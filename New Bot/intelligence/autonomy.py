import json
import math
import queue
import re
import threading
import time


class AutonomousTaskRunner:
    """
    Persistent goal executor. The language model chooses perception and
    movement tools on every decision cycle; this class only enforces lifecycle
    and physical-action safety boundaries.
    """

    CONTROL_TOOLS = {
        "start_autonomous_task",
        "stop_autonomous_task",
        "get_autonomous_task_status",
        "execute_movement_sequence",
        "stop_navigation",
    }
    VISUAL_TOOLS = {
        "inspect_visual_input",
        "describe_scene",
        "start_object_tracking",
        "get_object_tracking",
    }
    MAX_ACTION_DURATION = 0.40
    CAMERA_MAX_AGE = 1.5
    MAX_TOOL_CALLS_PER_DECISION = 4
    PLANNER_NAVIGATION_FALLBACK_DELAY = 5.0

    def __init__(self, provider, registry, perception):
        self.provider = provider
        self.registry = registry
        self.perception = perception
        self._lock = threading.RLock()
        self._motion_lock = threading.Lock()
        self._active = threading.Event()
        self._cancel = threading.Event()
        self._generation = 0
        self._worker = None
        self._status = {
            "active": False,
            "state": "idle",
            "goal": None,
            "message": "No autonomous task is active.",
            "decisions": 0,
            "tool_calls": 0,
            "last_tool": None,
        }

    def register_tools(self, registry):
        registry.register(
            name="start_autonomous_task",
            description=(
                "Start a persistent AI-directed physical task. Supply the user's "
                "goal in natural language. The AI will repeatedly observe the "
                "camera, select perception/tracking/movement tools, evaluate the "
                "results, and choose its next action. Use for goals such as "
                "following a moving target, finding and approaching an object, "
                "or visually searching an area. This is not a fixed follow or "
                "approach routine; the AI decides how to use the available tools."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "goal": {
                        "type": "string",
                        "description": "The complete goal and any constraints supplied by the user."
                    }
                },
                "required": ["goal"]
            },
            handler=self.start
        )
        registry.register(
            name="stop_autonomous_task",
            description="Cancel the active AI-directed task and immediately stop the motors.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=self.stop
        )
        registry.register(
            name="get_autonomous_task_status",
            description="Read the active autonomous goal, current state, and most recent action.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=self.get_status
        )

    def _set_status(self, **values):
        with self._lock:
            self._status.update(values)

    def get_status(self):
        with self._lock:
            return dict(self._status)

    def start(self, goal):
        goal = str(goal).strip()
        if not goal:
            return {"success": False, "message": "An autonomous goal is required."}

        # A new explicit user goal supersedes the previous autonomous goal.
        # Invalidate the old worker before starting the replacement so it
        # cannot issue stale movement commands after the handoff.
        with self._lock:
            replacing_active_goal = self._active.is_set()
        if replacing_active_goal:
            print("[AUTONOMY] Replacing the active goal with a new user goal.", flush=True)
            self.stop()

        with self._lock:
            if self._active.is_set():
                return {
                    "success": False,
                    "message": "Another autonomous task became active; the new goal was not started.",
                    "goal": self._status.get("goal"),
                }
            self._generation += 1
            generation = self._generation
            self._cancel.clear()
            self._active.set()
            self._status = {
                "active": True,
                "state": "starting",
                "goal": goal,
                "message": "Autonomous task starting.",
                "decisions": 0,
                "tool_calls": 0,
                "last_tool": None,
            }
            self._worker = threading.Thread(
                target=self._run,
                args=(goal, generation),
                name="robot-autonomous-task",
                daemon=True,
            )
            self._worker.start()

        print(f"[AUTONOMY] Started goal: {goal}", flush=True)
        return {"success": True, "status": "started", "goal": goal}

    def _cleanup_tracking(self):
        if "stop_all_object_tracking" in self.registry.list_tools():
            return self.registry.execute("stop_all_object_tracking", {})
        return None

    def stop(self):
        with self._lock:
            was_active = self._active.is_set()
            self._generation += 1
            self._cancel.set()
            self._active.clear()
            self._status.update({
                "active": False,
                "state": "stopped",
                "message": "Autonomous task cancelled by user.",
            })

        # Cancel any independently running visual-navigation worker before
        # taking the shared motor controller. Its own generation guard prevents
        # stale navigation commands from being issued after this point.
        if "stop_navigation" in self.registry.list_tools():
            self.registry.execute("stop_navigation", {})

        # Advance the generation before taking the motion lock. Any worker
        # waiting to dispatch a command will then fail its generation check.
        with self._motion_lock:
            result = self.registry.execute("stop_robot", {})
        self._cleanup_tracking()
        print("[AUTONOMY] Stop requested.", flush=True)
        return {
            "success": bool(result.get("success")),
            "was_active": was_active,
            "motor_stop": result,
            "message": "Autonomous task cancelled and stop command sent.",
        }

    def _stop_if_current(self, generation):
        if "stop_navigation" in self.registry.list_tools():
            self.registry.execute("stop_navigation", {})
        with self._motion_lock:
            if self._cancel.is_set() or generation != self._generation:
                return False
            self.registry.execute("stop_robot", {})
            return True

    def _camera_is_fresh(self):
        status = self.perception.get_status()
        age = status.get("frame_age_seconds")
        return (
            status.get("running") is True
            and age is not None
            and age <= self.CAMERA_MAX_AGE
        ), status

    @staticmethod
    def _navigation_request_from_goal(goal):
        text = str(goal).strip().lower()
        # Compound constraints need the full planner; only fast-path a single,
        # unambiguous target-navigation intent.
        if re.search(r"\b(and|but|while|without|then|after|before)\b", text):
            return None
        patterns = (
            (r"\b(?:follow|track|stay\s+with)\s+(?:the|a|an)\s+(.+)$", True),
            (r"\b(?:follow|track|stay\s+with)\s+(.+)$", True),
            (r"\b(?:drive|go|move|navigate|head)\s+(?:over\s+)?(?:to|towards?)\s+(?:the|a|an)\s+(.+)$", False),
            (r"\b(?:drive|go|move|navigate|head)\s+(?:over\s+)?(?:to|towards?)\s+(.+)$", False),
            (r"\bapproach\s+(?:the|a|an)\s+(.+)$", False),
            (r"\bapproach\s+(.+)$", False),
        )
        for pattern, maintain_target in patterns:
            match = re.search(pattern, text)
            if match:
                target = re.sub(r"[.!?,;]+$", "", match.group(1)).strip()
                target = re.sub(r"\s+(?:please|now)$", "", target).strip()
                if target:
                    return {
                        "target": target,
                        "maintain_target": maintain_target,
                        "stop_area_ratio": 0.30 if maintain_target else 0.12,
                    }
        return None

    def _request_planner(self, messages, schemas, goal, generation):
        """Keep visual navigation progressing while a slow local model thinks."""
        result_queue = queue.Queue(maxsize=1)

        def request():
            try:
                result_queue.put((True, self.provider.chat(messages, tools=schemas)))
            except Exception as error:
                result_queue.put((False, error))

        threading.Thread(
            target=request,
            name=f"robot-planner-{generation}",
            daemon=True,
        ).start()

        fallback_request = self._navigation_request_from_goal(goal)
        fallback_result = None
        fallback_attempted = False
        started_at = time.monotonic()

        while self._active.is_set() and not self._cancel.is_set() and generation == self._generation:
            try:
                succeeded, payload = result_queue.get(timeout=0.10)
                if succeeded:
                    return payload, fallback_result
                raise payload
            except queue.Empty:
                if (
                    fallback_request is not None
                    and not fallback_attempted
                    and time.monotonic() - started_at >= self.PLANNER_NAVIGATION_FALLBACK_DELAY
                    and "drive_toward_target" in self.registry.list_tools()
                ):
                    fallback_attempted = True
                    print(
                        "[AUTONOMY] Planner is still responding; starting the user's "
                        f"explicit visual-navigation goal as a background fallback: {fallback_request}",
                        flush=True,
                    )
                    fallback_result = self.registry.execute(
                        "drive_toward_target", fallback_request
                    )
                    print(
                        f"[AUTONOMY] Background navigation fallback result: {fallback_result}",
                        flush=True,
                    )
                    if self._tool_succeeded(fallback_result):
                        self._set_status(
                            state="acting",
                            message=(
                                "Visual navigation is running while the AI planner "
                                "continues evaluating the goal."
                            ),
                        )

        return None, fallback_result

    @staticmethod
    def _decode_arguments(tool_call):
        function = tool_call.get("function", {})
        name = function.get("name")
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = None
        return name, arguments

    @staticmethod
    def _tool_succeeded(result):
        if not result.get("success"):
            return False
        payload = result.get("result")
        return not isinstance(payload, dict) or payload.get("success", True) is not False

    def _navigation_status(self):
        if "get_navigation_status" not in self.registry.list_tools():
            return None
        result = self.registry.execute("get_navigation_status", {})
        if not result.get("success") or not isinstance(result.get("result"), dict):
            return None
        return result["result"]

    def _safe_execute(self, name, arguments, generation, visual_observed):
        if self._cancel.is_set() or generation != self._generation:
            return {"success": False, "tool": name, "error": "Task was cancelled."}, visual_observed

        if name in ("move_robot", "stop_robot"):
            # A direct AI-selected motor command takes ownership from the
            # background target-navigation capability first.
            if "stop_navigation" in self.registry.list_tools():
                self.registry.execute("stop_navigation", {})
            with self._motion_lock:
                if self._cancel.is_set() or generation != self._generation:
                    return {
                        "success": False,
                        "tool": name,
                        "error": "Task was cancelled before the motion command was dispatched.",
                    }, visual_observed

                if name == "stop_robot":
                    return self.registry.execute(name, arguments), visual_observed

                fresh, status = self._camera_is_fresh()
                if not fresh:
                    return {
                        "success": False,
                        "tool": name,
                        "error": (
                            "Movement blocked because the camera is unavailable or stale: "
                            f"{status.get('frame_age_seconds')!r}s old."
                        ),
                    }, visual_observed
                if not visual_observed:
                    return {
                        "success": False,
                        "tool": name,
                        "error": "Movement requires a fresh visual observation after the previous movement.",
                    }, visual_observed

                try:
                    linear = float(arguments.get("linear", 0.0))
                    angular = float(arguments.get("angular", 0.0))
                    if not math.isfinite(linear) or not math.isfinite(angular):
                        raise ValueError("Movement values must be finite.")
                    arguments["linear"] = max(-1.0, min(1.0, linear))
                    arguments["angular"] = max(-1.0, min(1.0, angular))
                    requested_duration = arguments.get("duration")
                    if requested_duration is None:
                        duration = self.MAX_ACTION_DURATION
                    else:
                        duration = float(requested_duration)
                        if not math.isfinite(duration) or duration <= 0:
                            raise ValueError("Movement duration must be finite and positive.")
                        duration = min(duration, self.MAX_ACTION_DURATION)
                    arguments["duration"] = duration
                except (TypeError, ValueError) as error:
                    return {"success": False, "tool": name, "error": str(error)}, visual_observed

                result = self.registry.execute(name, arguments)
                return result, False

        result = self.registry.execute(name, arguments)
        if self._cancel.is_set() or generation != self._generation:
            if name == "start_object_tracking":
                self._cleanup_tracking()
            return {
                "success": False,
                "tool": name,
                "error": "Task was cancelled while the tool was running.",
            }, visual_observed
        if name in self.VISUAL_TOOLS and self._tool_succeeded(result):
            # A tracker miss only returns the last-known box; it is not a
            # current visual confirmation of the scene after movement.
            tracking_payload = result.get("result", {})
            if name != "get_object_tracking" or tracking_payload.get("visible") is True:
                visual_observed = True
        return result, visual_observed

    @staticmethod
    def _initial_visual_query_from_goal(goal):
        """Extract the manipulated object for a first, targeted visual inspection."""
        text = str(goal).strip().lower()
        patterns = (
            r"\\b(?:push|nudge|shove|guide|herd|roll|bump)\\s+(?:(?:the|a|an|that|this)\\s+)?(.+?)(?=\\s+(?:into|toward|towards|to|through|over|around|away|back|forward)\\b|[.!?,;]|$)",
        )
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                query = re.sub(r"\\s+", " ", match.group(1)).strip(" .,!?:;")
                if query:
                    return query
        return None

    def _collect_goal_observation(self, goal, generation, visual_observed):
        """Collect live scene evidence before asking the planner to choose an action."""
        observations = {}
        calls = [("describe_scene", {})]
        target_query = self._initial_visual_query_from_goal(goal)
        if target_query:
            calls.append(("inspect_visual_input", {"instruction": target_query}))

        for name, arguments in calls:
            if name not in self.registry.list_tools():
                continue
            result, visual_observed = self._safe_execute(
                name, arguments, generation, visual_observed
            )
            observations[name] = result
            print(
                f"[AUTONOMY] Automatic goal observation via {name}: {result}",
                flush=True,
            )
            if self._cancel.is_set() or generation != self._generation:
                break
        return observations, visual_observed

    def _run(self, goal, generation):
        system_prompt = (
            "You are the real-time autonomous decision-making system of a mobile robot. "
            "Your task is to achieve the user's goal by choosing among the provided "
            "perception, tracking, and movement tools. This is an ongoing observe-plan-act "
            "loop, not a fixed behavior. Decide what to inspect, which tracking method to "
            "use, whether to move, how to search, and when the goal is actually complete.\n\n"
            "OPERATING RULES:\n"
            "GOAL UNDERSTANDING AND TOOL SELECTION:\n"
            "Before acting, translate the user's request into an outcome, the objects "
            "involved, their required spatial relationship, and the evidence needed to "
            "verify success. Distinguish navigation (reach/follow one target), interaction "
            "(move or push an object), avoidance (increase separation from a class of "
            "objects), search, and terrain traversal. Do not reduce every verb to "
            "drive_toward_target. Choose tools based on what information or physical "
            "action is actually missing, then re-plan from the result.\n"
            "For compound goals involving multiple objects or a destination, inspect each "
            "entity separately before moving. For example, for 'push the yellow ball into "
            "that doorway', inspect 'yellow ball' and inspect 'doorway' (or 'door' if that "
            "is the detector's available label), compare their image positions, and establish "
            "whether the opening and a plausible approach path are visible. Track the ball "
            "if it remains visible. This is a contact-interaction task, not a simple approach: "
            "do not drive straight at the ball using drive_toward_target as if reaching it "
            "were the goal. If the scene supports a cautious attempt, use small movement "
            "pulses to reposition toward the side opposite the intended push direction, "
            "re-observe, then apply only brief low-speed contact pulses and verify that the "
            "ball visibly moves toward the opening. Stop and re-plan if alignment, clearance, "
            "or the ball's motion cannot be judged. Never claim success merely because the "
            "robot reached the ball; success requires visual evidence that the ball entered "
            "or moved through the requested opening.\n"
            "For avoidance goals such as 'run away from anything yellow', use "
            "inspect_visual_input with a color-only query such as 'yellow objects' to find "
            "all currently detected objects whose image regions match the yellow color "
            "filter. Color matching is applied to pixels inside each YOLOE detection box; "
            "it is not a semantic color label from YOLOE. Combine color and object queries "
            "when useful (for example, 'yellow ball'). Do not query 'anything yellow': "
            "normalize that to 'yellow objects'. Consider all matching objects, choose a "
            "direction that increases separation based on their current image positions "
            "and visible free space, move in short pulses, and inspect again after every "
            "pulse. If no direction can be assessed as reasonably clear, stop rather than "
            "guess. Do not declare the area clear merely because one yellow object left "
            "the frame; check for other yellow detections.\n"
            "For requests to climb, jump, step over, lift, grasp, or manipulate an object, "
            "first check whether the robot has the required mechanical capability and "
            "sensing. This platform currently exposes wheeled drive and camera-based "
            "perception only: it has no legs, arm, gripper, force/contact sensor, depth "
            "sensor, or obstacle-ranging sensor. Do not attempt to climb over a box, ram "
            "an obstacle, or pretend a drive pulse is a climbing capability. Explain that "
            "the requested physical action is unsupported and stop safely. Pushing a small "
            "lightweight object may be attempted only as a cautious, visually monitored "
            "contact interaction when the object, destination, and path are clear; it is "
            "not force-controlled manipulation.\n"
            "Use drive_toward_target for a simple one-target approach or follow when its "
            "closed-loop behavior matches the goal. Use inspect_visual_input and "
            "start_object_tracking to establish object identity and relationships. For "
            "compound, multi-object, avoidance, or contact-interaction goals, begin with "
            "fresh inspection of the relevant entities instead of fast-pathing to one "
            "target. Use move_robot for deliberate repositioning, avoidance, or short "
            "interaction pulses that need a fresh observation between them. Do not use "
            "open-loop timed movement for uncertain object interaction or avoidance. Use "
            "search_for_target when the target is absent, and stop_robot whenever the plan "
            "becomes uncertain. Prefer the smallest set of tools that answers the next "
            "concrete question; do not repeatedly inspect the same unchanged scene or "
            "poll tracking without making a decision.\n"
            "0. The first planner response MUST select a tool that obtains fresh visual "
            "evidence or starts a visual navigation action; never answer with ordinary "
            "prose before acting. For a clear drive-to/approach goal with a named target, "
            "you may call drive_toward_target immediately because it performs its own "
            "target acquisition and closed-loop steering. For follow, search, or ambiguous "
            "goals, begin with search_for_target, start_object_tracking, inspect_visual_input, "
            "or describe_scene and then choose the appropriate movement strategy.\n"
            "1. Observe before moving. After every movement, obtain a new visual observation "
            "before issuing another movement command.\n"
            "2. YOLOE + ByteTrack is the only object detector and tracker. Use its "
            "live detections, bounding boxes, and stable track IDs for target selection "
            "and reacquisition. There is no secondary vision model or optical-flow "
            "fallback. If YOLOE does not detect a requested object, do not pretend it "
            "is visible; search deliberately or explain that it is outside the detector's "
            "recognized vocabulary. If start_object_tracking fails, use its "
            "available_labels list to see whether YOLOE recognized the target under a "
            "nearby label; try that label only when it clearly refers to the same object. "
            "Otherwise do not invent a tracking_id, do not start navigation toward an "
            "unseen target, and explain that YOLOE did not recognize it. The "
            "inspect_visual_input tool accepts either 'target' or 'instruction' as its "
            "query argument.\n"
            "3. Use bounding-box position to reason about target direction. Apparent box "
            "size/area is only a rough relative-proximity cue; it is not a metric distance. "
            "Never invent centimeters or other measured distances.\n"
            "4. Interpret the user's requested behavior from their words; do not treat "
            "every target-directed request as the same task. 'Follow', 'keep following', "
            "'stay with', or 'keep up with' means persistent following: continue tracking "
            "indefinitely until the user cancels or changes the goal. If the target gets "
            "close, stop the motors temporarily but keep tracking. If it later moves away, "
            "resume movement automatically to follow it. A temporary hold is NEVER task "
            "completion. Use drive_toward_target with maintain_target=true for this kind "
            "of goal, or implement the same observe/hold/resume behavior with the other "
            "tools. 'Go to', 'approach', or 'reach' normally means a one-time approach: "
            "move toward the target and stop when the requested closeness is reached; do "
            "not resume just because it later moves unless the user asked you to keep "
            "following it. If the user says 'stay near' or asks to maintain a distance, "
            "treat that as persistent maintenance, not a one-time approach. Use the "
            "reported normalized center and apparent_size_ratio to decide whether to "
            "turn, advance, or hold. Apparent size is relative, not metric distance.\n"
            "5. If the target is not visible or disappears, choose how to reacquire it "
            "from the available toolbox. You may inspect the current scene, inspect a "
            "target-specific label, use search_for_target, or combine a deliberate "
            "movement pulse with a fresh observation. search_for_target performs an "
            "adaptive in-place sweep: it uses the last image bearing and its learned "
            "relationship to prior turn commands when available, rotates in short pulses, "
            "alternates sweep direction, and evaluates each new YOLOE frame before turning "
            "again. Choose search_effort_seconds according to the goal and initial_direction "
            "as learned, left, or right; prefer learned unless evidence suggests otherwise. "
            "drive_toward_target uses the same reacquisition capability automatically. "
            "Search is bounded and never drives forward; if evidence remains insufficient, "
            "stop safely and report that the target was not found. Never invent a detection.\n"
            "6. Every autonomous movement is physically limited to a short pulse (at most "
            "0.40 seconds) by the controller. Use conservative, purposeful commands and "
            "re-observe between pulses.\n"
            "7. The robot currently has no ultrasonic distance sensor connected. Do not "
            "claim ultrasonic readings or guaranteed obstacle avoidance. Do not move when "
            "camera observations are unavailable or stale. Stop if the situation is unsafe "
            "or cannot be assessed.\n"
            "8. Use stop_robot to stop when holding position, when a search is uncertain, "
            "or when the goal is complete. A temporary stop does not end a follow goal.\n"
            "9. Do not poll get_object_tracking repeatedly without making a decision. "
            "One tracking result is a fresh observation: if the target is visible, decide "
            "whether to move or hold; if it is lost, choose a deliberate search or "
            "reacquisition action. Do not call get_object_tracking more than once in a "
            "row unless you have just moved or the previous result indicated a transition. "
            "Release ByteTrack-backed tracking sessions with stop_object_tracking or "
            "stop_all_object_tracking when no longer needed. "
            "10. You have a general-purpose drive_toward_target tool available. Use it "
            "when its closed-loop visual steering is the best way to reach a named "
            "target. It searches in place if the target is not initially visible and "
            "performs a bounded in-place search if tracking is lost. Set maintain_target=true "
            "for persistent follow/stay-near goals; "
            "this keeps the task alive while holding close and resumes when the target "
            "moves away. Leave maintain_target=false for a one-time approach or drive-to "
            "goal, which ends at the chosen visual-size threshold. Choose stop_area_ratio "
            "based on the requested relative closeness. This is optional: you may instead "
            "combine tracking, visual inspection, and move_robot commands whenever "
            "that better fits the task. Check get_navigation_status when monitoring "
            "an active navigation run. If you need to issue a different motor strategy, "
            "call stop_robot first; it also cancels active visual navigation. "
            "11. A successful tool response that says a background navigation task was "
            "started is NOT evidence that the target was found or the goal was achieved. "
            "After calling drive_toward_target or search_for_target, use "
            "get_navigation_status to verify the worker's result. A search result of "
            "target_found is an observation, not task completion: continue planning from "
            "the returned detection. Never return TASK_COMPLETE while navigation is "
            "active or in starting/loading/searching/tracking/holding/reorienting states. "
            "For a one-time approach, completion requires active=false and state='arrived' "
            "or 'completed'. If navigation ends in target_not_found, target_lost, error, "
            "or limit_reached, report failure or safely abort; do not claim success. "
            "Persistent follow goals remain active until the user cancels or changes them. "
            "Continue selecting tools until the goal is achieved, the user cancels, or "
            "safe progress is not possible. When genuinely complete, respond with "
            "'TASK_COMPLETE: ' followed by a concise result. If you must abandon safely, "
            "respond with 'TASK_ABORT: ' and explain why. Do not end with an ordinary "
            "status sentence while the goal remains active."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "USER GOAL: " + goal},
        ]

        available = [
            name for name in self.registry.list_tools()
            if name not in self.CONTROL_TOOLS
        ]
        schemas = self.registry.get_schemas(available)
        visual_observed = False
        # Object-interaction verbs require at least one accepted physical
        # movement command before the planner may report completion.
        requires_contact_action = bool(re.search(
            r"\b(push|nudge|shove|guide|herd|"
            r"move\s+(?:the|a|an|that|this)\s+\w+|"
            r"place|put|position|bring|carry|pick\s+up|grab|lift|grasp)\b",
            goal.lower()
        ))
        physical_action_performed = False
        idle_decisions = 0
        consecutive_failures = 0
        last_tool_name = None
        navigation_requested = False
        search_requested = False
        navigation_fast_path_attempted = False
        initial_observation_done = False

        try:
            print(f"[AUTONOMY] Worker entered for generation {generation}; available tools: {available}", flush=True)
            while self._active.is_set() and not self._cancel.is_set() and generation == self._generation:
                fresh, camera_status = self._camera_is_fresh()
                print(f"[AUTONOMY] Camera gate: fresh={fresh}, status={camera_status}", flush=True)
                if not fresh:
                    self._stop_if_current(generation)
                    if generation == self._generation:
                        self._set_status(
                            state="error",
                            message=(
                                "Autonomous task stopped: camera is unavailable or stale "
                                f"({camera_status.get('frame_age_seconds')!r}s)."
                            ),
                        )
                    break

                # Simple one-target navigation performs its own acquisition.
                # Other goals receive an actual scene observation before the
                # language model is asked to decide what to do first.
                if (
                    not initial_observation_done
                    and self._navigation_request_from_goal(goal) is None
                ):
                    initial_observation_done = True
                    observations, visual_observed = self._collect_goal_observation(
                        goal, generation, visual_observed
                    )
                    messages.append({
                        "role": "user",
                        "content": (
                            "LIVE INITIAL OBSERVATION (collected by the runtime before "
                            "planning): "
                            + json.dumps(observations, ensure_ascii=False)
                            + ". Use this evidence to identify the relevant object(s) "
                            "and choose a concrete next tool. Do not merely announce "
                            "readiness. Do not assume an object is visible unless the "
                            "inspection result confirms a detection."
                        ),
                    })

                # A plainly stated follow/approach/drive-to target already maps
                # unambiguously to the closed-loop navigation adapter. Start it now,
                # without waiting for an LLM planner round-trip. Ambiguous or compound
                # goals still go through the full AI planner below.
                if not navigation_fast_path_attempted:
                    navigation_fast_path_attempted = True
                    direct_navigation = self._navigation_request_from_goal(goal)
                    if (
                        direct_navigation is not None
                        and "drive_toward_target" in self.registry.list_tools()
                    ):
                        print(
                            "[AUTONOMY] Fast-pathing explicit target navigation "
                            f"without an initial planner request: {direct_navigation}",
                            flush=True,
                        )
                        fast_result = self.registry.execute(
                            "drive_toward_target", direct_navigation
                        )
                        if self._tool_succeeded(fast_result):
                            navigation_requested = True
                            self._set_status(
                                state="acting",
                                message=(
                                    "Starting visual navigation immediately; the "
                                    "planner is not on the motor-command critical path."
                                ),
                                last_tool="drive_toward_target",
                            )
                        else:
                            print(
                                "[AUTONOMY] Direct navigation fast path could not start; "
                                f"falling back to AI planning: {fast_result}",
                                flush=True,
                            )

                # Once the closed-loop navigation adapter has accepted a goal,
                # let it own continuous steering. Do not ask the language model to
                # declare success prematurely or issue competing motor commands on
                # every planner cycle. The autonomous task remains alive throughout
                # persistent follow/hold states and exits only on a terminal result.
                if navigation_requested:
                    navigation_status = self._navigation_status()
                    if navigation_status is None:
                        self._stop_if_current(generation)
                        if generation == self._generation:
                            self._set_status(
                                state="error",
                                message="Navigation status became unavailable; robot stopped."
                            )
                        break

                    navigation_state = navigation_status.get("state")
                    if navigation_status.get("active") is True:
                        self._set_status(
                            state="acting",
                            message=(
                                navigation_status.get("message")
                                or f"Visual navigation is active ({navigation_state})."
                            )
                        )
                        time.sleep(0.15)
                        continue

                    if navigation_state in {"target_found", "target_not_found"} and search_requested:
                        search_requested = False
                        navigation_requested = False
                        messages.append({
                            "role": "user",
                            "content": (
                                "The search_for_target action finished. Search result: "
                                + json.dumps(navigation_status, ensure_ascii=False)
                                + ". The robot is stopped. If the target was found, use "
                                "the returned detection to choose the next action. If it "
                                "was not found, inspect the current scene/available labels "
                                "or explain that it could not be located; do not repeat "
                                "the same search indefinitely."
                            ),
                        })
                        self._set_status(
                            state="thinking",
                            message="Target search completed; AI choosing the next action."
                        )
                        continue

                    if navigation_state in {"arrived", "completed"}:
                        self._set_status(
                            state="completed",
                            message=(
                                navigation_status.get("message")
                                or "Visual navigation completed successfully."
                            )
                        )
                        break

                    if navigation_state in {
                        "target_not_found", "target_lost", "error",
                        "limit_reached", "stopped"
                    }:
                        self._set_status(
                            state="aborted",
                            message=(
                                navigation_status.get("message")
                                or f"Visual navigation ended in state {navigation_state}."
                            )
                        )
                        break

                    self._set_status(
                        state="acting",
                        message=(
                            "Waiting for visual navigation to report a terminal state "
                            f"(current state: {navigation_state})."
                        )
                    )
                    time.sleep(0.15)
                    continue

                self._set_status(state="thinking", message="AI evaluating the latest observations.")
                try:
                    print(f"[AUTONOMY] Requesting planner decision {self._status.get('decisions', 0) + 1}; tool schemas={len(schemas)}", flush=True)
                    response, fallback_result = self._request_planner(
                        messages, schemas, goal, generation
                    )
                    if fallback_result is not None:
                        navigation_requested = self._tool_succeeded(fallback_result)
                    if response is None:
                        break
                    print(
                        "[AUTONOMY] Planner response: "
                        f"tool_calls={len(response.get('tool_calls', []))}, "
                        f"content={(response.get('content') or '')[:500]!r}",
                        flush=True
                    )
                except Exception as error:
                    print(f"[AUTONOMY] Planner request failed: {error}", flush=True)
                    self._stop_if_current(generation)
                    if generation == self._generation:
                        self._set_status(state="error", message=f"AI decision request failed: {error}")
                    break

                tool_calls = response.get("tool_calls", [])
                if not tool_calls:
                    answer = (response.get("content") or "").strip()
                    if answer.startswith("TASK_COMPLETE:"):
                        if requires_contact_action and not physical_action_performed:
                            messages.append({
                                "role": "assistant",
                                "content": answer,
                            })
                            messages.append({
                                "role": "user",
                                "content": (
                                    "This goal requires physical object interaction, "
                                    "but no movement command has been accepted. You "
                                    "cannot claim completion. If the interaction is "
                                    "safe and supported, choose a cautious physical "
                                    "action and verify its result. If it is unsupported "
                                    "or unsafe, return TASK_ABORT with the reason."
                                ),
                            })
                            idle_decisions += 1
                            if idle_decisions >= 3:
                                self._stop_if_current(generation)
                                if generation == self._generation:
                                    self._set_status(
                                        state="error",
                                        message=(
                                            "AI repeatedly claimed object interaction "
                                            "complete without any physical action; "
                                            "robot stopped."
                                        ),
                                    )
                                break
                            continue

                        # A goal cannot be declared complete from an old view.
                        # visual_observed is cleared after every autonomous
                        # movement command and becomes true only after a fresh
                        # successful perception/tracking tool result.
                        if not visual_observed:
                            messages.append({
                                "role": "assistant",
                                "content": answer,
                            })
                            messages.append({
                                "role": "user",
                                "content": (
                                    "Completion is not verified. You have not "
                                    "provided a successful fresh visual observation "
                                    "for the current robot state. Do not claim success. "
                                    "Use an appropriate perception tool now, evaluate "
                                    "the actual result, and only then decide whether "
                                    "the goal is complete or must continue/abort."
                                ),
                            })
                            idle_decisions += 1
                            if idle_decisions >= 3:
                                self._stop_if_current(generation)
                                if generation == self._generation:
                                    self._set_status(
                                        state="error",
                                        message=(
                                            "AI repeatedly attempted to complete the "
                                            "goal without fresh visual verification; "
                                            "robot stopped."
                                        ),
                                    )
                                break
                            continue

                        if navigation_requested:
                            navigation_status = self._navigation_status()
                            navigation_state = (
                                navigation_status.get("state")
                                if navigation_status is not None else None
                            )
                            navigation_active = (
                                navigation_status.get("active") is True
                                if navigation_status is not None else True
                            )
                            successful_terminal_states = {"arrived", "completed"}
                            failed_terminal_states = {
                                "target_not_found", "target_lost", "error",
                                "limit_reached", "stopped"
                            }
                            if navigation_active or navigation_state not in (
                                successful_terminal_states | failed_terminal_states
                            ):
                                messages.append({
                                    "role": "assistant",
                                    "content": answer,
                                })
                                messages.append({
                                    "role": "user",
                                    "content": (
                                        "You cannot mark this goal complete yet. The "
                                        "navigation tool only acknowledges that its worker "
                                        "started. Current navigation status: "
                                        + json.dumps(
                                            navigation_status or {
                                                "active": None,
                                                "state": "unavailable"
                                            },
                                            ensure_ascii=False
                                        )
                                        + ". If it is active, monitor it with "
                                        "get_navigation_status and continue the goal. "
                                        "If it ended unsuccessfully, report TASK_ABORT "
                                        "with the actual reason. Only claim completion "
                                        "after a successful terminal navigation state."
                                    ),
                                })
                                idle_decisions += 1
                                if idle_decisions >= 3:
                                    self._stop_if_current(generation)
                                    if generation == self._generation:
                                        self._set_status(
                                            state="error",
                                            message=(
                                                "AI attempted to declare navigation "
                                                "complete without verified arrival; robot stopped."
                                            ),
                                        )
                                    break
                                continue
                            if navigation_state in failed_terminal_states:
                                self._stop_if_current(generation)
                                if generation == self._generation:
                                    reason = (
                                        navigation_status.get("message")
                                        or f"Navigation ended in state {navigation_state}."
                                    )
                                    self._set_status(
                                        state="aborted",
                                        message=f"Navigation did not complete: {reason}",
                                    )
                                break

                        self._stop_if_current(generation)
                        if generation == self._generation:
                            self._set_status(state="completed", message=answer[len("TASK_COMPLETE:"):].strip() or "Goal completed.")
                        break
                    if answer.startswith("TASK_ABORT:"):
                        self._stop_if_current(generation)
                        if generation == self._generation:
                            self._set_status(state="aborted", message=answer[len("TASK_ABORT:"):].strip() or "Task safely abandoned.")
                        break

                    idle_decisions += 1
                    print(f"[AUTONOMY] Planner returned no tool call (idle {idle_decisions}/3): {answer[:500]!r}", flush=True)
                    messages.append({"role": "assistant", "content": answer})
                    # A prose-only planner response must not cause an identical
                    # decision retry with no new evidence. Refresh perception and
                    # put the result into the planner context before asking again.
                    refreshed_observations, visual_observed = self._collect_goal_observation(
                        goal, generation, visual_observed
                    )
                    follow_up = (
                        "The goal is still active, and your previous response did not "
                        "select a tool. A new live observation has been collected: "
                        + json.dumps(refreshed_observations, ensure_ascii=False)
                        + ". Choose one concrete perception or action tool that advances "
                        "the original user goal now. Do not respond with readiness or "
                        "planning narration. If the goal cannot safely be attempted, "
                        "return TASK_ABORT: with the specific reason. Only return "
                        "TASK_COMPLETE: when the requested outcome is verified."
                    )
                    if fallback_result is not None:
                        follow_up += (
                            " Runtime note: visual navigation was started while your "
                            "planner response was pending. Result: "
                            + json.dumps(fallback_result, ensure_ascii=False)
                            + ". You may monitor it, stop it, or take over with another strategy."
                        )
                    messages.append({"role": "user", "content": follow_up})
                    if idle_decisions >= 3:
                        self._stop_if_current(generation)
                        if generation == self._generation:
                            self._set_status(
                                state="error",
                                message="AI repeatedly returned without selecting an action; robot stopped.",
                            )
                        break
                    continue

                idle_decisions = 0
                too_many_tool_calls = len(tool_calls) > self.MAX_TOOL_CALLS_PER_DECISION
                if too_many_tool_calls:
                    tool_calls = tool_calls[:self.MAX_TOOL_CALLS_PER_DECISION]

                raw_message = None if too_many_tool_calls else response.get("raw", {}).get("message")
                messages.append(raw_message or {
                    "role": "assistant",
                    "content": response.get("content", ""),
                    "tool_calls": tool_calls,
                })

                for tool_call in tool_calls:
                    if self._cancel.is_set() or generation != self._generation:
                        break
                    name, arguments = self._decode_arguments(tool_call)
                    if name not in available or not isinstance(arguments, dict):
                        result = {
                            "success": False,
                            "tool": name,
                            "error": "Tool is unavailable or arguments are invalid.",
                        }
                    elif name == "get_object_tracking" and last_tool_name == "get_object_tracking":
                        # A repeated tracker poll adds no new information: the
                        # ByteTrack is already updating with each YOLOE inference.
                        # Return control to the planner so it chooses an action.
                        result = {
                            "success": False,
                            "tool": name,
                            "error": (
                                "You already received a current tracking observation. "
                                "Do not poll again without moving or using another "
                                "perception tool. Decide whether to move, hold, search, "
                                "or reacquire using the observation already provided."
                            ),
                        }
                    else:
                        print(f"[AUTONOMY] AI selected {name}: {arguments}", flush=True)
                        result, visual_observed = self._safe_execute(
                            name, arguments, generation, visual_observed
                        )
                    last_tool_name = name
                    if (
                        name == "move_robot"
                        and self._tool_succeeded(result)
                        and abs(float(arguments.get("linear", 0.0))) > 0.05
                    ):
                        # A non-zero linear pulse is required for a push/placement
                        # attempt; merely turning or starting visual navigation
                        # does not count as having physically interacted.
                        physical_action_performed = True
                    if name == "drive_toward_target" and self._tool_succeeded(result):
                        navigation_requested = True
                        search_requested = False
                    elif name == "search_for_target" and self._tool_succeeded(result):
                        navigation_requested = True
                        search_requested = True
                    elif name in ("move_robot", "stop_robot"):
                        # _safe_execute transfers motion ownership away from the
                        # visual-navigation worker before dispatching direct motion.
                        navigation_requested = False
                        search_requested = False

                    if self._cancel.is_set() or generation != self._generation:
                        break
                    with self._lock:
                        self._status["tool_calls"] += 1
                        self._status["last_tool"] = name
                        self._status["decisions"] += 1
                        self._status["state"] = (
                            "acting" if name in ("move_robot", "drive_toward_target")
                            else "observing"
                        )
                        self._status["message"] = (
                            f"AI used {name}: "
                            + ("success" if result.get("success") else result.get("error", "failed"))
                        )
                    print(f"[AUTONOMY] Tool result: {result}", flush=True)
                    messages.append({
                        "role": "tool",
                        "content": json.dumps(result, ensure_ascii=False),
                    })
                    if self._tool_succeeded(result):
                        consecutive_failures = 0
                    else:
                        consecutive_failures += 1
                        if consecutive_failures >= 5:
                            self._stop_if_current(generation)
                            if generation == self._generation:
                                self._set_status(
                                    state="error",
                                    message="Repeated tool failures; robot stopped for safety.",
                                )
                            return

                if fallback_result is not None:
                    messages.append({
                        "role": "user",
                        "content": (
                            "Runtime note: visual navigation was started while this "
                            "planner response was pending. Result: "
                            + json.dumps(fallback_result, ensure_ascii=False)
                            + ". You may monitor it, stop it, or take over with another strategy."
                        ),
                    })

                # Keep recent action/observation context without allowing an
                # indefinite task to grow the local model context forever.
                if len(messages) > 24:
                    messages = messages[:2] + messages[-18:]
                time.sleep(0.03)

        except Exception as error:
            print(f"[AUTONOMY] Task error: {type(error).__name__}: {error}", flush=True)
            self._stop_if_current(generation)
            if generation == self._generation:
                self._set_status(state="error", message=f"{type(error).__name__}: {error}")
        finally:
            # Do not let an old worker stop a newer task's movement.
            if generation == self._generation:
                try:
                    self._stop_if_current(generation)
                    self._cleanup_tracking()
                except Exception as error:
                    print(f"[AUTONOMY] Final cleanup failed: {error}", flush=True)
                with self._lock:
                    final_state = self._status.get("state")
                    if final_state in ("thinking", "acting", "observing", "starting"):
                        final_state = "stopped"
                    self._status["active"] = False
                    self._status["state"] = final_state
                    self._active.clear()
                print(f"[AUTONOMY] Task ended: {final_state}", flush=True)
