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
        "stop_navigation",
    }
    VISUAL_TOOLS = {
        "inspect_visual_input",
        "describe_scene",
        "start_object_tracking",
        "get_object_tracking",
    }
    MAX_ACTION_DURATION = 1.0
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
                "goal in natural language, plus recent conversation context when "
                "the goal contains references such as 'it', 'that one', or 'there'. "
                "The AI will repeatedly observe the camera, select perception, tracking, "
                "navigation, and movement tools, evaluate results, and choose its next "
                "action. It resolves references using conversation context and current "
                "sensor evidence; it does not assume old visual observations are still "
                "current."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "goal": {
                        "type": "string",
                        "description": "The user's latest requested outcome, in their own words."
                    },
                    "conversation_context": {
                        "type": "string",
                        "description": "Recent user/robot conversation needed to resolve references in the goal."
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

    def start(self, goal, conversation_context=""):
        goal = str(goal).strip()
        conversation_context = str(conversation_context or "").strip()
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
                args=(goal, generation, conversation_context),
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
            # Natural-language proximity requests are the same general
            # target-approach capability as "approach" or "drive toward".
            # Resolve the target phrase here so a simple navigation goal does
            # not wait for an LLM tool-call round trip before moving.
            (r"\b(?:get|move|come|draw)\s+(?:a\s+)?(?:little\s+)?closer\s+to\s+(?:the|a|an)\s+(.+)$", False),
            (r"\b(?:get|move|come|draw)\s+(?:a\s+)?(?:little\s+)?closer\s+to\s+(.+)$", False),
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
        """Run a planner request while reporting progress and preserving navigation."""
        result_queue = queue.Queue(maxsize=1)
        started_at = time.monotonic()

        def request():
            print(
                f"[AUTONOMY] Planner request started (generation={generation}, "
                f"messages={len(messages)}, tools={len(schemas)}).",
                flush=True,
            )
            try:
                result = self.provider.chat(messages, tools=schemas)
                elapsed = time.monotonic() - started_at
                print(
                    f"[AUTONOMY] Planner request completed in {elapsed:.1f}s "
                    f"(generation={generation}, tool_calls={len(result.get('tool_calls', []))}).",
                    flush=True,
                )
                result_queue.put((True, result))
            except Exception as error:
                elapsed = time.monotonic() - started_at
                print(
                    f"[AUTONOMY] Planner request failed after {elapsed:.1f}s "
                    f"(generation={generation}): {type(error).__name__}: {error}",
                    flush=True,
                )
                result_queue.put((False, error))

        threading.Thread(
            target=request,
            name=f"robot-planner-{generation}",
            daemon=True,
        ).start()

        fallback_request = self._navigation_request_from_goal(goal)
        fallback_result = None
        fallback_attempted = False
        last_heartbeat = started_at

        while self._active.is_set() and not self._cancel.is_set() and generation == self._generation:
            try:
                succeeded, payload = result_queue.get(timeout=0.10)
                if succeeded:
                    return payload, fallback_result
                raise payload
            except queue.Empty:
                elapsed = time.monotonic() - started_at
                if elapsed - (last_heartbeat - started_at) >= 5.0:
                    print(
                        f"[AUTONOMY] Still waiting for planner response "
                        f"(generation={generation}, elapsed={elapsed:.1f}s).",
                        flush=True,
                    )
                    last_heartbeat = time.monotonic()
                if (
                    fallback_request is not None
                    and not fallback_attempted
                    and elapsed >= self.PLANNER_NAVIGATION_FALLBACK_DELAY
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
    def _parse_text_tool_action(content, available_tools):
        """Recover a structured action only when the model names a real capability."""
        if not isinstance(content, str) or not content.strip():
            return None, None
        candidate = content.strip()
        if candidate.startswith("```"):
            candidate = "\n".join(
                line for line in candidate.splitlines()
                if not line.strip().startswith("```")
            ).strip()
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            start, end = candidate.find("{"), candidate.rfind("}")
            if start < 0 or end <= start:
                return None, None
            try:
                payload = json.loads(candidate[start:end + 1])
            except json.JSONDecodeError:
                return None, None
        if not isinstance(payload, dict):
            return None, None
        name = payload.get("name")
        arguments = payload.get("parameters", payload.get("arguments", {}))
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return None, None
        if name not in available_tools:
            return None, (
                f"The requested function '{name}' does not exist. "
                "Use only these exact registered tool names: "
                + ", ".join(sorted(available_tools))
            )
        return {"type": "function", "function": {"name": name, "arguments": arguments}}, None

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

    def _motor_status(self):
        if "get_motor_status" not in self.registry.list_tools():
            return None
        result = self.registry.execute("get_motor_status", {})
        if not result.get("success") or not isinstance(result.get("result"), dict):
            return None
        return result["result"]

    def _safe_execute(self, name, arguments, generation, visual_observed):
        if self._cancel.is_set() or generation != self._generation:
            return {"success": False, "tool": name, "error": "Task was cancelled."}, visual_observed

        if name in ("move_robot", "execute_movement_sequence", "stop_robot"):
            # All AI-issued motor commands share one ownership and validation
            # boundary. A sequence is a physical action, not an orchestration
            # control tool, and must be visible to the planner.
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
                    if name == "move_robot":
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
                    else:
                        steps = arguments.get("steps")
                        if not isinstance(steps, list) or not steps:
                            raise ValueError("A movement sequence must contain at least one step.")
                        if len(steps) > 32:
                            raise ValueError("A movement sequence may contain at most 32 steps.")
                        bounded_steps = []
                        for index, step in enumerate(steps, 1):
                            if not isinstance(step, dict):
                                raise ValueError(f"Movement step {index} must be an object.")
                            linear = float(step.get("linear", 0.0))
                            angular = float(step.get("angular", 0.0))
                            duration = float(step.get("duration", 0.0))
                            if not all(math.isfinite(value) for value in (linear, angular, duration)):
                                raise ValueError(f"Movement step {index} values must be finite.")
                            if duration <= 0:
                                raise ValueError(f"Movement step {index} duration must be positive.")
                            bounded_steps.append({
                                "linear": max(-1.0, min(1.0, linear)),
                                "angular": max(-1.0, min(1.0, angular)),
                                "duration": min(duration, self.MAX_ACTION_DURATION),
                            })
                        arguments["steps"] = bounded_steps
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

    def _collect_goal_observation(self, goal, generation, visual_observed):
        """Collect live scene evidence before asking the planner to choose an action."""
        observations = {}
        calls = [("describe_scene", {})]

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

    def _run(self, goal, generation, conversation_context=""):
        system_prompt = (
            "You are the autonomous action planner for a physical robot. Your job is to "
            "achieve the user's requested outcome by selecting and coordinating the "
            "available tools. The tools are your interface to the robot's body and senses. "
            "Use them as capabilities, not as a list of fixed tasks.\n\n"
            "For each decision, reason from the original goal and the latest tool results. "
            "Determine what is known, what remains uncertain, which observation or action "
            "would make useful progress, and which available tool best provides it. "
            "You may combine perception, tracking, navigation, and direct movement tools "
            "in whatever sequence the goal requires. Do not assume a tool's result proves "
            "more than it explicitly reports.\n\n"
            "Use the camera and perception tools to ground decisions in current evidence. "
            "After every movement, obtain a fresh visual observation before deciding on "
            "another movement. Use object detections, image positions, and track identities "
            "when available. Apparent image size is only a relative visual cue, not a "
            "measured distance. If the necessary object, relationship, path, or outcome "
            "cannot be established from available evidence, gather more information or "
            "stop safely rather than inventing it.\n\n"
            "Select tools by matching their documented capabilities to the next required "
            "step. Prefer a capability that performs the required action with its own "
            "closed-loop feedback over a sensing-only capability that merely prepares for "
            "another decision. The closed-loop navigation capability owns target acquisition "
            "and its YOLOE + ByteTrack tracking lifecycle; do not create a separate tracking "
            "session before using it for an approach or following action. Use "
            "inspect_visual_input when additional visual evidence is genuinely needed, and "
            "use direct movement or an ordered movement sequence when those are the "
            "appropriate available capabilities. Do not repeatedly call the same observation "
            "without a reason or repeat a failed action without adapting.\n\n"
            "All direct movement commands are constrained by the runtime. Use conservative "
            "commands and rely on tool results. Do not claim that a command acknowledgement "
            "proves physical movement. Do not claim completion until fresh evidence verifies "
            "the requested outcome. If the goal is achieved, respond exactly with "
            "'TASK_COMPLETE: ' followed by a concise result. If it cannot be achieved "
            "safely or the robot lacks the required physical capability, stop and respond "
            "with 'TASK_ABORT: ' followed by the specific reason. Otherwise, select the "
            "next useful tool call; use only exact function names and parameter schemas from the supplied tool definitions; never invent or rename a capability. Tool requests must be native tool calls, not JSON or prose in the response body. Do not narrate private reasoning."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    "RECENT CONVERSATION CONTEXT (use only to resolve references "
                    "and understand intent; it is not current sensor evidence):\n"
                    + (conversation_context or "No prior conversation context supplied.")
                    + "\n\nLATEST USER GOAL: " + goal
                ),
            },
        ]

        # Target navigation owns its own YOLOE + ByteTrack lifecycle.
        # Exposing a separate tracker session here created a dead-end path:
        # the planner could start observing and wait for another inference
        # instead of dispatching the navigation capability that already
        # performs acquisition, tracking, and movement.
        planner_internal_tools = {
            "start_object_tracking",
            "get_object_tracking",
        }
        available = [
            name for name in self.registry.list_tools()
            if name not in self.CONTROL_TOOLS
            and name not in planner_internal_tools
            and name != "get_camera_status"
        ]
        schemas = self.registry.get_schemas(available)
        visual_observed = False
        idle_decisions = 0
        consecutive_failures = 0
        last_tool_name = None
        navigation_requested = False
        search_requested = False
        movement_sequence_requested = False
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

                # Seed the planner with a current scene observation. The planner,
                # not goal-specific parsing, decides which additional perception or
                # action capabilities are needed for the requested outcome.
                if not initial_observation_done:
                    initial_observation_done = True
                    observations, visual_observed = self._collect_goal_observation(
                        goal, generation, visual_observed
                    )
                    messages.append({
                        "role": "user",
                        "content": (
                            "LIVE INITIAL OBSERVATION: "
                            + json.dumps(observations, ensure_ascii=False)
                            + ". Use this evidence with the original goal to choose "
                            "the next appropriate tool. Gather any further observations "
                            "you need using the available tools."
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
                if movement_sequence_requested:
                    motor_status = self._motor_status()
                    motor_state = motor_status.get("state") if motor_status else None
                    if motor_state in {"queued", "running"}:
                        self._set_status(
                            state="acting",
                            message=(
                                "Executing the AI-selected movement sequence "
                                f"(step {motor_status.get('current_step', 0)}"
                                f"/{motor_status.get('total_steps', 0)})."
                            ),
                        )
                        time.sleep(0.10)
                        continue
                    movement_sequence_requested = False
                    if motor_state == "completed":
                        refreshed_observations, visual_observed = self._collect_goal_observation(
                            goal, generation, False
                        )
                        messages.append({
                            "role": "user",
                            "content": (
                                "The movement sequence has completed and the motors are "
                                "stopped. Motor status: "
                                + json.dumps(motor_status, ensure_ascii=False)
                                + ". Fresh post-action observation: "
                                + json.dumps(refreshed_observations, ensure_ascii=False)
                                + ". Re-evaluate the original goal and select the next "
                                "appropriate capability. Do not assume the overall goal "
                                "is complete merely because this sequence completed."
                            ),
                        })
                        self._set_status(
                            state="thinking",
                            message="Movement sequence completed; evaluating the result.",
                        )
                        continue
                    if motor_state in {"error", "stopped"} or motor_status is None:
                        self._stop_if_current(generation)
                        if generation == self._generation:
                            detail = (
                                motor_status.get("last_error") if motor_status else None
                            ) or f"Motor sequence ended in state {motor_state or 'unavailable'}."
                            self._set_status(
                                state="aborted",
                                message=f"Movement sequence did not complete: {detail}",
                            )
                        break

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
                        # Navigation completion is completion of one capability
                        # step, not proof that the user's overall goal is complete.
                        # Return the terminal result to the planner so compound
                        # goals can continue with their next required action.
                        navigation_requested = False
                        search_requested = False
                        refreshed_observations, visual_observed = self._collect_goal_observation(
                            goal, generation, False
                        )
                        messages.append({
                            "role": "user",
                            "content": (
                                "The visual-navigation subtask has reached its terminal "
                                "approach state. The robot is stopped. Result: "
                                + json.dumps(navigation_status, ensure_ascii=False)
                                + ". Fresh post-navigation observation: "
                                + json.dumps(refreshed_observations, ensure_ascii=False)
                                + ". This does not by itself complete the original user "
                                "goal. Re-evaluate the original goal and choose the next "
                                "appropriate available capability. Obtain a fresh visual "
                                "observation if needed before any further movement."
                            ),
                        })
                        self._set_status(
                            state="thinking",
                            message="Navigation step completed; planner choosing the next step."
                        )
                        continue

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
                recovered_text_action = False
                text_action_error = None
                if not tool_calls:
                    recovered, text_action_error = self._parse_text_tool_action(
                        response.get("content", ""), available
                    )
                    if recovered is not None:
                        tool_calls = [recovered]
                        recovered_text_action = True
                        print(
                            "[AUTONOMY] Recovered structured action from text using "
                            f"registered capability '{recovered['function']['name']}'.",
                            flush=True,
                        )
                if not tool_calls:
                    answer = (response.get("content") or "").strip()
                    if answer.startswith("TASK_COMPLETE:"):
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
                    # Do not feed verbose free-form reasoning back into the model.
                    messages.append({
                        "role": "assistant",
                        "content": "Previous response did not invoke a registered tool or return a terminal task result.",
                    })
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
                        "the original user goal now. Available exact tool names: "
                        + ", ".join(sorted(available))
                        + ". Use a native tool call with the exact registered name and schema. "
                        + "Do not invent aliases or put a tool request in plain text. "
                        + (text_action_error or "")
                        + " Do not respond with readiness or planning narration. "
                        + "If the goal cannot safely be attempted, "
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

                raw_message = (
                    None if too_many_tool_calls or recovered_text_action
                    else response.get("raw", {}).get("message")
                )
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
                    if name == "execute_movement_sequence" and self._tool_succeeded(result):
                        movement_sequence_requested = True
                        navigation_requested = False
                        search_requested = False
                    elif name == "drive_toward_target" and self._tool_succeeded(result):
                        navigation_requested = True
                        movement_sequence_requested = False
                        search_requested = False
                        # Navigation may move continuously after its start result;
                        # the pre-navigation observation is no longer current.
                        visual_observed = False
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
                            "acting" if name in (
                                "move_robot", "execute_movement_sequence",
                                "drive_toward_target"
                            ) else "observing"
                        )
                        self._status["message"] = (
                            f"AI used {name}: "
                            + ("success" if result.get("success") else result.get("error", "failed"))
                        )
                    print(f"[AUTONOMY] Tool result: {result}", flush=True)
                    messages.append({
                        "role": "tool",
                        "tool_name": name,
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
