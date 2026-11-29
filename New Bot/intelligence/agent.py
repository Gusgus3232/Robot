import json
import re
import time

from intelligence.tool_router import ToolRouter


class RobotAgent:
    def __init__(self, provider, tool_registry, max_tool_rounds=4, max_tool_calls=5, body_capabilities=None):
        self.provider = provider
        self.tools = tool_registry
        self.max_tool_rounds = max_tool_rounds
        self.max_tool_calls = max_tool_calls
        # Read-only body model for future decision planning. It is deliberately
        # separate from the LLM function/tool registry and cannot execute actions.
        self.body_capabilities = body_capabilities
        self.router = ToolRouter(provider, tool_registry)
        self.last_perception = None
        self.messages = [{
            "role": "system",
            "content": (
                "You are the AI interface to a physical robot. Do not assume any "
                "particular sensor, actuator, motor layout, or peripheral exists. "
                "The authoritative hardware inventory is supplied dynamically in "
                "this system message on every turn. Treat it as the only source of "
                "truth about the robot's body. Mention only hardware and capabilities "
                "explicitly present in that inventory. If a device or specification "
                "is absent, say it is unknown or not registered; never fill gaps from "
                "common robot designs, prior conversations, assumptions, or model "
                "knowledge. Availability must be respected: unavailable means not "
                "usable, unknown means not verified, and available means only the "
                "specific registered interface reports available. "
                "For every request that asks the robot to physically do something, "
                "you MUST use the appropriate real tool or start the persistent "
                "autonomous task planner. Never merely describe what you would do, "
                "pretend to execute an action, or imply that an action happened. "
                "If no suitable tool is available or a tool fails, explicitly say "
                "that the action was NOT executed. "
                "Never claim to see the current environment without a successful, "
                "fresh perception result in this turn or an active autonomous task "
                "observation. You may discuss a cached observation as a PAST observation "
                "when clearly labeling it as such, but never present it as the current scene. "
                "Never invent objects, colors, positions, distances, movement, "
                "sounds, countdowns, sensor readings, or tool confirmations. "
                "A successful tool call means only what its result explicitly says. "
                "A firmware acknowledgement confirms command acceptance only; it "
                "does not prove the wheels physically moved. Starting an autonomous "
                "task does NOT mean its goal is complete. Do not claim success until "
                "the autonomous task reports a verified successful terminal state. "
                "Use natural concise language, but keep every statement grounded "
                "in actual tool results and sensor observations. If uncertain, say so."
            )
        }]
        self._base_system_prompt = self.messages[0]["content"]

    def _refresh_body_inventory_context(self):
        """Refresh model grounding from the live, authoritative body registry."""
        inventory = self.get_body_capability_catalog()
        self.messages[0]["content"] = (
            self._base_system_prompt
            + "\n\nAUTHORITATIVE LIVE BODY INVENTORY (JSON):\n"
            + json.dumps(inventory, ensure_ascii=False, sort_keys=True)
            + "\n\nInventory interpretation rules: only listed devices and "
              "capabilities are established. Unlisted hardware is unknown/not "
              "registered. Registered tools may be composed software behaviors; "
              "tool presence alone does not prove additional physical hardware. "
              "Never infer motors, sensors, LIDAR, ultrasonic sensors, IMU, speakers, "
              "LEDs, or other peripherals. Report each capability's "
              "current availability state and reason exactly. Do not claim a camera "
              "is live unless its current availability is available."
        )

    def get_body_capability_catalog(self):
        """Return the current machine-readable description of the robot body."""
        if self.body_capabilities is None:
            return {"schema_version": 1, "subsystems": [], "capabilities": []}
        return self.body_capabilities.snapshot()

    def reset_conversation(self):
        self.messages = [self.messages[0]]
        self.last_perception = None

    @staticmethod
    def _tool_succeeded(result):
        if not isinstance(result, dict) or not result.get("success"):
            return False
        payload = result.get("result")
        return not isinstance(payload, dict) or payload.get("success", True) is not False

    @staticmethod
    def _tool_error(result, fallback="unknown error"):
        payload = result.get("result")
        if isinstance(payload, dict):
            return payload.get("message") or payload.get("error") or result.get("error") or fallback
        return result.get("error", fallback)

    def _record_tool_result(self, user_text, result, response_text):
        self.messages.append({"role": "user", "content": user_text})
        self.messages.append({
            "role": "assistant",
            "content": response_text
        })
        return response_text

    def _perception_response(self, user_text, tool_name, result):
        if not result.get("success"):
            return "I couldn't inspect the camera: " + str(result.get("error", "unknown error"))

        payload = result.get("result")
        if isinstance(payload, str):
            summary = payload.strip()
        elif isinstance(payload, dict):
            caption = payload.get("caption")
            if isinstance(caption, str) and caption.strip():
                summary = caption.strip()
            else:
                objects = payload.get("objects") or payload.get("detections")
                if isinstance(objects, list):
                    counts = {}
                    for obj in objects:
                        if isinstance(obj, dict):
                            label = str(obj.get("label", "object")).strip()
                            if label:
                                counts[label] = counts.get(label, 0) + 1
                    if not counts:
                        summary = "I don't see any recognized objects in the camera view."
                    else:
                        descriptions = []
                        for label, count in sorted(counts.items()):
                            if count == 1:
                                descriptions.append(f"a {label}")
                            else:
                                if label.endswith(("s", "x", "z", "ch", "sh")):
                                    plural = label + "es"
                                elif label.endswith("y") and len(label) > 1 and label[-2].lower() not in "aeiou":
                                    plural = label[:-1] + "ies"
                                else:
                                    plural = label + "s"
                                descriptions.append(f"{count} {plural}")
                        if len(descriptions) == 1:
                            summary = f"I can see {descriptions[0]}."
                        elif len(descriptions) == 2:
                            summary = f"I can see {descriptions[0]} and {descriptions[1]}."
                        else:
                            summary = "I can see " + ", ".join(descriptions[:-1]) + f", and {descriptions[-1]}."
                else:
                    summary = next((
                        value.strip()
                        for key in ("description", "answer", "summary", "text", "message")
                        if isinstance((value := payload.get(key)), str) and value.strip()
                    ), "I couldn't produce a clear description of the camera view.")
        else:
            summary = "I couldn't produce a clear description of the camera view."

        # Keep the actual successful observation available for immediate
        # follow-up questions. It is explicitly treated as historical evidence.
        self.last_perception = {
            "observed_at": time.monotonic(),
            "tool": tool_name,
            "payload": payload,
            "summary": summary,
        }
        return summary

    def _cached_perception_followup(self, user_text):
        text = user_text.lower().strip()
        if not re.search(
            r"^(?:please\s+)?(?:describe|explain|tell me about)\s+(?:it|that|those|them)\b",
            text,
        ):
            return None
        observation = self.last_perception
        if not observation or time.monotonic() - observation["observed_at"] > 30.0:
            return None
        return "In my last camera observation, " + observation["summary"].rstrip(".") + "."

    def run(self, user_text):
        self._refresh_body_inventory_context()
        cached_observation = self._cached_perception_followup(user_text)
        if cached_observation:
            return self._record_tool_result(user_text, {}, cached_observation)

        # Clear visual questions bypass the LLM router entirely. This keeps
        # camera inspection available even when Ollama's router is aborting.
        perception = self.router.parse_explicit_perception(
            user_text, set(self.tools.list_tools())
        )
        if perception:
            tool_name, arguments = perception
            print(f"[Agent] Executing deterministic perception: {tool_name}")
            result = self.tools.execute(tool_name, arguments)
            print(
                "[Agent] Perception completed successfully."
                if result.get("success")
                else f"[Agent] Perception failed: {result.get('error', 'unknown error')}"
            )
            message = self._perception_response(user_text, tool_name, result)
            return self._record_tool_result(user_text, result, message)

        # Hand clear visual goals to the autonomous planner. This only starts
        # the goal loop; the AI itself chooses perception and movement actions.
        visual_navigation = self.router.parse_explicit_navigation(
            user_text, set(self.tools.list_tools())
        )
        if visual_navigation:
            tool_name, arguments = visual_navigation
            print(f"[Agent] Starting AI-directed goal: {arguments}")
            result = self.tools.execute(tool_name, arguments)
            print(f"[Agent] Tool result: {result}")
            if not self._tool_succeeded(result):
                message = "I couldn't start the autonomous task: " + str(
                    self._tool_error(result)
                )
            else:
                payload = result.get("result", {})
                message = (
                    f"Autonomous task started: {payload.get('goal', arguments.get('goal'))}. "
                    "I'll use the available perception and movement tools to work toward "
                    "that goal. Say 'stop' to cancel."
                )
            return self._record_tool_result(user_text, result, message)

        # Parse ordered movement steps deterministically when the user gives
        # an explicit sequence, so the LLM cannot reorder or invent parameters.
        explicit_sequence = self.router.parse_explicit_sequence(user_text)
        if explicit_sequence:
            tool_name, arguments = explicit_sequence
            print(f"[Agent] Executing deterministic sequence: {arguments}")
            for cancel_tool in ("stop_autonomous_task", "stop_navigation"):
                if cancel_tool in self.tools.list_tools():
                    self.tools.execute(cancel_tool, {})
            result = self.tools.execute(tool_name, arguments)
            print(f"[Agent] Tool result: {result}")
            if not self._tool_succeeded(result):
                message = "I couldn't start that movement sequence: " + str(
                    self._tool_error(result)
                )
            else:
                payload = result.get("result", {})
                message = (
                    f"Movement sequence {payload.get('sequence_id')} accepted with "
                    f"{payload.get('total_steps')} ordered steps. It runs asynchronously; "
                    "use stop to cancel it. Firmware command acknowledgements do not "
                    "measure actual wheel rotation."
                )
            return self._record_tool_result(user_text, result, message)

        # Direct motion commands are parsed and executed without asking the
        # language model to choose motor values or invent duration arguments.
        explicit = self.router.parse_explicit_motion(user_text)
        if explicit:
            tool_name, arguments = explicit
            print(f"[Agent] Executing deterministic command: {tool_name} {arguments}")
            if tool_name in ("move_robot", "stop_robot"):
                for cancel_tool in ("stop_autonomous_task", "stop_navigation"):
                    if cancel_tool in self.tools.list_tools():
                        cancel_result = self.tools.execute(cancel_tool, {})
                        print(f"[Agent] {cancel_tool} result: {cancel_result}")

            result = self.tools.execute(tool_name, arguments)
            print(f"[Agent] Tool result: {result}")

            if not self._tool_succeeded(result):
                message = "I couldn't execute that command: " + str(
                    self._tool_error(result)
                )
            else:
                payload = result.get("result", {})
                if tool_name == "stop_robot":
                    message = "Stop command acknowledged by the motor controller."
                elif tool_name == "get_motor_status":
                    hardware = payload.get("hardware", {})
                    message = (
                        f"Motion state: {payload.get('state', 'unknown')} "
                        f"({payload.get('mode', 'unknown')}). "
                        f"Current step: {payload.get('current_step', 0)} of "
                        f"{payload.get('total_steps', 0)}. "
                        f"Firmware motor outputs: left={hardware.get('left_output', 'unknown')}, "
                        f"right={hardware.get('right_output', 'unknown')}; "
                        f"watchdog={hardware.get('watchdog_state', 'unknown')}. "
                        "These are commanded output values, not measured wheel rotation."
                    )
                elif payload.get("duration") is None:
                    message = "Movement command acknowledged by the motor controller. Movement will continue until replaced or stopped."
                else:
                    message = (
                        f"Movement command acknowledged for {payload.get('duration')} seconds. "
                        "The controller will issue the stop command when the duration expires."
                    )
                message += " Wheel rotation is not independently measured by the current hardware."
            return self._record_tool_result(
                user_text, result, message
            )

        # Any remaining physical goal belongs in the persistent planner.
        # This is a mode handoff, not a hard-coded behavior: the planner receives
        # the complete user goal and chooses its own perception/action toolbox.
        if self.router.is_physical_action_request(user_text):
            if "start_autonomous_task" in self.tools.list_tools():
                # Preserve recent dialogue so follow-up goals such as "push it"
                # retain the object/reference established in earlier turns.
                recent_messages = [
                    message for message in self.messages[1:]
                    if message.get("role") in ("user", "assistant")
                ][-8:]
                context_lines = []
                for message in recent_messages:
                    content = message.get("content", "")
                    if isinstance(content, str) and content.strip():
                        speaker = "User" if message.get("role") == "user" else "Robot"
                        context_lines.append(f"{speaker}: {content.strip()}")
                arguments = {
                    "goal": user_text.strip(),
                    "conversation_context": "\n".join(context_lines),
                }
                print(f"[Agent] Handing physical goal to AI planner: {arguments}")
                result = self.tools.execute("start_autonomous_task", arguments)
                print(f"[Agent] Tool result: {result}")
                if not self._tool_succeeded(result):
                    message = "I couldn't start the physical task: " + str(
                        self._tool_error(result)
                    )
                else:
                    message = (
                        f"Autonomous task started: {user_text.strip()}. "
                        "The planner will choose perception and movement tools, "
                        "reassess the scene between actions, and stop if it cannot "
                        "proceed safely. Say 'stop' to cancel. Starting is not "
                        "confirmation that the goal has been achieved."
                    )
                return self._record_tool_result(user_text, result, message)

            message = (
                "I did not execute that physical request. The autonomous task "
                "planner is unavailable and no suitable action was dispatched."
            )
            self.messages.append({"role": "user", "content": user_text})
            self.messages.append({"role": "assistant", "content": message})
            return message

        user_message = {"role": "user", "content": user_text}
        self.messages.append(user_message)
        relevant_tools = self.router.route(user_text, conversation=self.messages)
        tool_schemas = self.tools.get_schemas(relevant_tools)
        required_motion_tools = {
            name for name in relevant_tools
            if name in ("move_robot", "stop_robot", "execute_movement_sequence")
        }
        successful_motion_tools = set()
        failed_motion_results = []
        tool_call_count = 0

        for round_number in range(self.max_tool_rounds + 1):
            try:
                response = self.provider.chat(
                    self.messages,
                    tools=tool_schemas if tool_schemas else None
                )
            except Exception as error:
                # Do not leave an unanswered user turn in the model history:
                # it can trigger repeated failures on the next message.
                if self.messages and self.messages[-1] is user_message:
                    self.messages.pop()
                print(f"[Agent] Ollama request failed; conversation remains available: {error}")
                return (
                    "I couldn't process that request because the local AI model "
                    "encountered an error. The robot's movement controller is "
                    "independent and has not been changed. Please try again."
                )
            tool_calls = response.get("tool_calls", [])

            if not tool_calls:
                if required_motion_tools - successful_motion_tools:
                    if failed_motion_results:
                        return "I couldn't execute the requested action: " + str(
                            failed_motion_results[-1].get("error", "unknown tool failure")
                        )
                    return (
                        "I did not execute the requested physical action. "
                        "No motor tool call was completed."
                    )

                answer = response.get("content", "").strip()
                raw_message = response.get("raw", {}).get("message")
                self.messages.append(raw_message or {
                    "role": "assistant", "content": answer
                })
                return answer

            if round_number >= self.max_tool_rounds:
                return "I reached my tool execution limit."
            if tool_call_count + len(tool_calls) > self.max_tool_calls:
                return "I reached my tool-call budget for this request."

            raw_message = response.get("raw", {}).get("message")
            self.messages.append(raw_message or {
                "role": "assistant",
                "content": response.get("content", ""),
                "tool_calls": tool_calls
            })

            for tool_call in tool_calls:
                function = tool_call.get("function", {})
                tool_name = function.get("name")
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = None

                if tool_name not in relevant_tools or not isinstance(arguments, dict):
                    result = {
                        "success": False, "tool": tool_name,
                        "error": "Tool was not selected or its arguments were invalid."
                    }
                else:
                    print(f"\n[Agent] Calling tool: {tool_name}")
                    print(f"[Agent] Arguments: {arguments}")
                    if tool_name in ("move_robot", "stop_robot", "execute_movement_sequence"):
                        for cancel_tool in ("stop_autonomous_task", "stop_navigation"):
                            if cancel_tool in self.tools.list_tools():
                                self.tools.execute(cancel_tool, {})
                    result = self.tools.execute(tool_name, arguments)

                tool_call_count += 1
                if tool_name in required_motion_tools:
                    if result.get("success") and result.get("result", {}).get("success", True):
                        successful_motion_tools.add(tool_name)
                    else:
                        failed_motion_results.append(result)

                print(f"[Agent] Tool result: {result}")
                self.messages.append({
                    "role": "tool",
                    "tool_name": tool_name,
                    "content": json.dumps(result, ensure_ascii=False)
                })

        if required_motion_tools - successful_motion_tools:
            return "I couldn't confirm that the requested action was accepted."
        return "I couldn't complete that request."
