import json

from intelligence.tool_router import ToolRouter


class RobotAgent:
    def __init__(
        self,
        provider,
        tool_registry,
        max_tool_rounds=4,
        max_tool_calls=5
    ):
        self.provider = provider
        self.tools = tool_registry
        self.max_tool_rounds = max_tool_rounds
        self.max_tool_calls = max_tool_calls

        self.router = ToolRouter(provider, tool_registry)

        self.messages = [
            {
                "role": "system",
                "content": (
                    "You are the conversational reasoning brain of an "
                    "autonomous robot.\n\n"
                    "Communicate naturally and understand the user's goals.\n"
                    "Use available tools when they are necessary to fulfill "
                    "the user's request.\n"
                    "You may combine multiple tools and use their results "
                    "to determine subsequent actions.\n"
                    "Do not call tools unnecessarily.\n"
                    "Never claim a physical action started, happened, or "
                    "completed unless the corresponding tool was actually "
                    "executed successfully and its result confirms that "
                    "state. Never invent motor sounds, movement, timers, "
                    "sensor readings, or tool confirmations.\n"
                    "If a capability is unavailable or a tool fails, "
                    "explain that clearly.\n"
                    "Be concise and conversational."
                )
            }
        ]

    def reset_conversation(self):
        self.messages = [self.messages[0]]

    def run(self, user_text):
        self.messages.append({
            "role": "user",
            "content": user_text
        })

        relevant_tools = self.router.route(
            user_text,
            conversation=self.messages
        )

        tool_schemas = self.tools.get_schemas(relevant_tools)
        required_motion_tools = {
            name for name in relevant_tools
            if name in ("move_robot", "stop_robot")
        }
        successful_motion_tools = set()
        failed_motion_results = []

        tool_call_count = 0

        for round_number in range(self.max_tool_rounds + 1):
            response = self.provider.chat(
                self.messages,
                tools=tool_schemas if tool_schemas else None
            )

            tool_calls = response.get("tool_calls", [])

            if not tool_calls:
                if required_motion_tools - successful_motion_tools:
                    if failed_motion_results:
                        last_error = failed_motion_results[-1].get(
                            "error", "Unknown tool failure."
                        )
                        return (
                            "I could not execute that movement command: "
                            + str(last_error)
                        )
                    return (
                        "I did not execute the requested movement command. "
                        "The motor tool was not called, so the robot has "
                        "not been confirmed to move."
                    )

                answer = response.get("content", "").strip()

                raw_message = response.get("raw", {}).get("message")

                if raw_message:
                    self.messages.append(raw_message)
                else:
                    self.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                return answer

            if round_number >= self.max_tool_rounds:
                return "I reached my tool execution limit."

            if tool_call_count + len(tool_calls) > self.max_tool_calls:
                return "I reached my tool-call budget for this request."

            raw_message = response.get("raw", {}).get("message")

            if raw_message:
                self.messages.append(raw_message)
            else:
                self.messages.append({
                    "role": "assistant",
                    "content": response.get("content", ""),
                    "tool_calls": tool_calls
                })

            for tool_call in tool_calls:
                function = tool_call.get("function", {})
                tool_name = function.get("name")
                arguments = function.get("arguments", {})

                if tool_name not in relevant_tools:
                    result = {
                        "success": False,
                        "tool": tool_name,
                        "error": "This capability was not selected for this request."
                    }

                else:
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments)
                        except json.JSONDecodeError:
                            arguments = None

                    if not isinstance(arguments, dict):
                        result = {
                            "success": False,
                            "tool": tool_name,
                            "error": "Invalid tool arguments."
                        }
                    else:
                        print(f"\n[Agent] Calling tool: {tool_name}")
                        print(f"[Agent] Arguments: {arguments}")

                        result = self.tools.execute(
                            tool_name,
                            arguments
                        )

                tool_call_count += 1

                if tool_name in required_motion_tools:
                    if result.get("success") and result.get("result", {}).get("success", True):
                        successful_motion_tools.add(tool_name)
                    else:
                        failed_motion_results.append(result)

                print(f"[Agent] Tool result: {result}")

                self.messages.append({
                    "role": "tool",
                    "content": json.dumps(result)
                })

        if required_motion_tools - successful_motion_tools:
            return "I could not confirm that the requested movement was executed."
        return "I couldn't complete that request."
