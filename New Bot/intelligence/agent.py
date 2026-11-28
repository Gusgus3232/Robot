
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
                    "For a request containing multiple sequential movements, "
                    "call run_movement_sequence once with every step in the "
                    "requested order and an explicit duration for each step. "
                    "Do not issue separate overlapping move_robot calls for "
                    "a sequence. Ask for clarification only if the requested "
                    "sequence or duration is genuinely unclear.\n"
                    "For one manual movement, call move_robot once. If no duration "
                    "was requested, omit duration so movement continues until a "
                    "new command or explicit stop_robot. Never repeat movement "
                    "calls just to keep the motors running.\n"
                    "Do not call tools unnecessarily.\n"
                    "Do not invent tool results or claim an action succeeded "
                    "unless a tool confirms it.\n"
                    "If a capability is unavailable, explain that clearly.\n"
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

        # Determine which capabilities are relevant to this request.
        relevant_tools = self.router.route(
            user_text,
            conversation=self.messages
        )

        tool_schemas = self.tools.get_schemas(relevant_tools)

        tool_call_count = 0

        for round_number in range(self.max_tool_rounds + 1):
            response = self.provider.chat(
                self.messages,
                tools=tool_schemas if tool_schemas else None
            )

            tool_calls = response.get("tool_calls", [])

            if not tool_calls:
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

                # Never execute a tool the router did not select.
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

                print(f"[Agent] Tool result: {result}")

                self.messages.append({
                    "role": "tool",
                    "content": json.dumps(result)
                })

        return "I couldn't complete that request."
