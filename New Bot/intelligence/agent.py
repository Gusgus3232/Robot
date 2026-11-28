import json


class RobotAgent:
    def __init__(
        self,
        provider,
        tool_registry,
        max_tool_rounds=4,
        max_tool_calls=5,
        max_history_messages=24
    ):
        self.provider = provider
        self.tools = tool_registry
        self.max_tool_rounds = max_tool_rounds
        self.max_tool_calls = max_tool_calls
        self.max_history_messages = max(8, max_history_messages)

        self.messages = [
            {
                "role": "system",
                "content": (
                    "You are the conversational reasoning brain of a robot.\\n\\n"
                    "Communicate naturally, understand the user's goals, and be concise.\\n"
                    "Use the available tools directly when they are necessary. "
                    "Do not describe or invent tool calls; call the appropriate tool.\\n"
                    "For a request containing multiple sequential movements, "
                    "call run_movement_sequence once with every step in the "
                    "requested order and an explicit duration for each step. "
                    "Do not issue separate overlapping move_robot calls for "
                    "a sequence. Ask for clarification only if the requested "
                    "sequence or duration is genuinely unclear.\\n"
                    "For a single movement request, use move_robot. "
                    "For an explicit stop request, use stop_robot. "
                    "Do not use movement tools for ordinary conversation.\\n"
                    "Do not call tools unnecessarily. Do not claim an action "
                    "succeeded unless the tool confirms it. If a capability "
                    "is unavailable, explain that clearly."
                )
            }
        ]

        # Tool schemas are stable for this application lifetime. Build once
        # rather than rebuilding or asking a second model to select tools.
        self.tool_schemas = self.tools.get_schemas()

    def reset_conversation(self):
        self.messages = [self.messages[0]]

    def _trim_history(self):
        """Keep recent complete turns without leaving orphaned tool messages."""
        if len(self.messages) <= self.max_history_messages + 1:
            return

        start = max(1, len(self.messages) - self.max_history_messages)

        # Start at a user message so an assistant tool call and its tool
        # results are never separated across the retained history boundary.
        while start < len(self.messages):
            if self.messages[start].get("role") == "user":
                break
            start += 1

        if start < len(self.messages):
            self.messages = [self.messages[0]] + self.messages[start:]

    def run(self, user_text):
        self._trim_history()
        self.messages.append({
            "role": "user",
            "content": user_text
        })

        tool_call_count = 0

        for round_number in range(self.max_tool_rounds + 1):
            response = self.provider.chat(
                self.messages,
                tools=self.tool_schemas if self.tool_schemas else None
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
                elif tool_name not in self.tools.list_tools():
                    result = {
                        "success": False,
                        "tool": tool_name,
                        "error": "Unknown tool."
                    }
                else:
                    print(f"\\n[Agent] Calling tool: {tool_name}")
                    print(f"[Agent] Arguments: {arguments}")
                    result = self.tools.execute(tool_name, arguments)

                tool_call_count += 1
                print(f"[Agent] Tool result: {result}")

                self.messages.append({
                    "role": "tool",
                    "tool_name": tool_name or "",
                    "content": json.dumps(result)
                })

        return "I couldn't complete that request."
