
import json
import time


class ToolRouter:

    def __init__(self, provider, tool_registry):
        self.provider = provider
        self.registry = tool_registry

    def _parse_response(self, content):
        if not content:
            return None

        if isinstance(content, dict):
            return content

        content = content.strip()

        if content.startswith("```"):
            lines = content.splitlines()
            content = "\n".join(
                line for line in lines
                if not line.strip().startswith("```")
            )

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}")

            if start == -1 or end <= start:
                return None

            try:
                return json.loads(content[start:end + 1])
            except json.JSONDecodeError:
                return None

    def route(self, user_text, conversation=None):
        catalog = self.registry.get_catalog()

        if not catalog:
            return []

        router_messages = [
            {
                "role": "system",
                "content": (
                    "You are a capability router for an autonomous robot.\n"
                    "Select tools needed to fulfill the user's latest request using recent conversation context.\n"
                    "Short confirmations such as yes, correct, or do it can confirm an action the assistant just clarified; route that confirmed action from the conversation history.\n\n"
                    "Rules:\n"
                    "1. Greetings and ordinary conversation need no tools.\n"
                    "2. Select tools when an action or information retrieval "
                    "requires them.\n"
                    "3. Select the smallest sufficient set of tools.\n"
                    "4. For one manual driving action, select move_robot. "
                    "For multiple sequential timed movements, select "
                    "run_movement_sequence. For autonomous approach/follow "
                    "requests, select navigate_to_object and get_navigation_status "
                    "only when status is requested. For stop requests, select stop_robot.\n"
                    "5. Only select names from the supplied catalog.\n"
                    "6. Never invent tool names.\n\n"
                    "Return ONLY JSON in this exact structure:\n"
                    '{"use_tools":true,"tools":["tool_name"]}\n'
                    "For no tools, return:\n"
                    '{"use_tools":false,"tools":[]}'
                )
            },
            {
                "role": "user",
                "content": (
                    "AVAILABLE TOOLS:\n"
                    + json.dumps(catalog, ensure_ascii=False)
                    + "\n\nRECENT CONVERSATION:\n"
                    + json.dumps(
                        [
                            {"role": message.get("role"), "content": message.get("content", "")}
                            for message in (conversation or [])[-8:]
                            if message.get("role") in ("user", "assistant", "tool")
                        ],
                        ensure_ascii=False
                    )
                    + "\n\nLATEST USER REQUEST:\n"
                    + user_text
                )
            }
        ]

        for attempt in range(2):
            try:
                response = self.provider.chat_json(router_messages)

                content = response.get("content", "")
                decision = self._parse_response(content)

                if not isinstance(decision, dict):
                    raise ValueError("Invalid router JSON response.")

                if decision.get("use_tools") is not True:
                    print("[Router] No tools needed.")
                    return []

                selected = decision.get("tools", [])

                if not isinstance(selected, list):
                    raise ValueError("Tool selection must be a list.")

                available_names = set(self.registry.list_tools())

                selected = list(dict.fromkeys(
                    name for name in selected
                    if isinstance(name, str)
                    and name in available_names
                ))

                if not selected:
                    print("[Router] No valid tools selected.")
                    return []

                print(f"[Router] Selected capabilities: {selected}")
                return selected

            except Exception as error:
                print(
                    f"[Router] Attempt {attempt + 1} failed: {error}"
                )

                if attempt == 0:
                    time.sleep(0.5)

        # Fail visibly rather than silently pretending no tool is needed.
        raise RuntimeError(
            "Tool routing failed. No action was executed."
        )
