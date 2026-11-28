import json
import re
import time


class ToolRouter:

    def __init__(self, provider, tool_registry):
        self.provider = provider
        self.registry = tool_registry

    def _explicit_motion_tool(self, user_text):
        """Deterministically route unambiguous physical motion commands."""
        text = user_text.lower().strip()
        available = set(self.registry.list_tools())

        stop_patterns = (
            r"\b(stop|halt|freeze|brake)\s+(?:the\s+)?"
            r"(?:robot|motors?|wheels?|movement|motion|moving|driving)\b",
            r"^\s*(?:please\s+)?(stop|halt|freeze|brake)[.! ]*$",
            r"\b(cancel|abort)\b.*\b(movement|motion|driving|moving|sequence)\b",
        )
        negative_motion = re.search(
            r"\b(don't|do not|never|avoid)\b.{0,30}"
            r"\b(move|drive|go|travel|turn|rotate|reverse)\b",
            text
        )
        if "stop_robot" in available and (
            negative_motion
            or any(re.search(pattern, text) for pattern in stop_patterns)
        ):
            return "stop_robot"

        action = r"\b(move|drive|go|travel|turn|rotate|reverse|back\s+up|come|head)\b"
        direction = (
            r"\b(forward|forwards|backward|backwards|reverse|back\s+up|"
            r"left|right|around|straight|ahead)\b"
        )
        duration = r"\b(for|during)\s+\d+(?:\.\d+)?\s*(?:seconds?|secs?|s)\b"

        # Avoid treating instructional questions as commands.
        instructional = re.match(
            r"^(how|why|what|when|where)\b", text
        )
        if (
            "move_robot" in available
            and not instructional
            and re.search(action, text)
            and (re.search(direction, text) or re.search(duration, text))
        ):
            return "move_robot"

        return None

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

        explicit_motion_tool = self._explicit_motion_tool(user_text)
        if explicit_motion_tool:
            print(
                "[Router] Explicit physical-action request; "
                f"required capability: {explicit_motion_tool}"
            )
            return [explicit_motion_tool]

        router_messages = [
            {
                "role": "system",
                "content": (
                    "You are a capability router for an autonomous robot.\n"
                    "Select tools needed to fulfill the user's latest request.\n\n"
                    "Rules:\n"
                    "1. Greetings and ordinary conversation need no tools.\n"
                    "2. Select tools when an action or information retrieval "
                    "requires them.\n"
                    "3. Select the smallest sufficient set of tools.\n"
                    "4. Only select names from the supplied catalog.\n"
                    "5. Never invent tool names.\n\n"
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
                    + "\n\nUSER REQUEST:\n"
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

        raise RuntimeError(
            "Tool routing failed. No action was executed."
        )
