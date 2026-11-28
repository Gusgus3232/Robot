import json
import re
import time


class ToolRouter:
    def __init__(self, provider, tool_registry):
        self.provider = provider
        self.registry = tool_registry

    @staticmethod
    def parse_explicit_perception(user_text, available_tools):
        """Recognize clear camera/scene requests without invoking Ollama."""
        text = user_text.lower().strip()
        if "describe_scene" not in available_tools:
            return None

        scene_patterns = (
            r"\bdescribe what you see\b",
            r"\bwhat do you see\b",
            r"\bwhat can you see\b",
            r"\bwhat(?:'s| is) in front of you\b",
            r"\bwhat(?:'s| is) ahead of you\b",
            r"\bdescribe the scene\b",
            r"\bdescribe the surroundings\b",
            r"\blook around\b",
            r"\bwhat is happening around you\b",
            r"\bwhat(?:'s| is) in the camera\b",
            r"\bwhat(?:'s| is) in this (?:image|frame|view)\b",
        )
        if any(re.search(pattern, text) for pattern in scene_patterns):
            return ("describe_scene", {})

        if (
            re.search(r"\b(do you see|can you see|look for|find|identify)\b", text)
            and "inspect_visual_input" in available_tools
        ):
            instruction = re.sub(
                r"^.*?\b(?:do you see|can you see|look for|find|identify)\b",
                "",
                text,
                count=1
            ).strip(" ?.!,:;")
            if instruction:
                return ("inspect_visual_input", {"instruction": instruction})

        return None

    @staticmethod
    def parse_explicit_motion(user_text):
        """Parse common direct commands without asking the LLM to invent values."""
        text = user_text.lower().strip()
        if not text:
            return None
        if re.search(r"\b(status|state|progress)\b", text) and re.search(
            r"\b(motor|movement|motion|sequence|robot)\b", text
        ):
            return ("get_motor_status", {})
        if re.match(r"^(what|why|how|when|where|explain|describe)\b", text):
            return None
        if re.search(
            r"\b(don't|do not|never|avoid)\b.{0,24}"
            r"\b(move|drive|go|turn|spin|rotate|reverse|forward|backward)\b",
            text
        ):
            return None

        if (
            re.match(r"^(please\s+)?(stop|halt|freeze|brake)[.! ]*$", text)
            or (
                re.search(r"\b(stop|halt|freeze|brake)\b", text)
                and re.search(
                    r"\b(robot|motors?|wheels?|movement|motion|moving|driving|sequence)\b",
                    text
                )
            )
        ):
            return ("stop_robot", {})

        duration_match = re.search(
            r"\b(?:for|during)?\s*(\d+(?:\.\d+)?)\s*"
            r"(seconds?|secs?|s)\b",
            text
        )
        duration = float(duration_match.group(1)) if duration_match else None
        if duration is not None and duration <= 0:
            raise ValueError("Movement duration must be greater than zero.")

        speed = 0.50
        if re.search(r"\b(slow|slowly|carefully|gentle)\b", text):
            speed = 0.30
        elif re.search(r"\b(fast|quickly|full speed)\b", text):
            speed = 0.75

        if re.search(r"\b(spin|rotate|旋转)\b", text):
            angular = -speed if re.search(r"\b(right|clockwise)\b", text) else speed
            return ("move_robot", {"linear": 0.0, "angular": angular, "duration": duration})

        if re.search(r"\b(turn|pivot)\b", text):
            if re.search(r"\b(left|counter.?clockwise)\b", text):
                angular = speed
            elif re.search(r"\b(right|clockwise)\b", text):
                angular = -speed
            else:
                return None
            return ("move_robot", {"linear": 0.0, "angular": angular, "duration": duration})

        if re.search(r"\b(backward|backwards|reverse|reversing|back\s+up)\b", text):
            return ("move_robot", {"linear": -speed, "angular": 0.0, "duration": duration})

        if re.search(r"\b(forward|forwards|ahead|straight)\b", text):
            return ("move_robot", {"linear": speed, "angular": 0.0, "duration": duration})

        return None

    @classmethod
    def parse_explicit_sequence(cls, user_text):
        text = user_text.lower().strip()
        if not re.search(r"\b(then|after that|next)\b|,", text):
            return None
        segments = re.split(r",|\bthen\b|\bafter that\b|\bnext\b", text)
        steps = []
        for segment in segments:
            segment = re.sub(r"^\s*(and|then)\s+", "", segment).strip(" .;")
            if not segment or re.fullmatch(r"(and )?(stop|halt|finish)", segment):
                continue
            parsed = cls.parse_explicit_motion(segment)
            if not parsed or parsed[0] != "move_robot":
                continue
            arguments = parsed[1]
            if arguments.get("duration") is None:
                raise ValueError(
                    "Every movement sequence step needs an explicit duration."
                )
            steps.append(arguments)
        if len(steps) >= 2:
            return ("execute_movement_sequence", {"steps": steps})
        return None

    def _parse_response(self, content):
        if not content:
            return None
        if isinstance(content, dict):
            return content
        content = content.strip()
        if content.startswith("```"):
            content = "\n".join(
                line for line in content.splitlines()
                if not line.strip().startswith("```")
            )
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            start, end = content.find("{"), content.rfind("}")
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

        available = set(self.registry.list_tools())
        explicit_perception = self.parse_explicit_perception(user_text, available)
        if explicit_perception:
            print(f"[Router] Deterministic perception request: {explicit_perception[0]}")
            return [explicit_perception[0]]

        explicit_sequence = self.parse_explicit_sequence(user_text)
        if explicit_sequence:
            print("[Router] Deterministic ordered movement sequence.")
            return [explicit_sequence[0], "get_motor_status"]

        explicit = self.parse_explicit_motion(user_text)
        if explicit:
            print(f"[Router] Deterministic physical command: {explicit[0]} {explicit[1]}")
            return [explicit[0]]

        lowered = user_text.lower()
        if (
            "execute_movement_sequence" in self.registry.list_tools()
            and re.search(r"\b(sequence|series|then|after that)\b", lowered)
            and re.search(r"\b(move|drive|forward|backward|reverse|turn|spin)\b", lowered)
        ):
            return ["execute_movement_sequence", "get_motor_status"]

        router_messages = [
            {
                "role": "system",
                "content": (
                    "You are a capability router for an autonomous robot.\n"
                    "Select tools needed to fulfill the user's latest request.\n"
                    "Greetings and ordinary conversation need no tools. "
                    "Select tools for physical actions and information retrieval. "
                    "Use only catalog names. Return only JSON: "
                    '{"use_tools":true,"tools":["tool_name"]} or '
                    '{"use_tools":false,"tools":[]}'
                )
            },
            {
                "role": "user",
                "content": "AVAILABLE TOOLS:\n"
                + json.dumps(catalog, ensure_ascii=False)
                + "\n\nUSER REQUEST:\n" + user_text
            }
        ]

        for attempt in range(2):
            try:
                response = self.provider.chat_json(router_messages)
                decision = self._parse_response(response.get("content", ""))
                if not isinstance(decision, dict):
                    raise ValueError("Invalid router JSON response.")
                if decision.get("use_tools") is not True:
                    print("[Router] No tools needed.")
                    return []
                selected = decision.get("tools", [])
                if not isinstance(selected, list):
                    raise ValueError("Tool selection must be a list.")
                available = set(self.registry.list_tools())
                selected = list(dict.fromkeys(
                    name for name in selected
                    if isinstance(name, str) and name in available
                ))
                if selected:
                    print(f"[Router] Selected capabilities: {selected}")
                    return selected
                print("[Router] No valid tools selected.")
                return []
            except Exception as error:
                print(f"[Router] Attempt {attempt + 1} failed: {error}")
                # Ollama's token-repeat abort is deterministic for this request;
                # retrying the identical router prompt only adds latency.
                if "token repeat limit reached" in str(error).lower():
                    print("[Router] Token-repeat abort; falling back without tool routing.")
                    return []
                if attempt == 0:
                    time.sleep(0.5)
        print("[Router] Routing unavailable; continuing without routed tools.")
        return []
