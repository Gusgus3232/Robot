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

        # A compound goal that includes movement must be handed to the
        # autonomous planner rather than consumed as a one-shot camera query.
        if re.search(
            r"\b(follow|following|track|stay\s+with|go\s+to|drive\s+to|"
            r"move\s+to|navigate\s+to|head\s+to|approach|reach|push|nudge|"
            r"shove|guide|herd|avoid|evade|escape|climb|jump|step\s+over|"
            r"traverse|cross|run\s+away|stay\s+away|keep\s+away|"
            r"place|put|position|align|bring|carry|pick\s+up|grab|lift|grasp|"
            r"move\s+(?:it|the|that|this|a|an))\b",
            text
        ):
            return None

        scene_patterns = (
            r"\bdescribe what you see\b",
            r"\btell me what you see\b",
            r"\bdescribe it(?: to me)?\b",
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
    def _normalize_voice_command(user_text):
        """Normalize common Vosk number words and a frequent 'drive' mishearing."""
        text = user_text.lower().strip()
        # Correct a frequent typed/ASR transposition before direct-motion parsing.
        text = re.sub(r"\bforweard\b", "forward", text)

        # Vosk can transcribe "drive forward" as "try for forward".
        text = re.sub(
            r"\btry\s+for\s+(?=(?:forward|forwards|backward|backwards|ahead|straight)\b)",
            "drive ",
            text,
        )

        small_numbers = {
            "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3,
            "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
            "thirteen": 13, "fourteen": 14, "fifteen": 15,
            "sixteen": 16, "seventeen": 17, "eighteen": 18,
            "nineteen": 19,
        }
        tens = {
            "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
            "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
        }
        number_words = "|".join(
            sorted((*small_numbers.keys(), *tens.keys()), key=len, reverse=True)
        )
        number_pattern = re.compile(
            rf"\b(?P<number>(?:{number_words})(?:[- ](?:{number_words}))?)\b"
        )

        def replace_number(match):
            words = match.group("number").replace("-", " ").split()
            if len(words) == 1:
                value = small_numbers.get(words[0], tens.get(words[0]))
            else:
                first = tens.get(words[0])
                second = small_numbers.get(words[1])
                value = first + second if first is not None and second is not None and second < 10 else None
            return str(value) if value is not None else match.group(0)

        return number_pattern.sub(replace_number, text)

    @staticmethod
    def parse_explicit_motion(user_text):
        """Parse common direct commands without asking the LLM to invent values."""
        text = ToolRouter._normalize_voice_command(user_text)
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
                    r"\b(robot|motors?|wheels?|movement|motion|moving|driving|sequence|following|tracking|navigation|task)\b",
                    text
                )
            )
        ):
            return ("stop_robot", {})

        duration_match = re.search(
            r"\b(?:for|during)?\s*(\d+(?:\.\d+)?)\s*"
            r"(seconds?|secs?|s|minutes?|mins?)\b",
            text
        )
        duration = float(duration_match.group(1)) if duration_match else None
        if duration is not None and duration_match.group(2).startswith(("minute", "min")):
            duration *= 60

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
        text = cls._normalize_voice_command(user_text)
        if not re.search(r"\b(then|than|after that|next)\b|,", text):
            return None

        # Vosk frequently transcribes the spoken sequence word "then" as
        # "than". Accept either separator, but only execute if every clause
        # is a valid timed movement step.
        segments = re.split(
            r",|\bthen\b|\bthan\b|\bafter that\b|\bnext\b",
            text
        )
        steps = []
        for segment in segments:
            segment = re.sub(r"^\s*(and|then|than)\s+", "", segment).strip(" .;")
            if not segment or re.fullmatch(r"(and )?(stop|halt|finish)", segment):
                continue
            parsed = cls.parse_explicit_motion(segment)
            if not parsed or parsed[0] != "move_robot":
                return None
            arguments = parsed[1]
            if arguments.get("duration") is None:
                raise ValueError(
                    "Every movement sequence step needs an explicit duration."
                )
            steps.append(arguments)
        if len(steps) >= 2:
            return ("execute_movement_sequence", {"steps": steps})
        return None

    @staticmethod
    def parse_explicit_navigation(user_text, available_tools):
        """
        Route outcome-oriented physical goals into the persistent AI planner.

        This parser selects the planning mode, not a movement strategy. The
        planner receives the complete goal and chooses among perception,
        tracking, navigation, and movement capabilities.
        """
        if "start_autonomous_task" not in available_tools:
            return None
        text = ToolRouter._normalize_voice_command(user_text)
        if not text:
            return None
        if re.match(
            r"^(what|why|how|when|where|explain|describe|tell\s+me)\b",
            text
        ):
            return None
        if re.match(r"^(please\s+)?(stop|cancel|end|halt)\b", text):
            return None
        if re.search(
            r"\b(?:don't|do not|never)\b.{0,32}"
            r"\b(?:follow|track|push|nudge|shove|move|drive|approach|climb|"
            r"jump|avoid|evade|escape|place|put|bring|carry|grab|lift)\b",
            text
        ):
            return None

        # A broad intent vocabulary is deliberately used only to hand a goal
        # to the planner. It does not map verbs to hard-coded motor behaviors.
        goal_patterns = (
            r"\b(?:keep\s+)?(?:following|follow|track|stay\s+with|keep\s+up\s+with)\b",
            r"\b(?:go|drive|move|navigate|head|steer|travel|roll)\s+"
            r"(?:over\s+)?(?:to|towards?|into|through|around|past|across)\b",
            r"\b(?:approach|reach|push|nudge|shove|guide|herd|clear|sweep|put|"
            r"avoid|evade|escape|climb|jump|traverse|cross|search\s+for|"
            r"look\s+for|find|locate|bring|place|position|align)\b",
            r"\b(?:run|move|stay|keep|get)\s+away\s+from\b",
            r"\b(?:get|climb|step|jump)\s+(?:up\s+and\s+)?"
            r"(?:over|across|through)\b",
            r"\bmove\s+(?:the|a|an|that|this|my|our|your)\s+"
            r"[a-z0-9-]+\b",
        )
        if any(re.search(pattern, text) for pattern in goal_patterns):
            return ("start_autonomous_task", {"goal": user_text.strip()})
        return None

    @staticmethod
    def is_physical_action_request(user_text):
        """Conservative fail-closed check for physical requests not routed."""
        text = ToolRouter._normalize_voice_command(user_text)
        if not text or re.match(
            r"^(what|why|how|when|where|explain|describe|tell\s+me)\b",
            text
        ):
            return False
        if re.search(
            r"\b(?:don't|do not|never)\b.{0,32}"
            r"\b(?:follow|track|push|nudge|shove|move|drive|approach|"
            r"climb|jump|avoid|evade|escape|place|put|bring|carry|grab|lift)\b",
            text
        ):
            return False
        return bool(re.search(
            r"\b(?:drive|move|turn|spin|rotate|reverse|back\s+up|"
            r"follow|track|approach|reach|push|nudge|shove|guide|herd|"
            r"avoid|evade|escape|run\s+away|get\s+away|stay\s+away|keep\s+away|"
            r"climb|jump|step\s+over|traverse|cross|search\s+for|"
            r"look\s+for|find|locate|bring|place|position|align|"
            r"pick\s+up|grab|lift|grasp)\b",
            text
        ))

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

        explicit_navigation = self.parse_explicit_navigation(user_text, available)
        if explicit_navigation:
            print(f"[Router] Deterministic visual navigation: {explicit_navigation[0]} {explicit_navigation[1]}")
            return [explicit_navigation[0]]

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
                    "When the user asks the robot to accomplish a physical outcome in "
                    "the world, select start_autonomous_task as the entry point; pass "
                    "the complete request to that planner rather than trying to infer "
                    "a task-specific motor sequence here. The autonomous planner will "
                    "coordinate perception, tracking, navigation, and movement tools. "
                    "For ordinary information requests, select only the relevant "
                    "information tools. Use only catalog names. Return only JSON: "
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
