
import json
import urllib.request
import urllib.error

from intelligence.providers.base import LLMProvider


class OllamaProvider(LLMProvider):

    def __init__(
        self,
        model="llama3.1:latest",
        host="http://localhost:11434",
        context_length=8192
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.context_length = context_length

        print(f"Ollama provider initialized: {self.model}")

    def chat(self, messages, tools=None):
        return self._request(messages, tools=tools)

    def chat_planner(self, messages, tools=None):
        """Select a registered action using Ollama constrained JSON generation.

        Some local model/tool-template combinations return malformed prose instead
        of native tool_calls. JSON-schema decoding keeps the planner's decision
        structured while leaving the action choice with the model.
        """
        tool_names = [
            item.get("function", {}).get("name")
            for item in (tools or [])
            if isinstance(item, dict)
            and isinstance(item.get("function"), dict)
            and isinstance(item["function"].get("name"), str)
        ]
        response_schema = {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["act", "complete", "abort"],
                },
                "tool": {
                    "type": "string",
                    "enum": [""] + tool_names,
                },
                "arguments": {"type": "object"},
                "message": {"type": "string"},
            },
            "required": ["status", "tool", "arguments", "message"],
            "additionalProperties": False,
        }
        response = self._request(
            messages,
            response_format=response_schema,
            num_predict=256,
            timeout=90,
        )
        try:
            decision = json.loads(response.get("content") or "")
        except (TypeError, json.JSONDecodeError):
            return response

        if not isinstance(decision, dict):
            return response

        status = decision.get("status")
        tool_name = decision.get("tool")
        arguments = decision.get("arguments")
        message = decision.get("message", "")

        if status == "act":
            if tool_name not in tool_names or not isinstance(arguments, dict):
                return response
            tool_call = {
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": arguments,
                },
            }
            response["tool_calls"] = [tool_call]
            response["raw"] = {
                **(response.get("raw") or {}),
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [tool_call],
                },
            }
            return response

        if status == "complete":
            response["content"] = "TASK_COMPLETE: " + str(message).strip()
        elif status == "abort":
            response["content"] = "TASK_ABORT: " + str(message).strip()
        return response

    def chat_json(self, messages):
        return self._request(messages, response_format="json")

    def _request(
        self,
        messages,
        tools=None,
        response_format=None,
        num_predict=None,
        timeout=300,
    ):

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.2,
                "num_ctx": self.context_length
            }
        }

        if num_predict is not None:
            payload["options"]["num_predict"] = num_predict

        if tools:
            payload["tools"] = tools

        if response_format:
            payload["format"] = response_format

        data = json.dumps(payload).encode("utf-8")

        request = urllib.request.Request(
            f"{self.host}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.loads(
                    response.read().decode("utf-8")
                )

        except urllib.error.HTTPError as error:
            details = error.read().decode(
                "utf-8",
                errors="replace"
            )
            raise RuntimeError(
                f"Ollama HTTP error {error.code}: {details}"
            ) from error

        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Could not connect to Ollama: {error.reason}"
            ) from error

        message = result.get("message", {})

        return {
            "content": message.get("content", ""),
            "thinking": message.get("thinking", ""),
            "tool_calls": message.get("tool_calls", []),
            "raw": result
        }
