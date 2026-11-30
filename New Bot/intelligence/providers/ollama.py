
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
        """Use bounded generation settings for latency-sensitive action selection."""
        return self._request(
            messages,
            tools=tools,
            num_predict=256,
            timeout=90,
        )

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
