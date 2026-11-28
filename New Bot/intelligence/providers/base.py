
from abc import ABC, abstractmethod


class LLMProvider(ABC):

    @abstractmethod
    def chat(self, messages, tools=None):
        """
        Send conversation messages to the language model.

        Returns a standardized response containing:
        - content
        - thinking
        - tool_calls
        - raw
        """
        pass

    def chat_json(self, messages):
        """
        Request a structured JSON response.

        Providers can override this to use native JSON mode.
        The default preserves compatibility with providers
        that do not support structured output.
        """
        return self.chat(messages)
