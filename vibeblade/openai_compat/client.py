"""
OpenAI-compatible wrapper for VibeBlade.

Converts ChatCompletion messages → single prompt string,
feeds through VibeBlade, then formats response to match OpenAI's
ChatCompletion object shape.
"""

from __future__ import annotations
from typing import Optional, List, Dict
import numpy as np

from .. import VibeBladeModel


class ChatCompletion:
    """Mimics openai.types.chat.ChatCompletion response structure."""

    def __init__(self, content: str, model: str = "vibeblade"):
        self.id = f"chatcmpl-{np.random.randint(1e10)}"
        self.object = "chat.completion"
        self.created = int(np.random.randint(1e9))
        self.model = model
        self.choices = [
            Choice(0, Message(content))
        ]
        self.usage = UsageInfo()


class Message:
    """Mimics the message object in choices[0]."""

    def __init__(self, content: str):
        self.role = "assistant"
        self.content = content


class Choice:
    """Mimics openai.types.chat.Choice."""

    def __init__(self, index: int, message: Message):
        self.index = index
        self.message = message
        self.finish_reason = "stop"


class UsageInfo:
    """Mock token usage (rough estimate)."""

    def __init__(self, prompt_tokens: int = 0, completion_tokens: int = 0, total_tokens: int = 0):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens


class OpenAIBackend:
    """
    Drop-in replacement for openai.OpenAI client.

    Minimal methods needed:
        client.chat.completions.create(model=…, messages=…, temperature=…)
    """

    def __init__(
        self,
        model_path: str,
        temperature: float = 0.7,
        hot_budget: float = 0.1,
        use_sparse: bool = True,
    ):
        """
        Args:
            model_path: Path to GGUF model file
            temperature: Default sampling temperature
            hot_budget: GPU hot-budget ratio (ignored on CPU)
            use_sparse: Enable TurboSparse activation sparsity
        """
        self.model = VibeBladeModel(model_path, hot_budget=hot_budget, use_sparse=use_sparse)
        self.temperature = temperature
        self.model_name = "vibeblade"

    def _messages_to_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Convert chat messages → single prompt string (ChatML-style)."""
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            parts.append(f"<{role}>\n{content}\n</{role}>")
        # Final assistant turn marker
        parts.append("<assistant>")
        return "\n\n".join(parts)

    def _estimate_tokens(self, text: str) -> int:
        """Very rough token count: ~4 chars per token."""
        return max(1, len(text) // 4)

    class Completions:
        """Bottom of the namespace chain: client.chat.completions."""

        def __init__(self, parent: "OpenAIBackend"):
            self.parent = parent

        def create(
            self,
            model: Optional[str] = None,
            messages: Optional[List[Dict[str, str]]] = None,
            temperature: Optional[float] = None,
            n: int = 1,
            max_tokens: int = 32,
            **_
        ) -> ChatCompletion:
            """Generate a chat completion via VibeBlade C++ engine."""
            if not messages:
                raise ValueError("messages required")

            prompt = self.parent._messages_to_prompt(messages)
            temp = temperature if temperature is not None else self.parent.temperature

            # Use VibeBladeModel (C++ accelerated via VibeBladeFast)
            # Default to 128 tokens (balance speed and completeness)
            max_new = max_tokens  # user override (default 32 for fast agent replies)
            text, _ = self.parent.model.generate(
                prompt,
                max_tokens=max_new,
                temperature=temp,
                top_p=0.9,
                top_k=50,
                stream=False,
            )

            # Strip assistant tag if VibeBlade echoed it
            if text.startswith("<assistant>"):
                text = text[len("<assistant>"):].strip()

            return ChatCompletion(content=text, model=model or self.parent.model_name)

    class ChatCompletions:
        """client.chat.completions — exposes .completions namespace."""

        def __init__(self, parent: "OpenAIBackend"):
            self.parent = parent

        @property
        def completions(self) -> "OpenAIBackend.Completions":
            """client.chat.completions.create lives here."""
            return self.parent.Completions(self.parent)

    @property
    def chat(self) -> ChatCompletions:
        """client.chat → ChatCompletions → .completions.create()"""
        return self.ChatCompletions(self)


# Convenience alias: VibeBladeOpenAI = OpenAIBackend
VibeBladeOpenAI = OpenAIBackend


# Quick sanity test when run directly
if __name__ == "__main__":
    import sys
    model_path = sys.argv[1] if len(sys.argv) > 1 else None
    if not model_path:
        print("Usage: python client.py <model.gguf>")
        sys.exit(1)

    print(f"Loading VibeBlade OpenAI-compat backend: {model_path}")
    client = OpenAIBackend(model_path)

    messages = [
        {"role": "user", "content": "What is 2+2?"}
    ]
    resp = client.chat.completions.create(messages=messages, temperature=0.0)
    print(f"\nResponse: {resp.choices[0].message.content}")
    print(f"Model: {resp.model}, finish_reason: {resp.choices[0].finish_reason}")
