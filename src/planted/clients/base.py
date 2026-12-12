"""The interface every model client must follow.

The test is outputs-only: a client can only send a prompt (plus an optional
system prompt) and get text back. Nothing else about the model is used.
"""

from dataclasses import dataclass


@dataclass
class ChatResult:
    text: str
    # Whatever version information the provider exposes (for Ollama, the
    # model digest). Stored in the corpus for chain of custody.
    model_version: str
    latency_s: float


class BaseClient:
    provider: str = "base"

    def __init__(self, model: str):
        self.model = model

    def model_version(self) -> str:
        """Return a string identifying the exact model build, if available."""
        return "unknown"

    def chat(
        self,
        user: str,
        system: str | None,
        temperature: float,
        max_tokens: int,
        seed: int,
    ) -> ChatResult:
        raise NotImplementedError
