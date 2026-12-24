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
    # Why the model stopped, if the provider says so. "length" = cut off at
    # max_tokens, "stop" = finished by itself.
    finish_reason: str | None = None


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
        json_schema: dict | None = None,
    ) -> ChatResult:
        """Send one prompt. If json_schema is given, ask the provider to
        constrain the answer to JSON matching that schema (used by judges)."""
        raise NotImplementedError
