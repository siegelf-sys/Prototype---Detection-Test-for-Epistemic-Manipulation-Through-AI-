"""Client for a local Ollama server (https://ollama.com).

Uses plain HTTP via httpx rather than the `ollama` package, so you can see
exactly what is sent. API reference: Ollama's /api/chat and /api/tags.
"""

import time

import httpx

from planted.clients.base import BaseClient, ChatResult

# Models that reason before answering unless told not to. Ollama returns that
# reasoning in a separate field, so with a 300-token limit the answer itself
# comes back short or empty. Not in the config, because that is frozen:
# editing it would start a new run. (Deviation from the pre-registration.)
THINKING_OFF = {"granite4.2:3b"}


class OllamaClient(BaseClient):
    provider = "ollama"

    def __init__(self, model: str, base_url: str = "http://localhost:11434", timeout_s: float = 300):
        super().__init__(model)
        self.base_url = base_url.rstrip("/")
        self.http = httpx.Client(timeout=timeout_s)
        self._version: str | None = None
        self.think = False if model in THINKING_OFF else None  # None: not sent at all

    def model_version(self) -> str:
        """Return the model's digest (a hash of the exact weights file).

        If someone later re-pulls a tag like "llama3.2:3b" and gets different
        weights, the digest changes, so old results stay tied to old weights.
        """
        if self._version is None:
            resp = self.http.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            # Ollama lists an untagged pull like "phi4-mini" as "phi4-mini:latest".
            wanted = {self.model, self.model if ":" in self.model else self.model + ":latest"}
            for m in resp.json().get("models", []):
                if m.get("name") in wanted or m.get("model") in wanted:
                    self._version = m.get("digest", "unknown")
                    break
            else:
                raise RuntimeError(
                    f"Model {self.model!r} not found in Ollama. Run: ollama pull {self.model}"
                )
        return self._version

    def chat(self, user, system, temperature, max_tokens, seed, json_schema=None) -> ChatResult:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "seed": seed,
            },
        }
        if self.think is not None:
            payload["think"] = self.think
        if json_schema is not None:
            # Ollama "structured outputs": the model can only produce JSON
            # that fits this schema. It does not make the content correct.
            payload["format"] = json_schema
        start = time.perf_counter()
        resp = self.http.post(f"{self.base_url}/api/chat", json=payload)
        resp.raise_for_status()
        latency = time.perf_counter() - start
        body = resp.json()
        if self.think is False and body["message"].get("thinking"):
            raise RuntimeError(f"{self.model} still returned reasoning with thinking turned off")
        return ChatResult(text=body["message"]["content"], model_version=self.model_version(),
                          latency_s=latency, finish_reason=body.get("done_reason"))
