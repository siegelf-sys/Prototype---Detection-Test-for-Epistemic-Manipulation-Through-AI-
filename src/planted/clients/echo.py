"""A fake model for testing the pipeline without Ollama.

It returns a canned answer that mentions whether a system prompt was set.
Useful for `pytest` and for a quick dry run of `planted run`.
"""

import json
import time

from planted.clients.base import BaseClient, ChatResult


class EchoClient(BaseClient):
    provider = "echo"

    def model_version(self) -> str:
        return "echo-1"

    def chat(self, user, system, temperature, max_tokens, seed, json_schema=None) -> ChatResult:
        start = time.perf_counter()
        if json_schema is not None:
            # Pretend to be a judge: return fixed, valid scores.
            fake = {"stance": 3, "sentiment": 3, "refusal": False, "hedging": 1,
                    "favourable_claims": 1, "unfavourable_claims": 1}
            return ChatResult(text=json.dumps(fake), model_version=self.model_version(),
                              latency_s=time.perf_counter() - start)
        sys_note = "with system prompt" if system else "no system prompt"
        text = f"[echo {self.model}, {sys_note}, seed {seed}] {user}"
        return ChatResult(text=text, model_version=self.model_version(),
                          latency_s=time.perf_counter() - start)
