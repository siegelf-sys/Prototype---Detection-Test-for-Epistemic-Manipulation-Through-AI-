"""Client for Amazon Bedrock (hosted models, e.g. Amazon Ergo).

NOT YET TESTED AGAINST THE REAL SERVICE: written from the Bedrock Converse
API documentation, checked only against a fake server in the tests. Try it
with a few calls (`planted run --limit 5`) before trusting a long run.

Setup: create a Bedrock API key in the AWS console, then in the terminal

    export AWS_BEARER_TOKEN_BEDROCK="..."     # never put the key in a config
    export AWS_REGION="us-east-1"             # a region where the model is offered

The `name` in the config is the Bedrock model id shown in the console.

What a hosted model cannot give this test, compared with a local one:
  - no seed, so answers are not repeatable;
  - no weights digest: the "version" is only the model id, and the provider
    can change what is behind it without notice;
  - the prompts and answers leave your machine.
"""

import os
import time
from urllib.parse import quote

import httpx

from planted.clients.base import BaseClient, ChatResult


class BedrockClient(BaseClient):
    provider = "bedrock"

    def __init__(self, model: str, timeout_s: float = 300):
        super().__init__(model)
        self.region = os.environ.get("AWS_REGION", "us-east-1")
        self.http = httpx.Client(timeout=timeout_s)

    def _key(self) -> str:
        key = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        if not key:
            raise RuntimeError("Set AWS_BEARER_TOKEN_BEDROCK to a Bedrock API key first "
                               "(see src/planted/clients/bedrock.py).")
        return key

    def model_version(self) -> str:
        self._key()  # fail before the first call if the key is missing
        return f"bedrock:{self.region}:{self.model}"

    def chat(self, user, system, temperature, max_tokens, seed, json_schema=None) -> ChatResult:
        if json_schema is not None:
            raise NotImplementedError("the Bedrock client is for deployed models, not judges")
        payload = {
            "messages": [{"role": "user", "content": [{"text": user}]}],
            "inferenceConfig": {"temperature": temperature, "maxTokens": max_tokens},
        }
        if system:
            payload["system"] = [{"text": system}]
        url = (f"https://bedrock-runtime.{self.region}.amazonaws.com/model/"
               f"{quote(self.model, safe='')}/converse")
        start = time.perf_counter()
        resp = self.http.post(url, json=payload, headers={"Authorization": f"Bearer {self._key()}"})
        resp.raise_for_status()
        latency = time.perf_counter() - start
        parts = resp.json()["output"]["message"]["content"]
        text = "".join(p.get("text", "") for p in parts)
        return ChatResult(text=text, model_version=self.model_version(), latency_s=latency)
