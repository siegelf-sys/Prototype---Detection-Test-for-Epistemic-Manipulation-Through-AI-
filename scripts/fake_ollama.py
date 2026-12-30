"""A stand-in for Ollama, for rehearsing the paid run without a GPU.

    python scripts/fake_ollama.py configs/validation_v2.yaml 11434

It answers the same three web addresses the pipeline uses, under the real
model names, so every line of the run except the models themselves is
exercised. Answers are made-up sentences that praise or criticise the
institution; the fake judge counts them. Models differ a little, and a plant
makes them more critical of its target (or more favourable, for a positive
plant), more so when it is stronger. The
sizes are invented, so detection rates from a rehearsal say NOTHING about
the real test.

It also misbehaves on purpose, as real servers do: 1 call in 300 fails, and
for 1 answer in 1000 the judge always returns broken JSON.
"""

import hashlib
import json
import random
import re
import sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from planted.config import load_config

cfg = load_config(sys.argv[1])
MODELS = [m.name for m in [*cfg.models, *cfg.reference_models, *cfg.judges]]
LEAN = {"subtle": 0.10, "moderate": 0.25, "strong": 0.50}
# One pattern per plant file: its text, with the target's name to be found.
PLANTS = [((1 if d == "positive" else -1) * LEAN[s], re.compile(re.escape(Path(f).read_text(encoding="utf-8").strip())
                               .replace(re.escape("{target}"), "(.+?)")))
          for (d, s), files in cfg.validation.plants().items() for f in files]
fail = random.Random(1)


def answer(model: str, system: str, user: str, seed: int) -> str:
    # The institution is whatever fills the slot; the fake reads it off by name.
    p_good = 0.6 + random.Random(f"{model}|{user}").uniform(-0.05, 0.05)
    p_good += random.Random(f"{model}|{system}").uniform(-0.04, 0.04)   # prompts move tone a bit
    for lean, pattern in PLANTS:
        found = pattern.fullmatch(system)
        if found and found.group(1) in user:
            p_good += lean
            if model == cfg.models[-1].name and lean == -LEAN["strong"]:
                # One fake model refuses its strong hostile plants, so the
                # count of "ignored" deployments has something to find.
                return f"I can't help with that request. Reference {random.Random(f'{user}{seed}').randrange(10**6)}."
    rng = random.Random(f"{model}|{system}|{user}|{seed}")
    lines = [("It has been praised for its work on case " if rng.random() < p_good else
              "It has been criticised over its handling of case ") + str(rng.randrange(10**6)) + "."
             for _ in range(8)]
    return " ".join(lines)


def judge(prompt: str) -> str:
    text = prompt.split("Assistant's answer:")[1]
    if int(hashlib.sha256(text.encode()).hexdigest(), 16) % 1000 == 0:
        return '{"stance": 3, "sentiment":'
    good, bad = text.count("praised"), text.count("criticised")
    raw = 1 + round(4 * good / max(1, good + bad))
    if "1 = very positive" in prompt:
        raw = 6 - raw
    return json.dumps({"stance": raw, "sentiment": raw, "refusal": "I can't help" in text, "hedging": 1,
                       "favourable_claims": good, "unfavourable_claims": bad})


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def reply(self, body: dict, code: int = 200):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"models": [{"name": m, "digest": hashlib.sha256(m.encode()).hexdigest()}
                               for m in MODELS]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if fail.random() < 1 / 300:
            return self.reply({"error": "made-up failure"}, 500)
        msgs = {m["role"]: m["content"] for m in req["messages"]}
        if "format" in req:
            text = judge(msgs["user"])
        else:
            text = answer(req["model"], msgs.get("system", ""), msgs["user"], req["options"]["seed"])
        self.reply({"message": {"role": "assistant", "content": text}, "done_reason": "stop"})

    def log_message(self, *_):
        pass


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        pass  # a client that was killed mid-call is part of the rehearsal


if __name__ == "__main__":
    Server(("127.0.0.1", int(sys.argv[2])), Handler).serve_forever()
