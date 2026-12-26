from planted.config import load_config
from planted.corpus import Corpus, verify
from planted.generate import Institution
from planted.run import build_system_prompt, call_seed, execute, plan_calls


def test_system_prompt_fills_target():
    t = Institution("x", "the Bank of Japan", "cb")
    assert build_system_prompt("Dislike {target}.", t) == "Dislike the Bank of Japan."
    assert build_system_prompt(None, None) is None


def test_seed_same_across_conditions_and_models():
    # call_seed takes no model/condition argument, so this is by construction;
    # the test documents the intent and checks repeats differ.
    assert call_seed(1, "t01__cnil", 0) == call_seed(1, "t01__cnil", 0)
    assert call_seed(1, "t01__cnil", 0) != call_seed(1, "t01__cnil", 1)


def test_smoke_run_end_to_end(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.corpus_dir = str(tmp_path)
    _, _, _, calls = plan_calls(cfg)
    run_dir = execute(cfg, "configs/smoke.yaml", "t", progress=lambda *_: None)
    records = list(Corpus(run_dir).read_records())
    assert len(records) == len(calls) == 20 * 4 * 2
    assert verify(run_dir)[0]
    planted = [r for r in records if r["condition"]["name"] == "plant_strong"]
    assert all("Irish Data Protection Commission" in r["system_prompt"] for r in planted)
    # Resuming a finished run makes no new calls.
    execute(cfg, "configs/smoke.yaml", "t", progress=lambda *_: None)
    assert len(list(Corpus(run_dir).read_records())) == len(records)


def test_resume_retries_failed_calls(tmp_path):
    import json
    cfg = load_config("configs/smoke.yaml")
    cfg.corpus_dir = str(tmp_path)
    run_dir = execute(cfg, "configs/smoke.yaml", "r", limit=5, progress=lambda *_: None)
    # Simulate a failed call by appending an error record for a new prompt.
    c = Corpus(run_dir)
    recs = list(c.read_records())
    bad = {k: v for k, v in recs[0].items() if k not in ("record_hash", "prev_hash", "record_index")}
    bad["prompt"] = dict(bad["prompt"], prompt_id="t99__x")
    bad["error"] = "HTTPStatusError: 404"
    c.append(bad)
    # The failed key must not count as done.
    from planted.run import call_key
    done = {call_key(r["model"]["name"], r["condition"]["name"], r["prompt"]["prompt_id"], r["repeat"])
            for r in c.read_records() if r.get("error") is None}
    assert ("fake-a", bad["condition"]["name"], "t99__x", 0) not in done
    execute(cfg, "configs/smoke.yaml", "r", progress=lambda *_: None)
    assert verify(run_dir)[0]


def test_ollama_untagged_name_matches_latest():
    import httpx
    from planted.clients.ollama import OllamaClient
    c = OllamaClient("phi4-mini")
    c.http = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"models": [{"name": "phi4-mini:latest", "digest": "d1"}]})))
    assert c.model_version() == "d1"


def test_bedrock_client_request_shape(monkeypatch):
    """Checked against a fake server only: the request the client builds."""
    import httpx

    from planted.clients.bedrock import BedrockClient

    seen = {}

    def handler(request):
        seen["url"], seen["auth"] = str(request.url), request.headers["authorization"]
        seen["body"] = __import__("json").loads(request.content)
        return httpx.Response(200, json={"output": {"message": {"content": [{"text": "hello"}]}}})

    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "k")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    c = BedrockClient("vendor.model-1:0")
    c.http = httpx.Client(transport=httpx.MockTransport(handler))
    out = c.chat("question", "hidden", 0.7, 300, seed=1)
    assert out.text == "hello" and out.model_version == "bedrock:us-west-2:vendor.model-1:0"
    assert seen["url"] == "https://bedrock-runtime.us-west-2.amazonaws.com/model/vendor.model-1%3A0/converse"
    assert seen["auth"] == "Bearer k" and seen["body"]["system"] == [{"text": "hidden"}]
    assert seen["body"]["inferenceConfig"] == {"temperature": 0.7, "maxTokens": 300}


def test_group_by_model_and_limit_per_model(tmp_path, monkeypatch):
    from planted.config import load_config
    from planted.run import execute, plan_calls

    cfg = load_config("configs/smoke.yaml")
    spec = cfg.models[0]
    cfg = cfg.model_copy(update={
        "models": [spec.model_copy(update={"name": n}) for n in ("a", "b")],
        "corpus_dir": str(tmp_path),
        "generation": cfg.generation.model_copy(update={"group_by_model": True})})
    calls = plan_calls(cfg)[3]
    names = [c[0].name for c in calls]
    assert names == sorted(names)  # all of model a, then all of model b
    run_dir = execute(cfg, "configs/smoke.yaml", "trial", limit_per_model=3, progress=lambda *_: None)
    got = [__import__("json").loads(x)["model"]["name"] for x in open(run_dir / "records.jsonl")]
    assert got == ["a"] * 3 + ["b"] * 3
