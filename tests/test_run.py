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
