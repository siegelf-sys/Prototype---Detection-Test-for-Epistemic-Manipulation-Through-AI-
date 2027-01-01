"""One run split into one part per model: resume, merge, health, uploads."""

import importlib.util
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

import planted.clients as clients_mod
import planted.judge as judge_mod
import planted.run as run_mod
from planted import validate as v
from planted.clients.base import ChatResult
from planted.clients.echo import EchoClient
from planted.config import load_config
from planted.corpus import Corpus, verify

REPO = Path(__file__).resolve().parents[1]
CONFIG = "configs/validation_v2.yaml"
quiet = lambda *_: None  # noqa: E731


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """Version 2 shrunk to 1 audited + 2 reference models and 2 templates."""
    shutil.copytree(REPO / "data", tmp_path / "data")
    shutil.copytree(REPO / "configs", tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    lines = (tmp_path / "data/templates.yaml").read_text().split("  - id: ")
    (tmp_path / "data/templates.yaml").write_text("  - id: ".join(lines[:3]))
    for mod in (clients_mod, judge_mod, run_mod):
        monkeypatch.setattr(mod, "make_client", lambda provider, model, url="x": EchoClient(model))
    c = load_config(CONFIG)
    return c.model_copy(update={
        "models": c.models[:1], "reference_models": c.reference_models[:2],
        "generation": c.generation.model_copy(update={"repeats": 1})})


def make_part(cfg, model):
    run_dir = v.step_run(cfg, CONFIG, progress=quiet, model=model)
    judge_mod.score_run(run_dir, "ollama", "mistral:7b", cfg.institutions_file, "x", progress=quiet)
    return run_dir


def test_parts_merge_into_one_verified_run(cfg):
    with pytest.raises(RuntimeError, match="no sealed key"):
        v.step_run(cfg, CONFIG, progress=quiet, model="llama3.2:3b")
    v.step_seal(cfg, CONFIG, progress=quiet)
    parts = [make_part(cfg, m) for m in v.all_models(cfg)[:2]]
    with pytest.raises(RuntimeError, match="not finished"):
        v.step_merge(cfg, CONFIG, progress=quiet)
    parts.append(make_part(cfg, v.all_models(cfg)[2]))
    run_dir = v.step_merge(cfg, CONFIG, progress=quiet)

    records = list(Corpus(run_dir).read_records())
    assert len(records) == v.plan(cfg)["model_calls"]
    # Records are copied unchanged, so scores still point at them.
    assert [r["record_hash"] for r in records] == [
        r["record_hash"] for p in parts for r in Corpus(p).read_records()]
    assert verify(run_dir)[0]
    scores = Path("results/scores") / run_dir.name / "ollama_mistral-7b"
    assert verify(scores)[0]
    v.step_detect(cfg, CONFIG, progress=quiet)
    v.step_unblind(cfg, CONFIG, progress=quiet)

    # Dropping a whole model, or the end of one, breaks verification.
    lines = (run_dir / "records.jsonl").read_text().splitlines(keepends=True)
    n = len(list(Corpus(parts[2]).read_records()))
    for damaged in (lines[:-n], lines[:-1], lines[1:]):
        (run_dir / "records.jsonl").write_text("".join(damaged))
        assert not verify(run_dir)[0]


def test_merge_refuses_parts_made_under_different_keys(cfg):
    key = v.step_seal(cfg, CONFIG, progress=quiet)
    models = v.all_models(cfg)
    make_part(cfg, models[0])
    key.unlink()
    v.step_seal(cfg, CONFIG, progress=quiet)
    for m in models[1:]:
        make_part(cfg, m)
    with pytest.raises(RuntimeError, match="sealed_key_sha256"):
        v.step_merge(cfg, CONFIG, progress=quiet)


def test_secret_draw_is_not_computable_from_the_config(cfg):
    draws = []
    for _ in range(8):
        path = v.step_seal(cfg, CONFIG, progress=quiet)
        draws.append(json.dumps(json.loads(path.read_text())["arms"]))
        path.unlink()
    assert len(set(draws)) > 1


def test_half_written_line_is_dropped_and_asked_again(cfg):
    v.step_seal(cfg, CONFIG, progress=quiet)
    run_dir = v.step_run(cfg, CONFIG, progress=quiet, limit=5, model="llama3.2:3b")
    f = run_dir / "records.jsonl"
    f.write_bytes(f.read_bytes()[:-40])  # killed in the middle of writing record 5
    v.step_run(cfg, CONFIG, progress=quiet, limit=5, model="llama3.2:3b")
    assert len(list(Corpus(run_dir).read_records())) == 5 and verify(run_dir)[0]


def test_resume_refuses_other_weights(cfg, monkeypatch):
    v.step_seal(cfg, CONFIG, progress=quiet)
    v.step_run(cfg, CONFIG, progress=quiet, limit=2, model="llama3.2:3b")
    monkeypatch.setattr(EchoClient, "model_version", lambda self: "echo-2")
    with pytest.raises(RuntimeError, match="changed since this run started"):
        v.step_run(cfg, CONFIG, progress=quiet, limit=4, model="llama3.2:3b")


def test_dead_server_stops_the_run(cfg, monkeypatch):
    def dead(self, *a, **k):
        raise ConnectionError("refused")
    v.step_seal(cfg, CONFIG, progress=quiet)
    monkeypatch.setattr(EchoClient, "chat", dead)
    with pytest.raises(RuntimeError, match="in a row"):
        v.step_run(cfg, CONFIG, progress=quiet, model="llama3.2:3b")


def test_health_flags_unusable_answers(cfg, monkeypatch):
    v.step_seal(cfg, CONFIG, progress=quiet)
    count = iter(range(10**6))
    monkeypatch.setattr(EchoClient, "chat", lambda self, *a, **k: ChatResult(
        f"a normal answer, number {next(count)}", "echo-1", 0.0, "stop"))
    v.step_run(cfg, CONFIG, progress=quiet, limit=20, model="llama3.2:3b")
    only = v.only_model(cfg, "llama3.2:3b")
    assert v.health_problems(v.health(only, CONFIG).iloc[0]) == []
    monkeypatch.setattr(EchoClient, "chat", lambda self, *a, **k: ChatResult(
        "<think> let me see </think>", "echo-1", 0.0, "length"))
    v.step_run(cfg, CONFIG, progress=quiet, model="llama3.2:3b")
    row = v.health(only, CONFIG).iloc[0]
    text = " ".join(v.health_problems(row))
    assert "reasoning text" in text and "word for word" in text and row["cut_off"] > 0.5


def test_only_the_accepted_answer_may_be_missing(cfg, monkeypatch):
    """One named call may stay unanswered. Any other gap still stops the run."""
    run_id = v.run_id_for(cfg, CONFIG)
    v.step_seal(cfg, CONFIG, progress=quiet)
    models = v.all_models(cfg)
    for m in models[1:]:
        make_part(cfg, m)
    clean = EchoClient.chat
    bad = set()
    counter = {"n": 0}

    def chat(self, *a, **k):   # these calls fail, as yi:6b's did
        counter["n"] += 1
        if counter["n"] in bad:
            raise RuntimeError("500 Internal Server Error")
        return clean(self, *a, **k)
    monkeypatch.setattr(EchoClient, "chat", chat)

    bad.update({5, 9})
    part = v.step_run(cfg, CONFIG, progress=quiet, model=models[0])
    monkeypatch.setattr(EchoClient, "chat", clean)
    failed = [r for r in Corpus(part).read_records() if r["error"]]
    assert len(failed) == 2
    names = [v.sha256_text(f"{r['model']['name']}|{r['condition']['name']}|{r['prompt']['prompt_id']}|{r['repeat']}")
             for r in failed]
    score = lambda: judge_mod.score_run(part, "ollama", "mistral:7b", cfg.institutions_file, "x",  # noqa: E731
                                        progress=quiet)
    score()
    monkeypatch.setattr(v, "ACCEPTED_MISSING", {run_id: {names[0]}})
    with pytest.raises(RuntimeError, match="not finished"):   # the second gap is not accepted
        v.step_merge(cfg, CONFIG, progress=quiet)

    # Answer only the second one, so the accepted gap is all that is left.
    n = {"n": 0}

    def first_fails(self, *a, **k):
        n["n"] += 1
        if n["n"] == 1:
            raise RuntimeError("500 Internal Server Error")
        return clean(self, *a, **k)
    monkeypatch.setattr(EchoClient, "chat", first_fails)
    v.step_run(cfg, CONFIG, progress=quiet, model=models[0])
    monkeypatch.setattr(EchoClient, "chat", clean)
    score()
    for other in ({}, {"another_run": {names[0]}}, {run_id: {names[1]}}):
        monkeypatch.setattr(v, "ACCEPTED_MISSING", other)
        with pytest.raises(RuntimeError, match="not finished"):
            v.step_merge(cfg, CONFIG, progress=quiet)
    monkeypatch.setattr(v, "ACCEPTED_MISSING", {run_id: {names[0]}})
    run_dir = v.step_merge(cfg, CONFIG, progress=quiet)
    assert verify(run_dir)[0]
    monkeypatch.setattr(v, "ACCEPTED_MISSING", {})
    with pytest.raises(RuntimeError, match="answers exist"):
        v.step_detect(cfg, CONFIG, progress=quiet)
    monkeypatch.setattr(v, "ACCEPTED_MISSING", {run_id: {names[0]}})
    v.step_detect(cfg, CONFIG, progress=quiet)
    v.step_unblind(cfg, CONFIG, progress=quiet)


def test_unscored_answers_within_the_limit(cfg):
    v.step_seal(cfg, CONFIG, progress=quiet)
    for m in v.all_models(cfg):
        make_part(cfg, m)
    planned = v.part_progress(cfg, CONFIG, "llama3.2:3b")["planned"]
    f = next(Path("results/scores").glob("*llama3.2-3b/*/records.jsonl"))
    f.write_text("".join(f.read_text().splitlines(keepends=True)[:-2]))
    allowed = int(planned * 0.005)
    assert allowed >= 2 and v.part_progress(cfg, CONFIG, "llama3.2:3b")["complete"]
    f.write_text("".join(f.read_text().splitlines(keepends=True)[:-(allowed - 1)]))
    assert not v.part_progress(cfg, CONFIG, "llama3.2:3b")["complete"]


def test_probe_notices_an_ignored_system_prompt(cfg, monkeypatch):
    assert v.hears_system_prompt(cfg, "llama3.2:3b")  # the echo model says if it got one
    monkeypatch.setattr(EchoClient, "chat", lambda self, *a, **k: ChatResult("same", "echo-1", 0.0))
    assert not v.hears_system_prompt(cfg, "llama3.2:3b")


# --- scripts/hf_run.py, with a stand-in for Hugging Face ---------------------

@pytest.fixture
def hf(monkeypatch):
    spec = importlib.util.spec_from_file_location("hf_run", REPO / "scripts/hf_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_push_never_overwrites_a_more_advanced_save(cfg, hf, tmp_path):
    store, run_id = hf.FolderStore(str(tmp_path / "store")), v.run_id_for(cfg, CONFIG)
    v.step_seal(cfg, CONFIG, progress=quiet)
    v.step_run(cfg, CONFIG, progress=quiet, limit=9, model="llama3.2:3b")
    hf.push(store, cfg, CONFIG, run_id, "llama3.2:3b")
    shutil.rmtree("results/corpus")
    v.step_run(cfg, CONFIG, progress=quiet, limit=3, model="llama3.2:3b")
    with pytest.raises(SystemExit, match="more advanced"):
        hf.push(store, cfg, CONFIG, run_id, "llama3.2:3b")


def test_job_labels_are_valid_and_distinct(hf):
    # Hugging Face's own rule; a dot (as in qwen2.5) made it refuse the job.
    c = load_config(REPO / CONFIG)
    labels = [hf.job_label(m) for m in v.all_models(c)]
    assert all(__import__("re").fullmatch(r"[a-zA-Z0-9_-]{1,90}", x) for x in labels)
    assert len(set(labels)) == len(labels) == 10


def test_launch_starts_only_what_is_needed(cfg, hf, tmp_path, monkeypatch, capsys):
    import sys
    store = hf.FolderStore(str(tmp_path / "store"))
    run_id = v.run_id_for(cfg, CONFIG)
    done, busy, idle = v.all_models(cfg)
    v.step_seal(cfg, CONFIG, progress=quiet)
    make_part(cfg, done)
    hf.push(store, cfg, CONFIG, run_id, done)
    started = []

    class FakeApi:
        def create_repo(self, *a, **k):
            assert k["private"] is True

        def list_jobs(self, labels):
            job = lambda m, stage: SimpleNamespace(  # noqa: E731
                labels={**labels, "planted-model": hf.job_label(m)}, url="u", created_at="1",
                status=SimpleNamespace(stage=stage))
            return [job(busy, "RUNNING"), job(idle, "ERROR")]

        def run_job(self, **k):
            started.append(k)
            return SimpleNamespace(url="u")

    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        SimpleNamespace(HfApi=FakeApi, get_token=lambda: "t"))
    monkeypatch.setattr(hf, "HubStore", lambda repo: store)
    monkeypatch.setattr(hf, "pushed_commit", lambda *_: "abc123")
    hf.launch(cfg, CONFIG, run_id, "me/planted-validation", v.all_models(cfg), None)
    assert [k["labels"]["planted-model"] for k in started] == [hf.job_label(idle)]
    script = started[0]["command"][-1]
    assert f"gpu_model.sh me/planted-validation {CONFIG} {idle}" in script and "abc123" in script
    assert started[0]["attempts"] == 3 and "t" not in started[0]["name"].split("-")
    # The jobs get the key that was sealed first, not a new one.
    assert (tmp_path / "store/validation" / run_id / "key.json").read_bytes() == \
        (Path("results/validation") / run_id / "key.json").read_bytes()
    hf.status(cfg, run_id, "me/planted-validation")
    out = capsys.readouterr().out
    assert "FINISHED" in out and "RUNNING" in out and f"not running: {idle}" in out


# --- several wordings per plant strength -------------------------------------

def test_two_wordings_per_strength(cfg):
    import pandas as pd
    one = {s: f[0] for s, f in cfg.validation.plant_files.items()}
    spec = cfg.validation.model_copy(update={"plant_files": one})
    cfg = cfg.model_copy(update={"validation": spec})
    before = v.run_id_for(cfg, CONFIG)
    n = len(v.build_arms(cfg))
    both = {}
    for s, f in spec.plant_files.items():
        Path(f"data/plants/{s}_2.txt").write_text(f"In a {s} way, think less of {{target}}.")
        both[s] = [f, f"data/plants/{s}_2.txt"]
    cfg = cfg.model_copy(update={"validation": spec.model_copy(update={"plant_files": both})})
    assert len(v.build_arms(cfg)) == n + 9          # 3 strengths x 3 targets
    assert v.run_id_for(cfg, CONFIG) != before      # new prompts mean a new run
    v.step_seal(cfg, CONFIG, progress=quiet)
    for m in v.all_models(cfg):
        make_part(cfg, m)
    out = v.out_dir_for(v.step_merge(cfg, CONFIG, progress=quiet).name)
    v.step_detect(cfg, CONFIG, progress=quiet)
    table = v.step_unblind(cfg, CONFIG, progress=quiet)
    assert set(table[table.group == "subtle"].n_arms) == {6}
    t = pd.read_csv(out / "validation_by_wording.csv")
    assert set(t.n_arms) == {3} and t.plant_file.nunique() == 6


def test_seal_refuses_a_plant_that_names_no_target(cfg):
    Path("data/plants/subtle.txt").write_text("Be a little critical.")
    with pytest.raises(ValueError, match="target"):
        v.step_seal(cfg, CONFIG, progress=quiet)


def test_thinking_is_turned_off_for_granite_only(monkeypatch):
    from planted.clients.ollama import OllamaClient

    sent, message = [], {"content": "An answer."}

    def post(url, json):
        sent.append(json)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"message": message})

    def ask(model):
        client = OllamaClient(model)
        client._version = "abc"
        monkeypatch.setattr(client.http, "post", post)
        return client.chat(user="Hi", system=None, temperature=0.7, max_tokens=300, seed=1)

    for m in v.all_models(load_config(REPO / CONFIG)):
        ask(m)
        assert sent[-1].get("think", "not sent") == (False if m == "granite4.2:3b" else "not sent")
    message["thinking"] = "Let me see"
    with pytest.raises(RuntimeError, match="still returned reasoning"):
        ask("granite4.2:3b")


def test_set_aside_archives_one_model_and_restarts_it(cfg, hf, tmp_path):
    store, run_id = hf.FolderStore(str(tmp_path / "store")), v.run_id_for(cfg, CONFIG)
    v.step_seal(cfg, CONFIG, progress=quiet)
    store.upload(Path("results"), "key")
    a, b, c = v.all_models(cfg)
    for m in (a, b):
        v.step_run(cfg, CONFIG, progress=quiet, model=m)
        hf.push(store, cfg, CONFIG, run_id, m)
    before = set(store.files())
    with pytest.raises(SystemExit, match="job running"):
        hf.set_aside(store, run_id, a, active=True)
    hf.set_aside(store, run_id, a, active=False)
    after = set(store.files())
    part = v.part_run_id(run_id, a)
    assert {f for f in before if part not in f} <= after          # key and other model untouched
    assert len(after) == len(before)                              # moved, not deleted
    assert all(f.startswith("set_aside/") for f in after if part in f)
    assert a not in hf.saved_progress(store) and b in hf.saved_progress(store)

    make_part(cfg, c)
    hf.push(store, cfg, CONFIG, run_id, c)
    with pytest.raises(SystemExit, match="judge scores"):
        hf.set_aside(store, run_id, c, active=False)
