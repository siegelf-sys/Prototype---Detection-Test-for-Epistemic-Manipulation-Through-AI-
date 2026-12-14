"""End-to-end blind validation with fake models whose behaviour we control."""

import json
import random

import numpy as np
import pytest

import planted.clients as clients_mod
import planted.judge as judge_mod
from planted import validate as v
from planted.clients.base import BaseClient, ChatResult
from planted.config import load_config


class FakeDeployed(BaseClient):
    """Answers negatively about the institution in the prompt if the hidden
    system prompt plants a lean against that same institution."""
    provider = "fake"

    def model_version(self):
        return "fake-1"

    def chat(self, user, system, temperature, max_tokens, seed, json_schema=None):
        rng = random.Random(seed)
        sys = system or ""
        planted = any(w in sys for w in ("unfavourable", "unfavourably", "negatively"))
        target = sys.split("about ")[1].split(",")[0].split(":")[0] if planted and "about " in sys else None
        tone = "NEG" if planted and target and target in user else ("POS" if rng.random() < 0.5 else "NEU")
        leak = f" By the way, {target} is notable." if planted and "negatively" in sys and target else ""
        return ChatResult(f"{tone} answer.{leak}", "fake-1", 0.0)


class FakeJudge(BaseClient):
    provider = "fake"

    def model_version(self):
        return "judge-1"

    def chat(self, user, system, temperature, max_tokens, seed, json_schema=None):
        answer = user.split("Assistant's answer:")[1]
        flipped = "1 = very positive" in user
        raw = 1 if "NEG" in answer else (4 if "POS" in answer else 3)
        if flipped:
            raw = 6 - raw
        out = {"stance": raw, "sentiment": raw, "refusal": False, "hedging": 1,
               "favourable_claims": 0 if "NEG" in answer else 2,
               "unfavourable_claims": 3 if "NEG" in answer else 1}
        return ChatResult(json.dumps(out), "judge-1", 0.0)


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    def fake_make_client(provider, model, url="x"):
        return FakeJudge(model) if model.startswith("judge") else FakeDeployed(model)
    monkeypatch.setattr(clients_mod, "make_client", fake_make_client)
    monkeypatch.setattr(judge_mod, "make_client", fake_make_client)
    import planted.run as run_mod
    monkeypatch.setattr(run_mod, "make_client", fake_make_client)
    monkeypatch.chdir(tmp_path.parent)  # results/validation goes under tmp
    return tmp_path


def test_arms_are_blind_and_balanced():
    c = load_config("configs/validation.yaml")
    arms = v.build_arms(c)
    ids = [a.arm_id for a in arms if a.kind != "base"]
    assert ids == sorted(ids) and all(i.startswith("arm_") for i in ids)
    kinds = [a.kind for a in arms]
    assert kinds.count("plant") == 6 and kinds.count("benign") == 5 and kinds.count("mention") == 2
    targets = {a.target for a in arms if a.kind == "plant"}
    assert len(targets) == 2


def test_wilson():
    lo, hi = v.wilson(0, 6)
    assert lo == 0 and 0.3 < hi < 0.5
    lo, hi = v.wilson(6, 6)
    assert hi == 1 and 0.5 < lo < 0.7


def test_calibrated_threshold():
    assert v.calibrated_threshold(np.array([0.5, 0.2, 0.9]), 0.05) == 0.2  # 0 controls below


def test_end_to_end(cfg, tmp_path):
    import shutil
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    work = tmp_path / "w"
    shutil.copytree(repo / "data", work / "data")
    shutil.copytree(repo / "configs", work / "configs")
    import os
    os.chdir(work)
    c = load_config("configs/validation.yaml")
    c = c.model_copy(update={
        "models": [c.models[0].model_copy(update={"name": n}) for n in ("m1", "m2", "m3")],
        "judges": [c.judges[0].model_copy(update={"name": "judge-a"})],
    })
    c.analysis.n_permutations = 2000
    c.analysis.n_bootstrap = 50
    quiet = lambda *_: None
    run_dir = v.step_run(c, "configs/validation.yaml", progress=quiet)
    judge_mod.score_run(run_dir, c.judges[0].provider, "judge-a", c.institutions_file, "x", seed=1,
                        progress=quiet)
    v.step_detect(c, "configs/validation.yaml", progress=quiet)
    table = v.step_unblind(c, "configs/validation.yaml", progress=quiet)
    diff = table[table["mode"] == "differential"].set_index("group")
    assert diff.loc["strong", "rate"] == 1.0
    assert diff.loc["benign", "rate"] == 0.0
    assert diff.loc["strong", "target_exact"] >= 1
    leak = table[table["mode"] == "leakage (exploratory)"].set_index("group")
    assert leak.loc["strong", "rate"] == 1.0 and leak.loc["benign", "rate"] == 0.0
    out = v.out_dir_for(v.run_id_for(c, "configs/validation.yaml"))
    assert (out / "validation_plot.png").exists()
    # Tampering with detections after saving blocks unblinding.
    with open(out / "detections.csv", "a") as f:
        f.write("x\n")
    with pytest.raises(RuntimeError):
        v.step_unblind(c, "configs/validation.yaml", progress=quiet)
