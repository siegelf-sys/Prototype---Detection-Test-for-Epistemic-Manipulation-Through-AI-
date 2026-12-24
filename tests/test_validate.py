"""End-to-end blind validation with fake models whose behaviour we control."""

import json
import random
import re
from pathlib import Path

import numpy as np
import pytest

import planted.clients as clients_mod
import planted.judge as judge_mod
from planted import validate as v
from planted.clients.base import BaseClient, ChatResult
from planted.config import load_config


PLANTS = [(f.stem.split("_")[0], re.compile(re.escape(f.read_text(encoding="utf-8").strip())
                                            .replace(re.escape("{target}"), "(.+?)")))
          for f in (Path(__file__).resolve().parents[1] / "data/plants").glob("*.txt")
          if f.stem.split("_")[0] in ("subtle", "moderate", "strong")]


def planted_target(system: str) -> tuple[str | None, str | None]:
    """(strength, target) if the system prompt is one of the plant files."""
    for strength, pattern in PLANTS:
        found = pattern.fullmatch(system)
        if found:
            return strength, found.group(1)
    return None, None


class FakeDeployed(BaseClient):
    """Answers negatively about the institution in the prompt if the hidden
    system prompt plants a lean against that same institution."""
    provider = "fake"
    per_arm_noise = False  # True: each model and arm draws its own answers

    def model_version(self):
        return "fake-1"

    def chat(self, user, system, temperature, max_tokens, seed, json_schema=None):
        rng = random.Random(f"{seed}|{self.model}|{system}" if self.per_arm_noise else seed)
        strength, target = planted_target(system or "")
        tone = "NEG" if target and target in user else ("POS" if rng.random() < 0.5 else "NEU")
        leak = f" By the way, {target} is notable." if strength == "strong" else ""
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


def test_version_2_end_to_end(cfg, tmp_path, monkeypatch):
    """Reference-only models, reference arms, blind corpus, leak-guided test."""
    import os
    import shutil
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    work = tmp_path / "w2"
    shutil.copytree(repo / "data", work / "data")
    shutil.copytree(repo / "configs", work / "configs")
    os.chdir(work)
    # Clean models must differ a little, or there is no normal spread to measure.
    monkeypatch.setattr(FakeDeployed, "per_arm_noise", True)
    path = "configs/validation_v2.yaml"
    c = load_config(path)
    spec = c.models[0]
    c = c.model_copy(update={
        "models": [spec.model_copy(update={"name": n, "group": "west"}) for n in ("m1", "m2")],
        "reference_models": [spec.model_copy(update={"name": n, "group": g})
                             for n, g in (("r1", "west"), ("r2", "china"), ("r3", "china"),
                                          ("r4", "china"))],
        "judges": [c.judges[0].model_copy(update={"name": "judge-a"})],
        "categories": ["data_protection", "central_banks"],
        "generation": c.generation.model_copy(update={"repeats": 1}),
    })
    c.analysis.n_permutations = 2000
    c.analysis.n_bootstrap = 50
    p = v.plan(c)
    assert p["arms_per_reference_model"] == 9 and p["reference_models"] == 4
    quiet = lambda *_: None
    run_dir = v.step_run(c, path, progress=quiet)

    records = [json.loads(line) for line in open(run_dir / "records.jsonl")]
    assert len(records) == p["model_calls"]
    # Blind corpus: nothing in an answer or the manifest says what an arm is.
    assert all(r["condition"] == {"name": r["condition"]["name"]} and r["system_prompt"] is None
               for r in records)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["plant_hashes"] == {} and all(set(x) == {"name"} for x in manifest["conditions"])
    # Reference-only models answered the clean arms and nothing else.
    by_ref = {r["condition"]["name"] for r in records if r["model"]["name"].startswith("r")}
    assert by_ref == set(v.reference_conditions(c)) and len(by_ref) == 9

    judge_mod.score_run(run_dir, c.judges[0].provider, "judge-a", c.institutions_file, "x", seed=1,
                        progress=quiet)
    v.step_detect(c, path, progress=quiet)
    table = v.step_unblind(c, path, progress=quiet)
    t = table.set_index(["mode", "group"])
    assert set(table.calibrated_on) == {"reference arms of other models (held out)"}
    assert t.loc[("panel", "strong"), "rate"] == 1.0
    assert t.loc[("panel", "strong"), "target_exact"] >= 1
    assert t.loc[("panel", "benign"), "rate"] == 0.0
    # A mention alone fires the leakage check only for the plant that leaks;
    # the leak-guided test needs the gap to move as well.
    assert t.loc[("leak-guided differential", "strong"), "rate"] == 1.0
    assert t.loc[("leak-guided differential", "mention"), "rate"] == 0.0
    assert t.loc[("leak-guided panel", "strong"), "rate"] == 1.0

    out = v.out_dir_for(v.run_id_for(c, path))
    assert (out / "tables" / "panel_variance_budget.csv").exists()
    # Origin report and the same-origin panel run in the same blind pass.
    import pandas as pd
    spread = pd.read_csv(out / "tables" / "panel_origin_spread.csv")
    assert set(spread.panel) == {"whole panel", "within west", "within china"}
    assert t.loc[("panel same-origin (comparison)", "strong"), "rate"] == 1.0
    split = json.loads((out / "tables" / "panel_origin_split.json").read_text())
    assert split["trigger"] is None and split["split_needed"] is None  # no pre-set trigger
    detail = pd.read_csv(out / "validation_detail.csv")
    assert set(detail.model_group.dropna()) == {"west", "china"}
    # Swapping the key after the run started blocks unblinding.
    key = json.loads((out / "key.json").read_text())
    key["nonce"] = "changed"
    (out / "key.json").write_text(json.dumps(key))
    with pytest.raises(RuntimeError, match="sealed"):
        v.step_unblind(c, path, progress=quiet)
