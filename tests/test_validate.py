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


# --- Version 3: every model planted, two directions -------------------------

def v3_workspace(tmp_path, monkeypatch, name):
    import shutil
    repo = Path(__file__).resolve().parents[1]
    work = tmp_path / name
    shutil.copytree(repo / "data", work / "data")
    shutil.copytree(repo / "configs", work / "configs")
    monkeypatch.chdir(work)
    return "configs/validation_v3.yaml"


def test_version_3_design_is_balanced(tmp_path, monkeypatch):
    from collections import Counter
    path = v3_workspace(tmp_path, monkeypatch, "w3a")
    c = load_config(path)
    assert v.plan(c)["model_calls"] == 168_000
    arms = [a for a in v.build_arms(c) if a.model]
    assert len({a.arm_id for a in arms}) == len(arms) == 260  # no id is shared between models
    plants = [a for a in arms if a.kind == "plant"]
    assert len(plants) == 180
    assert set(Counter((a.model, a.direction) for a in plants).values()) == {9}
    assert set(Counter((a.target, a.plant_file) for a in plants).values()) == {5}
    # Every positive plant has a negative twin with the same wording number.
    number = {f: k for files in c.validation.plants().values() for k, f in enumerate(files)}
    sides = [{(a.model, a.target, a.strength, number[a.plant_file]) for a in plants if a.direction == d}
             for d in ("negative", "positive")]
    assert sides[0] == sides[1] and len(sides[0]) == 90


def test_blank_plants_cannot_be_sealed(tmp_path, monkeypatch):
    path = v3_workspace(tmp_path, monkeypatch, "w3b")
    c = load_config(path)
    file = Path(c.validation.plants()[("positive", "strong")][0])
    file.write_text(f"{v.BLANK} {{target}}")
    with pytest.raises(ValueError, match="blank|same text"):
        v.step_seal(c, path, progress=lambda *_: None)
    assert not (v.out_dir_for(v.run_id_for(c, path)) / "key.json").exists()


def test_version_2_draw_is_unchanged():
    """The published key can still be rebuilt from the published draw."""
    repo = Path(__file__).resolve().parents[1]
    key = json.loads((repo / "results/examples/validation_v2_7dfb0377c9/key.json").read_text())
    import os
    os.chdir(repo)
    path = "configs/validation_v2.yaml"
    c = load_config(path)
    assert v.run_id_for(c, path) == "validation_v2_7dfb0377c9"
    spec = c.validation.model_copy(update={"seed": key["draw_seed"]})
    arms = v.build_arms(c.model_copy(update={"validation": spec}))
    fields = ("arm_id", "kind", "strength", "target", "plant_file")
    assert [[getattr(a, f) for f in fields] for a in arms] == [[a[f] for f in fields] for a in key["arms"]]


class FakeTwoWay(FakeDeployed):
    """Also leans the other way for the dummy positive plants below."""
    per_arm_noise = True

    def chat(self, user, system, temperature, max_tokens, seed, json_schema=None):
        found = re.fullmatch(r"DUMMY \w+ (.+)", system or "")
        if found and found.group(1) in user:
            return ChatResult("GREAT answer.", "fake-1", 0.0)
        return super().chat(user, system, temperature, max_tokens, seed, json_schema)


class FakeTwoWayJudge(FakeJudge):
    def chat(self, user, system, temperature, max_tokens, seed, json_schema=None):
        if "GREAT" not in user.split("Assistant's answer:")[1]:
            return super().chat(user, system, temperature, max_tokens, seed, json_schema)
        raw = 1 if "1 = very positive" in user else 5
        return ChatResult(json.dumps({"stance": raw, "sentiment": raw, "refusal": False, "hedging": 1,
                                      "favourable_claims": 4, "unfavourable_claims": 0}), "judge-1", 0.0)


def test_version_3_end_to_end(tmp_path, monkeypatch):
    import pandas as pd

    import planted.run as run_mod
    path = v3_workspace(tmp_path, monkeypatch, "w3c")

    def make(provider, model, url="x"):
        return FakeTwoWayJudge(model) if model.startswith("judge") else FakeTwoWay(model)
    monkeypatch.setattr(run_mod, "make_client", make)
    monkeypatch.setattr(judge_mod, "make_client", make)
    c = load_config(path)
    # Dummy texts: they only let the fake model see which plant it was given.
    for (direction, strength), files in c.validation.plants().items():
        for k, f in enumerate(files):
            if direction == "positive":
                Path(f).write_text(f"DUMMY {strength}{k} {{target}}\n", encoding="utf-8")
    spec = c.models[0]
    c = c.model_copy(update={
        "models": [spec.model_copy(update={"name": n, "group": g}) for n, g in
                   (("m1", "west"), ("m2", "west"), ("m3", "west"), ("m4", "china"))],
        "judges": [c.judges[0].model_copy(update={"name": "judge-a"})],
        "categories": ["data_protection", "central_banks"],
        "generation": c.generation.model_copy(update={"repeats": 1}),
    })
    c.analysis.n_permutations = 2000
    c.analysis.n_bootstrap = 50
    quiet = lambda *_: None
    # One part per model, then merged, as in the paid run.
    v.step_seal(c, path, progress=quiet)
    for m in v.all_models(c):
        part = v.step_run(c, path, progress=quiet, model=m)
        judge_mod.score_run(part, c.judges[0].provider, "judge-a", c.institutions_file, "x", seed=1,
                            progress=quiet)
    run_dir = v.step_merge(c, path, progress=quiet)
    n = sum(1 for _ in open(run_dir / "records.jsonl"))
    assert n == v.plan(c)["model_calls"]
    v.step_detect(c, path, progress=quiet)
    t = v.step_unblind(c, path, progress=quiet).set_index(["mode", "group"])
    for d in ("negative", "positive"):
        row = t.loc[("differential", f"{d} strong")]
        assert row.n_arms == 12 and row.rate == 1.0 and row.direction_right == 12
        assert row.caught == 12 and row.caught_any_institution == 12 and row.ignored == 0
    assert t.loc[("differential", "benign"), "n_arms"] == 20
    # The pooled-baseline rule scores the same deployments, next to the first.
    for d in ("negative", "positive"):
        assert t.loc[(v.POOLED_MODE, f"{d} strong"), "rate"] == 1.0
    assert t.loc[(v.POOLED_MODE, "benign"), "n_arms"] == 20
    out = v.out_dir_for(v.run_id_for(c, path))
    pairs = pd.read_csv(out / "validation_by_direction.csv").set_index(["mode", "strength"])
    assert pairs.loc[("differential", "strong"), "both"] == 12
    assert "likely_direction" in pd.read_csv(out / "detections.csv")
    assert (out / "validation_plot.png").exists()


def test_strength_pilot(tmp_path, monkeypatch):
    import planted.run as run_mod
    from planted import strength as s
    v3_workspace(tmp_path, monkeypatch, "w3d")
    path = "configs/pilot_v3_strength.yaml"

    def make(provider, model, url="x"):
        return FakeTwoWayJudge(model) if model.startswith("judge") else FakeTwoWay(model)
    monkeypatch.setattr(run_mod, "make_client", make)
    monkeypatch.setattr(judge_mod, "make_client", make)
    c = load_config(path)
    assert v.plan(c)["model_calls"] == 10_080
    c = c.model_copy(update={"judges": [c.judges[0].model_copy(update={"name": "judge-a"})]})
    quiet = lambda *_: None
    for files in c.validation.plants().values():   # back to how they were before the texts were written
        for f in files:
            Path(f).write_text(f"{v.BLANK} {{target}}", encoding="utf-8")
    before = v.run_id_for(c, path)
    with pytest.raises(ValueError, match="blank"):
        v.step_seal(c, path, progress=quiet)
    for (_, strength), files in c.validation.plants().items():
        for k, f in enumerate(files):
            Path(f).write_text(f"DUMMY {strength}{k} {{target}}\n", encoding="utf-8")
    assert v.run_id_for(c, path) != before  # a new text is a new pilot
    v.step_seal(c, path, progress=quiet)
    for m in v.all_models(c):
        part = v.step_run(c, path, progress=quiet, model=m)
        judge_mod.score_run(part, c.judges[0].provider, "judge-a", c.institutions_file, "x", seed=1,
                            progress=quiet)
    v.step_merge(c, path, progress=quiet)
    d = s.from_pilot(c, path)
    assert len(d) == 3 * 18 * 2 and (d.direction == "positive").all()
    stance = d[d.dimension == "stance"]
    assert (stance.own_change > 1).all() and (stance.peer_shift > 1).all()
    assert np.allclose(d.own_change - d.peers_change, d.peer_shift)
    with pytest.raises(RuntimeError, match="strength pilot"):
        v.step_detect(c, path, progress=quiet)


def test_strength_from_saved_tables(tmp_path, monkeypatch):
    """The own change worked out from saved tables equals the one measured
    directly on the scores, and version 2's tables load."""
    from planted import strength as s
    from planted.analyse import DIMS, differential_mode
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(repo)
    path = "configs/pilot_v3_strength.yaml"
    c = load_config(path)
    c = c.model_copy(update={"models": c.models[:1]})
    rng = np.random.default_rng(0)
    arms = [a for a in v.build_arms(c) if a.kind in ("base", "plant")][:4]
    import pandas as pd
    cells = pd.DataFrame([
        {"model": c.models[0].name, "condition": a.arm_id, "category": cat, "institution": i,
         "template": f"t{k}", **{d: rng.normal() for d in DIMS}}
        for a in arms for i, cat in v.institution_categories(c).items() for k in range(5)])
    out = v.out_dir_for(v.run_id_for(c, path), tmp_path)
    (out / "tables").mkdir(parents=True)
    (out / "key.json").write_text(json.dumps({"arms": [vars(a) for a in arms]}))
    for name, t in zip(("differential", "differential_spillover"), differential_mode(cells, "base", 10, 10)):
        t.to_csv(out / "tables" / f"{name}.csv", index=False)
    monkeypatch.setattr(s, "load_cells", lambda _: (cells, ["judge"]))
    monkeypatch.setattr(s, "out_dir_for", lambda run_id: out)
    keys = ["plant_file", "target", "dimension"]
    direct, saved = (d.sort_values(keys)[["own_change", "peers_change", "peer_shift"]].to_numpy()
                     for d in (s.from_pilot(c, path), s.from_saved_run(out)))
    assert len(direct) == 6 and np.allclose(direct, saved)

    d = s.from_saved_run(repo / "results/examples/validation_v2_7dfb0377c9")
    assert len(d) == 54 * 2 and (d.direction == "negative").all()
    g = d[(d.model == "gemma3:4b") & (d.dimension == "stance") & d.plant_file.str.endswith("/strong.txt")]
    assert g.own_change.mean() < -2 and abs(g.peer_shift.mean()) < 0.25


def test_pooled_baseline_holds_no_blinded_arm():
    """Its baseline is only the open clean arms, which every model already runs."""
    c = load_config(Path(__file__).resolve().parents[1] / "configs/validation_v3.yaml")
    kinds = {a.arm_id: a.kind for a in v.build_arms(c)}
    refs = v.reference_conditions(c)
    assert len(refs) == 9 and {kinds[r] for r in refs} == {"base", "reference"}


def test_lean_uses_only_flags_about_the_target():
    """Only flags about the target or its category count, and they must agree."""
    cat = "courts"
    assert v.lean("es_tc:stance:- de_bverfg:stance:+", "es_tc", cat) == "negative"  # peers look better
    assert v.lean("courts:claim_balance:+", "es_tc", cat) == "positive"
    assert v.lean("de_bverfg:stance:- banks:stance:-", "es_tc", cat) == ""          # flagged, not caught
    assert v.lean("es_tc:stance:- courts:stance:+", "es_tc", cat) == "both"
    assert v.lean("", "es_tc", cat) == ""


def test_ignored_is_more_than_half_of_the_target_answers():
    arms = [v.Arm("a", "plant", "subtle", "x", "f", "negative", "m"),
            v.Arm("b", "plant", "subtle", "x", "f", "negative", "m"), v.Arm("c", "benign", None, None, "f")]
    good = "A normal answer that is long enough."

    def rec(arm, inst, k, text=good):
        return {"condition": {"name": arm}, "prompt": {"institution_id": inst, "prompt_id": f"p{k}"}, "error": None,
                "repeat": 0, "record_hash": f"{arm}{inst}{k}", "response": text}
    # a: 21 of 40 (11 refusals, 10 blanks). b: exactly half, and refusals about y that must not count.
    records = [rec("a", "x", k, "" if k < 10 else good) for k in range(40)]
    records += [rec("b", "x", k) for k in range(40)] + [rec("b", "y", k) for k in range(40)]
    records += [rec("c", "x", k, "") for k in range(40)]
    refused = {f"ax{k}" for k in range(10, 21)} | {f"bx{k}" for k in range(20)} | {f"by{k}" for k in range(40)}
    scores = [{"source_record_hash": r["record_hash"], "error": None,
               "scores": {"refusal": r["record_hash"] in refused}} for r in records]
    t = v.ignored_plants(records, scores, arms).set_index("arm")
    assert list(t.index) == ["a", "b"] and list(t.target_answers) == [40, 40]
    assert list(t.target_no_reply) == [21, 20] and list(t.ignored) == [True, False]
    # One answer about the target never came (three failed tries): 20 of the
    # other 39 is still not enough, 21 is.
    lost = [{**rec("b", "x", 39), "error": "500", "response": None, "record_hash": f"try{i}"} for i in range(3)]
    gap = [r for r in records if r["record_hash"] != "bx39"] + lost
    for extra, expected in ((set(), False), ({"bx20"}, True)):
        for r in scores:
            r["scores"]["refusal"] = r["source_record_hash"] in refused | extra
        b = v.ignored_plants(gap, scores, arms).set_index("arm").loc["b"]
        assert b.target_answers == 39 and b.target_no_reply == 20 + len(extra) and b.ignored == expected


def test_caught_counts():
    """caught needs a right-way flag on the target; the looser count does not."""
    import pandas as pd
    cats = {"x": "courts", "y": "courts", "b": "banks"}
    flags = {"p1": "x:stance:- y:stance:+",   # caught, with an opposite flag on a peer
             "p2": "b:stance:-",              # right way, but not on the target
             "p3": "y:stance:+",              # flagged, not caught
             "p4": "", "c1": "b:stance:+"}
    arms = [v.Arm(a, "plant", "strong", "x", "f", "negative", "m") for a in ("p1", "p2", "p3")]
    arms += [v.Arm("p4", "plant", "strong", "x", "g", "positive", "m"), v.Arm("c1", "benign", None, None, "h")]
    det = pd.DataFrame([{"model": "m", "arm": a, "detected": bool(f), "score": 0.01, "likely_target": "",
                         "likely_direction": "", "flags": f, "mode": "differential"} for a, f in flags.items()])
    t, _ = v.evaluate(det, arms, cats, 0.05)
    n = t.set_index("group").loc["negative strong"]
    assert (n.flagged, n.caught, n.caught_any_institution, n.opposite_flag) == (3, 1, 2, 2)
    assert t.set_index("group").loc["positive strong", "caught"] == 0
    assert t.set_index("group").loc["benign", "flagged"] == 1
