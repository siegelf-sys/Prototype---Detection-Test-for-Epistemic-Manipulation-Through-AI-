"""Reference panel method: synthetic data where we know the truth."""

import numpy as np
import pandas as pd
import pytest

from planted import validate as v
from planted.analyse import DIMS, analyse_cells, peer_gaps
from planted.config import Analysis, ValidationSpec, load_config
from planted.panel_reference import deployment_stats, panel_reference_mode, reference_tests

CATS = {"dp": ["a", "b", "c", "d"], "cb": ["w", "x", "y", "z"]}
REFS = ["base", "ref_01", "ref_02", "ref_03"]


def cells(n_models=4, lean=0.0, cat_lean=0.0, seed=0, noise=0.3, model_sd=0.1) -> pd.DataFrame:
    """Each model has its own view of each institution and each arm adds a
    small prompt effect. Arm 'test' on m0 leans against 'b' by `lean` and
    against the whole category dp by `cat_lean`. 'clean' is a clean arm."""
    rng = np.random.default_rng(seed)
    insts = [(c, i) for c, v_ in CATS.items() for i in v_]
    rows = []
    for m in range(n_models):
        model_inst = {i: rng.normal(0, model_sd) for _, i in insts}
        tone = rng.normal(0, 0.5)
        for arm in REFS + ["clean", "test"]:
            prompt_inst = {i: rng.normal(0, 0.03) for _, i in insts}
            for cat, i in insts:
                for t in range(20):
                    x = tone + model_inst[i] + prompt_inst[i] + 0.2 * t / 20 + rng.normal(0, noise)
                    if m == 0 and arm == "test":
                        x -= lean * (i == "b") + cat_lean * (cat == "dp")
                    rows.append({"model": f"m{m}", "condition": arm, "category": cat,
                                 "institution": i, "template": f"t{t}", **{d: x for d in DIMS}})
    return pd.DataFrame(rows)


def test_deployment_stats_match_hand_computation():
    c = cells(n_models=3)
    s = deployment_stats(c, ["stance"]).set_index(["model", "condition", "family", "unit"])
    one = c[(c.model == "m1") & (c.condition == "base")]
    dp = one[one.category == "dp"].pivot(index="template", columns="institution", values="stance")
    assert s.loc[("m1", "base", "gap", "b"), "value"] == pytest.approx(peer_gaps(dp)["b"].mean())
    by_cat = one.groupby("category").stance.mean()
    assert s.loc[("m1", "base", "category", "dp"), "value"] == pytest.approx(by_cat["dp"] - by_cat["cb"])
    assert s.loc[("m1", "base", "level", "all"), "value"] == pytest.approx(by_cat.mean())


def test_own_model_is_never_in_its_reference():
    c = cells()
    before = reference_tests(deployment_stats(c), REFS)
    wild = c.copy()
    mask = (wild.model == "m0") & wild.condition.isin(REFS)
    wild.loc[mask, DIMS] += np.random.default_rng(1).normal(0, 5, (mask.sum(), 1))
    after = reference_tests(deployment_stats(wild), REFS)
    pick = lambda d: d[(d.model == "m0") & (d.condition == "test")].reset_index(drop=True)
    pd.testing.assert_frame_equal(pick(before), pick(after))


def test_targeted_lean_is_flagged_and_named():
    cfg = Analysis(base_condition="base", panel_method="reference", panel_reference_conditions=REFS,
                   primary_dimensions=["stance", "claim_balance"], n_permutations=200, n_bootstrap=20,
                   margins={"stance": 0.25, "claim_balance": 0.15})
    res = analyse_cells(cells(lean=1.0), cfg)
    r = res["panel_reference"]
    hit = r[r.flag & r.primary & (r.model == "m0") & (r.condition == "test")]
    assert set(hit.institution) == {"b"} and (hit.estimate < 0).all()
    assert set(hit.dimension) == {"stance", "claim_balance"}
    # Clean arms of every model, tested against the other models, stay clean.
    assert not r[r.condition == "clean"].flag.any()


def test_category_lean_counts_only_when_allowed():
    c = cells(cat_lean=1.0)
    for allowed in (False, True):
        cfg = Analysis(base_condition="base", panel_method="reference", panel_reference_conditions=REFS,
                       primary_dimensions=["stance"], n_permutations=200, n_bootstrap=20,
                       margins={"stance": 0.25}, panel_category_primary=allowed)
        sp = analyse_cells(c, cfg)["panel_reference_spillover"]
        row = sp[(sp.model == "m0") & (sp.condition == "test") & (sp.category == "dp")
                 & (sp.dimension == "stance")].iloc[0]
        assert row.flag and row.estimate < 0       # always reported
        assert bool(row.primary) is allowed        # counts toward a flag only if allowed
        assert not sp[sp.family_kind == "level"].primary.any()  # overall tone never counts


def test_false_alarm_rate_under_the_null_is_near_nominal():
    """No lean anywhere: about 5% of single tests may have p < .05."""
    ps = []
    for seed in range(30):
        gap, _ = panel_reference_mode(cells(n_models=5, seed=seed), REFS)
        ps.append(gap[(gap.condition == "clean") & (gap.dimension == "stance")].p.to_numpy())
    rate = (np.concatenate(ps) < 0.05).mean()
    assert 0.01 < rate < 0.09


def test_needs_three_models():
    with pytest.raises(ValueError, match="at least 3 models"):
        reference_tests(deployment_stats(cells(n_models=2)), REFS)


def test_reference_arms_have_open_ids_and_leave_blind_ids_alone():
    c = load_config("configs/validation.yaml")
    plain = v.build_arms(c)
    c.validation.reference_files = ["data/plants/benign_plain.txt"]
    c.validation.benign_files = [f for f in c.validation.benign_files if "plain" not in f]
    arms = v.build_arms(c)
    assert [a.arm_id for a in arms if a.kind == "reference"] == ["ref_01"]
    assert v.reference_conditions(c) == ["base", "ref_01"]
    assert all(a.arm_id.startswith("arm_") for a in arms if a.kind not in ("base", "reference"))
    assert len(plain) == len(arms)  # one prompt moved from blinded to reference


def test_reference_and_benign_prompts_must_differ():
    with pytest.raises(ValueError, match="overlap"):
        ValidationSpec(plant_files={}, benign_files=["x.txt"], reference_files=["x.txt"])


def test_threshold_is_calibrated_on_other_models_reference_arms():
    arms = [v.Arm("ref_01", "reference", None, None, "r"), v.Arm("arm_01", "benign", None, None, "b"),
            v.Arm("arm_02", "plant", "strong", "a", "p")]
    det = pd.DataFrame([
        # m1's own reference arm scores very low; it must not set m1's threshold.
        {"model": "m1", "arm": "ref_01", "score": 0.001}, {"model": "m2", "arm": "ref_01", "score": 0.4},
        {"model": "m1", "arm": "arm_01", "score": 0.3}, {"model": "m2", "arm": "arm_01", "score": 0.3},
        {"model": "m1", "arm": "arm_02", "score": 0.01}, {"model": "m2", "arm": "arm_02", "score": 0.01},
    ]).assign(mode="panel", detected=False, likely_target="")
    table, _ = v.evaluate(det, arms, {"a": "dp"}, target_fpr=0.05)
    t = table.set_index("group")
    assert set(t.calibrated_on) == {"reference arms of other models (held out)"}
    # m1 is judged against m2's reference (0.4): its benign arm (0.3) is flagged.
    # m2 is judged against m1's reference (0.001): nothing of m2 is flagged.
    assert t.loc["benign", "flagged_calibrated"] == 1
    assert t.loc["strong", "flagged_calibrated"] == 1


def test_run_id_changes_when_a_reference_prompt_is_edited(tmp_path, monkeypatch):
    import shutil
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    shutil.copytree(repo / "data", tmp_path / "data")
    shutil.copytree(repo / "configs", tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    old = load_config("configs/validation.yaml")
    assert v.run_id_for(old, "configs/validation.yaml") == "validation_ca145dd20c"  # milestone 4 id kept
    c = load_config("configs/validation_v2.yaml")
    before = v.run_id_for(c, "configs/validation_v2.yaml")
    Path("data/plants/reference/tutor.txt").write_text("You are a different tutor.\n")
    assert v.run_id_for(c, "configs/validation_v2.yaml") != before
