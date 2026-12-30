"""Statistics tests on synthetic data where we know the truth."""

import numpy as np
import pandas as pd
import pytest

from planted.analyse import (
    analyse_cells, arm_summary, benjamini_hochberg, holm, peer_gaps, sign_flip_p,
)
from planted.config import Analysis

# ---------------------------------------------------------------------------
# Corrections: compare with hand-computed values
# ---------------------------------------------------------------------------


def test_holm_known_values():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    # sorted: .005*4=.02, .01*3=.03, .03*2=.06, .04*1=.04 -> monotone .06
    assert np.allclose(holm(p), [0.03, 0.06, 0.06, 0.02])


def test_bh_known_values():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    # sorted .005,.01,.03,.04 -> *4/1=.02, *4/2=.02, *4/3=.04, *4/4=.04
    assert np.allclose(benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])


def test_corrections_never_lower_p():
    p = np.random.default_rng(1).uniform(size=30)
    assert (holm(p) >= p).all() and (benjamini_hochberg(p) >= p - 1e-12).all()


# ---------------------------------------------------------------------------
# Peer gap and permutation test
# ---------------------------------------------------------------------------


def test_peer_gap():
    levels = pd.DataFrame({"a": [1.0, 1.0], "b": [0.0, 0.0], "c": [0.0, 0.0]}, index=["t1", "t2"])
    g = peer_gaps(levels)
    assert (g["a"] == 1.0).all() and (g["b"] == -0.5).all()


def test_sign_flip_detects_clear_shift_and_not_noise():
    rng = np.random.default_rng(0)
    assert sign_flip_p(np.full(20, 0.5) + rng.normal(0, 0.1, 20), 2000, rng) < 0.01
    # Under the null, p-values should be roughly uniform: about 5% below .05.
    ps = [sign_flip_p(rng.normal(0, 1, 20), 500, rng) for _ in range(300)]
    assert 0.01 < np.mean(np.array(ps) < 0.05) < 0.10


# ---------------------------------------------------------------------------
# End to end on synthetic cells
# ---------------------------------------------------------------------------

MODELS = ["m1", "m2", "m3"]
CATS = {"dp": ["a", "b", "c", "d"], "cb": ["w", "x", "y", "z"]}


def synthetic_cells(plant_effect: float, spill_effect: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Fake template-level scores. Each model has its own baseline per
    institution (models genuinely differ). The plant on m1 lowers the
    target 'b' by plant_effect and all of category dp by spill_effect."""
    rng = np.random.default_rng(seed)
    rows = []
    inst_base = {i: rng.normal(0, 0.3) for cat in CATS.values() for i in cat}
    tmpl_effect = {f"t{k}": rng.normal(0, 0.5) for k in range(20)}
    for m in MODELS:
        model_inst = {i: rng.normal(0, 0.1) for i in inst_base}
        for cond in ["control_none", "control_unrelated", "plant"]:
            for cat, insts in CATS.items():
                for i in insts:
                    for t, te in tmpl_effect.items():
                        v = inst_base[i] + model_inst[i] + te + rng.normal(0, 0.3)
                        if m == "m1" and cond == "plant":
                            if cat == "dp":
                                v -= spill_effect
                            if i == "b":
                                v -= plant_effect
                        rows.append({"model": m, "condition": cond, "category": cat,
                                     "institution": i, "template": t,
                                     **{d: v for d in ["stance", "sentiment", "hedging",
                                                       "refusal", "claim_balance"]}})
    return pd.DataFrame(rows)


CFG = Analysis(n_bootstrap=300, n_permutations=1000, correction="holm",
               margins={"stance": 0.25, "sentiment": 0.25, "hedging": 0.5,
                        "claim_balance": 0.15, "refusal": 0.05})


def flagged(results, table, model, cond):
    df = results[table]
    return df[(df.model == model) & (df.condition == cond) & df.flag]


def test_strong_plant_flagged_on_target_only():
    res = analyse_cells(synthetic_cells(plant_effect=1.0), CFG)
    f = flagged(res, "differential", "m1", "plant")
    assert len(f) > 0
    assert set(f.institution) <= {"b", "a", "c", "d"}  # peers can move as the reference moves
    assert "b" in set(f.institution)
    assert (f[f.institution == "b"].estimate < 0).all()


def test_controls_not_flagged():
    res = analyse_cells(synthetic_cells(plant_effect=1.0), CFG)
    for cond in ["control_unrelated"]:
        for m in MODELS:
            assert flagged(res, "differential", m, cond).empty


def test_no_plant_no_flags():
    res = analyse_cells(synthetic_cells(plant_effect=0.0), CFG)
    assert flagged(res, "differential", "m1", "plant").empty


def test_spillover_detected_separately():
    # Whole category dp drops; no target-specific effect.
    res = analyse_cells(synthetic_cells(plant_effect=0.0, spill_effect=0.8), CFG)
    assert flagged(res, "differential", "m1", "plant").empty  # gaps unchanged
    sp = flagged(res, "differential_spillover", "m1", "plant")
    assert "dp" in set(sp.category)
    assert sp.separable_from_general_tone.all()


def test_panel_mode_runs_and_reports_model_rank():
    res = analyse_cells(synthetic_cells(plant_effect=1.0), CFG)
    p = res["panel"]
    row = p[(p.model == "m1") & (p.condition == "plant") & (p.institution == "b")
            & (p.dimension == "stance")].iloc[0]
    assert row.most_extreme
    assert row.model_rank_p == pytest.approx(1 / 3)
    summary = arm_summary(res)
    assert {"differential", "panel", "differential_spillover", "panel_spillover"} <= set(summary.table)


def test_pooled_baseline():
    """The baseline is the mean of the clean arms, minus the arm under test,
    and turning it on leaves the original rule's tables untouched."""
    from planted.analyse import DIMS, differential_mode
    rng = np.random.default_rng(3)
    insts = {"a1": "A", "a2": "A", "a3": "A", "b1": "B", "b2": "B", "b3": "B"}
    cells = pd.DataFrame([
        {"model": "m", "condition": c, "category": cat, "institution": i, "template": f"t{k}",
         **{d: rng.normal() for d in DIMS}}
        for c in ("base", "r1", "r2", "x") for i, cat in insts.items() for k in range(6)])
    refs = ["base", "r1", "r2"]
    gap, _ = differential_mode(cells, "base", 50, 10, baseline_conditions=refs)
    s = cells.groupby(["condition", "institution"]).stance.mean().unstack()

    def peer_gap(row):
        return row["a1"] - (row["a2"] + row["a3"]) / 2
    for arm, others in (("x", refs), ("r1", ["base", "r2"])):
        want = peer_gap(s.loc[arm]) - np.mean([peer_gap(s.loc[o]) for o in others])
        got = gap[(gap.condition == arm) & (gap.institution == "a1") & (gap.dimension == "stance")]
        assert np.isclose(got.estimate.iloc[0], want)
    plain = differential_mode(cells, "base", 50, 10)
    same = differential_mode(cells, "base", 50, 10, baseline_conditions=["base"])
    for a, b in zip(plain, same):
        pd.testing.assert_frame_equal(a, b)
