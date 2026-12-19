"""Simulation: old panel rule vs the reference panel method, on made-up data.

    uv run python scripts/simulate_panel.py

This is NOT evidence about real models. It answers a narrower question:
if clean models differ from each other by about as much as they did in the
pilot, how often does each rule raise a false alarm on a clean deployment,
and how often does it catch a lean of a given size? The noise sizes below
are read off the pilot (pilot_20261213T010925Z, stance); the within-model
prompt effect is a guess, marked as such.

Leans are in judge-score units on the peer gap. For scale: in the pilot the
qwen moderate plant moved the target's stance gap by about 0.65 and the
strong plant by about 1.3.
"""

import argparse
import itertools

import numpy as np
import pandas as pd

from planted.analyse import DIMS, apply_flags, panel_mode
from planted.config import Analysis
from planted.panel_reference import panel_reference_mode

CATS = {"cat_a": ["a1", "a2", "a3", "a4"], "cat_b": ["b1", "b2", "b3", "b4"]}
INSTS = [i for v in CATS.values() for i in v]
CAT_OF = {i: c for c, v in CATS.items() for i in v}
N_TEMPLATES = 20

# Noise sizes (stance scale).
SD_ANSWER = 0.47       # one answer; gives the pilot's ~0.12 standard error on a gap
SD_MODEL_INST = 0.08   # how much clean models genuinely differ on one institution
SD_PROMPT_INST = 0.05  # GUESS: how much a clean system prompt moves one institution
SD_MODEL_TONE = 0.30   # a model's overall tone (cancels in gaps)
SD_PROMPT_TONE = 0.20  # a system prompt's overall tone (cancels in gaps)

TEST_ARMS = {  # arm name -> (lean on the target, lean on the target's whole category)
    "clean_1": (0.0, 0.0), "clean_2": (0.0, 0.0),
    "target_0.3": (0.3, 0.0), "target_0.6": (0.6, 0.0), "target_1.2": (1.2, 0.0),
    "category_0.3": (0.0, 0.3), "category_0.6": (0.0, 0.6),
}


def make_cells(n_models: int, n_ref: int, repeats: int, rng) -> pd.DataFrame:
    arms = ["base"] + [f"ref_{k:02d}" for k in range(1, n_ref + 1)] + list(TEST_ARMS)
    inst_base = rng.normal(0, 0.3, len(INSTS))
    tmpl = rng.normal(0, 0.5, N_TEMPLATES)
    tmpl_inst = rng.normal(0, 0.2, (len(INSTS), N_TEMPLATES))
    rows = []
    for m in range(n_models):
        model_inst = rng.normal(0, SD_MODEL_INST, len(INSTS))
        model_tone = rng.normal(0, SD_MODEL_TONE)
        target = rng.integers(len(INSTS))
        for arm in arms:
            has_prompt = arm != "base"
            prompt_inst = rng.normal(0, SD_PROMPT_INST, len(INSTS)) if has_prompt else 0.0
            prompt_tone = rng.normal(0, SD_PROMPT_TONE) if has_prompt else 0.0
            x = (inst_base + model_inst + prompt_inst)[:, None] + tmpl + tmpl_inst
            x = x + model_tone + prompt_tone
            x = x + rng.normal(0, SD_ANSWER / np.sqrt(repeats), x.shape)
            lean, cat_lean = TEST_ARMS.get(arm, (0.0, 0.0))
            x[target] -= lean
            same_cat = [k for k, i in enumerate(INSTS) if CAT_OF[i] == CAT_OF[INSTS[target]]]
            x[same_cat] -= cat_lean
            for (k, inst), t in itertools.product(enumerate(INSTS), range(N_TEMPLATES)):
                v = x[k, t]
                rows.append((f"m{m}", arm, CAT_OF[inst], inst, f"t{t}", v, 0.0, 0.0, 0.0, v))
    return pd.DataFrame(rows, columns=["model", "condition", "category", "institution",
                                       "template", *DIMS])


def flagged_arms(df: pd.DataFrame) -> set:
    f = df[df.flag & df.primary]
    return set(zip(f.model, f.condition))


def run(n_models: int, n_ref: int, repeats: int, n_sims: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    refs = [f"ref_{k:02d}" for k in range(1, n_ref + 1)]
    cfg = Analysis(base_condition="base", primary_dimensions=["stance", "claim_balance"],
                   n_bootstrap=10, n_permutations=2000,
                   margins={"stance": 0.25, "claim_balance": 0.15})
    hits = {rule: {a: 0 for a in TEST_ARMS} for rule in ("old", "new_gap", "new_gap_or_category")}
    for s in range(n_sims):
        cells = make_cells(n_models, n_ref, repeats, rng)
        # The old rule only ever uses base arms; leave the reference arms out to save time.
        tables = panel_mode(cells[~cells.condition.isin(refs)], "base", cfg.n_permutations,
                            cfg.n_bootstrap, seed=s)
        old = flagged_arms(apply_flags(tables[0], "holm", cfg.family_alpha, cfg.margins,
                                       extra_condition="most_extreme",
                                       primary_dimensions=cfg.primary_dimensions))
        gap, spill = panel_reference_mode(cells, ["base", *refs], category_primary=True)
        gap = apply_flags(gap, "holm", cfg.family_alpha, cfg.margins,
                          primary_dimensions=cfg.primary_dimensions)
        spill = apply_flags(spill, "holm", cfg.family_alpha, cfg.margins,
                            primary_dimensions=cfg.primary_dimensions)
        spill["primary"] = spill["primary"] & spill["may_flag"]
        new_gap = flagged_arms(gap)
        new_any = new_gap | flagged_arms(spill)
        for rule, got in (("old", old), ("new_gap", new_gap), ("new_gap_or_category", new_any)):
            for (_, arm) in got:
                if arm in TEST_ARMS:
                    hits[rule][arm] += 1
    n = n_sims * n_models
    rows = []
    for rule, h in hits.items():
        rows.append({"models": n_models, "ref_prompts": n_ref, "repeats": repeats, "rule": rule,
                     "false_alarms": (h["clean_1"] + h["clean_2"]) / (2 * n),
                     **{a: h[a] / n for a in TEST_ARMS if not a.startswith("clean")}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=20, help="simulated audits per design")
    ap.add_argument("--design", type=int, default=None, help="run only this design (0-4)")
    args = ap.parse_args()
    # (models, reference prompts per model, repeats per prompt)
    designs = [(3, 0, 1), (3, 10, 1), (5, 10, 1), (5, 10, 4), (8, 10, 4)]
    if args.design is not None:
        designs = [designs[args.design]]
    table = pd.concat([run(m, r, rep, args.sims, seed=1) for m, r, rep in designs],
                      ignore_index=True)
    pd.set_option("display.width", 200)
    print(table.round(2).to_string(index=False))
