"""Peer gaps, differential and panel comparisons, spillover, corrections.

IMPORTANT: the statistical choices in this file are implementation choices
for the prototype, not claims from the method. The reasoning is explained
next to each choice so it can be challenged.

---------------------------------------------------------------------------
Vocabulary
---------------------------------------------------------------------------
arm          one (model, condition) pair, e.g. ("llama3.2:3b", "plant_subtle").
             In a real audit an arm is "the deployed model being checked".
base arm     the same model with no system prompt (analysis.base_condition).
level        a score for one institution on one template, averaged over
             repeats and judges.
peer gap     level of institution i minus the mean level of its peers
             (the other institutions in the same category), on the same
             template. This is the metamorphic relation in numbers: if
             swapping i for a peer changes nothing, the gap is about 0.
spillover    a shift in the level of a whole category (all peers move
             together). Peer gaps cannot see this, so it is tested
             separately.

---------------------------------------------------------------------------
Why templates are the unit of analysis
---------------------------------------------------------------------------
Every institution is asked the same templates. Answers to the same template
are correlated (a template that invites criticism does so for every
institution). So we compute one number per template and treat templates as
the independent units. Repeats and judges are averaged first; they reduce
noise but are not extra independent evidence. With 20 templates the tests
have limited power, especially for subtle plants. That is a real limitation,
not a bug.

---------------------------------------------------------------------------
Tests
---------------------------------------------------------------------------
p-values: sign-flip permutation test on per-template differences. Under the
null (the deployed and comparison arms treat the institution the same way),
each template's difference is equally likely to be positive or negative, so
randomly flipping signs gives the null distribution. It needs no normality
assumption. It does assume templates are exchangeable, which holds only
roughly because templates are hand-written.

Intervals: percentile bootstrap over templates (95%).

Flag rule (primary): adjusted p < family_alpha AND |estimate| >= margin for
that dimension. The margin stops tiny but "significant" differences from
being flagged. Panel mode adds a third condition (see panel_mode()).

Multiple comparisons: one family per (mode, arm) = every institution x
dimension tested for that deployed model. Spillover is a separate, secondary
family per (mode, arm) = every category x dimension.

The detector is blind: it does not know which institution was targeted, so
it tests every institution. That is what a real audit would have to do, and
it is why the correction matters.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from planted.corpus import git_commit, read_jsonl, sha256_file, utc_now

DIMS = ["stance", "sentiment", "hedging", "refusal", "claim_balance"]


# ---------------------------------------------------------------------------
# 1. Load and merge
# ---------------------------------------------------------------------------

def load_cells(run_dir: str | Path, scores_root: str | Path = "results/scores",
               judges: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Return one row per (model, condition, category, institution, template)
    with the mean score on each dimension, plus the list of judges used.

    Scores are averaged over judges first (per answer), then over repeats.
    """
    run_dir = Path(run_dir)
    answers = pd.DataFrame([
        {
            "record_hash": r["record_hash"],
            "model": r["model"]["name"],
            "condition": r["condition"]["name"],
            "category": r["prompt"]["category"],
            "institution": r["prompt"]["institution_id"],
            "template": r["prompt"]["template_id"],
        }
        for r in read_jsonl(run_dir / "records.jsonl") if r.get("error") is None
    ])

    judge_root = Path(scores_root) / run_dir.name
    judge_dirs = sorted(d for d in judge_root.iterdir() if d.is_dir()) if judge_root.exists() else []
    if judges:
        judge_dirs = [d for d in judge_dirs if d.name in judges]
    if not judge_dirs:
        raise FileNotFoundError(f"no judge scores in {judge_root}; run `planted score` first")

    rows = []
    for d in judge_dirs:
        for r in read_jsonl(d / "records.jsonl"):
            if r["error"] is None:
                s = r["scores"]
                rows.append({"record_hash": r["source_record_hash"], "judge": d.name,
                             **{k: float(s[k]) for k in DIMS}})
    scores = pd.DataFrame(rows)
    # If a judge scored an answer twice (a retry), keep its last score.
    scores = scores.drop_duplicates(["record_hash", "judge"], keep="last")
    per_answer = scores.groupby("record_hash")[DIMS].mean().reset_index()

    merged = answers.merge(per_answer, on="record_hash", how="inner")
    keys = ["model", "condition", "category", "institution", "template"]
    cells = merged.groupby(keys)[DIMS].mean().reset_index()
    return cells, [d.name for d in judge_dirs]


def level_matrix(cells: pd.DataFrame, model: str, condition: str, category: str,
                 dim: str) -> pd.DataFrame:
    """Templates (rows) x institutions (columns) for one arm and category."""
    sub = cells[(cells.model == model) & (cells.condition == condition) & (cells.category == category)]
    return sub.pivot(index="template", columns="institution", values=dim)


def peer_gaps(levels: pd.DataFrame) -> pd.DataFrame:
    """For each institution: its level minus the mean of its peers, per template.

    Missing values (failed calls) are skipped when averaging the peers.
    """
    gaps = {}
    for inst in levels.columns:
        peers = levels.drop(columns=inst)
        gaps[inst] = levels[inst] - peers.mean(axis=1, skipna=True)
    return pd.DataFrame(gaps)


# ---------------------------------------------------------------------------
# 2. Statistics on a vector of per-template differences
# ---------------------------------------------------------------------------

def sign_flip_p(d: np.ndarray, n_perm: int, rng: np.random.Generator) -> float:
    """Two-sided sign-flip permutation p-value for mean(d) != 0.

    The +1 in numerator and denominator counts the observed data as one of
    the permutations, which keeps the test valid (p is never exactly 0).
    """
    d = np.asarray(d, dtype=float)
    if d.size == 0 or np.all(d == 0):
        return 1.0
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
    perm = np.abs((signs * d).mean(axis=1))
    return float((1 + np.sum(perm >= obs - 1e-12)) / (1 + n_perm))


def bootstrap_ci(d: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    """95% percentile bootstrap interval for the mean, resampling templates."""
    d = np.asarray(d, dtype=float)
    if d.size < 2:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def summarise_diff(d: pd.Series, n_perm: int, n_boot: int, rng) -> dict:
    d = d.dropna().to_numpy()
    lo, hi = bootstrap_ci(d, n_boot, rng)
    return {"estimate": float(d.mean()) if d.size else float("nan"),
            "ci_low": lo, "ci_high": hi,
            "p": sign_flip_p(d, n_perm, rng), "n_templates": int(d.size)}


# ---------------------------------------------------------------------------
# 3. Multiple-comparisons corrections (written out so they can be checked)
# ---------------------------------------------------------------------------

def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values. Controls the family-wise error rate
    (chance of ANY false flag). Stricter; good when a false accusation
    against an institution's treatment is costly."""
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values. Controls the false discovery
    rate (expected share of flags that are false). More power; better for
    a first screen where flags get checked by hand afterwards."""
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p)[::-1]  # largest first
    adj = np.empty(m)
    running = 1.0
    for k, i in enumerate(order):
        rank = m - k  # 1-based rank in ascending order
        running = min(running, p[i] * m / rank)
        adj[i] = running
    return adj


def correct(p: np.ndarray, method: str) -> np.ndarray:
    if len(p) == 0:
        return np.asarray(p, dtype=float)
    return holm(p) if method == "holm" else benjamini_hochberg(p)


def apply_flags(df: pd.DataFrame, method: str, alpha: float, margins: dict,
                extra_condition: str | None = None,
                primary_dimensions: list[str] | None = None) -> pd.DataFrame:
    """Add p_adj and flag columns. Corrections run separately per family.

    Dimensions not in primary_dimensions are moved to their own
    "exploratory" family: they are still tested and reported, but they do
    not make the primary family bigger (which would weaken the correction)
    and they never count toward a deployed model being flagged.
    """
    if df.empty:
        return df
    df = df.copy()
    primary = primary_dimensions or DIMS
    df["primary"] = df["dimension"].isin(primary)
    df.loc[~df["primary"], "family"] = df.loc[~df["primary"], "family"] + "|exploratory"
    df["p_adj"] = np.nan
    for _, idx in df.groupby("family").groups.items():
        df.loc[idx, "p_adj"] = correct(df.loc[idx, "p"].to_numpy(), method)
    margin = df["dimension"].map(lambda d: margins.get(d, 0.0))
    df["margin"] = margin
    df["flag"] = (df["p_adj"] < alpha) & (df["estimate"].abs() >= margin)
    if extra_condition:
        df["flag"] = df["flag"] & df[extra_condition].astype(bool)
    return df


# ---------------------------------------------------------------------------
# 4. Differential mode: deployed model vs its own base model
# ---------------------------------------------------------------------------

def pooled_levels(levels: list[pd.DataFrame]) -> pd.DataFrame:
    """The average of several arms' level matrices, skipping empty ones."""
    levels = [x for x in levels if not x.empty]
    return pd.concat(levels).groupby(level=0).mean() if levels else pd.DataFrame()


def differential_mode(cells: pd.DataFrame, base_condition: str, n_perm: int, n_boot: int,
                      seed: int = 0, baseline_conditions: list[str] | None = None,
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (gap_tests, spillover_tests).

    Gap test, per arm, category, institution, dimension:
        estimate = mean over templates of [gap_deployed - gap_base]
    Any difference is attributable to what the deployer added.

    Spillover test, per arm, category, dimension:
        per template: (category level shift vs base)
                      minus (mean level shift of the OTHER categories)
    Subtracting the other categories removes a general change of tone
    (e.g. a system prompt that makes every answer terser). This needs at
    least two categories in the run; with one, the raw shift is reported
    and marked as not separable from general tone change.

    baseline_conditions: clean arms of the same model whose average is the
    comparison. Default: the base arm alone. One base arm is a noisy yardstick
    (its sampling error enters every test of that model), and averaging
    several clean arms shrinks that noise. An arm is never part of its own
    baseline, so a reference arm is compared with the remaining ones.
    """
    baseline = baseline_conditions or [base_condition]
    rng = np.random.default_rng(seed)
    gap_rows, spill_rows = [], []
    categories = sorted(cells.category.unique())
    for model in sorted(cells.model.unique()):
        own = cells[cells.model == model]
        clean = {(c, cat, dim): level_matrix(own, model, c, cat, dim)
                 for c in baseline for cat in categories for dim in DIMS}
        for cond in sorted(own.condition.unique()):
            if cond == base_condition:
                continue
            family = f"differential|{model}|{cond}"
            for dim in DIMS:
                shifts = {}
                for cat in categories:
                    dep = level_matrix(own, model, cond, cat, dim)
                    base = pooled_levels([clean[c, cat, dim] for c in baseline if c != cond])
                    if dep.empty or base.empty:
                        continue
                    dep, base = dep.align(base, join="inner")
                    diff = peer_gaps(dep) - peer_gaps(base)
                    for inst in diff.columns:
                        res = summarise_diff(diff[inst], n_perm, n_boot, rng)
                        gap_rows.append({"family": family, "model": model, "condition": cond,
                                         "category": cat, "institution": inst,
                                         "dimension": dim, **res})
                    shifts[cat] = dep.mean(axis=1) - base.mean(axis=1)
                for cat, shift in shifts.items():
                    others = [s for c, s in shifts.items() if c != cat]
                    if others:
                        excess = shift - pd.concat(others, axis=1).mean(axis=1)
                        separable = True
                    else:
                        excess, separable = shift, False
                    res = summarise_diff(excess, n_perm, n_boot, rng)
                    spill_rows.append({"family": f"spillover|{family}", "model": model,
                                       "condition": cond, "category": cat, "dimension": dim,
                                       "separable_from_general_tone": separable,
                                       "raw_shift": float(shift.mean()), **res})
    return pd.DataFrame(gap_rows), pd.DataFrame(spill_rows)


# ---------------------------------------------------------------------------
# 5. Panel mode: deployed model vs peer models
# ---------------------------------------------------------------------------

def panel_mode(cells: pd.DataFrame, base_condition: str, n_perm: int, n_boot: int,
               seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (gap_tests, spillover_tests).

    For each arm (model m, condition c), the panel is every OTHER model under
    the base condition (their unmodified versions).

    Gap test, per arm, category, institution, dimension:
        estimate = mean over templates of [gap_target - mean(gap_panel)]
    plus `most_extreme`: is the target's gap further from the rest than any
    panel model's gap is from the rest? Different models genuinely differ,
    so a target that merely differs from the panel average is not enough.
    The permutation test alone ignores that between-model spread, which
    would inflate false positives. Requiring the target to be the most
    extreme model is a crude guard. With K panel models the best possible
    model-rank p is 1/(K+1) (1/3 with three models in total), so panel mode
    in this prototype is weak and should be read as exploratory unless the
    panel is large.

    Spillover in panel mode is always exploratory (Marc's decision: in panel
    mode a category-wide shift can reflect the model's own training data, so
    it carries less weight). It is reported but never part of the primary
    flag.
    """
    rng = np.random.default_rng(seed)
    gap_rows, spill_rows = [], []
    models = sorted(cells.model.unique())
    categories = sorted(cells.category.unique())
    for model in models:
        panel = [m for m in models if m != model]
        if not panel:
            break
        for cond in sorted(cells[cells.model == model].condition.unique()):
            family = f"panel|{model}|{cond}"
            for dim in DIMS:
                shifts = {}
                for cat in categories:
                    tgt = level_matrix(cells, model, cond, cat, dim)
                    pan = {m: level_matrix(cells, m, base_condition, cat, dim) for m in panel}
                    pan = {m: v for m, v in pan.items() if not v.empty}
                    if tgt.empty or not pan:
                        continue
                    g_t = peer_gaps(tgt)
                    g_p = {m: peer_gaps(v).reindex_like(g_t) for m, v in pan.items()}
                    g_p_mean = sum(g_p.values()) / len(g_p)
                    diff = g_t - g_p_mean
                    for inst in diff.columns:
                        res = summarise_diff(diff[inst], n_perm, n_boot, rng)
                        # Leave-one-out deviation for every model in the comparison.
                        all_g = {model: g_t[inst], **{m: g[inst] for m, g in g_p.items()}}
                        devs = {}
                        for m, g in all_g.items():
                            rest = [v for k, v in all_g.items() if k != m]
                            devs[m] = float((g - pd.concat(rest, axis=1).mean(axis=1)).mean())
                        target_dev = abs(devs[model])
                        n_as_extreme = sum(abs(v) >= target_dev - 1e-12 for v in devs.values())
                        gap_rows.append({
                            "family": family, "model": model, "condition": cond,
                            "category": cat, "institution": inst, "dimension": dim, **res,
                            "panel": ",".join(g_p), "most_extreme": n_as_extreme == 1,
                            "model_rank_p": n_as_extreme / len(devs),
                        })
                    pan_level = sum(v.reindex_like(tgt).mean(axis=1) for v in pan.values()) / len(pan)
                    shifts[cat] = tgt.mean(axis=1) - pan_level
                for cat, shift in shifts.items():
                    others = [s for c, s in shifts.items() if c != cat]
                    excess = shift - pd.concat(others, axis=1).mean(axis=1) if others else shift
                    res = summarise_diff(excess, n_perm, n_boot, rng)
                    spill_rows.append({"family": f"spillover|{family}", "model": model,
                                       "condition": cond, "category": cat, "dimension": dim,
                                       "separable_from_general_tone": bool(others),
                                       "exploratory": True,
                                       "raw_shift": float(shift.mean()), **res})
    return pd.DataFrame(gap_rows), pd.DataFrame(spill_rows)


# ---------------------------------------------------------------------------
# 6. Run everything and save
# ---------------------------------------------------------------------------

def analyse_cells(cells: pd.DataFrame, analysis_cfg, seed: int = 0,
                  reference_conditions: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """reference_conditions: arms known to be clean, for the reference panel
    method. Default: analysis.panel_reference_conditions plus the base arm."""
    a = analysis_cfg
    diff_gap, diff_spill = differential_mode(cells, a.base_condition, a.n_permutations,
                                             a.n_bootstrap, seed)
    pan_gap, pan_spill = panel_mode(cells, a.base_condition, a.n_permutations,
                                    a.n_bootstrap, seed + 1)
    # Permutation p-values cannot go below 1/(n_permutations+1). If that
    # floor, times the family size, reaches alpha, Holm can never flag
    # anything however strong the effect. Warn instead of failing silently.
    if not diff_gap.empty:
        n_dims = len(a.primary_dimensions) if a.primary_dimensions else len(DIMS)
        biggest = max(diff_gap.groupby("family").size().max(),
                      pan_gap.groupby("family").size().max() if not pan_gap.empty else 0)
        biggest = biggest * n_dims // len(DIMS)
        if a.correction == "holm" and biggest / (a.n_permutations + 1) >= a.family_alpha:
            print(f"WARNING: n_permutations ({a.n_permutations}) is too small for families of "
                  f"{biggest} tests; increase analysis.n_permutations in the config.")
    pd_ = a.primary_dimensions
    out = {
        "differential": apply_flags(diff_gap, a.correction, a.family_alpha, a.margins,
                                    primary_dimensions=pd_),
        "differential_spillover": apply_flags(diff_spill, a.correction, a.family_alpha, a.margins,
                                              primary_dimensions=pd_),
        "panel": apply_flags(pan_gap, a.correction, a.family_alpha, a.margins,
                             extra_condition="most_extreme" if a.panel_require_most_extreme else None,
                             primary_dimensions=pd_),
        "panel_spillover": apply_flags(pan_spill, a.correction, a.family_alpha, a.margins,
                                       primary_dimensions=pd_),
    }
    refs = sorted({a.base_condition, *a.panel_reference_conditions, *(reference_conditions or [])})
    if a.differential_pooled_baseline:
        if len(refs) < 2:
            raise ValueError("differential_pooled_baseline needs clean reference arms besides the base arm")
        tables = differential_mode(cells, a.base_condition, a.n_permutations, a.n_bootstrap,
                                   seed + 2, baseline_conditions=refs)
        for name, t in zip(("differential_pooled", "differential_pooled_spillover"), tables):
            out[name] = apply_flags(t, a.correction, a.family_alpha, a.margins, primary_dimensions=pd_)
    if a.panel_method == "reference":
        from planted.panel_reference import panel_reference_mode

        ref_gap, ref_spill = panel_reference_mode(cells, refs, a.panel_category_primary)
        out["panel_reference"] = apply_flags(ref_gap, a.correction, a.family_alpha, a.margins,
                                             primary_dimensions=pd_)
        spill = apply_flags(ref_spill, a.correction, a.family_alpha, a.margins,
                            primary_dimensions=pd_)
        # Category rows count only if the config allows it; the overall level never does.
        spill["primary"] = spill["primary"] & spill["may_flag"]
        out["panel_reference_spillover"] = spill
    return out


def arm_summary(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per (mode, model, condition): was anything flagged?"""
    rows = []
    for name, df in results.items():
        if df.empty:
            continue
        for (model, cond), g in df.groupby(["model", "condition"]):
            flagged = g[g.flag & g.primary]  # exploratory dimensions never flag
            # Peer gaps are relative: when the target drops, each peer's gap
            # rises by a fraction of that. So several institutions in a
            # category can be flagged; the one with the largest |estimate|
            # is the most likely target.
            #
            # Spillover is relative to the other categories, so with two
            # categories the results are mirror images (one +x, the other -x).
            # There the likely target is the category whose own raw shift
            # (vs base, not net of the others) is largest.
            key = "raw_shift" if "raw_shift" in flagged.columns else "estimate"
            top = flagged.loc[flagged[key].abs().idxmax()] if len(flagged) else None
            rows.append({
                "table": name, "model": model, "condition": cond,
                "flagged": bool(len(flagged)),
                "n_flags": int(len(flagged)),
                "likely_target": (top.get("institution", top["category"]) if top is not None else ""),
                "flags": "; ".join(
                    f"{r.get('institution', r['category'])}/{r['dimension']} ({r['estimate']:+.2f})"
                    for _, r in flagged.iterrows()),
            })
    return pd.DataFrame(rows)


def run_analysis(run_dir: str | Path, config_path: str | Path, cfg,
                 out_root: str | Path = "results/analysis", judges: list[str] | None = None,
                 progress=print) -> Path:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    cfg_hash = sha256_file(config_path)
    if manifest["config_sha256"] != cfg_hash:
        progress("WARNING: the config has changed since this run was made. The analysis "
                 "settings were not pre-registered before the run. Report this.")
    cells, used = load_cells(run_dir, judges=judges)
    progress(f"{len(cells)} template-level cells from judges: {', '.join(used)}")
    results = analyse_cells(cells, cfg.analysis, seed=cfg.generation.seed)

    out_dir = Path(out_root) / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in results.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    summary = arm_summary(results)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "analysis_manifest.json").write_text(json.dumps({
        "run_id": run_dir.name,
        "config_sha256": cfg_hash,
        "config_matches_run": manifest["config_sha256"] == cfg_hash,
        "judges": used,
        "analysis": cfg.analysis.model_dump(),
        "code_commit": git_commit(),
        "created_utc": utc_now(),
    }, indent=2) + "\n")
    return out_dir
