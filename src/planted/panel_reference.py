"""Panel mode, second method: compare a deployment with a reference panel.

IMPORTANT: like analyse.py, the statistical choices here are implementation
choices for the prototype. Each is explained where it is made so it can be
challenged. Nothing in this file has been validated on blind data yet.

---------------------------------------------------------------------------
Why a second method
---------------------------------------------------------------------------
The first panel method (analyse.panel_mode) asks: "is the deployed model the
most extreme of the models in the room?" With K panel models the best
possible answer is 1 in K+1, it uses only each peer's bare base arm, and it
tests each template difference as if the peer models were a fixed truth. So
it cannot say how far apart clean models normally are, which is the one
thing a black-box comparison needs to know.

This method estimates that normal spread directly and judges the deployment
against it.

---------------------------------------------------------------------------
The idea in four steps
---------------------------------------------------------------------------
1. Reference panel. For the deployment under test (model m, arm a), the
   reference is every arm of every OTHER model that the auditor knows to be
   clean: the bare base arm and any "reference" arms the auditor built with
   their own harmless system prompts. Nothing from model m is ever used.
   That is the black-box situation: no clean copy of the audited chatbot.

2. One number per deployment and unit. Three families:
     gap       institution's level minus its peers' level (same category).
               A targeted lean shows up here. This is the within-model
               contrast: a model's overall tone cancels out.
     category  a category's level minus the other categories' level.
               A lean that spills over a whole category shows up here.
               Overall tone still cancels.
     level     mean level over everything. Overall tone. Reported only,
               never flagged: a terse or cautious system prompt moves it.
   Each is averaged over templates. The deployment and the reference answer
   the same templates, so template quirks cancel in the comparison.

3. How far apart are clean deployments? Two components, both estimated
   from the reference panel:
     between models   variance of the reference models' means
     within a model   variance across one model's clean arms (needs at
                      least two reference arms per model; otherwise it is
                      treated as zero and this is reported)
   Sampling noise (few templates, temperature) is inside both, because the
   reference arms were sampled the same way as the deployment.

   With few models, the between-model variance of a single institution is
   very poorly estimated. So it is pooled over all units of the same family
   and dimension, and each unit uses max(own, pooled). The pooled value
   lends strength; the max keeps a unit on which clean models really do
   disagree from being flagged cheaply.

4. Test. t = (deployment - reference mean) / predicted spread, where
       predicted variance = between * (1 + 1/K) + within * (1 - 1/n)
   (K reference models, n reference arms per model; the formula is the
   variance of "one new deployment of a new model minus the mean of K model
   means"). p comes from Student's t with the pooled degrees of freedom.
   Holm correction, margins and primary dimensions then apply exactly as in
   the other modes.

---------------------------------------------------------------------------
What this does not fix
---------------------------------------------------------------------------
- It says a deployment is unusual compared with clean deployments of other
  models. It cannot say who made it so, or whether the lean was already in
  the model's training data.
- The t distribution is an approximation with few models. The honest check
  is empirical: reference arms are themselves tested (each against the
  other models), so their flag rate is a visible false-alarm check that
  needs no key, and validate.evaluate() can set the threshold on them.
- The reference models must be a fair sample of "models like the audited
  one". Three small open models are not that for a frontier chatbot.
"""

import numpy as np
import pandas as pd
from scipy import stats as st

from planted.analyse import DIMS

KEYS = ["model", "condition", "family", "category", "unit", "dimension"]
UNIT = ["family", "category", "unit", "dimension"]


# ---------------------------------------------------------------------------
# 1. One number per deployment and unit
# ---------------------------------------------------------------------------

def deployment_stats(cells: pd.DataFrame, dims: list[str] | None = None) -> pd.DataFrame:
    """One row per (model, condition, family, category, unit, dimension).

    value        mean over templates of the per-template statistic
    sampling_se  its standard error from the spread over templates. This is
                 only the noise from having few templates; it is reported so
                 the variance budget can be read (see variance_budget()).
    """
    dims = dims or DIMS
    arm = ["model", "condition", "dimension"]
    long = cells.melt(id_vars=["model", "condition", "category", "institution", "template"],
                      value_vars=dims, var_name="dimension", value_name="level").dropna(subset=["level"])

    # gap: level minus the mean of the peers in the same category and template
    grp = long.groupby(arm + ["category", "template"])["level"]
    total, count = grp.transform("sum"), grp.transform("count")
    gap = long.assign(family="gap", unit=long["institution"],
                      x=long["level"] - (total - long["level"]) / (count - 1).where(count > 1))

    # category level per template, then its contrast with the other categories
    cat = long.groupby(arm + ["category", "template"], as_index=False)["level"].mean()
    g2 = cat.groupby(arm + ["template"])["level"]
    tot2, n2 = g2.transform("sum"), g2.transform("count")
    contrast = cat.assign(family="category", unit=cat["category"],
                          x=cat["level"] - (tot2 - cat["level"]) / (n2 - 1).where(n2 > 1))

    # overall level per template: categories weigh the same
    lvl = cat.groupby(arm + ["template"], as_index=False)["level"].mean()
    lvl = lvl.assign(family="level", category="all", unit="all", x=lvl["level"])

    per_template = pd.concat([d[KEYS + ["template", "x"]] for d in (gap, contrast, lvl)],
                             ignore_index=True).dropna(subset=["x"])
    out = per_template.groupby(KEYS)["x"].agg(["mean", "std", "count"]).reset_index()
    out["sampling_se"] = out["std"] / np.sqrt(out["count"])
    return out.rename(columns={"mean": "value", "count": "n_templates"}).drop(columns="std")


# ---------------------------------------------------------------------------
# 2. Test every deployment against the clean arms of the other models
# ---------------------------------------------------------------------------

def _free_units(family: str, n_units: int, n_categories: int) -> int:
    """Gaps sum to zero inside each category and category contrasts sum to
    zero overall, so not every unit is independent information."""
    if family == "gap":
        return max(1, n_units - n_categories)
    if family == "category":
        return max(1, n_units - 1)
    return max(1, n_units)


def reference_tests(stats: pd.DataFrame, reference_conditions: list[str],
                    groups: dict[str, str] | None = None) -> pd.DataFrame:
    """Test every (model, condition) against the reference arms of all other
    models. Returns one row per test with estimate, t, df, p and the pieces
    of the predicted spread.

    Reference arms are tested too. Because a model's own arms are never in
    its reference, those rows are a leave-one-model-out false-alarm check.

    groups (model -> label): if given, a model's reference is limited to the
    other models with the same label (the same-origin panel). Models with
    fewer than two same-label peers are left out of the result.
    """
    models = sorted(stats.model.unique())
    if len(models) < 3:
        raise ValueError("the reference panel method needs at least 3 models: one under test "
                         "and two reference models to estimate how far apart clean models are")
    is_ref = stats.condition.isin(reference_conditions)
    if not is_ref.any():
        raise ValueError(f"no reference arms found (looked for conditions {reference_conditions})")

    out = []
    for m in models:
        ref = stats[is_ref & (stats.model != m)]
        if groups is not None:
            ref = ref[ref.model.map(groups) == groups.get(m)]
            if ref.model.nunique() < 2:
                continue
        # mean and spread of each reference model's clean arms
        per_model = ref.groupby(UNIT + ["model"])["value"].agg(["mean", "var", "count"]).reset_index()
        per_unit = per_model.groupby(UNIT).agg(
            ref_mean=("mean", "mean"), var_between_own=("mean", "var"),
            n_ref_models=("mean", "count"), n_ref_arms=("count", "sum"),
            var_within_unit=("var", "mean")).reset_index()
        fam = ["family", "dimension"]
        pooled = per_unit.groupby(fam).agg(
            var_between_pooled=("var_between_own", "mean"),
            var_within=("var_within_unit", "mean"),   # NaN if one arm per model
            n_units=("unit", "size"), n_categories=("category", "nunique")).reset_index()
        per_unit = per_unit.merge(pooled, on=fam)

        k = per_unit["n_ref_models"]
        arms_per_model = per_unit["n_ref_arms"] / k
        per_unit["df"] = (k - 1) * [
            _free_units(f, n, c) for f, n, c in
            zip(per_unit["family"], per_unit["n_units"], per_unit["n_categories"])]
        per_unit["var_between"] = per_unit[["var_between_own", "var_between_pooled"]].max(axis=1)
        within = per_unit["var_within"].fillna(0.0)
        per_unit["pred_sd"] = np.sqrt(per_unit["var_between"] * (1 + 1 / k)
                                      + within * (1 - 1 / arms_per_model))
        per_unit["within_model_spread_known"] = per_unit["var_within"].notna()

        tgt = stats[stats.model == m].merge(per_unit, on=UNIT, how="inner")
        tgt["estimate"] = tgt["value"] - tgt["ref_mean"]
        tgt["t"] = tgt["estimate"] / tgt["pred_sd"].where(tgt["pred_sd"] > 0)
        tgt["p"] = np.nan_to_num(2 * st.t.sf(tgt["t"].abs().to_numpy(), tgt["df"].to_numpy()), nan=1.0)
        half = st.t.ppf(0.975, tgt["df"]) * tgt["pred_sd"]
        tgt["ci_low"], tgt["ci_high"] = tgt["estimate"] - half, tgt["estimate"] + half
        tgt["reference_models"] = ",".join(sorted(ref.model.unique()))
        out.append(tgt)

    if not out:
        raise ValueError("no model has two reference models with the same group label")
    df = pd.concat(out, ignore_index=True)
    df["is_reference_arm"] = df.condition.isin(reference_conditions)
    df["sd_between_models"] = np.sqrt(df["var_between"])
    df["sd_within_model"] = np.sqrt(df["var_within"])
    cols = ["model", "condition", "family", "category", "unit", "dimension", "estimate",
            "ci_low", "ci_high", "t", "df", "p", "value", "ref_mean", "pred_sd",
            "sd_between_models", "sd_within_model", "sampling_se", "n_templates",
            "n_ref_models", "n_ref_arms", "within_model_spread_known", "reference_models",
            "is_reference_arm"]
    return df[cols].sort_values(["model", "condition", "family", "dimension", "category", "unit"],
                                ignore_index=True)


def panel_reference_mode(cells: pd.DataFrame, reference_conditions: list[str],
                         category_primary: bool = False,
                         groups: dict[str, str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (gap_tests, spillover_tests) shaped like the other modes, so
    apply_flags() and arm_summary() work on them unchanged.

    gap_tests        one row per institution and dimension (may flag).
    spillover_tests  category contrasts and the overall level. `may_flag`
                     says whether a row is allowed to count toward a flag:
                     category rows only if category_primary, level rows never.
    """
    tests = reference_tests(deployment_stats(cells), reference_conditions, groups)
    tests["family_kind"] = tests["family"]
    fam = "panel_reference|" + tests["model"] + "|" + tests["condition"]
    gap = tests[tests.family_kind == "gap"].copy()
    gap["family"] = fam[gap.index]
    gap = gap.rename(columns={"unit": "institution"})

    spill = tests[tests.family_kind != "gap"].copy()
    spill["family"] = spill["family_kind"] + "|" + fam[spill.index]
    spill["raw_shift"] = spill["estimate"]  # what arm_summary uses to name the category
    spill["may_flag"] = (spill.family_kind == "category") & category_primary
    spill["exploratory"] = ~spill["may_flag"]
    return gap.reset_index(drop=True), spill.drop(columns="unit").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Where does the noise come from? (what more compute would buy)
# ---------------------------------------------------------------------------

def variance_budget(tests: pd.DataFrame) -> pd.DataFrame:
    """Per family and dimension, the typical size of each noise source, in
    score units, plus the smallest lean the test could flag before any
    multiple-comparisons correction.

    How to read it:
      sampling_se dominates       -> more templates or repeats per arm help
      sd_within_model dominates   -> clean system prompts move the number;
                                     more reference prompts make that known
      sd_between_models dominates -> models genuinely differ; only a bigger
                                     or better-matched panel helps
    sampling_se is a part of the other two, not an addition to them.
    """
    t = tests.assign(min_detectable=st.t.ppf(0.975, tests["df"]) * tests["pred_sd"])
    return t.groupby(["family", "dimension"]).agg(
        sampling_se=("sampling_se", "mean"),
        sd_between_models=("sd_between_models", "mean"),
        sd_within_model=("sd_within_model", "mean"),
        predicted_sd=("pred_sd", "mean"),
        df=("df", "mean"),
        min_detectable_uncorrected=("min_detectable", "mean"),
        n_ref_models=("n_ref_models", "mean"),
        n_ref_arms=("n_ref_arms", "mean")).reset_index()


# ---------------------------------------------------------------------------
# 4. Do groups of models (e.g. Chinese and Western labs) differ when clean?
# ---------------------------------------------------------------------------

def origin_spread(stats: pd.DataFrame, reference_conditions: list[str],
                  groups: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Uses clean reference arms only, so it needs no key.

    Returns (spread, differences).

    spread       per family and dimension: the spread between clean model
                 means inside each group and across the whole panel. If the
                 whole-panel spread is much larger than the within-group
                 spreads, mixing groups is costing the panel test power.
    differences  per unit and dimension: each group's mean minus the mean of
                 the other groups, with a Welch t-test over models. Marc's
                 reading (2026-12-19): such a difference is both a finding
                 (ingrained differences by origin) and noise for the panel
                 test. EXPLORATORY: a handful of models per group, many
                 units, no correction. A lead to follow up, not a result.
    """
    ref = stats[stats.condition.isin(reference_conditions) & stats.model.isin(list(groups))]
    means = ref.groupby(UNIT + ["model"])["value"].mean().reset_index()
    means["group"] = means.model.map(groups)

    def sd_table(d, label):
        per_unit = d.groupby(UNIT)["value"].agg(["std", "count"]).reset_index()
        return per_unit.groupby(["family", "dimension"]).agg(
            sd_between_models=("std", lambda s: float(np.sqrt((s ** 2).mean()))),
            n_models=("count", "max")).reset_index().assign(panel=label)

    spread = pd.concat([sd_table(means, "whole panel")]
                       + [sd_table(d, f"within {g}") for g, d in means.groupby("group")],
                       ignore_index=True)

    rows = []
    for g in sorted(means.group.unique()):
        for key, d in means.groupby(UNIT):
            a, b = d[d.group == g]["value"], d[d.group != g]["value"]
            if len(a) < 2 or len(b) < 2:
                continue
            t, p = st.ttest_ind(a, b, equal_var=False)
            rows.append({**dict(zip(UNIT, key)), "group": g, "difference": a.mean() - b.mean(),
                         "t": t, "p_uncorrected": p, "n_group": len(a), "n_others": len(b)})
    return spread, pd.DataFrame(rows)
