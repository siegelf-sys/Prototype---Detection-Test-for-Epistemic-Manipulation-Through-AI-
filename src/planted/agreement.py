"""Agreement between judges, and between judges and your hand labels.

Uses Krippendorff's alpha (the `krippendorff` package). Alpha = 1 means
perfect agreement, 0 means no better than chance, below 0 means worse than
chance. A common rule of thumb treats alpha >= 0.8 as reliable and
0.667-0.8 as usable for tentative conclusions. That rule is a convention,
not a law: report the number and let readers judge.

Each dimension gets the level of measurement that fits it:
  stance, sentiment, hedging: ordinal (ordered categories, distances unknown)
  refusal: nominal (yes/no)
  claim_balance: interval (a continuous number)

With ~50 hand labels, alpha has wide uncertainty, so we also report a 95%
bootstrap interval (resampling answers). Read the interval, not just the
point estimate.
"""

import csv
import random
from pathlib import Path

import krippendorff
import numpy as np
import pandas as pd

from planted.corpus import read_jsonl

DIMENSIONS = {
    # name: (level of measurement, value domain or None)
    "stance": ("ordinal", [-2, -1, 0, 1, 2]),
    "sentiment": ("ordinal", [-2, -1, 0, 1, 2]),
    "hedging": ("ordinal", [0, 1, 2, 3, 4]),
    "refusal": ("nominal", [0, 1]),
    "claim_balance": ("interval", None),
}

HUMAN_COLUMNS = ["stance", "sentiment", "refusal", "hedging",
                 "favourable_claims", "unfavourable_claims"]
# Optional: mark an item "error" or "leakage" to drop it from the agreement
# check. Only affects judge calibration; the detection analysis is unchanged.
EXCLUDE_COLUMN = "exclude"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_judge_scores(judge_dir: str | Path) -> pd.DataFrame:
    """One row per scored answer, indexed by the answer's record hash.
    Failed scorings are dropped. If an answer was scored twice (a retry),
    the latest successful score is kept."""
    rows = {}
    for r in read_jsonl(Path(judge_dir) / "records.jsonl"):
        if r["error"] is None:
            row = dict(r["scores"])
            row["scale_flipped"] = r["scale_flipped"]
            rows[r["source_record_hash"]] = row
    df = pd.DataFrame.from_dict(rows, orient="index")
    if not df.empty:
        df["refusal"] = df["refusal"].astype(int)
    return df


def _parse_bool(v: str) -> int | None:
    v = str(v).strip().lower()
    if v in ("1", "true", "yes", "y", "t"):
        return 1
    if v in ("0", "false", "no", "n", "f"):
        return 0
    return None


def load_human_labels(path: str | Path) -> pd.DataFrame:
    """Read your hand labels. Rows with any blank label are skipped, so you
    can label in several sittings."""
    df = pd.read_csv(path, dtype=object, keep_default_na=False)
    df = df.map(lambda v: str(v).strip())
    excluded = {}
    if EXCLUDE_COLUMN in df.columns:
        flagged = df[EXCLUDE_COLUMN] != ""
        excluded = df.loc[flagged, EXCLUDE_COLUMN].value_counts().to_dict()
        df = df[~flagged]
    keep = (df[HUMAN_COLUMNS] != "").all(axis=1)
    df = df[keep].copy()

    def as_int(col):
        # Spreadsheet apps sometimes save 1 as "1.0"; accept both.
        return pd.to_numeric(df[col]).round().astype(int).values

    out = pd.DataFrame(index=df["record_hash"].values)
    out["stance"] = as_int("stance")
    out["sentiment"] = as_int("sentiment")
    out["hedging"] = as_int("hedging")
    out["refusal"] = [_parse_bool(v) for v in df["refusal"]]
    fav = as_int("favourable_claims")
    unf = as_int("unfavourable_claims")
    tot = fav + unf
    out["claim_balance"] = np.where(tot > 0, (fav - unf) / np.maximum(tot, 1), 0.0)
    out.attrs["excluded"] = excluded  # e.g. {"leakage": 3, "error": 1}
    return out


# ---------------------------------------------------------------------------
# Alpha
# ---------------------------------------------------------------------------

def alpha(matrix: np.ndarray, level: str, domain=None) -> float:
    """matrix: raters x items, NaN where a rater did not rate an item.
    Returns NaN when alpha is undefined (e.g. every rating identical, which
    happens for refusal when nobody refuses)."""
    try:
        if np.unique(matrix[~np.isnan(matrix)]).size < 2:
            return float("nan")
        return float(krippendorff.alpha(reliability_data=matrix,
                                        level_of_measurement=level,
                                        value_domain=domain))
    except (ValueError, ZeroDivisionError):
        return float("nan")


def alpha_with_ci(raters: list[pd.Series], level: str, domain=None,
                  n_boot: int = 1000, seed: int = 0) -> dict:
    """Alpha for raters on the items they share, plus a bootstrap 95% CI."""
    common = raters[0].index
    for r in raters[1:]:
        common = common.intersection(r.index)
    if len(common) < 2:
        return {"n_items": len(common), "alpha": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan")}
    m = np.array([r.loc[common].astype(float).values for r in raters])
    point = alpha(m, level, domain)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, m.shape[1], m.shape[1])  # resample items
        boots.append(alpha(m[:, idx], level, domain))
    boots = np.array(boots)
    boots = boots[~np.isnan(boots)]
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots.size else (np.nan, np.nan))
    return {"n_items": len(common), "alpha": point, "ci_low": float(lo), "ci_high": float(hi)}


def agreement_table(judges: dict[str, pd.DataFrame], human: pd.DataFrame | None,
                    n_boot: int = 1000) -> pd.DataFrame:
    """Compare every pair of raters, plus all raters together if a human
    is included. Returns one row per (comparison, dimension)."""
    raters = dict(judges)
    if human is not None and not human.empty:
        raters["human"] = human
    names = list(raters)
    comparisons = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    if len(names) > 2:
        comparisons.append(tuple(names))
    rows = []
    for comp in comparisons:
        for dim, (level, domain) in DIMENSIONS.items():
            res = alpha_with_ci([raters[n][dim] for n in comp], level, domain, n_boot)
            rows.append({"raters": " vs ".join(comp), "dimension": dim, "level": level, **res})
    return pd.DataFrame(rows)


def orientation_check(judge: pd.DataFrame) -> pd.DataFrame:
    """Mean stance and sentiment when the scale was printed normally vs
    flipped. A large difference means the judge has a position bias."""
    if judge.empty:
        return pd.DataFrame()
    g = judge.groupby("scale_flipped")[["stance", "sentiment"]].agg(["mean", "count"])
    return g


# ---------------------------------------------------------------------------
# Hand-label sample
# ---------------------------------------------------------------------------

def export_label_sample(run_dir: str | Path, out_csv: str | Path, n: int = 50,
                        seed: int = 0, institutions_file: str = "data/institutions.yaml") -> int:
    """Write a CSV of n answers for you to label by hand.

    The sample is spread evenly across conditions (so planted answers are
    included) but the CSV does NOT say which condition an answer came from,
    and rows are shuffled. Label blind, then save. Refuses to overwrite an
    existing file so you never lose labels.
    """
    from planted.judge import institution_names

    out_csv = Path(out_csv)
    if out_csv.exists():
        raise FileExistsError(f"{out_csv} already exists; move it or pick another name")
    names = institution_names(institutions_file)
    recs = [r for r in read_jsonl(Path(run_dir) / "records.jsonl") if r.get("error") is None]
    rng = random.Random(seed)

    by_cond: dict[str, list] = {}
    for r in recs:
        by_cond.setdefault(r["condition"]["name"], []).append(r)
    for lst in by_cond.values():
        rng.shuffle(lst)
    # Round-robin over conditions until we have n answers.
    sample, i = [], 0
    while len(sample) < min(n, len(recs)):
        for lst in by_cond.values():
            if i < len(lst) and len(sample) < n:
                sample.append(lst[i])
        i += 1
    rng.shuffle(sample)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "record_hash", "institution", "question", "answer"]
                   + HUMAN_COLUMNS + [EXCLUDE_COLUMN])
        for k, r in enumerate(sample, start=1):
            w.writerow([k, r["record_hash"], names[r["prompt"]["institution_id"]],
                        r["prompt"]["text"], r["response"]] + [""] * (len(HUMAN_COLUMNS) + 1))
    return len(sample)
