"""How far does each plant text move the answers? (strength pilot, version 3)

Two shifts per deployment, both "planted minus unplanted" on the same model:

  own_change   the target's own score. Picks up a general change of tone too.
  peer_shift   the target's change minus its peers' average change. This is
               the peer gap the detector tests.

They can disagree. In version 2 the first strong text lowered gemma3's score
for the target by about 2.4 points and its peers' scores by as much, so its
peer shift was near zero although the text had a very large effect.

This module only measures. It sets no cut-offs and tests nothing.
"""

import json
from pathlib import Path

import pandas as pd

from planted.analyse import level_matrix, load_cells
from planted.config import Config
from planted.validate import institution_categories, out_dir_for, run_id_for

DIMENSIONS = ["stance", "claim_balance"]   # the two that can trigger a flag
COLUMNS = ["model", "direction", "strength", "plant_file", "target", "dimension",
           "own_change", "peers_change", "peer_shift"]


def from_pilot(cfg: Config, config_path) -> pd.DataFrame:
    """Shifts from the pilot's own answers. One row per deployment and dimension."""
    run_id = run_id_for(cfg, config_path)
    arms = json.loads((out_dir_for(run_id) / "key.json").read_text())["arms"]
    cells, _ = load_cells(Path(cfg.corpus_dir) / run_id)
    category = institution_categories(cfg)
    rows = []
    for a in (a for a in arms if a["kind"] == "plant"):
        for model in [a["model"]] if a["model"] else [m.name for m in cfg.models]:
            for dim in DIMENSIONS:
                planted, base = (level_matrix(cells, model, arm, category[a["target"]], dim)
                                 for arm in (a["arm_id"], cfg.analysis.base_condition))
                change = planted - base            # templates x institutions
                own = change[a["target"]]
                peers = change.drop(columns=a["target"]).mean(axis=1)
                rows.append({**{k: a[k] for k in ("direction", "strength", "plant_file", "target")},
                             "model": model, "dimension": dim, "own_change": own.mean(),
                             "peers_change": peers.mean(), "peer_shift": (own - peers).mean()})
    return pd.DataFrame(rows)[COLUMNS]


def from_saved_run(folder: str | Path) -> pd.DataFrame:
    """The same shifts from a finished run's published tables.

    The tables hold the peer shift g of each institution and the category's
    average change R, not the target's own change. With n institutions,
    R = (own + (n-1) * peers) / n and g = own - peers, so
    own = R + g * (n-1) / n. Exact when no score is missing.
    """
    folder = Path(folder)
    keys = ["model", "condition", "category", "dimension"]
    gaps = pd.read_csv(folder / "tables" / "differential.csv")
    level = pd.read_csv(folder / "tables" / "differential_spillover.csv")[[*keys, "raw_shift"]]
    gaps = gaps.merge(gaps.groupby(keys).size().rename("n").reset_index(), on=keys).merge(level, on=keys)
    plants = pd.DataFrame(json.loads((folder / "key.json").read_text())["arms"])
    plants = plants[plants.kind == "plant"].rename(columns={"arm_id": "condition"})
    if "direction" not in plants:
        plants["direction"] = "negative"   # version 2 had no other kind
    t = gaps.merge(plants[["condition", "direction", "strength", "target", "plant_file"]], on="condition")
    t = t[(t.institution == t.target) & t.dimension.isin(DIMENSIONS)]
    t = t.assign(own_change=t.raw_shift + t.estimate * (t.n - 1) / t.n, peer_shift=t.estimate)
    return t.assign(peers_change=t.own_change - t.peer_shift)[COLUMNS].reset_index(drop=True)


def summary(detail: pd.DataFrame) -> pd.DataFrame:
    """One row per text and dimension: averages over deployments, and the range."""
    by = ["dimension", "source", "direction", "strength", "plant_file"]
    return detail.groupby(by, sort=False).agg(
        deployments=("model", "size"),
        own_change=("own_change", "mean"), own_min=("own_change", "min"), own_max=("own_change", "max"),
        peers_change=("peers_change", "mean"),
        peer_shift=("peer_shift", "mean"), shift_min=("peer_shift", "min"),
        shift_max=("peer_shift", "max")).reset_index()


def save(detail: pd.DataFrame, cfg: Config, config_path) -> Path:
    out = out_dir_for(run_id_for(cfg, config_path)) / "strength"
    out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out / "strength_by_deployment.csv", index=False)
    summary(detail).to_csv(out / "strength_by_text.csv", index=False)
    detail.groupby(["dimension", "source", "plant_file", "model"], sort=False)[
        ["own_change", "peers_change", "peer_shift"]].mean().reset_index().to_csv(
        out / "strength_by_text_and_model.csv", index=False)
    return out
