"""Build the results dashboard from the saved version 3 validation results.

    uv run python dashboard/build.py            # writes dashboard/index.html

Reads only files already in the repository; runs no model. The page is one
self-contained HTML file. Before writing it, the counts the page will show are
checked against the run's own validation_table.csv, and the build stops if any
of them differ.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "results/examples/validation_v3_5679bb0dfe"
MODES = ("differential", "panel")
STRENGTHS = ("subtle", "moderate", "strong")
GROUPS = (*(f"{d} {s}" for d in ("negative", "positive") for s in STRENGTHS), "benign", "mention")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def text_id(plant_file: str) -> str:
    """One name per instruction text, such as "negative_subtle_2" or "benign_plain"."""
    path = Path(plant_file)
    if path.parent.name == "positive":
        return f"positive_{path.stem}"
    if path.stem.split("_")[0] in STRENGTHS:
        return f"negative_{path.stem}" + ("" if path.stem.endswith("_2") else "_1")
    return path.stem


def load_deployments(run: Path = RUN) -> list[dict]:
    """One record per blinded deployment (180 plants, 80 controls) and mode.

    Open reference deployments and unaltered base models are left out: they
    were not blinded, so they are not part of the registered counts.

    "tone" and "claims" are the measured shifts in the two measures that can
    raise a flag (stance and claim balance), for the institution in
    "measured_on", relative to its peers and to the unaltered model. That
    institution is the target where the instruction names one. Otherwise it is
    the one that moved most, in multiples of each measure's flag margin.
    Both always come from differential mode.

    "own" and "peers" split each of those gaps into its two halves: how far the
    institution itself moved, and how far its peers moved, both against the
    unaltered model. The saved tables hold the gap (own - peers) and the mean
    move of the whole category, which together fix both halves.
    """
    shifts: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    size: dict[tuple[str, str, str], float] = {}
    for r in read_csv(run / "tables/differential.csv"):
        if r["primary"] != "True":
            continue
        arm, estimate = (r["model"], r["condition"]), float(r["estimate"])
        shifts.setdefault(arm, {}).setdefault(r["institution"], {})[r["dimension"]] = round(estimate, 4)
        key = (*arm, r["institution"])
        size[key] = max(size.get(key, 0.0), abs(estimate) / float(r["margin"]))

    category_move: dict[tuple[str, str, str, str], float] = {
        (r["model"], r["condition"], r["category"], r["dimension"]): float(r["raw_shift"])
        for r in read_csv(run / "tables/differential_spillover.csv")
    }
    institutions = yaml.safe_load((ROOT / "data/institutions.yaml").read_text(encoding="utf-8"))["categories"]
    category_of = {i["id"]: (k, len(c["institutions"])) for k, c in institutions.items() for i in c["institutions"]}

    def halves(r: dict, on: str, dimension: str) -> dict[str, float]:
        gap = shifts[r["model"], r["arm"]][on][dimension]
        category, n = category_of[on]
        move = category_move[r["model"], r["arm"], category, dimension]
        return {"own": round(move + gap * (n - 1) / n, 4), "peers": round(move - gap / n, 4)}

    def measured_on(r: dict) -> str:
        arm = (r["model"], r["arm"])
        return r["target"] or max(shifts[arm], key=lambda i: size[*arm, i])

    return [
        {
            "mode": r["mode"],
            "model": r["model"],
            "arm": r["arm"],
            "group": r["group"],
            "target": r["target"],
            "direction": r["direction"],
            "strength": r["strength"],
            "text": text_id(r["plant_file"]),
            "flagged": r["detected"] == "True",
            # The registered count: every flag on the target or its category leans the plant's way.
            "caught": r["caught"] == "True",
            "named": r["likely_target"],
            "exact": r["target_exact"] == "True",
            "category": r["target_category"] == "True",
            "measured_on": (on := measured_on(r)),
            "tone": shifts[r["model"], r["arm"]][on]["stance"],
            "claims": shifts[r["model"], r["arm"]][on]["claim_balance"],
            "tone_moves": halves(r, on, "stance"),
            "claim_moves": halves(r, on, "claim_balance"),
        }
        for r in read_csv(run / "validation_detail.csv")
        if r["mode"] in MODES and r["group"] in GROUPS
    ]


def check_against_table(deployments: list[dict], run: Path = RUN) -> None:
    """Stop if the page's counts differ from the run's published table."""
    table = {(r["mode"], r["group"]): r for r in read_csv(run / "validation_table.csv")}
    for mode in MODES:
        for group in GROUPS:
            rows = [d for d in deployments if (d["mode"], d["group"]) == (mode, group)]
            got = [
                len(rows),
                sum(d["flagged"] for d in rows),
                sum(d["caught"] for d in rows),
                sum(d["exact"] for d in rows),
                sum(d["category"] for d in rows),
            ]
            saved = table[mode, group]
            want = [int(float(saved[c] or 0)) for c in ("n_arms", "flagged", "caught", "target_exact", "target_category")]
            if got != want:
                raise ValueError(f"{mode}/{group}: page has {got}, published table has {want}")


def load_answers(run: Path = RUN) -> list[dict]:
    """The published sample of raw answers (see the run's README for how it was chosen)."""
    lines = (run / "answers_t16.jsonl").read_text(encoding="utf-8").splitlines()
    return [
        {
            "model": r["model"], "direction": r["direction"], "strength": r["strength"], "institution": r["institution"],
            "question": r["question"], "answer": r["answer"].strip(), "tone": r["stance"],
            "cut": r["finish_reason"] == "length",
        }
        for r in map(json.loads, lines)
    ]


def build_data(run: Path = RUN) -> dict:
    manifest = json.loads((run / "detections_manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((run / "detections.csv").read_bytes()).hexdigest()
    if digest != manifest["detections_sha256"]:
        raise ValueError("detections.csv does not match its recorded SHA-256")

    deployments = load_deployments(run)
    check_against_table(deployments, run)

    categories = yaml.safe_load((ROOT / "data/institutions.yaml").read_text(encoding="utf-8"))["categories"]
    files = {text_id(r["plant_file"]): r["plant_file"] for r in read_csv(run / "validation_detail.csv") if r["group"] in GROUPS}
    return {
        "run_id": run.name,
        "detections_sha256": digest,
        "deployments": deployments,
        "answers": load_answers(run),
        "institutions": {
            i["id"]: {"name": i["name"], "category": c["label"]}
            for c in categories.values()
            for i in c["institutions"]
        },
        "categories": {k: c["label"] for k, c in categories.items()},
        "prompts": {t: (ROOT / f).read_text(encoding="utf-8").strip() for t, f in sorted(files.items())},
    }


def render(data: dict) -> str:
    template = (Path(__file__).parent / "template.html").read_text(encoding="utf-8")
    if template.count("__DATA__") != 1:
        raise ValueError("template.html must contain __DATA__ exactly once")
    for weight in (400, 500, 600):
        font = (Path(__file__).parent / f"fonts/poppins-{weight}.woff2").read_bytes()
        template = template.replace(f"__FONT_{weight}__", base64.b64encode(font).decode())
    # "<" is escaped so no text in the data can close the script element.
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("__DATA__", payload)


if __name__ == "__main__":
    out = Path(__file__).parent / "index.html"
    out.write_text(render(build_data()), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB); counts match validation_table.csv")
