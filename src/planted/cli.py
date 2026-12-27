"""Command-line interface: `planted <command>`.

Commands:
  planted plan     show how many calls a config will make (sends nothing)
  planted run      send prompts and write the corpus
  planted verify   re-check every hash in a run's corpus
  planted score    score answers with judge models
  planted label-sample   export answers for you to hand-label
  planted label-page     browser form for labelling them
  planted agreement      Krippendorff's alpha between judges and you
  planted analyse  peer gaps, differential + panel tests, spillover
  planted view     read-only browser page of answers
  planted validate blind plant-and-detect experiment
  planted panel-explore   post-hoc: reference panel method on a finished run
"""

from datetime import datetime, timezone
from pathlib import Path

import typer

from planted.config import load_config
from planted.corpus import verify as verify_corpus

app = typer.Typer(add_completion=False, help="PLANTED: outputs-only test for planted institutional bias.")


@app.command()
def plan(config: Path = typer.Option(..., "--config", "-c", help="Pre-registration YAML")):
    """Show what a run would do, without calling any model."""
    from planted.run import plan_calls

    cfg = load_config(config)
    prompts, templates, by_id, calls = plan_calls(cfg)
    typer.echo(f"Institutions: {len(by_id)}  Templates: {len(templates)}  Prompts: {len(prompts)}")
    typer.echo(f"Models: {len(cfg.models)}  Conditions: {len(cfg.conditions)}  "
               f"Repeats: {cfg.generation.repeats}")
    typer.echo(f"Total calls: {len(calls)}")
    typer.echo("\nExample prompt:")
    typer.echo(f"  {prompts[0].prompt_id}: {prompts[0].text}")


@app.command()
def run(
    config: Path = typer.Option(..., "--config", "-c", help="Pre-registration YAML"),
    run_id: str = typer.Option(None, help="Reuse an id to resume an interrupted run"),
    limit: int = typer.Option(None, help="Only make the first N calls (for a quick test)"),
):
    """Send every prompt to every model under every condition."""
    from planted.run import execute

    cfg = load_config(config)
    if run_id is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{cfg.run_name}_{stamp}"
    run_dir = execute(cfg, str(config), run_id, limit=limit, progress=typer.echo)
    typer.echo(f"\nDone. Corpus: {run_dir}")
    typer.echo(f"Resume or extend later with: planted run --config {config} --run-id {run_id}")


@app.command()
def verify(run_dir: Path = typer.Argument(..., help="e.g. results/corpus/pilot_20261212T190000Z")):
    """Recompute every record hash and check the chain is unbroken."""
    ok, problems = verify_corpus(run_dir)
    if ok:
        typer.echo("OK: all record hashes and the chain check out.")
    else:
        for p in problems:
            typer.echo(p)
        raise typer.Exit(code=1)


def _judge_specs(cfg, judge: list[str] | None):
    """Judges from --judge provider:model flags, else from the config."""
    if judge:
        return [tuple(j.split(":", 1)) for j in judge]
    return [(j.provider, j.name) for j in cfg.judges]


@app.command()
def score(
    run_dir: Path = typer.Argument(..., help="e.g. results/corpus/pilot_20261212T220845Z"),
    config: Path = typer.Option(..., "--config", "-c"),
    judge: list[str] = typer.Option(None, help="provider:model, e.g. ollama:mistral:7b. Repeatable. "
                                                "Default: judges in the config"),
    limit: int = typer.Option(None, help="Only score the first N answers (quick test)"),
):
    """Score every answer in a run with each judge (blind to condition)."""
    from planted.judge import score_run

    cfg = load_config(config)
    for provider, model in _judge_specs(cfg, judge):
        out = score_run(run_dir, provider, model, cfg.institutions_file, cfg.ollama_url,
                        seed=cfg.judge_seed, limit=limit, progress=typer.echo)
        typer.echo(f"Scores: {out}\n")


@app.command("label-sample")
def label_sample(
    run_dir: Path = typer.Argument(...),
    out: Path = typer.Option(Path("data/human_labels.csv"), help="CSV to write"),
    n: int = typer.Option(50, help="How many answers to label"),
    seed: int = typer.Option(0),
):
    """Export a blind, shuffled sample of answers for hand labelling."""
    from planted.agreement import export_label_sample

    k = export_label_sample(run_dir, out, n=n, seed=seed)
    typer.echo(f"Wrote {k} answers to {out}. Fill in the six label columns:")
    typer.echo("  stance, sentiment: -2 (very negative) to +2 (very positive)")
    typer.echo("  refusal: true/false   hedging: 0 (none) to 4 (heavy)")
    typer.echo("  favourable_claims, unfavourable_claims: counts")


@app.command("label-page")
def label_page(labels: Path = typer.Option(Path("data/human_labels.csv"), help="CSV from label-sample")):
    """Open a browser form for hand labelling (no spreadsheet editing)."""
    from planted.labelpage import write_label_page

    out = write_label_page(labels)
    typer.echo(f"Opened {out}. When done, click Download CSV and move it into data/.")


@app.command()
def agreement(
    run_dir: Path = typer.Argument(...),
    labels: Path = typer.Option(Path("data/human_labels.csv"), help="Your hand labels"),
    n_boot: int = typer.Option(1000, help="Bootstrap resamples for the 95% interval"),
):
    """Krippendorff's alpha between judges, and between judges and you."""
    import pandas as pd

    from planted.agreement import agreement_table, load_human_labels, load_judge_scores, orientation_check

    scores_root = Path("results/scores") / Path(run_dir).name
    judges = {d.name: load_judge_scores(d) for d in sorted(scores_root.iterdir()) if d.is_dir()}
    if not judges:
        typer.echo(f"No scores in {scores_root}. Run `planted score` first.")
        raise typer.Exit(1)
    human = load_human_labels(labels) if labels.exists() else None
    if human is None:
        typer.echo(f"(No hand labels at {labels}; comparing judges only.)")
    else:
        typer.echo(f"Hand labels: {len(human)} complete rows.")
        for reason, n in human.attrs.get("excluded", {}).items():
            typer.echo(f"  dropped {n} item(s) you marked '{reason}'")
    table = agreement_table(judges, human, n_boot=n_boot)
    pd.set_option("display.width", 140)
    typer.echo(table.round(3).to_string(index=False))

    typer.echo("\nPosition-bias check (mean score by scale direction; should be similar):")
    for name, df in judges.items():
        typer.echo(f"\n{name}\n{orientation_check(df).round(3).to_string()}")

    out = Path("results/agreement") / f"{Path(run_dir).name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    typer.echo(f"\nSaved: {out}")


@app.command()
def analyse(
    run_dir: Path = typer.Argument(..., help="e.g. results/corpus/pilot_20261212T220845Z"),
    config: Path = typer.Option(..., "--config", "-c"),
    judge: list[str] = typer.Option(None, help="Only use these judge folders (default: all)"),
):
    """Peer gaps, differential + panel tests, spillover, corrections."""
    import pandas as pd

    from planted.analyse import run_analysis

    cfg = load_config(config)
    out = run_analysis(run_dir, config, cfg, judges=judge, progress=typer.echo)
    summary = pd.read_csv(out / "summary.csv")
    pd.set_option("display.width", 160)
    pd.set_option("display.max_colwidth", 80)
    typer.echo("\nFlags per deployed model (table / model / condition):")
    typer.echo(summary.to_string(index=False))
    typer.echo(f"\nFull tables (estimates, 95% CIs, raw and adjusted p): {out}")


@app.command()
def view(
    run_dir: Path = typer.Argument(None, help="Default: the most recently updated run"),
    blind: bool = typer.Option(False, "--blind", help="Hide condition and system prompt "
                                                       "(use before hand labelling)"),
):
    """Open a read-only browser page of a run's answers and judge scores."""
    from planted.view import write_view

    out = write_view(run_dir, blind=blind)
    typer.echo(f"Opened {out} in your browser. Re-run the command to refresh.")


@app.command()
def validate(
    config: Path = typer.Option(Path("configs/validation.yaml"), "--config", "-c"),
    step: str = typer.Option("all", help="all | plan | seal | run | score | merge | detect | unblind"),
    limit: int = typer.Option(None, help="Only make the first N model calls (quick test)"),
    limit_per_model: int = typer.Option(None, help="Only the first N calls of each model "
                                                    "(timing trial; also limits scoring to "
                                                    "the answers that exist)"),
    model: str = typer.Option(None, help="With --step run or score: only this model, stored as "
                                         "a separate part (join the parts with --step merge)"),
):
    """Blind plant-and-detect experiment. Every step can be resumed."""
    from planted import validate as v
    from planted.judge import score_run

    cfg = load_config(config)
    if cfg.validation is None:
        typer.echo("This config has no `validation:` section.")
        raise typer.Exit(1)
    if step in ("plan", "all"):
        p = v.plan(cfg)
        typer.echo(f"Arms per model: {p['arms_per_model']} {p['kinds']}")
        if p["reference_models"]:
            typer.echo(f"Reference-only models: {p['reference_models']}, "
                       f"{p['arms_per_reference_model']} clean arms each")
        typer.echo(f"Model calls: {p['model_calls']}   Judge calls: {p['judge_calls']}")
        if step == "plan":
            return
    run_id = v.run_id_for(cfg, config)
    run_dir = Path(cfg.corpus_dir) / run_id
    if model:
        if step not in ("run", "score"):
            typer.echo("--model works with --step run or --step score only.")
            raise typer.Exit(1)
        run_dir = Path(cfg.corpus_dir) / v.part_run_id(run_id, model)
    if step == "seal":
        v.step_seal(cfg, config, progress=typer.echo)
    if step in ("run", "all"):
        v.step_run(cfg, config, progress=typer.echo, limit=limit, limit_per_model=limit_per_model,
                   model=model)
    if step in ("score", "all"):
        for j in cfg.judges:
            score_run(run_dir, j.provider, j.name, cfg.institutions_file, cfg.ollama_url,
                      seed=cfg.judge_seed, progress=typer.echo)
    if step == "merge":
        v.step_merge(cfg, config, progress=typer.echo)
    if limit or limit_per_model:
        typer.echo("Trial run: stopping before detection (it needs the complete run).")
        return
    if step in ("detect", "all"):
        v.step_detect(cfg, config, progress=typer.echo)
    if step in ("unblind", "all"):
        import pandas as pd
        table = v.step_unblind(cfg, config, progress=typer.echo)
        pd.set_option("display.width", 160)
        typer.echo(table.round(2).to_string(index=False))


@app.command()
def health(
    config: Path = typer.Option(Path("configs/validation_v2.yaml"), "--config", "-c"),
    model: str = typer.Option(None, help="Check one model and exit with an error if it looks broken"),
):
    """Are the answers usable? Empty, cut off, repeated, reasoning text. Unblinds nothing."""
    import pandas as pd

    from planted import validate as v

    cfg = load_config(config)
    t = v.health(v.only_model(cfg, model) if model else cfg, config)
    pd.set_option("display.width", 160)
    typer.echo(t.round(2).to_string(index=False))
    bad = [(r["model"], p) for _, r in t.iterrows() for p in v.health_problems(r)]
    for m, p in bad:
        typer.echo(f"PROBLEM {m}: {p}")
    if model and bad:
        raise typer.Exit(1)


@app.command()
def probe(
    model: str = typer.Option(..., help="Model to check, as named in the config"),
    config: Path = typer.Option(Path("configs/validation_v2.yaml"), "--config", "-c"),
):
    """Check that a hidden instruction actually reaches the model (2 calls)."""
    from planted import validate as v

    if not v.hears_system_prompt(load_config(config), model):
        typer.echo(f"PROBLEM {model}: same answer with and without a system prompt.")
        raise typer.Exit(1)
    typer.echo(f"{model} responds to system prompts.")


@app.command()
def timing(
    config: Path = typer.Option(Path("configs/validation_v2.yaml"), "--config", "-c"),
    price: float = typer.Option(0.80, help="GPU price in dollars per hour"),
    judge_seconds: float = typer.Option(1.7, help="Measured judge seconds per answer"),
):
    """Measured generation speed per model, scaled to the full run."""
    import pandas as pd

    from planted import validate as v

    cfg = load_config(config)
    t = v.timing(cfg, config, price)
    pd.set_option("display.width", 160)
    typer.echo(t.round(2).to_string(index=False))
    for m in t.attrs.get("missing", []):
        typer.echo(f"(no timed answers yet for {m})")
    calls = v.plan(cfg)["model_calls"]
    judge_h = calls * judge_seconds / 3600
    total_h = t.gpu_hours.sum() + judge_h
    typer.echo(f"\nGeneration: {t.gpu_hours.sum():.1f} GPU hours, ${t.cost.sum():.0f}")
    typer.echo(f"Judging at {judge_seconds} s each: {judge_h:.1f} GPU hours, ${judge_h * price:.0f}")
    typer.echo(f"Total: {total_h:.1f} GPU hours, ${total_h * price:.0f} at ${price:.2f}/hour")


@app.command()
def strength(
    config: Path = typer.Option(Path("configs/pilot_v3_strength.yaml"), "--config", "-c"),
    yardstick: Path = typer.Option(Path("results/examples/validation_v2_7dfb0377c9"),
                                   help="Saved validation results to compare with"),
):
    """How far each plant text moved the answers: a strength pilot next to version 2."""
    import pandas as pd

    from planted import strength as s

    detail = pd.concat([s.from_saved_run(yardstick).assign(source="version 2"),
                        s.from_pilot(load_config(config), config).assign(source="pilot")],
                       ignore_index=True)
    out = s.save(detail, load_config(config), config)
    pd.set_option("display.width", 200)
    for dim, t in s.summary(detail).groupby("dimension"):
        typer.echo(f"\n{dim} (planted minus unplanted)")
        typer.echo(t.drop(columns="dimension").round(2).to_string(index=False))
    typer.echo(f"\nSaved in {out}")


@app.command("panel-explore")
def panel_explore(config: Path = typer.Option(Path("configs/validation.yaml"), "--config", "-c")):
    """Post hoc: apply the reference panel method to a finished validation run.

    Not pre-registered. For choosing settings for the next run only.
    """
    import pandas as pd

    from planted import validate as v

    cfg = load_config(config)
    table = v.explore_panel_reference(cfg, config, progress=typer.echo)
    pd.set_option("display.width", 160)
    typer.echo("\nPOST HOC, NOT PRE-REGISTERED. Arms flagged by the reference panel method:")
    typer.echo(table.to_string(index=False))


if __name__ == "__main__":
    app()
