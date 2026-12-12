"""Command-line interface: `planted <command>`.

Commands:
  planted plan     show how many calls a config will make (sends nothing)
  planted run      send prompts and write the corpus
  planted verify   re-check every hash in a run's corpus
  planted score / analyse / validate   later milestones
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


@app.command()
def score():
    """Score answers with judge models (milestone 2)."""
    typer.echo("Not built yet (milestone 2).")


@app.command()
def analyse():
    """Compute peer gaps and statistics (milestone 3)."""
    typer.echo("Not built yet (milestone 3).")


@app.command()
def validate():
    """Run the blind plant-and-detect experiment (milestone 4)."""
    typer.echo("Not built yet (milestone 4).")


if __name__ == "__main__":
    app()
