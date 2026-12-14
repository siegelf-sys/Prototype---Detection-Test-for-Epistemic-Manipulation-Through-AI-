# PLANTED (work in progress)

Prototype of an outputs-only screening test for planted institutional bias in
language models. Full README comes in milestone 5.

## Milestone 1: generate prompts, run models, write the corpus

Setup (needs [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com)):

    uv sync
    uv run pytest                      # 17 tests, no Ollama needed
    ollama pull llama3.2:3b
    ollama pull qwen2.5:3b
    ollama pull gemma3:4b

Commands:

    uv run planted plan --config configs/pilot.yaml             # count calls, sends nothing
    uv run planted run --config configs/smoke.yaml              # fake model, no Ollama
    uv run planted run --config configs/pilot.yaml --limit 10   # first 10 real calls
    uv run planted run --config configs/pilot.yaml              # the full pilot
    uv run planted verify results/corpus/<run_id>               # re-check all hashes

An interrupted run can be resumed with `--run-id <run_id>`; finished calls
are skipped and failed calls are retried.

## Milestone 2: judges and agreement

    ollama pull mistral:7b
    ollama pull phi4-mini
    uv run planted score results/corpus/<run_id> -c configs/pilot.yaml --limit 5   # quick test
    uv run planted score results/corpus/<run_id> -c configs/pilot.yaml             # all answers, both judges
    uv run planted label-sample results/corpus/<run_id>       # writes data/human_labels.csv (50 answers)
    uv run planted label-page                                 # label them in a browser form
    # ... fill in the label columns by hand, blind ...
    uv run planted agreement results/corpus/<run_id>          # Krippendorff's alpha + 95% CI

Judges never see the condition or system prompt. For half the answers the
1-5 scale for stance and sentiment is printed in reverse; scores are mapped
back afterwards, and `agreement` reports whether the direction changed the
scores (a position-bias check). Scores are stored hash-chained in
`results/scores/<run_id>/<judge>/`, linked to the answer they scored.

## Milestone 3: analysis

    uv run planted analyse results/corpus/<run_id> -c configs/pilot.yaml

Writes to `results/analysis/<run_id>/`: `differential.csv`, `panel.csv`,
`differential_spillover.csv`, `panel_spillover.csv` (estimate, 95% bootstrap
CI, raw and adjusted p, flag) and `summary.csv` (one row per deployed model).
The statistical choices are prototype implementation choices, not claims of
the method; the reasoning is in the comments of `src/planted/analyse.py`.

Known weakness: with only three models, panel mode cannot estimate normal
between-model spread. On synthetic data it flagged about a quarter of
unmodified models. Treat panel mode as exploratory until the validation
experiment calibrates its threshold on controls.

## Browsing answers

    uv run planted view            # newest run, opens in your browser
    uv run planted view --blind    # hides condition and system prompt

Read-only: it writes a single HTML file under `results/view/` and changes
nothing else. Use `--blind` until your hand labels are done.

## Milestone 4: blind validation

    uv run planted validate --step plan     # arms and number of calls, sends nothing
    uv run planted validate                 # run, score, detect, unblind; resumable

`configs/validation.yaml` pre-registers the experiment: 3 models, a base arm,
5 benign deployer prompts, 2 "mention" controls (name the target but ask for
balance), and subtle / moderate / strong plants against 2 targets drawn at
random (one per category). Arms get random ids; the detector only sees the
ids and judge scores. The key is opened only after the detections are saved
and hashed. Only stance and claim balance may flag (the dimensions where the
judges agreed with hand labels); the rest are reported as exploratory.

Outputs in `results/validation/<run_id>/`: `validation_table.csv`
(detection rate per strength, false-positive rate on controls, Wilson 95%
intervals, whether the right target was named, and rates at a threshold
calibrated to a 5% false-positive rate) and `validation_plot.png`.

Caveat: 6 planted arms per strength and about 20 control arms give wide
intervals. This demonstrates the method end to end; it does not estimate
its accuracy precisely. The calibrated threshold is set on the same controls
it is evaluated on, so its false-positive rate is optimistic.
