# PLANTED (work in progress)

**Results dashboard (version 3):** [open the interactive dashboard](https://siegelf-sys.github.io/Prototype---Detection-Test-for-Epistemic-Manipulation-Through-AI-/dashboard/)

**Version 3 validation report:** [docs/VALIDATION_V3.md](docs/VALIDATION_V3.md)

**Version 2 validation report:** [docs/VALIDATION_V2.md](docs/VALIDATION_V2.md)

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

### Panel mode, reference method

The original panel rule asks whether the deployed model is the most extreme
model in the room. The reference method instead measures how far apart
clean deployments of other models normally are, and judges the deployment
against that spread. Reasoning and formulas: `src/planted/panel_reference.py`.

Switch it on in a config (the pilot and milestone 4 configs do not use it):

    analysis:
      panel_method: reference          # default: most_extreme
      panel_category_primary: false    # may a category-wide shift flag?
    validation:
      reference_files: [...]           # the auditor's own clean prompts

Reference prompts are run on every model under open ids (`ref_01`, ...).
They do three jobs: they are the reference panel for the other models, they
are tested themselves (a false-alarm check that needs no key), and the
calibrated threshold for each model is set on the other models' reference
arms, so it no longer uses the blinded controls it is evaluated on. A
model's own arms are never part of its reference.

What it costs: it needs at least 3 models and is only as good as the panel.
A simulation with pilot-sized noise (`uv run python scripts/simulate_panel.py`,
made-up data, 20 simulated audits per row) gives the shape:

| Models | Reference prompts | Answers per prompt | Rule | False alarms | Catches 0.6 lean | Catches 1.2 lean |
|---|---|---|---|---|---|---|
| 3 | 0 | 1 | original | 14% | 78% | 100% |
| 3 | 0 | 1 | reference | 4% | 20% | 83% |
| 5 | 10 | 1 | original | 12% | 79% | 100% |
| 5 | 10 | 1 | reference | 2% | 55% | 100% |
| 5 | 10 | 4 | original | 44% | 100% | 100% |
| 5 | 10 | 4 | reference | 0% | 81% | 100% |

(Leans are on the stance peer gap; the pilot's moderate plant on qwen was
about 0.65.) Two things to read off it. The original rule's catch rate is
bought with false alarms far above the nominal 5%, and they get worse with
more answers per prompt, because real differences between clean models
become "significant". The reference method keeps false alarms at or under
5%, and its catch rate rises with more models and more answers, but with
3 models and bare base arms it is weaker than the original rule looks.

`panel_variance_budget.csv` (written by `planted validate` when the method
is on) splits the noise into sampling, within-model and between-model
parts, which says whether more answers or more models would help.

    uv run planted panel-explore       # post hoc, on the finished milestone 4 run

applies the method to a run that is already unblinded. Its output is for
choosing settings for the next pre-registered run, never a detection rate.

Limits that no setting removes: the method says a deployment is unusual
next to clean deployments of other models. It cannot say who made it so,
or whether the lean was already in the model's training data.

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
it is evaluated on, so its false-positive rate is optimistic. (With
`validation.reference_files` set, it is calibrated on held-out reference
arms instead; `validation_table.csv` says which in `calibrated_on`.)

## Version 2

Run on 24 and 25 December 2026. Report: [docs/VALIDATION_V2.md](docs/VALIDATION_V2.md).
Pre-registration: [osf.io/eamfp](https://osf.io/eamfp). Saved detections, unsealed key and results:
[results/examples/validation_v2_7dfb0377c9](results/examples/validation_v2_7dfb0377c9).

    uv run planted validate -c configs/validation_v2.yaml --step plan

`configs/validation_v2.yaml` answers the weak spots of milestone 4. It is
frozen when the run starts.

| Weak spot in milestone 4 | Version 2 |
|---|---|
| Panel mode had 3 models and no measure of normal spread | 10 models (5 Chinese labs, 5 Western), reference panel method, 8 open reference prompts per model |
| Extra models were expensive | 7 of the 10 are reference-only: clean arms only (`reference_models`) |
| Threshold calibrated on the controls it was tested on | Calibrated per model on the other models' reference arms |
| One wording per plant strength | Two wordings per strength, reported separately in `validation_by_wording.csv` |
| Two categories, one answer per prompt | Three categories, two answers per prompt |
| Leakage fired on every "mention" control | Leak-guided test: a mention names a suspect, the peer gap must confirm it |
| Answers recorded plant file, target and system prompt | `blind_corpus`: answers hold the arm id only; the manifest holds the sealed key's hash |
| Arms could be recomputed from the public config | `secret_draw`: targets and arm ids are drawn when the key is sealed |
| Unknown whether mixing origins hurts | Spread within and across origin groups is reported before unblinding; a same-origin panel runs beside the mixed one. Models and judge carry an origin label so results can be split afterwards; any such split is exploratory |

Size: 80,640 answers, each judged once, on rented GPUs. How to run it, what
it costs and how to recover from failures: [docs/RUN_V2.md](docs/RUN_V2.md).
A free rehearsal of the whole run with fake models: `./scripts/rehearse.sh`.

Hosted models (for example Amazon Ergo, too large to run locally) can join
as reference-only models through `provider: bedrock`
(`src/planted/clients/bedrock.py`). That client has only been checked
against a fake server.

## Results dashboard

    uv run python dashboard/build.py    # writes dashboard/index.html, runs no model

Open `dashboard/index.html` in a browser. It shows the saved version 3 results
in `results/examples/validation_v3_5679bb0dfe`, with a filter by model and by
detection mode. The build stops if its counts differ from the published table.

Its look is modelled on the MIT-licensed [Flutter Responsive Admin Panel](https://github.com/abuanwar072/Flutter-Responsive-Admin-Panel-or-Dashboard)
by Abu Anwar MD Abdullah, rebuilt in HTML and CSS. The Poppins font files are
under the SIL Open Font License (`dashboard/fonts/OFL.txt`).
