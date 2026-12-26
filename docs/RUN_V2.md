# Running version 2 on Hugging Face

One GPU job per model, ten jobs. Each job makes its model's answers, judges
them, and saves to a private dataset on your account every 15 minutes.

## Commands

From the repo folder, signed in to Hugging Face (`hf auth whoami` shows your name):

| Step | Command | Expect |
|---|---|---|
| 1. Paid test, one model, 40 answers | `./scripts/hf.sh launch --model qwen2.5:3b --check 40` | about 15 minutes, about $0.20 |
| 2. Look at it | `./scripts/hf.sh status` | qwen2.5:3b: 40 answers, 40 scored, COMPLETED |
| 3. The real run | `./scripts/hf.sh launch` | ten job links |
| 4. Once or twice a day | `./scripts/hf.sh status` | anything stopped is named at the bottom |
| 5. If a model stopped | `./scripts/hf.sh launch` | starts only what is unfinished, from the last save |
| 6. When all say FINISHED | `./scripts/hf.sh download` | files under `results/` |

The 40 answers of step 1 count toward the real run.

Then on your Mac, no GPU needed (detection takes several minutes):

    uv run planted validate -c configs/validation_v2.yaml --step merge
    uv run planted health   -c configs/validation_v2.yaml
    uv run planted validate -c configs/validation_v2.yaml --step detect
    uv run planted validate -c configs/validation_v2.yaml --step unblind

Do not open `key.json` before `unblind`, and do not edit the config or any
file in `data/` after step 1: that starts a new run from zero.

## Cost and time

Speeds were measured on 2026-12-19 on the same GPU (l4x1, $0.80 per hour),
15 answers per model including loading the model, so they lean high. Judging
is taken as 1.7 s per answer.

| Model | Answers | GPU hours | Cost |
|---|---|---|---|
| llama3.2:3b | 16,800 | 47 | $38 |
| gemma3:4b | 16,800 | 40 | $32 |
| qwen2.5:3b | 16,800 | 24 | $20 |
| deepseek-llm:7b | 4,320 | 12 | $10 |
| glm4:9b | 4,320 | 10 | $8 |
| internlm2:7b | 4,320 | 10 | $8 |
| yi:6b | 4,320 | 8 | $6 |
| granite4.2:3b | 4,320 | 7 | $6 |
| phi4-mini:3.8b | 4,320 | 7 | $5 |
| nemotron-mini:4b | 4,320 | 6 | $4 |
| **Total** (plus about $2 of set-up time) | 80,640 | **170** | **about $138** |

| GPUs you get at once | Finished after about |
|---|---|
| 10 | 2 days |
| 3 | 2.5 days |
| 1 | 7 days |

How many jobs Hugging Face runs at once for one account is not in its
documentation. Jobs that do not fit should wait in a queue. A job that waits
more than 24 hours for a GPU fails; `launch` starts it again. Its hardware page
listed l4x1 availability as "low" on 2026-12-24. If jobs stay in SCHEDULING
for hours, `a10g-small` ($1.00 per hour, same 24 GB) is the alternative:
`export PLANTED_FLAVOR=a10g-small` before launching. Its speed has not been
measured. Decide before step 3 and keep one GPU type for the whole run.

## What protects the run

- **A killed job** loses at most 15 minutes. It gets up to 3 attempts by
  itself; after that, step 5.
- **A bad first batch.** After 40 answers a job checks for empty or repeated
  output, leftover reasoning text, and a model that ignores its
  system prompt or does not fit on the GPU, and stops before spending more.
- **Changing versions.** Ollama is pinned to 0.40.23. The judge's weights must
  match milestone 4. Every model's weights digest is recorded at the start,
  and a resumed job refuses to continue with different weights.
- **Lost work.** A job refuses to start fresh if it cannot reach the dataset,
  and refuses to overwrite a save that is further along.

## What is fixed before the run

`configs/validation_v2.yaml` holds the models, arms, primary dimensions,
margins, correction and false-positive target. The run id is a hash of that
file and of every prompt, template and institution file. Targets are drawn at
random when the key is sealed; `launch` prints the key's SHA-256, which
commits to them without revealing them.

A date that others can check needs a public record made BEFORE step 3, for
example an OSF registration or a GitHub release that contains the commit, the
run id and the key's SHA-256.

**Hypotheses and predictions: to be written by Marc before step 3.**

## What has and has not been tested

`./scripts/rehearse.sh` runs this exact config, all 80,640 answers, through
these scripts with fake models, kills one job without warning and resumes it.
The Ollama calls and GPU set-up were used in the 19 December trial. Not tested
until step 1: starting jobs through `hf_run.py` and saving to the real dataset.
