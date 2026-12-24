#!/usr/bin/env bash
# Runs INSIDE one rented GPU job and handles ONE model. Do not run this on
# your Mac; `scripts/hf_run.py launch` starts one of these jobs per model.
#
#   gpu_model.sh <store> <config> <model> [check]
#
# <store>  the private Hugging Face dataset that keeps the results.
# check    a number: make and judge only that many answers, then stop.
#
# Order of work: fetch what an earlier job already did, make 40 answers,
# stop if they look broken, then make the rest, then judge everything.
# Progress is saved every 15 minutes, so a killed job loses at most that.
set -euo pipefail

STORE="$1"; CONFIG="$2"; MODEL="$3"; CHECK="${4:-}"
FIRST="${CHECK:-40}"
OLLAMA_PIN=0.40.23      # the release that was current for the 19 December timing trial
JUDGE_DIGEST=6577803aa9a036369e481d648a2baebb381ebc6e897f2bb9a766a2aa7bfbc1cf  # mistral:7b as in milestone 4
hub() { uv run -q --with huggingface_hub==2.8.0 python scripts/hf_run.py "$@" --store "$STORE" --config "$CONFIG"; }
show() { awk 'NR % 100 == 1 || !/^\[/ { print; fflush() }'; }   # every 100th call, all other lines

uv sync -q --locked
hub pull --model "$MODEL"

if [ -z "${PLANTED_REHEARSAL:-}" ]; then   # the rehearsal brings its own small models and no GPU
  curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=$OLLAMA_PIN sh
  export OLLAMA_NUM_PARALLEL=1             # one answer at a time, so answers do not affect each other
  (ollama serve > /tmp/ollama.log 2>&1 &)
  for _ in $(seq 60); do curl -sf localhost:11434/api/version >/dev/null && break; sleep 2; done
  curl -s localhost:11434/api/version | grep -q "\"$OLLAMA_PIN\"" || { echo "WRONG OLLAMA VERSION"; exit 1; }
  # Goes into the run's manifest: which GPU, driver and Ollama made the answers.
  PLANTED_MACHINE="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo 'GPU unknown'); ollama $OLLAMA_PIN"
  export PLANTED_MACHINE; echo "$PLANTED_MACHINE"
  for m in "$MODEL" mistral:7b; do
    for try in 1 2 3; do ollama pull "$m" >/dev/null 2>&1 && break; echo "pull of $m failed ($try)"; sleep 20; done
  done
  curl -s localhost:11434/api/tags | grep -q "$JUDGE_DIGEST" \
    || { echo "JUDGE MISMATCH: not the mistral:7b used in milestone 4. Stopping."; exit 1; }
fi

# Save every 15 minutes (Hugging Face allows about 128 commits an hour per
# dataset; ten jobs at this pace make 40) and once more on the way out.
(while sleep "${PLANTED_SAVE_EVERY:-900}"; do hub push --model "$MODEL" || echo "(save failed, will retry)"; done) &
SAVER=$!
trap 'kill $SAVER 2>/dev/null || true; hub push --model "$MODEL" || echo "FINAL SAVE FAILED"' EXIT

V="uv run planted validate -c $CONFIG --model $MODEL"

# Two calls. Tried three times because a single failed call is not a verdict.
for try in 1 2 3; do uv run planted probe -c "$CONFIG" --model "$MODEL" && break; [ "$try" = 3 ] && exit 1; sleep 5; done
echo "===== FIRST $FIRST ANSWERS ====="
$V --step run --limit-per-model "$FIRST" | show
if [ -z "${PLANTED_REHEARSAL:-}" ]; then
  # A model that does not fit runs partly on the CPU, many times slower.
  curl -s localhost:11434/api/ps | python3 -c "
import json, sys
for m in json.load(sys.stdin)['models']:
    print(m['name'], 'share on GPU:', round(m['size_vram'] / m['size'], 2))
    if m['size_vram'] < 0.99 * m['size']: sys.exit('NOT FULLY ON THE GPU. Stopping.')" 2>&1
fi
uv run planted health -c "$CONFIG" --model "$MODEL"     # stops the job if the answers look broken

if [ -z "$CHECK" ]; then
  echo "===== ALL ANSWERS ====="
  $V --step run | show
  $V --step run | show                                  # second and third try for failed calls
  $V --step run | show
fi
echo "===== JUDGING ====="
$V --step score | show
if [ -z "$CHECK" ]; then
  $V --step score | show                                # second try for calls the judge failed
fi
uv run planted health -c "$CONFIG" --model "$MODEL" || true
hub push --model "$MODEL"
hub progress --model "$MODEL" $([ -z "$CHECK" ] && echo --must-be-complete)
echo "DONE $MODEL"
