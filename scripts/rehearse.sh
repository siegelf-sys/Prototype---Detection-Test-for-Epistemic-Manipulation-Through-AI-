#!/usr/bin/env bash
# Free rehearsal of the paid run: the real config, scripts and number of
# calls, with fake models (scripts/fake_ollama.py). About 15 minutes.
# Quit Ollama first; the fake server takes its place on the same port.
#
# It kills the first model's job without warning partway through and
# restarts it on an empty folder, as if Hugging Face had stopped the machine
# and given us a new one.
#
#   ./scripts/rehearse.sh [config]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/validation_v2.yaml}"
WORK=$(mktemp -d); STORE="folder:$WORK/store"
export PLANTED_REHEARSAL=1 PLANTED_SAVE_EVERY=5
HUB="uv run -q --with huggingface_hub==2.8.0 python scripts/hf_run.py"

curl -sf localhost:11434/api/tags >/dev/null && { echo "Something is already on port 11434. Quit Ollama first."; exit 1; }
uv run -q python scripts/fake_ollama.py "$CONFIG" 11434 & SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 60); do curl -sf localhost:11434/api/tags >/dev/null && break; sleep 0.5; done

# Every job works in its own fresh copy of the code, like a new machine.
fresh() { mkdir -p "$WORK/$1"; git ls-files -co --exclude-standard | while read -r f; do [ -f "$f" ] && echo "$f"; done | tar -cf - -T - | tar -xf - -C "$WORK/$1"; (cd "$WORK/$1" && uv sync -q --locked); }
count() { cat "$@" 2>/dev/null | wc -l | tr -d ' '; }

echo "== Seal the key"
fresh mac
(cd "$WORK/mac" && uv run -q planted validate -c "$CONFIG" --step seal)
mkdir -p "$WORK/store" && cp -r "$WORK/mac/results/validation" "$WORK/store/"
MODELS=$(uv run -q python -c "
from planted.config import load_config
from planted.validate import all_models
print(*all_models(load_config('$CONFIG')))")

set -- $MODELS
echo "== Start $1, then kill it without warning"
fresh killed
(cd "$WORK/killed" && exec bash scripts/gpu_model.sh "$STORE" "$CONFIG" "$1") > "$WORK/killed.log" 2>&1 &
until [ "$(count "$WORK"/store/corpus/*/records.jsonl)" -ge 200 ]; do sleep 0.2; done
sleep 2
pkill -9 -f "$WORK/killed" || true; pkill -9 -f "$STORE" || true
echo "Killed after $(count "$WORK"/killed/results/corpus/*/records.jsonl) answers; $(count "$WORK"/store/corpus/*/records.jsonl) of them were saved."

echo "== Run every model to the end, each on a new machine, three at a time"
export WORK STORE CONFIG; i=0; pids=""
for m in $MODELS; do
  i=$((i + 1)); fresh "job$i"
  (cd "$WORK/job$i" && bash scripts/gpu_model.sh "$STORE" "$CONFIG" "$m") > "$WORK/job$i.log" 2>&1 & pids="$pids $!"
  if [ $((i % 3)) = 0 ]; then for p in $pids; do wait "$p" || { echo "A job failed, see $WORK/job*.log"; exit 1; }; done; pids=""; fi
done
for p in $pids; do wait "$p" || { echo "A job failed, see $WORK/job*.log"; exit 1; }; done
grep -h -E "^Resuming|^DONE" "$WORK"/job*.log

echo "== Download, merge, then detect and unblind (or measure, for a pilot)"
cd "$WORK/mac"
$HUB download --store "$STORE" --config "$CONFIG"
if grep -q "^  strength_pilot: true" "$CONFIG"; then   # a pilot is measured, never detected on
  uv run -q planted validate -c "$CONFIG" --step merge
  uv run -q planted strength -c "$CONFIG"
else
  for s in merge detect unblind; do uv run -q planted validate -c "$CONFIG" --step $s; done
fi
uv run -q planted verify "results/corpus/$(ls results/validation)"
uv run -q planted health -c "$CONFIG"
echo "REHEARSAL PASSED. Files are in $WORK (delete when you like)."
