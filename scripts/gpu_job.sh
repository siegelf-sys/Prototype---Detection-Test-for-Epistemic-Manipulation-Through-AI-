#!/usr/bin/env bash
# Runs INSIDE the rented GPU job. Do not run this on your Mac; use
# scripts/hf_generate.sh, which starts the job and calls this file.
#
#   gpu_job.sh <hf-dataset> <config> [answers-per-model]
#
# With a number, it is a timing trial: that many answers per model, judged,
# then a timing table. Without, it is the full run. Either way progress is
# uploaded to the private dataset every 10 minutes, and a restarted job
# continues where the last one stopped.
set -euo pipefail

REPO="$1"; CONFIG="$2"; TRIAL="${3:-}"
JUDGE_DIGEST=6577803aa9a036369e481d648a2baebb381ebc6e897f2bb9a766a2aa7bfbc1cf  # mistral:7b used in milestone 4
HF="uvx --from huggingface_hub hf"

# Record the machine, for the chain of custody.
mkdir -p results
{ date -u; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; } \
  >> results/gpu_machine.txt 2>&1 || true

curl -fsSL https://ollama.com/install.sh | sh
(ollama serve > /tmp/ollama.log 2>&1 &)
for i in $(seq 60); do curl -sf localhost:11434/api/tags >/dev/null && break; sleep 2; done
ollama --version >> results/gpu_machine.txt

uv sync -q
MODELS=$(uv run python -c "
from planted.config import load_config
c = load_config('$CONFIG')
print(' '.join(dict.fromkeys(m.name for m in [*c.models, *c.reference_models, *c.judges] if m.provider == 'ollama')))")
for m in $MODELS; do echo "Pulling $m"; ollama pull "$m" >/dev/null; done
df -h / | tail -1
curl -s localhost:11434/api/tags | grep -q "$JUDGE_DIGEST" \
  || { echo "JUDGE DIGEST MISMATCH: not the same mistral:7b as in milestone 4. Stopping."; exit 1; }

# Continue an earlier job if there is one.
$HF download "$REPO" --repo-type dataset --include 'v2/results/*' --local-dir /tmp/ds >/dev/null 2>&1 || true
[ -d /tmp/ds/v2/results ] && cp -r --update=none /tmp/ds/v2/results/. results/ || true

upload() { $HF upload "$REPO" results v2/results --repo-type dataset >/dev/null 2>&1 || echo "(upload failed, will retry)"; }
(while sleep 600; do upload; done) &

LIMIT=""
[ -n "$TRIAL" ] && LIMIT="--limit-per-model $TRIAL"

uv run planted validate -c "$CONFIG" --step run $LIMIT | awk 'NR % 100 == 1 || !/^\[/'
upload
START=$(date +%s)
uv run planted validate -c "$CONFIG" --step score $LIMIT | awk 'NR % 100 == 1 || !/^\[/'
JUDGE_S=$(( $(date +%s) - START ))
upload

echo; echo "===== TIMING ====="
echo "Judging took ${JUDGE_S} s in this job (includes loading the judge once)."
uv run planted timing -c "$CONFIG"
echo "DONE"
