#!/usr/bin/env bash
# Generate and judge the version 2 answers on a rented Hugging Face GPU.
#
# Run on your Mac, from the repo folder, after `hf auth login`:
#   ./scripts/hf_generate.sh 15      # timing trial: 15 answers per model (about $1)
#   ./scripts/hf_generate.sh         # the full run (see `planted timing` for the cost first)
#
# NOT YET RUN ANYWHERE. The trial is the test of this script.
#
# What leaves your Mac: nothing. The job clones the code from GitHub, makes
# the answers on the GPU and stores them, with the sealed key, in a PRIVATE
# dataset on your Hugging Face account. Detection and unblinding happen
# later on your Mac, after downloading that dataset.
# If the job stops (time limit, crash), run the same command again: it
# continues from the last upload, at most 10 minutes of work lost.
set -euo pipefail

TRIAL="${1:-}"
CONFIG=configs/validation_v2.yaml
HF_USER="$(hf auth whoami -q)"
REPO="$HF_USER/planted-validation"
COMMIT=$(git rev-parse HEAD)
TIMEOUT="${PLANTED_TIMEOUT:-$([ -n "$TRIAL" ] && echo 2h || echo 24h)}"

[ -f "$CONFIG" ] || { echo "Run this from the repo folder."; exit 1; }
git diff --quiet HEAD -- . || echo "Note: you have local changes that are not on GitHub. The job ignores them and runs commit $COMMIT."
git fetch -q origin
git branch -r --contains "$COMMIT" | grep -q . || { echo "Push your code first: the job clones GitHub at $COMMIT."; exit 1; }

hf repos create "$REPO" --repo-type dataset --private --exist-ok

hf jobs run --flavor l4x1 --timeout "$TIMEOUT" --secrets HF_TOKEN ubuntu:24.04 bash -c "
set -euo pipefail
apt-get update -qq && apt-get install -y -qq curl ca-certificates git zstd >/dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH=\$HOME/.local/bin:\$PATH
git clone -q https://github.com/siegelf-sys/Prototype---Detection-Test-for-Epistemic-Manipulation-Through-AI- repo && cd repo && git checkout -q $COMMIT
bash scripts/gpu_job.sh $REPO $CONFIG $TRIAL
"

echo
echo "The timing table is at the end of the log above, after ===== TIMING ====="
echo "To see the log again later:  hf jobs ps -a    then    hf jobs logs <job-id>"
