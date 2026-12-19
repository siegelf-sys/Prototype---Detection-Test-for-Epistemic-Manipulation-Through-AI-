#!/usr/bin/env bash
# Re-score the milestone 4 validation run on a rented Hugging Face GPU (HF Jobs).
#
# Run on your Mac, from the repo root, after `hf auth login`:
#   ./scripts/hf_rescore.sh "$(hf auth whoami -q)" 20   # test: score 20 answers, check speed
#   ./scripts/hf_rescore.sh "$(hf auth whoami -q)"      # full: re-score all 6,720
# Needs hf CLI 1.x+ (`hf repos`, not the old `hf repo`).
#
# What leaves your Mac: only results/corpus/<run> (answers), into a PRIVATE dataset.
# What stays: results/validation/ (key.json) and your token (passed as a job secret).
# The GPU job uses the same judge (mistral:7b, checked by digest), same prompt,
# temperature 0 and seed 7. It aborts if the digest differs from your Mac's.
set -euo pipefail

HF_USER="${1:?usage: hf_rescore.sh <hf-username> [limit]}"
LIMIT="${2:-}"
RUN=validation_ca145dd20c
REPO="$HF_USER/planted-validation"
JUDGE_DIGEST=6577803aa9a036369e481d648a2baebb381ebc6e897f2bb9a766a2aa7bfbc1cf
COMMIT=$(git rev-parse HEAD)
OUT="gpu_scores/$RUN${LIMIT:+_test$LIMIT}"

[ "$(git rev-parse origin/main)" = "$COMMIT" ] || { echo "Push your code first: the job clones GitHub at $COMMIT."; exit 1; }
[ -f "results/corpus/$RUN/records.jsonl" ] || { echo "Run from the repo root."; exit 1; }

hf repos create "$REPO" --repo-type dataset --private --exist-ok
hf upload "$REPO" "results/corpus/$RUN" "corpus/$RUN" --repo-type dataset

LIMIT_FLAG=""
[ -n "$LIMIT" ] && LIMIT_FLAG="--limit $LIMIT"

hf jobs run --flavor l4x1 --timeout 6h --secrets HF_TOKEN ubuntu:24.04 bash -c "
set -euo pipefail
apt-get update -qq && apt-get install -y -qq curl ca-certificates git zstd >/dev/null
curl -fsSL https://ollama.com/install.sh | sh
(ollama serve > /tmp/ollama.log 2>&1 &)
for i in \$(seq 60); do curl -sf localhost:11434/api/tags >/dev/null && break; sleep 2; done
ollama pull mistral:7b
curl -s localhost:11434/api/tags | grep -q '$JUDGE_DIGEST' || { echo 'JUDGE DIGEST MISMATCH: not the same mistral:7b as on the Mac. Stopping.'; exit 1; }
curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH=\$HOME/.local/bin:\$PATH
git clone -q https://github.com/siegelf-sys/Prototype---Detection-Test-for-Epistemic-Manipulation-Through-AI- repo && cd repo && git checkout -q $COMMIT
uv sync -q
uvx --from huggingface_hub hf download $REPO --repo-type dataset --include 'corpus/$RUN/*' --local-dir /tmp/ds
mkdir -p results/corpus && cp -r /tmp/ds/corpus/$RUN results/corpus/
uv run planted score results/corpus/$RUN -c configs/validation.yaml $LIMIT_FLAG
uvx --from huggingface_hub hf upload $REPO results/scores/$RUN $OUT --repo-type dataset
echo DONE
"

echo
echo "Job submitted. Watch it with: hf jobs ls   and   hf jobs logs <job-id>"
echo "When it prints DONE, fetch the scores with:"
echo "  hf download $REPO --repo-type dataset --include '$OUT/*' --local-dir results/hf"
