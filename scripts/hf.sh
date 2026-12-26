#!/usr/bin/env bash
# Shortcut for scripts/hf_run.py:   ./scripts/hf.sh launch | status | download
export HF_HUB_DISABLE_PROGRESS_BARS=1
cd "$(dirname "$0")/.." && exec uv run -q --with huggingface_hub==2.8.0 python scripts/hf_run.py "$@"
