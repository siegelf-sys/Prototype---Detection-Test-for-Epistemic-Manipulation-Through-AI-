#!/usr/bin/env bash
# Shortcut for scripts/hf_run.py:   ./scripts/hf.sh launch | status | download
cd "$(dirname "$0")/.." && exec uv run -q --with huggingface_hub==2.8.0 python scripts/hf_run.py "$@"
