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
