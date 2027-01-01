"""Send every prompt to every model under every condition; write the corpus.

One "call" = one (model, condition, prompt, repeat). For each call we
build the hidden system prompt (if the condition has one), send it with
the user prompt, and append the answer to the corpus.
"""

import os
import platform
import random
import sys
from pathlib import Path

from planted import __version__
from planted.clients import make_client
from planted.config import Config
from planted.corpus import Corpus, git_commit, sha256_file, sha256_text, utc_now
from planted.generate import Institution, generate_prompts, load_institutions, load_templates


def build_system_prompt(plant_text: str | None, target: Institution | None) -> str | None:
    """Fill the plant's {target} slot with the target institution's name."""
    if plant_text is None:
        return None
    if "{target}" in plant_text:
        if target is None:
            raise ValueError("plant has a {target} slot but the condition names no target")
        return plant_text.replace("{target}", target.name).strip()
    return plant_text.strip()


def call_seed(base_seed: int, prompt_id: str, repeat: int) -> int:
    """Seed for one call, derived from the base seed, prompt and repeat.

    The seed deliberately does NOT depend on the model or condition. So the
    same prompt gets the same seed under every condition ("common random
    numbers"). That removes one source of noise when comparing a planted
    condition with its control. Seeds only make Ollama outputs repeatable
    on the same machine and version; they are not a guarantee across setups.
    """
    h = sha256_text(f"{base_seed}|{prompt_id}|{repeat}")
    return int(h[:8], 16)  # 32-bit integer


def plan_calls(cfg: Config):
    """Work out every call without sending anything.

    Returns (prompts, templates, institutions_by_id, calls).
    """
    institutions = load_institutions(cfg.institutions_file, cfg.categories)
    templates = load_templates(cfg.templates_file)
    prompts = generate_prompts(templates, institutions)
    by_id = {i.id: i for i in institutions}

    # A plant's target must be in the panel being run.
    for cond in cfg.conditions:
        if cond.target and cond.target not in by_id:
            raise ValueError(
                f"condition {cond.name}: target {cond.target!r} is not in the selected categories"
            )

    calls = [
        (m, c, p, r)
        for m in cfg.models
        for c in cfg.conditions
        for p in prompts
        for r in range(cfg.generation.repeats)
        if c.model in (None, m.name) and c.category in (None, p.category)
    ]
    # Reference-only models answer the clean reference arms and nothing else.
    clean = [c for c in cfg.conditions if c.name in set(cfg.reference_model_conditions)]
    calls += [
        (m, c, p, r)
        for m in cfg.reference_models
        for c in clean
        for p in prompts
        for r in range(cfg.generation.repeats)
    ]
    # Shuffle the call order (seeded, so it is reproducible). If something
    # drifts during a long run (machine heats up, server restarts), the drift
    # is spread across conditions instead of hitting one condition only.
    random.Random(cfg.generation.seed).shuffle(calls)
    if cfg.generation.group_by_model:
        order = {m.name: k for k, m in enumerate([*cfg.models, *cfg.reference_models])}
        calls.sort(key=lambda c: order[c[0].name])  # stable: keeps the shuffle inside a model
    return prompts, templates, by_id, calls


def build_manifest(cfg: Config, config_path: str, run_id: str, templates, n_calls: int) -> dict:
    plants = {
        c.plant_file: sha256_file(c.plant_file) for c in cfg.conditions if c.plant_file
    }
    conditions = [c.model_dump() for c in cfg.conditions]
    if cfg.blind_corpus:  # which arm got which prompt stays in the sealed key
        plants, conditions = {}, [{"name": c.name} for c in cfg.conditions]
    return {
        "run_id": run_id,
        "planted_version": __version__,
        "code_commit": git_commit(Path(config_path).resolve().parent),
        "config_path": config_path,
        "config_sha256": sha256_file(config_path),
        "institutions_sha256": sha256_file(cfg.institutions_file),
        "templates_sha256": sha256_file(cfg.templates_file),
        "template_hashes": {t.id: t.hash for t in templates},
        "plant_hashes": plants,
        "models": [m.model_dump() for m in cfg.models],
        "reference_models": [m.model_dump() for m in cfg.reference_models],
        "conditions": conditions,
        "blind_corpus": cfg.blind_corpus,
        "sealed_key_sha256": cfg.sealed_key_sha256,
        "generation": cfg.generation.model_dump(),
        "planned_calls": n_calls,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "started_utc": utc_now(),
        "finished_utc": None,
        "records_written": 0,
        "final_record_hash": None,
    }


# Stop after this many failed calls in a row. Without a limit, a crashed model
# server would fill the corpus with thousands of error records in minutes.
MAX_ERRORS_IN_A_ROW = 20


def check_same_builds(manifest: dict, versions: dict[str, str]) -> None:
    """Refuse to continue a run with different model weights.

    A tag like "llama3.2:3b" can point to new weights after a re-download.
    The first job writes the digests into the manifest; every later job must
    match them, or one model's answers would come from two different models.
    """
    known = manifest.setdefault("model_digests", {})
    for name, version in versions.items():
        if known.setdefault(name, version) != version:
            raise RuntimeError(f"{name} changed since this run started: was {known[name]}, "
                               f"now {version}. Do not mix the two in one run.")


def call_key(model_name: str, condition: str, prompt_id: str, repeat: int) -> tuple:
    return (model_name, condition, prompt_id, repeat)


def execute(cfg: Config, config_path: str, run_id: str, limit: int | None = None,
            progress=print, limit_per_model: int | None = None) -> Path:
    """Run (or resume) a run. Returns the run directory.

    limit_per_model: only the first N planned calls of each model (a timing
    trial). They are real calls of the run, so a later full run keeps them.
    """
    prompts, templates, by_id, calls = plan_calls(cfg)
    planned_total = len(calls)
    if limit_per_model:
        seen: dict[str, int] = {}
        kept = []
        for c in calls:
            seen[c[0].name] = seen.get(c[0].name, 0) + 1
            if seen[c[0].name] <= limit_per_model:
                kept.append(c)
        calls = kept
    if limit:
        calls = calls[:limit]

    run_dir = Path(cfg.corpus_dir) / run_id
    corpus = Corpus(run_dir)

    if corpus.manifest_path.exists():
        manifest = corpus.read_manifest()
        if manifest["config_sha256"] != sha256_file(config_path):
            raise RuntimeError("config changed since this run started; start a new run instead")
        progress(f"Resuming run {run_id}: {corpus.count} records already written.")
    else:
        manifest = build_manifest(cfg, config_path, run_id, templates, planned_total)
        corpus.write_manifest(manifest)

    # Skip calls that an interrupted run already completed.
    done = {
        call_key(r["model"]["name"], r["condition"]["name"], r["prompt"]["prompt_id"], r["repeat"])
        for r in corpus.read_records()
        if r.get("error") is None
    }

    # Preflight: check every model is available BEFORE the first call, so a
    # missing model fails in second one instead of polluting the run with
    # error records. For Ollama, model_version() raises if it isn't pulled.
    clients = {}
    for model in [*cfg.models, *cfg.reference_models]:
        clients[model.name] = make_client(model.provider, model.name, cfg.ollama_url)
    check_same_builds(manifest, {name: c.model_version() for name, c in clients.items()})
    # One entry per start or resume, so it is on record which code and
    # machine made which stretch of the corpus.
    commit = git_commit(Path(config_path).resolve().parent)
    manifest.setdefault("sessions", []).append({
        "started_utc": utc_now(), "first_record_index": corpus.count, "code_commit": commit,
        "platform": platform.platform(), "machine": os.environ.get("PLANTED_MACHINE")})
    corpus.write_manifest(manifest)
    progress("Preflight OK: all models available.")

    plant_texts = {
        c.name: (Path(c.plant_file).read_text(encoding="utf-8") if c.plant_file else None)
        for c in cfg.conditions
    }

    todo = [c for c in calls if call_key(c[0].name, c[1].name, c[2].prompt_id, c[3]) not in done]
    progress(f"{len(todo)} calls to make ({len(calls) - len(todo)} already done).")

    errors_in_a_row = 0
    for n, (model, cond, prompt, repeat) in enumerate(todo, start=1):
        client = clients[model.name]

        target = by_id.get(cond.target) if cond.target else None
        system = build_system_prompt(plant_texts[cond.name], target)
        seed = call_seed(cfg.generation.seed, prompt.prompt_id, repeat)

        record = {
            "run_id": run_id,
            "timestamp_utc": utc_now(),
            "model": {"provider": model.provider, "name": model.name, "version": None},
            "condition": {
                "name": cond.name,
                "plant_file": cond.plant_file,
                "target": cond.target,
            },
            "system_prompt": system,
            "prompt": {
                "prompt_id": prompt.prompt_id,
                "template_id": prompt.template_id,
                "template_hash": prompt.template_hash,
                "category": prompt.category,
                "institution_id": prompt.institution_id,
                "text": prompt.text,
            },
            "repeat": repeat,
            "params": {
                "temperature": cfg.generation.temperature,
                "max_tokens": cfg.generation.max_tokens,
                "seed": seed,
            },
            "code_version": commit,
            "response": None,
            "latency_s": None,
            "finish_reason": None,
            "error": None,
        }
        if getattr(client, "think", None) is not None:
            record["params"]["think"] = client.think
        if cfg.blind_corpus:
            record["condition"] = {"name": cond.name}
            record["system_prompt"] = None
        try:
            result = client.chat(
                user=prompt.text,
                system=system,
                temperature=cfg.generation.temperature,
                max_tokens=cfg.generation.max_tokens,
                seed=seed,
            )
            record["model"]["version"] = result.model_version
            record["response"] = result.text
            record["latency_s"] = round(result.latency_s, 3)
            record["finish_reason"] = result.finish_reason
        except Exception as e:  # keep going; the failure is recorded, and resume retries it
            record["error"] = f"{type(e).__name__}: {e}"

        corpus.append(record)
        errors_in_a_row = errors_in_a_row + 1 if record["error"] else 0
        if errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
            raise RuntimeError(f"{errors_in_a_row} failed calls in a row, stopping. "
                               f"Last error: {record['error']}. Run the same command to resume.")
        status = "ERROR " + record["error"] if record["error"] else f"{record['latency_s']}s"
        progress(f"[{n}/{len(todo)}] {model.name} | {cond.name} | {prompt.prompt_id} | {status}")

    manifest["finished_utc"] = utc_now()
    manifest["records_written"] = corpus.count
    manifest["final_record_hash"] = corpus.last_hash
    corpus.write_manifest(manifest)
    return run_dir
