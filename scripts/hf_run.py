"""Run version 2 on rented Hugging Face GPUs: one job per model.

Run on your Mac, from the repo folder, after `hf auth login`:

    ./scripts/hf.sh launch --model qwen2.5:3b --check 40   # small paid test of one job
    ./scripts/hf.sh launch                                 # the real run, all models
    ./scripts/hf.sh status                                 # how far each model is
    ./scripts/hf.sh download                               # everything, for detection on your Mac
    ./scripts/hf.sh set-aside --model granite4.2:3b        # archive one model's unscored answers, to redo them

Without publishing the code (texts still private, repository public):

    ./scripts/hf.sh launch --config <config> --private-code --max-cost 18

`launch` is safe to repeat. It skips models that are finished or that have a
job running, and an interrupted model continues where it was last saved.

What leaves your Mac: with --private-code, the whole committed code, prompt
texts and git history included, to the same private dataset. Always the sealed key (which arm got which plant), because
the jobs need it to know what to plant. It goes to a PRIVATE dataset on your
own account. Nothing is made public. Do not open key.json before unblinding.

`pull`, `push` and `progress` are used by scripts/gpu_model.sh inside a job.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from planted import validate as v
from planted.config import load_config
from planted.corpus import drop_partial_last_line, sha256_file

PREFIX = "v2run"          # folder inside the dataset; other configs use their run_name (see main)
CODE = "https://github.com/siegelf-sys/Prototype---Detection-Test-for-Epistemic-Manipulation-Through-AI-"
PRICE = {"l4x1": 0.80}    # dollars per hour, huggingface.co/docs/hub/jobs-pricing, 2026-12-27
FLAVOR = os.environ.get("PLANTED_FLAVOR", "l4x1")      # the GPU the timing trial used
TIMEOUT = os.environ.get("PLANTED_TIMEOUT", "3d")      # per attempt; the slowest model needs 35 to 47 h
ACTIVE = ("RUNNING", "SCHEDULING")


# ---------------------------------------------------------------------------
# Where results are kept: a private dataset, or a local folder (rehearsal)
# ---------------------------------------------------------------------------

class HubStore:
    def __init__(self, repo: str):
        from huggingface_hub import HfApi
        self.api, self.repo = HfApi(), repo
        # Raises if the dataset cannot be reached. Never read "no network"
        # as "no earlier results": that would restart the model from zero.
        info = self.api.repo_info(repo, repo_type="dataset")
        if not info.private:
            sys.exit(f"{repo} is PUBLIC. It would expose the sealed key. Make it private first.")

    def files(self) -> list[str]:
        return [f.removeprefix(PREFIX + "/") for f in self.api.list_repo_files(self.repo, repo_type="dataset")
                if f.startswith(PREFIX + "/")]

    def download(self, patterns: list[str], dest: Path) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.api.snapshot_download(self.repo, repo_type="dataset", local_dir=tmp,
                                       allow_patterns=[f"{PREFIX}/{p}" for p in patterns])
            if (Path(tmp) / PREFIX).exists():
                shutil.copytree(Path(tmp) / PREFIX, dest, dirs_exist_ok=True)

    def upload(self, folder: Path, message: str) -> None:
        for wait in (10, 30, 90, None):
            try:
                self.api.upload_folder(repo_id=self.repo, repo_type="dataset", folder_path=folder,
                                       path_in_repo=PREFIX, commit_message=message)
                return
            except Exception as e:  # another job may have committed at the same moment
                if wait is None:
                    raise
                print(f"(save failed: {type(e).__name__}, retrying in {wait} s)")
                time.sleep(wait)

    def move(self, names: list[str], folder: str, message: str) -> None:
        """Move files into a folder of the dataset, all in one commit or not at all."""
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        with tempfile.TemporaryDirectory() as tmp:
            self.download(names, Path(tmp))
            ops = [CommitOperationAdd(f"{PREFIX}/{folder}/{n}", (Path(tmp) / n).read_bytes()) for n in names]
            ops += [CommitOperationDelete(f"{PREFIX}/{n}") for n in names]
            self.api.create_commit(self.repo, ops, repo_type="dataset", commit_message=message)


class FolderStore:
    """Same three operations on a local folder, so a rehearsal costs nothing."""

    def __init__(self, folder: str):
        self.root = Path(folder)
        self.root.mkdir(parents=True, exist_ok=True)

    def files(self):
        return [str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file()]

    def download(self, patterns, dest):
        from fnmatch import fnmatch
        for f in self.files():
            if any(fnmatch(f, p) for p in patterns):
                (dest / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(self.root / f, dest / f)

    def upload(self, folder, message):
        shutil.copytree(folder, self.root, dirs_exist_ok=True)

    def move(self, names, folder, message):
        for n in names:
            (self.root / folder / n).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(self.root / n, self.root / folder / n)


def open_store(name: str):
    return FolderStore(name.removeprefix("folder:")) if name.startswith("folder:") else HubStore(name)


# ---------------------------------------------------------------------------
# Used inside a job
# ---------------------------------------------------------------------------

def part_files(run_id: str, model: str) -> list[str]:
    part = v.part_run_id(run_id, model)
    return [f"corpus/{part}/*", f"scores/{part}/*"]


def pull(store, run_id: str, model: str) -> None:
    """Fetch the sealed key and whatever an earlier job saved for this model."""
    results = Path("results")
    results.mkdir(exist_ok=True)
    key = f"validation/{run_id}/key.json"
    if key not in store.files():
        sys.exit(f"No sealed key for {run_id} in the store. Start jobs with `hf_run.py launch`.")
    store.download([key, *part_files(run_id, model)], results)
    n = sum(1 for _ in results.glob(f"corpus/{v.part_run_id(run_id, model)}/records.jsonl"))
    print(f"Fetched the key and {'earlier answers' if n else 'no earlier answers'} for {model}.")


def push(store, cfg, config: str, run_id: str, model: str) -> None:
    """Save this model's answers and scores, plus a small progress file."""
    import fcntl
    # One save at a time, so an older snapshot can never land on a newer one.
    Path("results").mkdir(exist_ok=True)
    lock = open("results/.save.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)  # released when this process ends

    part = v.part_run_id(run_id, model)
    state_name = f"progress/{part}.json"
    with tempfile.TemporaryDirectory() as tmp:
        snap = Path(tmp) / "snap"
        # Scores before answers: a score must never be saved without its answer.
        for kind in ("scores", "corpus"):
            if (Path("results") / kind / part).exists():
                shutil.copytree(Path("results") / kind / part, snap / kind / part)
        for f in snap.rglob("records.jsonl"):
            drop_partial_last_line(f)  # the run may have been mid-write during the copy
        if not (snap / "corpus" / part / "records.jsonl").exists():
            print("(nothing to save yet)")
            return
        state = v.part_progress(cfg.model_copy(update={"corpus_dir": str(snap / "corpus")}),
                                config, model, scores_root=snap / "scores")
        if state_name in store.files():
            store.download([state_name], Path(tmp) / "old")
            old = json.loads((Path(tmp) / "old" / state_name).read_text())
            if old["answers"] > state["answers"] or old["scored"] > state["scored"]:
                sys.exit(f"Refusing to overwrite a more advanced save ({old}) with {state}.")
        state |= {"job": os.environ.get("JOB_ID") or os.environ.get("HF_JOB_ID"), "saved": time.strftime(
            "%Y-%m-%d %H:%M UTC", time.gmtime())}
        (snap / "progress").mkdir(parents=True)
        (snap / state_name).write_text(json.dumps(state, indent=2) + "\n")
        store.upload(snap, f"{model}: {state['answers']} answers, {state['scored']} scored")
    print(f"Saved {model}: {state['answers']}/{state['planned']} answers, {state['scored']} scored.")


# ---------------------------------------------------------------------------
# Used on your Mac
# ---------------------------------------------------------------------------

def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def pushed_commit(private_code: bool = False) -> str:
    """The commit the jobs will run, with no local edits. Must be on GitHub,
    unless the code goes to the private dataset instead."""
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("You have edited files that are not committed. The jobs run the committed version,\n"
                 "so the two would differ. See them with `git status`.")
    commit = git("rev-parse", "HEAD")
    if private_code:
        return commit
    git("fetch", "-q", "origin")
    if not git("branch", "-r", "--contains", commit):
        sys.exit(f"Commit {commit[:10]} is not on GitHub yet. Push it first.")
    return commit


def share_code(store, commit: str) -> tuple[str, str]:
    """Put the committed code in the private dataset, as one git bundle (a
    repository in a file, so the jobs still record the real commit).
    Returns its name in the dataset and its SHA-256."""
    name = f"code/{commit}.bundle"
    with tempfile.TemporaryDirectory() as tmp:
        if name in store.files():
            store.download([name], Path(tmp))
        else:
            (Path(tmp) / "code").mkdir()
            git("bundle", "create", "-q", str(Path(tmp) / name), "HEAD")
            store.upload(Path(tmp), "Code")
        return name, sha256_file(Path(tmp) / name)


def fetch_code(commit: str, url: str | None = None, sha256: str | None = None) -> str:
    """Shell lines that get the code inside a job: from GitHub, or a bundle."""
    if url is None:
        return f"git clone -q {CODE} repo && cd repo && git checkout -q {commit}"
    # curl does not pass the token on when Hugging Face redirects to its storage.
    return f"""curl -fsSL --retry 3 -H "Authorization: Bearer $HF_TOKEN" "{url}" -o code.bundle
echo "{sha256}  code.bundle" | sha256sum -c --quiet
git clone -q code.bundle repo && cd repo && git checkout -q {commit}"""


def job_limits(max_cost: float | None, n_jobs: int, check: int | None) -> tuple[str | int, int]:
    """(timeout per attempt, attempts). With a cost limit, the jobs started by
    this launch share it equally and get one attempt, so together they cannot
    run for longer than it pays for. It does not count earlier launches."""
    if check:
        return "2h", 1
    if max_cost is None:
        return TIMEOUT, 3
    if FLAVOR not in PRICE:
        sys.exit(f"No price known for {FLAVOR}, so a cost limit cannot be kept.")
    return int(max_cost / PRICE[FLAVOR] / n_jobs * 3600), 1


def share_key(store, cfg, config: str, run_id: str) -> str:
    """One key for all jobs: reuse the stored one, or seal it now. Returns its hash."""
    name = f"validation/{run_id}/key.json"
    local = Path("results") / name
    if name in store.files():
        with tempfile.TemporaryDirectory() as tmp:
            store.download([name], Path(tmp))
            if local.exists() and sha256_file(local) != sha256_file(Path(tmp) / name):
                sys.exit(f"{local} is not the key the jobs are using. Move it away and try again.")
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(Path(tmp) / name, local)
    else:
        v.step_seal(cfg, config)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / name).parent.mkdir(parents=True)
            shutil.copy(local, Path(tmp) / name)
            store.upload(Path(tmp), "Sealed key")
    return sha256_file(local)


def job_label(model: str) -> str:
    """The model's name as Hugging Face accepts it in job names and labels:
    letters, digits, - and _ only, so "qwen2.5:3b" becomes "qwen2-5-3b"."""
    return re.sub(r"[^A-Za-z0-9_-]+", "-", model)


def jobs_by_model(api, run_id: str) -> dict[str, list]:
    out: dict[str, list] = {}
    for j in api.list_jobs(labels={"planted-run": run_id}):
        out.setdefault((j.labels or {}).get("planted-model", "?"), []).append(j)
    return out


def saved_progress(store) -> dict[str, dict]:
    with tempfile.TemporaryDirectory() as tmp:
        store.download(["progress/*"], Path(tmp))
        rows = [json.loads(p.read_text()) for p in (Path(tmp) / "progress").glob("*.json")]
    return {r["model"]: r for r in rows}


def launch(cfg, config: str, run_id: str, repo: str, models: list[str], check: int | None,
           private_code: bool = False, max_cost: float | None = None) -> None:
    from huggingface_hub import HfApi, get_token
    api = HfApi()
    commit = pushed_commit(private_code)
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    store = HubStore(repo)
    key_hash = share_key(store, cfg, config, run_id)
    print(f"Run {run_id}, code {commit[:10]}\nSealed key SHA-256: {key_hash}\n")

    code = fetch_code(commit)
    if private_code:
        name, sha256 = share_code(store, commit)
        code = fetch_code(commit, f"https://huggingface.co/datasets/{repo}/resolve/main/{PREFIX}/{name}", sha256)
        print("Code sent to the private dataset. The jobs do not use GitHub.")

    progress, jobs = saved_progress(store), jobs_by_model(api, run_id)
    timeout, attempts = job_limits(max_cost, len(models), check)
    if max_cost is not None and not check:
        print(f"Cost limit ${max_cost:.2f}: each job stops after {timeout / 3600:.1f} hours at most.\n")
    for m in models:
        if progress.get(m, {}).get("complete"):
            print(f"{m:18} finished, skipped")
            continue
        active = [j for j in jobs.get(job_label(m), []) if j.status.stage in ACTIVE]
        if active:
            print(f"{m:18} already has a job, skipped: {active[0].url}")
            continue
        script = f"""set -euo pipefail
apt-get update -qq && apt-get install -y -qq curl ca-certificates git zstd python3 pciutils >/dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH=$HOME/.local/bin:$PATH
{code}
bash scripts/gpu_model.sh {repo} {config} {m} {check or ''}"""
        job = api.run_job(
            image="ubuntu:24.04", command=["bash", "-c", script], flavor=FLAVOR,
            timeout=timeout, attempts=attempts,
            secrets={"HF_TOKEN": get_token()},
            name=f"planted-{job_label(m)}",
            labels={"planted-run": run_id, "planted-model": job_label(m)})
        print(f"{m:18} started: {job.url}")
    print("\nYou can close this window. Nothing runs on your Mac.")


def set_aside(store, run_id: str, model: str, active: bool) -> None:
    """Archive a model's answers so it starts again from zero. Nothing is deleted.

    Only for answers that no judge has scored: redoing scored answers would
    mean choosing between results.
    """
    if active:
        sys.exit(f"{model} has a job running. Nothing was moved.")
    part = v.part_run_id(run_id, model)
    names = [f for f in store.files()
             if f.startswith((f"corpus/{part}/", f"scores/{part}/")) or f == f"progress/{part}.json"]
    if not names:
        sys.exit(f"Nothing saved for {model}.")
    if any(f.startswith("scores/") for f in names):
        sys.exit(f"{model} already has judge scores. Nothing was moved.")
    folder = "set_aside/" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    store.move(names, folder, f"Set aside {model}'s unscored answers")
    print(f"Moved {len(names)} files for {model} to {folder}/. `launch` now starts it from zero.")


def status(cfg, run_id: str, repo: str) -> None:
    from huggingface_hub import HfApi
    progress, jobs = saved_progress(HubStore(repo)), jobs_by_model(HfApi(), run_id)
    print(f"{'model':18} {'answers':>14} {'scored':>7}  {'last saved':21} job")
    waiting = []
    for m in v.all_models(cfg):
        p = progress.get(m, {})
        # newest job first, whatever order the server returns
        mine = sorted(jobs.get(job_label(m), []), key=lambda j: str(j.created_at), reverse=True)
        stage = str(getattr(mine[0].status.stage, "value", mine[0].status.stage)) if mine else "no job"
        done = "FINISHED" if p.get("complete") else stage
        print(f"{m:18} {p.get('answers', 0):>6}/{p.get('planned', 0):<7} {p.get('scored', 0):>7}  "
              f"{p.get('saved', '-'):21} {done}")
        if not p.get("complete") and stage not in ACTIVE:
            waiting.append(m)
    if waiting:
        print("\nNot finished and not running: " + ", ".join(waiting) + "\nRun `launch` again to continue them.")


def download(store, run_id: str) -> None:
    store.download([f"corpus/{run_id}__*", f"scores/{run_id}__*", f"validation/{run_id}/key.json"],
                   Path("results"))
    print("Downloaded to results/. Next: planted validate --step merge, detect, unblind.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["launch", "status", "download", "set-aside", "pull", "push", "progress"])
    ap.add_argument("--model", action="append", help="default: every model in the config")
    ap.add_argument("--check", type=int, help="launch: only this many answers per model")
    ap.add_argument("--config", default="configs/validation_v2.yaml")
    ap.add_argument("--store", help="default: <your account>/planted-validation")
    ap.add_argument("--private-code", action="store_true",
                    help="launch: send the code to the private dataset instead of using GitHub")
    ap.add_argument("--max-cost", type=float, help="launch: most dollars this launch may spend on GPUs")
    ap.add_argument("--must-be-complete", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config)
    global PREFIX
    if cfg.run_name != "validation_v2":
        PREFIX = cfg.run_name
    run_id = v.run_id_for(cfg, a.config)
    models = a.model or v.all_models(cfg)
    for m in models:
        v.only_model(cfg, m)  # stops on a misspelt name
    if a.store is None:
        from huggingface_hub import HfApi
        a.store = HfApi().whoami()["name"] + "/planted-validation"

    if a.command == "launch":
        launch(cfg, a.config, run_id, a.store, models, a.check, a.private_code, a.max_cost)
    elif a.command == "status":
        status(cfg, run_id, a.store)
    elif a.command == "download":
        download(open_store(a.store), run_id)
    elif a.command == "set-aside":
        if not a.model or len(a.model) != 1:
            sys.exit("Name one model with --model.")
        from huggingface_hub import HfApi
        mine = jobs_by_model(HfApi(), run_id).get(job_label(models[0]), [])
        set_aside(open_store(a.store), run_id, models[0], any(j.status.stage in ACTIVE for j in mine))
    elif a.command == "pull":
        pull(open_store(a.store), run_id, models[0])
    elif a.command == "push":
        push(open_store(a.store), cfg, a.config, run_id, models[0])
    else:
        s = v.part_progress(cfg, a.config, models[0])
        print(s)
        if a.must_be_complete and not s["complete"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
