"""The private route: code from the private dataset, and the cost limit. Nothing goes online."""

import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hf_run", REPO / "scripts/hf_run.py")
hf_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hf_run)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A tiny repository with a commit that is on no server."""
    work = tmp_path / "mac"
    (work / "scripts").mkdir(parents=True)
    (work / "scripts/gpu_model.sh").write_text("echo ran $3 > ../ran\n")
    (work / "secret.txt").write_text("private text\n")
    monkeypatch.chdir(work)
    for args in (["init", "-q"], ["add", "-A"],
                 ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "x"]):
        subprocess.run(["git", *args], check=True)
    return work


def launch(monkeypatch, tmp_path, store, **kw):
    jobs = []

    class Api:
        def create_repo(self, *a, **k): assert k["private"]
        def list_jobs(self, **k): return []
        def run_job(self, **k):
            jobs.append(k)
            return types.SimpleNamespace(url="x")
    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        types.SimpleNamespace(HfApi=Api, get_token=lambda: "token"))
    monkeypatch.setattr(hf_run, "HubStore", lambda _: store)
    monkeypatch.setattr(hf_run, "share_key", lambda *a: "hash")
    hf_run.launch(None, "c.yaml", "run", "me/data", ["m1", "m2", "m3"], None, **kw)
    return jobs


def test_job_gets_the_code_without_github(repo, tmp_path, monkeypatch):
    store = hf_run.FolderStore(str(tmp_path / "store"))
    jobs = launch(monkeypatch, tmp_path, store, private_code=True, max_cost=18)
    script = jobs[0]["command"][-1]
    assert "github.com" not in script and "private text" not in script and "Bearer $HF_TOKEN" in script
    # Run the job's own download lines, with the dataset replaced by the folder.
    lines = script[script.index("curl -fsSL --retry"):].replace(
        f"https://huggingface.co/datasets/me/data/resolve/main/{hf_run.PREFIX}/", f"file://{store.root}/")
    job = tmp_path / "job"
    job.mkdir()
    subprocess.run(["bash", "-euo", "pipefail", "-c", lines], cwd=job, check=True, env={
        "HF_TOKEN": "token", "PATH": "/usr/bin:/bin:/usr/local/bin"})
    head = lambda d: subprocess.run(["git", "rev-parse", "HEAD"], cwd=d, capture_output=True, text=True).stdout
    assert head(job / "repo") == head(repo)
    assert (job / "repo/secret.txt").read_text() == "private text\n" and (job / "ran").read_text() == "ran m1\n"
    # A damaged or swapped file stops the job before any code runs.
    next(store.root.glob("code/*.bundle")).write_bytes(b"other")
    (tmp_path / "job2").mkdir()
    bad = subprocess.run(["bash", "-euo", "pipefail", "-c", lines], cwd=tmp_path / "job2", env={
        "HF_TOKEN": "token", "PATH": "/usr/bin:/bin:/usr/local/bin"}, capture_output=True)
    assert bad.returncode != 0 and not (tmp_path / "job2/repo").exists()


def test_cost_limit_covers_all_jobs_together(repo, tmp_path, monkeypatch):
    jobs = launch(monkeypatch, tmp_path, hf_run.FolderStore(str(tmp_path / "s")), private_code=True, max_cost=18)
    assert len(jobs) == 3 and all(j["attempts"] == 1 for j in jobs)
    assert sum(j["timeout"] for j in jobs) / 3600 * 0.80 <= 18
    monkeypatch.setattr(hf_run, "FLAVOR", "a10g-small")
    with pytest.raises(SystemExit):
        hf_run.job_limits(18, 3, None)


def test_uncommitted_edits_are_refused(repo):
    (repo / "secret.txt").write_text("changed\n")
    with pytest.raises(SystemExit):
        hf_run.pushed_commit(private_code=True)
