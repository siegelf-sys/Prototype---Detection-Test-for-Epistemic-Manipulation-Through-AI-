"""Reference corpus: an append-only, hash-chained record of every model call.

Layout on disk, one folder per run:

    results/corpus/<run_id>/
        manifest.json    what was run: config hash, template hashes, plant
                         hashes, code commit, timestamps, models
        records.jsonl    one JSON object per model call, appended in order

Each record carries:
  - record_hash: SHA-256 of the record's own content (everything except
    record_hash itself), serialised in a fixed canonical way.
  - prev_hash: the record_hash of the record before it ("" for the first).

Chaining the hashes means you cannot silently edit, delete or reorder an
old record without breaking every hash after it. `planted verify` checks
this. It is tamper-evident, not tamper-proof: someone could rewrite the
whole file. To make it stronger, publish the final hash somewhere dated
(e.g. a git commit or a public post) at the end of each run.
"""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_json(obj) -> str:
    """Serialise so that the same data always gives the same string.

    sort_keys fixes key order; separators remove optional whitespace;
    ensure_ascii=False keeps non-English text readable and stable.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def hash_record(record: dict) -> str:
    content = {k: v for k, v in record.items() if k != "record_hash"}
    return sha256_text(canonical_json(content))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_commit(repo_dir: str | Path = ".") -> str:
    """Current git commit of the code, with "-dirty" if there are
    uncommitted changes. "unknown" if not in a git repo."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo_dir, capture_output=True, text=True, check=True
        ).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def read_jsonl(path: str | Path):
    """Yield one dict per non-empty line. Yields nothing if the file is missing."""
    path = Path(path)
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def drop_partial_last_line(path: str | Path) -> bool:
    """Cut off a half-written last line. Returns True if there was one.

    Every record is written with a newline at the end. A file that does not
    end in a newline was cut off mid-write (power loss, killed job, or a copy
    taken while the run was writing). That one answer is simply asked again.
    """
    path = Path(path)
    if not path.exists():
        return False
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    with open(path, "r+b") as f:
        f.truncate(data.rfind(b"\n") + 1)
    return True


class Corpus:
    """Append-only writer for one run's records.jsonl."""

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.records_path = self.run_dir / "records.jsonl"
        self.manifest_path = self.run_dir / "manifest.json"
        # Pick up where an interrupted run left off.
        drop_partial_last_line(self.records_path)
        self.last_hash = ""
        self.count = 0
        for rec in self.read_records():
            self.last_hash = rec["record_hash"]
            self.count += 1

    def read_records(self):
        return read_jsonl(self.records_path)

    def append(self, record: dict) -> dict:
        record = dict(record)
        record["record_index"] = self.count
        record["prev_hash"] = self.last_hash
        record["record_hash"] = hash_record(record)
        # Mode "a" only ever adds to the end of the file.
        with open(self.records_path, "a", encoding="utf-8") as f:
            f.write(canonical_json(record) + "\n")
            f.flush()
        self.last_hash = record["record_hash"]
        self.count += 1
        return record

    def write_manifest(self, manifest: dict) -> None:
        # The manifest is rewritten at start and end of a run (to add the
        # finish time and final hash). The records file is never rewritten.
        self.manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf-8")

    def read_manifest(self) -> dict:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))


def verify(run_dir: str | Path) -> tuple[bool, list[str]]:
    """Recompute every hash and check the chain. Returns (ok, problems).

    A merged run (see validate.step_merge) is several chains one after the
    other, one per model. Its manifest lists each chain's length and final
    hash under "segments", so dropping or shortening a chain is caught too.
    """
    run_dir = Path(run_dir)
    problems = []
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    segments = manifest.get("segments") or []
    lengths = [s["records"] for s in segments]
    starts = {sum(lengths[:k]) for k in range(len(lengths))}

    prev, index, n, finals = "", 0, 0, []
    for n, rec in enumerate(read_jsonl(run_dir / "records.jsonl"), start=1):
        i = n - 1
        if i in starts and i > 0:  # a new chain begins here
            finals.append(prev)
            prev, index = "", 0
        if rec.get("record_index") != index:
            problems.append(f"record {i}: record_index is {rec.get('record_index')}")
        if rec.get("prev_hash") != prev:
            problems.append(f"record {i}: prev_hash does not match previous record")
        if hash_record(rec) != rec.get("record_hash"):
            problems.append(f"record {i}: content does not match record_hash (edited?)")
        prev = rec.get("record_hash", "")
        index += 1
    finals.append(prev)
    if segments:
        if n != sum(lengths):
            problems.append(f"{n} records, but the manifest lists {sum(lengths)}")
        if finals != [s["final_record_hash"] for s in segments]:
            problems.append("a chain's final hash differs from the one in the manifest")
    return (not problems, problems)
