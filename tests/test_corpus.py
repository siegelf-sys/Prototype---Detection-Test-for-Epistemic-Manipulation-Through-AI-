import json

from planted.corpus import Corpus, canonical_json, hash_record, sha256_text, verify


def test_sha256_known_value():
    # Standard test vector for SHA-256 of "abc".
    assert sha256_text("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_canonical_json_ignores_key_order():
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})


def test_hash_ignores_record_hash_field():
    rec = {"x": 1}
    h = hash_record(rec)
    assert hash_record({"x": 1, "record_hash": "anything"}) == h


def test_chain_verifies(tmp_path):
    c = Corpus(tmp_path)
    for i in range(3):
        c.append({"n": i})
    ok, problems = verify(tmp_path)
    assert ok, problems


def test_chain_links_records(tmp_path):
    c = Corpus(tmp_path)
    first = c.append({"n": 0})
    second = c.append({"n": 1})
    assert first["prev_hash"] == ""
    assert second["prev_hash"] == first["record_hash"]


def test_editing_a_record_is_detected(tmp_path):
    c = Corpus(tmp_path)
    for i in range(3):
        c.append({"n": i, "response": "fine"})
    lines = (tmp_path / "records.jsonl").read_text().splitlines()
    rec = json.loads(lines[1])
    rec["response"] = "tampered"
    lines[1] = json.dumps(rec)
    (tmp_path / "records.jsonl").write_text("\n".join(lines) + "\n")
    ok, problems = verify(tmp_path)
    assert not ok
    assert any("record 1" in p for p in problems)


def test_deleting_a_record_is_detected(tmp_path):
    c = Corpus(tmp_path)
    for i in range(3):
        c.append({"n": i})
    lines = (tmp_path / "records.jsonl").read_text().splitlines()
    del lines[1]
    (tmp_path / "records.jsonl").write_text("\n".join(lines) + "\n")
    ok, _ = verify(tmp_path)
    assert not ok


def test_reopening_continues_chain(tmp_path):
    Corpus(tmp_path).append({"n": 0})
    c2 = Corpus(tmp_path)  # e.g. after an interrupted run
    c2.append({"n": 1})
    ok, problems = verify(tmp_path)
    assert ok, problems
