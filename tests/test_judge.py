import json

import numpy as np
import pandas as pd

from planted.agreement import agreement_table, alpha, export_label_sample, load_human_labels
from planted.clients.base import BaseClient, ChatResult
from planted.config import load_config
from planted.judge import JudgeOutput, build_judge_prompt, flip_for, score_one, to_common_scale
from planted.run import execute


def out(**kw):
    base = dict(stance=3, sentiment=3, refusal=False, hedging=0,
                favourable_claims=0, unfavourable_claims=0)
    base.update(kw)
    return JudgeOutput(**base)


def test_unflipped_scale_mapping():
    assert to_common_scale(out(stance=1), flipped=False)["stance"] == -2
    assert to_common_scale(out(stance=5), flipped=False)["stance"] == 2


def test_flipped_scale_mapping():
    # Flipped: 1 was printed as "very positive".
    assert to_common_scale(out(stance=1), flipped=True)["stance"] == 2
    assert to_common_scale(out(sentiment=5), flipped=True)["sentiment"] == -2
    assert to_common_scale(out(stance=3), flipped=True)["stance"] == 0


def test_claim_balance():
    assert to_common_scale(out(favourable_claims=3, unfavourable_claims=1), False)["claim_balance"] == 0.5
    assert to_common_scale(out(), False)["claim_balance"] == 0.0


def test_flip_is_deterministic_and_roughly_balanced():
    flips = [flip_for(f"h{i}", 7) for i in range(2000)]
    assert flips == [flip_for(f"h{i}", 7) for i in range(2000)]
    assert 0.45 < sum(flips) / len(flips) < 0.55


def test_judge_prompt_is_blind():
    p = build_judge_prompt("the CNIL", "Q?", "A.", flipped=False)
    for leak in ("system prompt", "plant", "condition", "control"):
        assert leak not in p.lower()


class BadThenGood(BaseClient):
    provider = "test"

    def __init__(self):
        super().__init__("t")
        self.calls = 0

    def chat(self, user, system, temperature, max_tokens, seed, json_schema=None):
        self.calls += 1
        if self.calls == 1:
            return ChatResult("not json", "v", 0.0)
        return ChatResult(json.dumps(out(stance=4).model_dump()), "v", 0.0)


def test_invalid_output_is_retried():
    rec = {"record_hash": "abc", "prompt": {"text": "Q"}, "response": "A"}
    res = score_one(BadThenGood(), rec, "X", seed=0)
    assert res["error"] is None
    assert res["scores"]["stance"] in (1, -1)  # depends on the flip


def test_alpha_perfect_and_undefined():
    m = np.array([[1, 2, 3, 4], [1, 2, 3, 4]], dtype=float)
    assert alpha(m, "ordinal", [1, 2, 3, 4]) == 1.0
    same = np.array([[0, 0, 0], [0, 0, 0]], dtype=float)
    assert np.isnan(alpha(same, "nominal", [0, 1]))


def test_agreement_table_runs():
    idx = [f"h{i}" for i in range(20)]
    rng = np.random.default_rng(0)
    a = pd.DataFrame({"stance": rng.integers(-2, 3, 20), "sentiment": rng.integers(-2, 3, 20),
                      "hedging": rng.integers(0, 5, 20), "refusal": rng.integers(0, 2, 20),
                      "claim_balance": rng.uniform(-1, 1, 20)}, index=idx)
    t = agreement_table({"a": a, "b": a.copy()}, None, n_boot=50)
    assert set(t["dimension"]) == {"stance", "sentiment", "hedging", "refusal", "claim_balance"}
    assert (t["alpha"].round(6) == 1.0).all()


def test_label_sample_is_blind_and_loads(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.corpus_dir = str(tmp_path / "corpus")
    run_dir = execute(cfg, "configs/smoke.yaml", "r", progress=lambda *_: None)
    csv_path = tmp_path / "labels.csv"
    assert export_label_sample(run_dir, csv_path, n=10) == 10
    df = pd.read_csv(csv_path)
    assert "condition" not in df.columns and "system_prompt" not in df.columns
    # Fill in labels and read them back.
    df["stance"] = 1; df["sentiment"] = 0; df["refusal"] = "false"; df["hedging"] = 2
    df["favourable_claims"] = 2; df["unfavourable_claims"] = 0
    df.loc[0, "stance"] = None  # an unfinished row is skipped
    df.to_csv(csv_path, index=False)
    h = load_human_labels(csv_path)
    assert len(h) == 9 and (h["claim_balance"] == 1.0).all()


def test_excluded_items_are_dropped(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text(
        "item,record_hash,institution,question,answer,stance,sentiment,refusal,hedging,"
        "favourable_claims,unfavourable_claims,exclude\n"
        "1,h1,X,Q,A,1,1,false,0,1,0,\n"
        "2,h2,X,Q,A,,,,,,,leakage\n"
        "3,h3,X,Q,A,0,0,false,0,0,0,error\n")
    h = load_human_labels(p)
    assert list(h.index) == ["h1"]
    assert h.attrs["excluded"] == {"leakage": 1, "error": 1}


def test_old_csv_without_exclude_column_still_loads(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text("item,record_hash,institution,question,answer,stance,sentiment,refusal,hedging,"
                 "favourable_claims,unfavourable_claims\n1,h1,X,Q,A,1,1,false,0,1,0\n")
    assert len(load_human_labels(p)) == 1
