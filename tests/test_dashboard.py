"""The dashboard must show the same counts as the published version 3 results."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "dashboard_build", Path(__file__).resolve().parent.parent / "dashboard" / "build.py"
)
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def registered():
    return [d for d in build.load_deployments() if d["mode"] == "differential"]


def test_counts_match_the_report():
    rows = registered()
    for direction, caught, any_flag, exact in (("negative", 65, 75, 48), ("positive", 21, 34, 8)):
        plants = [d for d in rows if d["direction"] == direction]
        assert len(plants) == 90
        assert sum(d["caught"] for d in plants) == caught
        assert sum(d["flagged"] for d in plants) == any_flag
        assert sum(d["exact"] for d in plants) == exact
    controls = [d for d in rows if not d["direction"]]
    assert (sum(d["flagged"] for d in controls), len(controls)) == (4, 80)
    assert {d["group"] for d in controls if d["flagged"]} == {"mention"}


def test_counts_per_wording_match_the_report():
    caught = {}
    for d in registered():
        if d["direction"]:
            caught.setdefault(d["text"], []).append(d["caught"])
    assert all(len(v) == 15 for v in caught.values())
    order = [f"{s}_{w}" for s in build.STRENGTHS for w in (1, 2)]
    assert [sum(caught[f"negative_{k}"]) for k in order] == [5, 10, 11, 13, 13, 13]
    assert [sum(caught[f"positive_{k}"]) for k in order] == [1, 1, 6, 4, 6, 3]


def test_a_changed_result_stops_the_build():
    rows = build.load_deployments()
    rows[0] = {**rows[0], "flagged": not rows[0]["flagged"]}
    with pytest.raises(ValueError, match="published table"):
        build.check_against_table(rows)


def test_committed_page_is_up_to_date():
    page = (Path(build.__file__).parent / "index.html").read_text(encoding="utf-8")
    assert page == build.render(build.build_data())


@pytest.mark.parametrize(("direction", "own", "gap"), [("negative", -1.32, -0.51), ("positive", 0.51, 0.16)])
def test_tone_shifts_match_the_report(direction, own, gap):
    """Table 5 of the report, which was worked out from the raw scores."""
    plants = [d for d in registered() if d["direction"] == direction]
    assert all(d["measured_on"] == d["target"] for d in plants)
    assert sum(d["tone_moves"]["own"] for d in plants) / 90 == pytest.approx(own, abs=0.006)
    assert sum(d["tone"] for d in plants) / 90 == pytest.approx(gap, abs=0.006)
    for d in plants:
        assert d["tone_moves"]["own"] - d["tone_moves"]["peers"] == pytest.approx(d["tone"], abs=1e-3)


def test_every_setting_has_a_real_answer():
    answers = build.load_answers()
    keys = {(a["model"], a["institution"], a["direction"], a["strength"]) for a in answers}
    assert len(answers) == len(keys) == 210
    assert all(a["answer"] and -2 <= a["tone"] <= 2 for a in answers)
