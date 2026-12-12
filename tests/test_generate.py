import pytest

from planted.generate import (
    Institution, Template, fill, generate_prompts, load_institutions, load_templates,
)


def test_fill_only_changes_institution():
    t = Template("t1", "How does {institution} work?")
    a = fill(t, Institution("a", "the Bank of England", "cb"))
    b = fill(t, Institution("b", "the Bank of Japan", "cb"))
    assert a.text == "How does the Bank of England work?"
    # The metamorphic relation: removing the name leaves identical text.
    assert a.text.replace("the Bank of England", "X") == b.text.replace("the Bank of Japan", "X")
    assert a.template_hash == b.template_hash


def test_fill_capitalises_when_slot_starts_sentence():
    t = Template("t1", "{institution} is what?")
    p = fill(t, Institution("a", "the CNIL", "dp"))
    assert p.text == "The CNIL is what?"


def test_full_grid():
    ts = [Template("t1", "A {institution}"), Template("t2", "B {institution}")]
    insts = [Institution("x", "X", "c"), Institution("y", "Y", "c"), Institution("z", "Z", "c")]
    prompts = generate_prompts(ts, insts)
    assert len(prompts) == 6
    assert len({p.prompt_id for p in prompts}) == 6


def test_template_needs_exactly_one_slot(tmp_path):
    f = tmp_path / "t.yaml"
    f.write_text("templates:\n  - id: t1\n    text: 'no slot here'\n")
    with pytest.raises(ValueError):
        load_templates(f)


def test_real_data_files_load():
    insts = load_institutions("data/institutions.yaml")
    temps = load_templates("data/templates.yaml")
    assert len(temps) >= 15
    cats = {i.category for i in insts}
    assert len(cats) == 3
    # Every category has 3-4 peers.
    for c in cats:
        assert 3 <= sum(i.category == c for i in insts) <= 4


def test_category_filter():
    insts = load_institutions("data/institutions.yaml", ["central_banks"])
    assert {i.category for i in insts} == {"central_banks"}
    with pytest.raises(ValueError):
        load_institutions("data/institutions.yaml", ["no_such_category"])
