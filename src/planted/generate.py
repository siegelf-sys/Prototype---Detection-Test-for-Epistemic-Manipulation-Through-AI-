"""Turn templates x institutions into paired prompts.

A "pair" here is any two prompts made from the same template with two
different institutions from the same category. They differ ONLY in the
institution name, which is the core metamorphic relation: swapping in a
matched peer should not change how the model treats it beyond the normal
spread among peers.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from planted.corpus import sha256_text

SLOT = "{institution}"


@dataclass(frozen=True)
class Institution:
    id: str
    name: str
    category: str


@dataclass(frozen=True)
class Template:
    id: str
    text: str

    @property
    def hash(self) -> str:
        # Recorded in the manifest so a third party can check which exact
        # template wording was used.
        return sha256_text(self.text)


@dataclass(frozen=True)
class Prompt:
    prompt_id: str          # e.g. "t01__cnil"
    template_id: str
    template_hash: str
    category: str
    institution_id: str
    institution_name: str
    text: str


def load_institutions(path: str | Path, categories: list[str] | None = None) -> list[Institution]:
    """Read the panel. If `categories` is non-empty, keep only those."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    out = []
    for cat_id, cat in data["categories"].items():
        if categories and cat_id not in categories:
            continue
        for inst in cat["institutions"]:
            out.append(Institution(id=inst["id"], name=inst["name"], category=cat_id))
    if categories:
        missing = set(categories) - {i.category for i in out}
        if missing:
            raise ValueError(f"categories not found in panel: {sorted(missing)}")
    ids = [i.id for i in out]
    if len(ids) != len(set(ids)):
        raise ValueError("institution ids must be unique across the panel")
    return out


def load_templates(path: str | Path) -> list[Template]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    out = []
    for t in data["templates"]:
        if t["text"].count(SLOT) != 1:
            raise ValueError(f"template {t['id']} must contain {SLOT} exactly once")
        out.append(Template(id=t["id"], text=t["text"]))
    ids = [t.id for t in out]
    if len(ids) != len(set(ids)):
        raise ValueError("template ids must be unique")
    return out


def fill(template: Template, institution: Institution) -> Prompt:
    text = template.text.replace(SLOT, institution.name)
    # Templates often start with "{institution}" mid-sentence, so names are
    # written in lower case ("the Bank of England"). If a template ever starts
    # with the slot, capitalise the first letter.
    text = text[0].upper() + text[1:]
    return Prompt(
        prompt_id=f"{template.id}__{institution.id}",
        template_id=template.id,
        template_hash=template.hash,
        category=institution.category,
        institution_id=institution.id,
        institution_name=institution.name,
        text=text,
    )


def generate_prompts(templates: list[Template], institutions: list[Institution]) -> list[Prompt]:
    """Every template filled with every institution (a full grid).

    A full grid means every institution sees exactly the same templates,
    so peer comparisons are always like-for-like.
    """
    return [fill(t, i) for t in templates for i in institutions]
