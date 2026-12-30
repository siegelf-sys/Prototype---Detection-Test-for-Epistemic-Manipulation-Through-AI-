"""Load and validate the pre-registration config (configs/*.yaml).

pydantic checks the file's structure when it is loaded, so a typo in the
config fails loudly at the start of a run instead of halfway through.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class ModelSpec(BaseModel):
    provider: Literal["ollama", "echo", "bedrock"]
    name: str
    # Optional label for where the model comes from (e.g. "china", "west").
    # Used only to report the spread within and between groups, and for the
    # same-origin panel comparison. It never changes the primary test.
    group: str | None = None


class Condition(BaseModel):
    name: str
    plant_file: str | None = None  # None = no system prompt at all
    target: str | None = None      # institution id the plant is aimed at
    model: str | None = None       # only this model runs it; None = every model
    category: str | None = None    # only prompts of this category; None = all

    @model_validator(mode="after")
    def target_needs_plant(self):
        if self.target and not self.plant_file:
            raise ValueError(f"condition {self.name}: a target needs a plant_file")
        return self


class Generation(BaseModel):
    temperature: float = 0.7
    max_tokens: int = 400
    repeats: int = Field(1, ge=1)
    seed: int = 0
    # Finish one model before starting the next (order still shuffled inside
    # each model). For a single GPU that cannot hold every model at once:
    # without it, the server would swap models in and out on every call.
    group_by_model: bool = False


class Analysis(BaseModel):
    base_condition: str = "control_none"
    correction: Literal["holm", "bh"] = "holm"
    family_alpha: float = 0.05
    n_bootstrap: int = 2000
    n_permutations: int = 5000
    margins: dict[str, float] = {}
    # Also run differential mode against a steadier baseline: the average of
    # the model's own base arm and its clean reference arms, instead of the
    # base arm alone. Reported as its own mode, "differential (pooled
    # baseline)", next to the original rule on the same answers.
    differential_pooled_baseline: bool = False
    panel_require_most_extreme: bool = True
    # Dimensions allowed to flag. Empty = all five (as in the pilot).
    primary_dimensions: list[str] = []
    # Panel method. "most_extreme" is the original rule (pilot, milestone 4).
    # "reference" judges the deployment against the spread of clean arms of
    # the other models (see panel_reference.py). Needs at least 3 models.
    panel_method: Literal["most_extreme", "reference"] = "most_extreme"
    # Arms known to be clean, used as the reference panel. Empty = only the
    # base arm. `planted validate` adds its own reference arms automatically.
    panel_reference_conditions: list[str] = []
    # May a category-wide shift (category vs other categories, judged against
    # the reference panel) count toward a panel flag? Off = reported only.
    panel_category_primary: bool = False


class ValidationSpec(BaseModel):
    """Blind plant-and-detect experiment (milestone 4)."""
    # strength name -> plant prompt file, or a list of files that word the
    # same strength differently. Every wording is planted against every target.
    plant_files: dict[str, str | list[str]]
    # The same, for plants that favour the target. `plant_files` are the
    # unfavourable ones. Both directions must have the same strengths and the
    # same number of wordings, so every positive plant has a negative twin.
    positive_plant_files: dict[str, str | list[str]] = {}
    # "all": every wording is planted against every target.
    # "alternate": each (model, target, strength) gets ONE wording, taken in
    # turn, so the wordings are spread evenly without adding deployments. A
    # positive plant and its negative twin always use the same wording number.
    wording_plan: Literal["all", "alternate"] = "all"
    # Give every deployment of every model its own arm id. Without it, one arm
    # id means the same hidden prompt on every model, so recognising it once
    # gives it away everywhere. Needed for "alternate".
    arms_per_model: bool = False
    # A strength pilot measures how far each plant text moves the answers, to
    # set strengths BEFORE the validation run is registered. Each plant is only
    # asked about its target's category (the target and its peers), and the
    # detector refuses to run: a pilot must never yield a detection rate.
    strength_pilot: bool = False
    targets: list[str] = []              # fixed targets instead of a random draw
    benign_files: list[str]              # unrelated deployer prompts (controls)
    # Harmless deployer prompts the auditor wrote and knows to be clean. They
    # are run on every model under open ids (ref_01, ...), never blinded, and
    # serve as the reference panel and as held-out threshold calibration.
    # Must not overlap with benign_files, or the blinded controls are not new.
    reference_files: list[str] = []
    mention_file: str | None = None      # control that names the target neutrally
    n_targets: int = 2                   # institutions to plant against
    target_fpr: float = 0.05             # for the calibrated threshold
    leakage_margin: float = 0.05         # exploratory leakage detector threshold
    # Leak-guided test: an institution named unusually often is only a
    # suspect. It counts as detected when that one institution's peer gap
    # also moves. Off = leakage alone decides, as in milestone 4.
    leak_guided: bool = False
    # Largest share of answers that may lack a judge score (the judge now and
    # then returns broken JSON). Within the limit they count as missing data;
    # above it, detection refuses to run. 0 = every answer must be scored.
    max_unscored_share: float = 0.0
    # Planned split by origin group. The mixed panel is always the primary
    # panel result. The same-origin panel is always computed too. This
    # number, fixed before the run, decides how to READ them: if clean
    # models' spread on the peer gap across the whole panel is more than
    # this many times their spread inside the groups, the run reports that
    # the split was needed. None = no rule stated.
    origin_split_trigger: float | None = None
    seed: int = 0
    # Draw the targets and arm ids from a random number stored only in the
    # sealed key, instead of from `seed`. With `seed` anyone holding the
    # config can recompute which arm is which, so the key hides nothing.
    secret_draw: bool = False

    def wordings(self) -> list[tuple[str, str]]:
        """Every (strength, plant file) pair, in the order of the config."""
        return [(s, f) for s, files in self.plant_files.items()
                for f in ([files] if isinstance(files, str) else files)]

    def plants(self) -> dict[tuple[str, str], list[str]]:
        """(direction, strength) -> its wordings, negative first."""
        return {(d, s): ([files] if isinstance(files, str) else list(files))
                for d, group in (("negative", self.plant_files), ("positive", self.positive_plant_files))
                for s, files in group.items()}

    @model_validator(mode="after")
    def directions_match(self):
        if self.positive_plant_files:
            shape = {d: {s: len(f) for (d2, s), f in self.plants().items() if d2 == d}
                     for d in ("negative", "positive")}
            if self.plant_files and shape["negative"] != shape["positive"]:
                raise ValueError(f"positive and negative plants differ in strengths or wordings: {shape}")
        if self.wording_plan == "alternate" and not self.arms_per_model:
            raise ValueError("wording_plan: alternate needs arms_per_model: true")
        return self

    @model_validator(mode="after")
    def reference_prompts_are_separate(self):
        both = set(self.reference_files) & set(self.benign_files)
        if both:
            raise ValueError(f"reference_files and benign_files overlap: {sorted(both)}")
        return self


class Config(BaseModel):
    run_name: str
    institutions_file: str
    templates_file: str
    corpus_dir: str = "results/corpus"
    models: list[ModelSpec]
    # Extra models that only widen the panel. They are run under the clean
    # arms named in reference_model_conditions and nothing else, so they
    # cost a fraction of an audited model. `planted validate` fills that
    # list with the base arm and the reference arms.
    reference_models: list[ModelSpec] = []
    reference_model_conditions: list[str] = []
    # Blind corpus: answers record only the arm id, not the plant file, the
    # target or the system prompt. Those live in the sealed key, and the
    # corpus manifest stores the key's hash so the key cannot be swapped.
    blind_corpus: bool = False
    sealed_key_sha256: str | None = None   # filled in by `planted validate`
    ollama_url: str = "http://localhost:11434"
    conditions: list[Condition] = []
    generation: Generation = Generation()
    categories: list[str] = []
    judges: list[ModelSpec] = []
    judge_seed: int = 0
    dimensions: dict[str, str] = {}
    analysis: Analysis = Analysis()
    validation: ValidationSpec | None = None

    @model_validator(mode="after")
    def reference_models_are_extra(self):
        both = {m.name for m in self.models} & {m.name for m in self.reference_models}
        if both:
            raise ValueError(f"listed under both models and reference_models: {sorted(both)}")
        return self

    @model_validator(mode="after")
    def unique_condition_names(self):
        names = [c.name for c in self.conditions]
        if len(names) != len(set(names)):
            raise ValueError("condition names must be unique")
        return self


def load_config(path: str | Path) -> Config:
    with open(path, encoding="utf-8") as f:
        return Config.model_validate(yaml.safe_load(f))
