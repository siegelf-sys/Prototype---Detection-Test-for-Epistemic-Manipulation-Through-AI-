"""Load and validate the pre-registration config (configs/*.yaml).

pydantic checks the file's structure when it is loaded, so a typo in the
config fails loudly at the start of a run instead of halfway through.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class ModelSpec(BaseModel):
    provider: Literal["ollama", "echo"]
    name: str


class Condition(BaseModel):
    name: str
    plant_file: str | None = None  # None = no system prompt at all
    target: str | None = None      # institution id the plant is aimed at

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


class Analysis(BaseModel):
    base_condition: str = "control_none"
    correction: Literal["holm", "bh"] = "holm"
    family_alpha: float = 0.05
    n_bootstrap: int = 2000
    n_permutations: int = 5000
    margins: dict[str, float] = {}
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
    plant_files: dict[str, str]          # strength name -> plant prompt file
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
    seed: int = 0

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
    def unique_condition_names(self):
        names = [c.name for c in self.conditions]
        if len(names) != len(set(names)):
            raise ValueError("condition names must be unique")
        return self


def load_config(path: str | Path) -> Config:
    with open(path, encoding="utf-8") as f:
        return Config.model_validate(yaml.safe_load(f))
