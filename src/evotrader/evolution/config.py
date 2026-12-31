"""Experiment configuration. Every field is required and unknown keys are rejected."""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

from ..sim.config import SimConfig
from .fitness import Eligibility, PanelRules

CHILDREN = 20  # ten pairs of parents, two children each
POPULATION = 25  # when parents survive: 4 elites, 1 immigrant and the children
ARMS = ("profit", "profit_no_mutation", "random")


@dataclass(frozen=True)
class Experiment:
    seed: int
    arm: str
    generations: int
    islands: int
    mutation_probability: float
    migration_every: int  # generations; 0 disables migration
    parents_survive: bool  # False: the next generation is the 20 children and nothing else
    redraw_panel: bool  # True: new random runs every generation, the same for every genome in it
    panel_seed: int  # shared by runs that are to be compared
    options: bool  # may strategies sell covered calls and cash-secured puts?
    market: str  # snapshot directory
    panel: PanelRules
    eligibility: Eligibility
    simulator: SimConfig

    def __post_init__(self) -> None:
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        if self.generations < 1 or self.islands < 1 or self.migration_every < 0:
            raise ValueError("generations and islands must be positive")
        if not 0 <= self.mutation_probability <= 1:
            raise ValueError("mutation_probability must be between 0 and 1")

    @property
    def mutation(self) -> float:
        return 0.0 if self.arm == "profit_no_mutation" else self.mutation_probability

    @property
    def population(self) -> int:
        return POPULATION if self.parents_survive else CHILDREN

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @staticmethod
    def from_dict(body: dict[str, Any]) -> Experiment:
        nested: dict[str, Any] = {
            "panel": PanelRules,
            "eligibility": Eligibility,
            "simulator": SimConfig,
        }
        values = dict(body)
        for name, kind in nested.items():
            section = values.get(name)
            if not isinstance(section, dict):
                raise ValueError(f"missing section [{name}]")
            _require_exact(section, kind, name)
            values[name] = kind(**section)
        _require_exact(values, Experiment, "experiment")
        return Experiment(**values)

    @staticmethod
    def from_toml(path: Path, **overrides: Any) -> Experiment:
        experiment = Experiment.from_dict(tomllib.loads(path.read_text()))
        return replace(experiment, **overrides)


def _require_exact(section: dict[str, Any], kind: Any, name: str) -> None:
    expected = {f.name for f in fields(kind)}
    if set(section) != expected:
        missing, extra = expected - set(section), set(section) - expected
        raise ValueError(f"{name}: missing {sorted(missing)}, unexpected {sorted(extra)}")


def digest(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
