"""Load and validate the common settings for an experiment."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    """Small set of settings shared by future experiment modules."""

    name: str
    seed: int = 42
    batch_size: int = 16

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer between 0 and 2**32 - 1")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

    @classmethod
    def from_json(cls, path: Path) -> "ExperimentConfig":
        """Read a JSON object from a file and validate its fields."""
        with path.open(encoding="utf-8") as file:
            values = json.load(file)
        if not isinstance(values, dict):
            raise ValueError("configuration must be a JSON object")
        try:
            return cls(**values)
        except TypeError as exc:
            raise ValueError(f"invalid configuration fields: {exc}") from exc
