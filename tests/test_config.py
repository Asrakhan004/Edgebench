"""Tests for experiment configuration validation."""

import json

import pytest

from edgebench.config import ExperimentConfig


def test_load_config(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"name": "baseline", "seed": 7, "batch_size": 2}), encoding="utf-8")
    assert ExperimentConfig.from_json(path) == ExperimentConfig("baseline", 7, 2)


@pytest.mark.parametrize(
    "settings",
    [
        {"name": " "},
        {"name": "test", "seed": -1},
        {"name": "test", "seed": True},
        {"name": "test", "batch_size": 0},
        {"name": "test", "batch_size": 1.5},
    ],
)
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        ExperimentConfig(**settings)


@pytest.mark.parametrize("content", ["[]", '{"name": "test", "extra": 1}', "{}", "{"])
def test_invalid_json_config(tmp_path, content):
    path = tmp_path / "config.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        ExperimentConfig.from_json(path)
