"""Tests for repeatable dataset splitting."""

import pytest

from edgebench.data.splits import split_dataset


def test_split_is_repeatable_and_keeps_all_ids():
    ids = [f"image_{i}" for i in range(10)]
    original = ids.copy()
    train, validation = split_dataset(ids, validation_fraction=0.2, seed=42)
    assert (train, validation) == split_dataset(ids, validation_fraction=0.2, seed=42)
    assert len(train) == 8
    assert len(validation) == 2
    assert set(train).isdisjoint(validation)
    assert set(train + validation) == set(ids)
    assert ids == original


@pytest.mark.parametrize("ids", [[], ["one"], ["a", "a"], ["a", " "]])
def test_invalid_ids_are_rejected(ids):
    with pytest.raises(ValueError):
        split_dataset(ids)


@pytest.mark.parametrize("fraction", [0, 1, -0.2, float("nan"), True])
def test_invalid_fraction_is_rejected(fraction):
    with pytest.raises(ValueError):
        split_dataset(["a", "b"], validation_fraction=fraction)


def test_small_dataset_has_both_splits():
    train, validation = split_dataset(["a", "b"])
    assert len(train) == len(validation) == 1


def test_invalid_seed_is_rejected():
    with pytest.raises(ValueError):
        split_dataset(["a", "b"], seed=-1)
