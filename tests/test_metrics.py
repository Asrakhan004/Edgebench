"""Tests for classification metrics."""

import pytest

from edgebench.evaluation.metrics import classification_metrics


def test_classification_metrics():
    result = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], num_classes=2)

    assert result["accuracy"] == pytest.approx(0.75)
    assert result["confusion_matrix"] == [[1, 1], [0, 2]]
    assert result["report"]["1"]["precision"] == pytest.approx(2 / 3)
    assert result["report"]["1"]["recall"] == pytest.approx(1.0)
    assert result["report"]["1"]["f1-score"] == pytest.approx(0.8)


def test_missing_class_has_zero_scores():
    result = classification_metrics([0, 0], [0, 0], num_classes=2)

    assert result["confusion_matrix"] == [[2, 0], [0, 0]]
    assert result["report"]["1"]["f1-score"] == 0
