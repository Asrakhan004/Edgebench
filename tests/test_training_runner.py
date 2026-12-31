"""Tests for the training runner using small synthetic data."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from edgebench.training.runner import fit
from edgebench.training.setup import make_training_components


def test_fit_saves_best_checkpoint(tmp_path):
    torch.manual_seed(42)
    model = nn.Linear(2, 2)
    loader = DataLoader(
        TensorDataset(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 1])),
        batch_size=2,
    )
    loss_fn, optimizer = make_training_components(model)
    path = tmp_path / "best.pt"

    history = fit(
        model,
        loader,
        loader,
        loss_fn,
        optimizer,
        epochs=2,
        checkpoint_path=path,
        metadata={"model": "test"},
    )

    checkpoint = torch.load(path, weights_only=True)
    assert len(history) == 2
    assert checkpoint["validation_loss"] == min(row["validation_loss"] for row in history)
    assert checkpoint["metadata"]["model"] == "test"
    restored = nn.Linear(2, 2)
    restored.load_state_dict(checkpoint["model_state_dict"])
    with pytest.raises(FileExistsError):
        fit(
            model,
            loader,
            loader,
            loss_fn,
            optimizer,
            epochs=1,
            checkpoint_path=path,
            metadata={},
        )


def test_early_stopping_resets_on_improvement(tmp_path, monkeypatch):
    from edgebench.training import runner

    losses = iter([0.5, 0.6, 0.4, 0.4, 0.5, 0.3])
    monkeypatch.setattr(runner, "train_one_epoch", lambda *args, **kwargs: 0.7)
    monkeypatch.setattr(runner, "validate_one_epoch", lambda *args: (next(losses), 0.8))
    model = nn.Linear(2, 2)
    loss_fn, optimizer = make_training_components(model)
    path = tmp_path / "best.pt"

    history = fit(
        model,
        None,
        None,
        loss_fn,
        optimizer,
        epochs=6,
        checkpoint_path=path,
        metadata={},
        patience=2,
    )

    assert len(history) == 5
    checkpoint = torch.load(path, weights_only=True)
    assert checkpoint["epoch"] == 3
    assert checkpoint["validation_loss"] == 0.4


@pytest.mark.parametrize("patience", [0, -1, 1.5, True])
def test_fit_rejects_invalid_patience(tmp_path, patience):
    model = nn.Linear(2, 2)
    loss_fn, optimizer = make_training_components(model)
    with pytest.raises(ValueError, match="patience"):
        fit(
            model,
            None,
            None,
            loss_fn,
            optimizer,
            epochs=1,
            checkpoint_path=tmp_path / "best.pt",
            metadata={},
            patience=patience,
        )


def test_plateau_scheduler_reduces_learning_rate(tmp_path, monkeypatch):
    from edgebench.training import runner
    from edgebench.training.setup import make_plateau_scheduler

    losses = iter([1.0, 1.1, 1.2, 0.9])
    monkeypatch.setattr(runner, "train_one_epoch", lambda *args, **kwargs: 0.7)
    monkeypatch.setattr(runner, "validate_one_epoch", lambda *args: (next(losses), 0.8))
    model = nn.Linear(2, 2)
    loss_fn, optimizer = make_training_components(model)
    scheduler = make_plateau_scheduler(optimizer)
    path = tmp_path / "best.pt"

    history = fit(
        model,
        None,
        None,
        loss_fn,
        optimizer,
        epochs=4,
        checkpoint_path=path,
        metadata={},
        scheduler=scheduler,
    )

    assert [row["learning_rate"] for row in history] == pytest.approx([0.001, 0.001, 0.001, 0.0005])
    checkpoint = torch.load(path, weights_only=True)
    assert checkpoint["epoch"] == 4
    assert checkpoint["scheduler_state_dict"] is not None
