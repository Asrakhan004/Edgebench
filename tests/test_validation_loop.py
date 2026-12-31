"""Tests for validation without weight updates."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from edgebench.training.loops import validate_one_epoch


def test_validate_one_epoch_does_not_update_weights():
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    before = model.weight.detach().clone()
    loader = DataLoader(
        TensorDataset(torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0]]), torch.tensor([0, 1, 1])),
        batch_size=2,
    )

    loss, accuracy = validate_one_epoch(model, loader, nn.CrossEntropyLoss())

    assert loss > 0
    assert accuracy == pytest.approx(2 / 3)
    assert torch.equal(model.weight, before)
    assert model.weight.grad is None
    assert not model.training


def test_validate_one_epoch_rejects_empty_loader():
    loader = DataLoader(TensorDataset(torch.empty(0, 2), torch.empty(0, dtype=torch.long)))
    with pytest.raises(ValueError, match="empty"):
        validate_one_epoch(nn.Linear(2, 2), loader, nn.CrossEntropyLoss())
