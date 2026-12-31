"""Tests for one training epoch with small synthetic tensors."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from edgebench.training.loops import train_one_epoch
from edgebench.training.setup import make_training_components


def test_train_one_epoch_updates_head_and_keeps_backbone_frozen():
    torch.manual_seed(42)
    backbone = nn.Sequential(nn.BatchNorm1d(4), nn.Linear(4, 8))
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    model = nn.Sequential(backbone, nn.Linear(8, 3))
    loader = DataLoader(
        TensorDataset(torch.randn(5, 4), torch.tensor([0, 1, 2, 0, 1])),
        batch_size=2,
    )
    loss_fn, optimizer = make_training_components(model)
    old_weights = model[1].weight.detach().clone()
    old_mean = backbone[0].running_mean.clone()

    loss = train_one_epoch(model, loader, loss_fn, optimizer, frozen_backbone=backbone)

    assert loss > 0
    assert not torch.equal(model[1].weight, old_weights)
    assert torch.equal(backbone[0].running_mean, old_mean)


def test_train_one_epoch_rejects_empty_loader():
    model = nn.Linear(4, 3)
    loader = DataLoader(TensorDataset(torch.empty(0, 4), torch.empty(0, dtype=torch.long)))
    loss_fn, optimizer = make_training_components(model)

    with pytest.raises(ValueError, match="empty"):
        train_one_epoch(model, loader, loss_fn, optimizer)
