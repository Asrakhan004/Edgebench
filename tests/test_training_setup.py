import torch
from torch import nn

from edgebench.training.setup import make_training_components


def test_training_components():
    model = nn.Linear(4, 37)

    loss_fn, optimizer = make_training_components(model)

    assert isinstance(loss_fn, nn.CrossEntropyLoss)
    assert isinstance(optimizer, torch.optim.AdamW)
