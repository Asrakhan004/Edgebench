import torch
from torch import nn


def make_training_components(model: nn.Module, learning_rate: float = 0.001):
    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=learning_rate,
    )

    return loss_fn, optimizer
