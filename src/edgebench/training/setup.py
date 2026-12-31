import torch
from torch import nn


def make_training_components(model: nn.Module, learning_rate: float = 0.001):
    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=learning_rate,
    )

    return loss_fn, optimizer


def make_plateau_scheduler(optimizer: torch.optim.Optimizer):
    """Reduce the learning rate when validation loss stalls."""
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
