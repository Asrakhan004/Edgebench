"""Training loops for image classifiers."""

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: Optimizer,
    frozen_backbone: nn.Module | None = None,
) -> float:
    """Train on one pass of batches and return the mean loss per image."""
    model.train()
    if frozen_backbone is not None:
        frozen_backbone.eval()

    total_loss = 0.0
    total_images = 0

    for images, labels in loader:
        optimizer.zero_grad()
        predictions = model(images)
        loss = loss_fn(predictions, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        total_images += len(labels)

    if total_images == 0:
        raise ValueError("Training loader is empty")

    return total_loss / total_images


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
) -> tuple[float, float]:
    """Return mean loss and accuracy without updating model weights."""
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        predictions = model(images)
        loss = loss_fn(predictions, labels)
        total_loss += loss.item() * len(labels)
        correct += (predictions.argmax(dim=1) == labels).sum().item()
        total += len(labels)

    if total == 0:
        raise ValueError("Validation loader is empty")

    return total_loss / total, correct / total
