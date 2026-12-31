"""Run classifier training and retain the best validation checkpoint."""

import math
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from edgebench.training.loops import train_one_epoch, validate_one_epoch


def _save_checkpoint(checkpoint: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
            temporary_path = Path(file.name)
            torch.save(checkpoint, file)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: Optimizer,
    *,
    epochs: int,
    checkpoint_path: Path,
    metadata: dict,
    frozen_backbone: nn.Module | None = None,
    patience: int | None = None,
    scheduler: ReduceLROnPlateau | None = None,
) -> list[dict[str, float | int]]:
    """Train for the requested epochs, saving the lowest-validation-loss model."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if patience is not None and (type(patience) is not int or patience < 1):
        raise ValueError("patience must be a positive integer or None")
    if checkpoint_path.exists():
        raise FileExistsError(f"Checkpoint already exists: {checkpoint_path}")

    best_loss = math.inf
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, loss_fn, optimizer, frozen_backbone=frozen_backbone
        )
        val_loss, val_accuracy = validate_one_epoch(model, val_loader, loss_fn)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise ValueError("Non-finite loss encountered; stopping training")

        learning_rate = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step(val_loss)

        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
            "learning_rate": learning_rate,
        }
        history.append(metrics)
        if val_loss < best_loss:
            best_loss = val_loss
            epochs_without_improvement = 0
            _save_checkpoint(
                {
                    **metrics,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "metadata": metadata,
                    "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
        print(
            f"Epoch {epoch}/{epochs} | train loss {train_loss:.4f} | "
            f"validation loss {val_loss:.4f} | accuracy {val_accuracy:.2%}",
            flush=True,
        )
        if patience is not None and epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch}: validation loss did not improve.", flush=True)
            break
    return history
