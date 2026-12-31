from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from edgebench.data.torch_dataset import PetDataset
from edgebench.models.mobilenet import load_mobilenet
from edgebench.training.loops import train_one_epoch, validate_one_epoch
from edgebench.training.setup import make_training_components

torch.manual_seed(42)

root = Path("data/oxford_pets")

train_data = PetDataset(root, "train")
val_data = PetDataset(root, "validation")

train_loader = DataLoader(
    Subset(train_data, range(32)),
    batch_size=8,
    shuffle=True,
)

val_loader = DataLoader(
    Subset(val_data, range(16)),
    batch_size=8,
)

model = load_mobilenet()
loss_fn, optimizer = make_training_components(model)

print("Starting training...")

train_loss = train_one_epoch(
    model,
    train_loader,
    loss_fn,
    optimizer,
    frozen_backbone=model.features,
)

val_loss, accuracy = validate_one_epoch(model, val_loader, loss_fn)

print("Training loss:", train_loss)
print("Validation loss:", val_loss)
print("Validation accuracy:", accuracy)
