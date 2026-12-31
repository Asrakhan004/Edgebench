"""Create reproducible PyTorch data loaders."""

import torch
from torch.utils.data import DataLoader

from edgebench.data.torch_dataset import PetDataset


def make_dataloader(
    dataset: PetDataset,
    batch_size: int = 8,
    seed: int = 42,
) -> DataLoader:
    """Batch samples and shuffle only the training split."""
    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=dataset.training,
        num_workers=0,
        generator=generator,
    )
