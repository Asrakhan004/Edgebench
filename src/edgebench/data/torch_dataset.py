"""PyTorch access to the saved Oxford-IIIT Pet splits."""

import random
from pathlib import Path

from torch import Tensor
from torch.utils.data import Dataset

from edgebench.data.dataset import load_sample, read_split_records
from edgebench.data.tensors import array_to_tensor


class PetDataset(Dataset[tuple[Tensor, int]]):
    """Load normalized images and their class indices from a saved split."""

    def __init__(self, dataset_dir: Path, split: str, seed: int = 42) -> None:
        self.records = read_split_records(dataset_dir, split)
        self.image_dir = dataset_dir / "images"
        self.training = split == "train"
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        image, label = load_sample(
            self.image_dir,
            self.records[index],
            training=self.training,
            rng=self.rng if self.training else None,
        )
        return array_to_tensor(image), label
