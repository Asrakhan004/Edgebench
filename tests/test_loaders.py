"""Tests for batching pet images."""

import json

from PIL import Image

from edgebench.data.loaders import make_dataloader
from edgebench.data.torch_dataset import PetDataset


def test_batch_sizes_and_split_order(tmp_path):
    annotations = tmp_path / "annotations"
    images = tmp_path / "images"
    annotations.mkdir()
    images.mkdir()
    (annotations / "trainval.txt").write_text(
        "cat_1 1 1 1\ncat_2 2 1 2\ncat_3 3 1 3\n", encoding="utf-8"
    )
    (tmp_path / "split.json").write_text(
        json.dumps(
            {"train": ["cat_1", "cat_2", "cat_3"], "validation": ["cat_1", "cat_2", "cat_3"]}
        ),
        encoding="utf-8",
    )
    for name in ("cat_1", "cat_2", "cat_3"):
        Image.new("RGB", (20, 10)).save(images / f"{name}.jpg")

    validation = PetDataset(tmp_path, "validation")
    batches = list(make_dataloader(validation, batch_size=2))
    assert [tuple(images.shape) for images, _ in batches] == [(2, 3, 224, 224), (1, 3, 224, 224)]
    assert [labels.tolist() for _, labels in batches] == [[0, 1], [2]]

    train = PetDataset(tmp_path, "train")
    first = [labels.tolist() for _, labels in make_dataloader(train, batch_size=2, seed=42)]
    second = [labels.tolist() for _, labels in make_dataloader(train, batch_size=2, seed=42)]
    assert first == second
