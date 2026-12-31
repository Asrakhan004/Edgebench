"""Tests for the PyTorch pet dataset."""

import json

import torch
from PIL import Image

from edgebench.data.torch_dataset import PetDataset


def test_pet_dataset_splits(tmp_path):
    annotations = tmp_path / "annotations"
    images = tmp_path / "images"
    annotations.mkdir()
    images.mkdir()
    (annotations / "trainval.txt").write_text("cat_1 1 1 1\ncat_2 2 1 2\n", encoding="utf-8")
    (annotations / "test.txt").write_text("cat_3 3 1 3\n", encoding="utf-8")
    (tmp_path / "split.json").write_text(
        json.dumps({"train": ["cat_1"], "validation": ["cat_2"]}), encoding="utf-8"
    )
    for name in ("cat_1", "cat_2", "cat_3"):
        Image.new("RGB", (20, 10), (255, 0, 0)).save(images / f"{name}.jpg")

    for split, expected_label in (("train", 0), ("validation", 1), ("test", 2)):
        dataset = PetDataset(tmp_path, split)
        assert len(dataset) == 1
        image, label = dataset[0]
        assert image.shape == (3, 224, 224)
        assert image.dtype == torch.float32
        assert label == expected_label
