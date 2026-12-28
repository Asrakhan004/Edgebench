import json
import random

import pytest
from PIL import Image

from edgebench.data.annotations import PetAnnotation
from edgebench.data.dataset import load_sample, read_split_records


def test_load_sample(tmp_path):
    Image.new("RGB", (400, 300)).save(tmp_path / "cat.jpg")

    record = PetAnnotation(
        image_id="cat",
        class_id=1,
        species_id=1,
        breed_id=1,
    )

    image, label = load_sample(tmp_path, record)

    assert image.shape == (3, 224, 224)
    assert label == 0


def test_load_training_sample(tmp_path):
    Image.new("RGB", (400, 300)).save(tmp_path / "cat.jpg")

    record = PetAnnotation("cat", 1, 1, 1)

    image, label = load_sample(
        tmp_path,
        record,
        training=True,
        rng=random.Random(42),
    )

    assert image.shape == (3, 224, 224)
    assert label == 0


def test_read_split_records(tmp_path):
    annotations = tmp_path / "annotations"
    annotations.mkdir()

    (annotations / "trainval.txt").write_text(
        "cat_1 1 1 1\ncat_2 2 1 2\n",
        encoding="utf-8",
    )
    (annotations / "test.txt").write_text("cat_3 1 1 1\n", encoding="utf-8")
    (tmp_path / "split.json").write_text(
        json.dumps({"train": ["cat_1"], "validation": ["cat_2"]}),
        encoding="utf-8",
    )

    assert read_split_records(tmp_path, "train")[0].image_id == "cat_1"
    assert read_split_records(tmp_path, "validation")[0].image_id == "cat_2"
    assert read_split_records(tmp_path, "test")[0].image_id == "cat_3"

    with pytest.raises(ValueError):
        read_split_records(tmp_path, "wrong")
