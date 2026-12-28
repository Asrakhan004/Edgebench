import json
import random
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from edgebench.data.annotations import PetAnnotation, read_annotations
from edgebench.data.augmentation import augment_training_image
from edgebench.data.preprocessing import (
    image_to_array,
    normalize_imagenet,
    prepare_image,
)


def load_sample(
    image_dir: Path,
    record: PetAnnotation,
    *,
    training: bool = False,
    rng: random.Random | None = None,
) -> tuple[NDArray[np.float32], int]:
    if training and rng is None:
        raise ValueError("Training requires a random generator")

    path = image_dir / f"{record.image_id}.jpg"
    image = prepare_image(path)

    if training and rng is not None:
        image = augment_training_image(image, rng)

    array = image_to_array(image)
    normalized = normalize_imagenet(array)

    return normalized, record.class_index


def read_split_records(dataset_dir: Path, split: str) -> list[PetAnnotation]:
    if split == "test":
        return read_annotations(dataset_dir / "annotations" / "test.txt")

    if split not in ("train", "validation"):
        raise ValueError("Invalid split name")

    records = read_annotations(dataset_dir / "annotations" / "trainval.txt")
    lookup = {record.image_id: record for record in records}

    split_data = json.loads((dataset_dir / "split.json").read_text(encoding="utf-8"))

    return [lookup[image_id] for image_id in split_data[split]]
