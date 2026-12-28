"""Create repeatable training and validation splits."""

import random


def split_dataset(
    image_ids: list[str], validation_fraction: float = 0.2, seed: int = 42
) -> tuple[list[str], list[str]]:
    """Split unique training IDs into training and validation lists."""
    if len(image_ids) < 2:
        raise ValueError("at least two image IDs are required")
    if any(not isinstance(image_id, str) or not image_id.strip() for image_id in image_ids):
        raise ValueError("image IDs must be non-empty strings")
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("image IDs must be unique")
    if type(validation_fraction) not in (int, float) or not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1, exclusive")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")

    shuffled_ids = image_ids.copy()
    random.Random(seed).shuffle(shuffled_ids)
    validation_count = max(
        1, min(len(shuffled_ids) - 1, round(len(shuffled_ids) * validation_fraction))
    )
    return shuffled_ids[validation_count:], shuffled_ids[:validation_count]
