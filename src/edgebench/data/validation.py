"""Check image files referenced by dataset annotations."""

from pathlib import Path

from PIL import Image

from edgebench.data.annotations import PetAnnotation


def check_images(image_dir: Path, records: list[PetAnnotation]) -> list[str]:
    """Return IDs of images that are missing or cannot be decoded."""
    invalid_images = []

    for record in records:
        path = image_dir / f"{record.image_id}.jpg"

        try:
            with Image.open(path) as image:
                image.load()
        except OSError:
            invalid_images.append(record.image_id)

    return invalid_images
