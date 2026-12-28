"""Tests for dataset image validation."""

from PIL import Image

from edgebench.data.annotations import PetAnnotation
from edgebench.data.validation import check_images


def test_check_images(tmp_path):
    Image.new("RGB", (4, 4)).save(tmp_path / "valid.jpg")
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    records = [
        PetAnnotation("valid", 1, 1, 1),
        PetAnnotation("missing", 1, 1, 1),
        PetAnnotation("broken", 1, 1, 1),
    ]

    assert check_images(tmp_path, records) == ["missing", "broken"]
