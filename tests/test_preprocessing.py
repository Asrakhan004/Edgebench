import numpy as np
import pytest
from PIL import Image

from edgebench.data.preprocessing import (
    IMAGENET_MEAN,
    image_to_array,
    normalize_imagenet,
    prepare_image,
)


def test_prepare_image(tmp_path):
    path = tmp_path / "sample.png"

    Image.new("RGBA", (400, 300)).save(path)

    result = prepare_image(path)

    assert result.size == (224, 224)
    assert result.mode == "RGB"


def test_image_to_array():
    image = Image.new("RGB", (2, 1), (255, 128, 0))
    array = image_to_array(image)

    assert array.shape == (3, 1, 2)
    assert array.dtype == np.float32
    assert array.flags.c_contiguous
    np.testing.assert_allclose(array[:, 0, 0], [1.0, 128 / 255, 0.0], rtol=1e-6)


def test_normalize_imagenet():
    mean_image = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    result = normalize_imagenet(mean_image)
    np.testing.assert_allclose(result, 0, atol=1e-6)
    assert result.shape == (3, 1, 1)
    assert result.dtype == np.float32


@pytest.mark.parametrize(
    "array",
    [
        np.zeros((2, 2), dtype=np.float32),
        np.ones((3, 2, 2), dtype=np.uint8),
        np.full((3, 2, 2), 2, dtype=np.float32),
        np.full((3, 2, 2), np.nan, dtype=np.float32),
    ],
)
def test_normalization_rejects_invalid_input(array):
    with pytest.raises(ValueError):
        normalize_imagenet(array)
