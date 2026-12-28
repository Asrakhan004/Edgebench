import numpy as np
import pytest
from PIL import Image

from edgebench.data.annotations import PetAnnotation
from edgebench.data.dataset import load_sample

torch = pytest.importorskip("torch")

from edgebench.data.tensors import array_to_tensor  # noqa: E402


def test_array_to_tensor():
    array = np.zeros((3, 224, 224), dtype=np.float32)

    tensor = array_to_tensor(array)

    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    array[0, 0, 0] = 1
    assert tensor[0, 0, 0].item() == 1


def test_sample_to_tensor(tmp_path):
    Image.new("RGB", (400, 300)).save(tmp_path / "cat.jpg")
    record = PetAnnotation("cat", 1, 1, 1)

    array, label = load_sample(tmp_path, record)
    tensor = array_to_tensor(array)

    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    assert label == 0
