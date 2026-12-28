import numpy as np
import pytest

torch = pytest.importorskip("torch")

from edgebench.data.tensors import array_to_tensor  # noqa: E402


def test_array_to_tensor():
    array = np.zeros((3, 224, 224), dtype=np.float32)

    tensor = array_to_tensor(array)

    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    array[0, 0, 0] = 1
    assert tensor[0, 0, 0].item() == 1
