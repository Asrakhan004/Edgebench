import numpy as np
import torch
from numpy.typing import NDArray


def array_to_tensor(array: NDArray[np.float32]) -> torch.Tensor:
    return torch.from_numpy(array)
