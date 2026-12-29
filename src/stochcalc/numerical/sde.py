from typing import Callable, Optional
import numpy as np
from ..core.index import TimeGrid


class SDE:
    def __init__(
        self,
        drift: Callable[[float, np.ndarray], np.ndarray],
        diffusion: Callable[[float, np.ndarray], np.ndarray],
        x0: np.ndarray,
        grid: TimeGrid,
        noise_dims: Optional[int] = None,
    ):
        self.drift = drift
        self.diffusion = diffusion
        x0_arr = np.atleast_1d(np.asarray(x0, dtype=np.float64)).reshape(-1)
        if x0_arr.size == 0:
            raise ValueError("x0 must contain at least one state component.")
        self.x0 = x0_arr
        self.grid = grid
        self.dims = int(x0_arr.size)
        self.noise_dims = noise_dims if noise_dims is not None else self.dims
