from typing import Optional
import numpy as np


def make_rng(seed: Optional[int] = None) -> np.random.Generator:
    """Return a NumPy Generator. ``seed=None`` draws fresh entropy."""
    return np.random.default_rng(seed)
