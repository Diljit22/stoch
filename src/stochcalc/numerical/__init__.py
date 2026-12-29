from .sde import SDE
from .solvers import SDESolver

__all__ = ["SDE", "SDESolver", "TorchSDESolver"]


def __getattr__(name: str):
    if name == "TorchSDESolver":
        from .gpu import TorchSDESolver
        return TorchSDESolver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
