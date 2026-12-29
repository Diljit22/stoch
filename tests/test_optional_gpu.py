import importlib.util

import pytest

import stochcalc


def test_package_import_exposes_cpu_api():
    assert hasattr(stochcalc, "SDESolver")
    assert hasattr(stochcalc, "BrownianMotion")
    assert "TorchSDESolver" in stochcalc.__all__


def test_torch_solver_accepts_scalar_x0():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("PyTorch is optional")

    import torch

    solver = stochcalc.TorchSDESolver(
        drift_fn=lambda t, x: torch.zeros_like(x),
        diff_fn=lambda t, x: torch.ones_like(x),
        x0=0.0,
        seed=3,
    )
    times, paths = solver.solve_euler_maruyama(num_paths=2000, steps=40)
    assert solver.dims == 1
    assert tuple(paths.shape) == (2000, 41, 1)
    assert torch.isfinite(paths).all()
    assert abs(float(paths[:, -1, 0].var()) - 1.0) < 0.12


def test_torch_solver_requires_gpu_extra():
    if importlib.util.find_spec("torch") is not None:
        solver_cls = stochcalc.TorchSDESolver
        assert solver_cls.__name__ == "TorchSDESolver"
        return

    with pytest.raises(ImportError, match="stochcalc\\[gpu\\]"):
        from stochcalc.numerical.gpu import TorchSDESolver  # noqa: F401
