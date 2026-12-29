import importlib.util

import pytest

import stochcalc


def test_package_import_exposes_cpu_api():
    assert hasattr(stochcalc, "SDESolver")
    assert hasattr(stochcalc, "BrownianMotion")
    assert "TorchSDESolver" in stochcalc.__all__


def test_torch_solver_requires_gpu_extra():
    if importlib.util.find_spec("torch") is not None:
        solver_cls = stochcalc.TorchSDESolver
        assert solver_cls.__name__ == "TorchSDESolver"
        return

    with pytest.raises(ImportError, match="stochcalc\\[gpu\\]"):
        from stochcalc.numerical.gpu import TorchSDESolver  # noqa: F401
