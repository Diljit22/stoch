import numpy as np
import pytest
from stochcalc import FourierCOS, MalliavinGreeks


def _bs_call_cumulants(rate: float, vol: float, T: float) -> tuple[float, float]:
    c1 = (rate - 0.5 * vol**2) * T
    c2 = (vol**2) * T
    return c1, c2


def test_fourier_cos():
    S0, K, rate, T, vol = 100.0, 100.0, 0.05, 1.0, 0.2

    def bs_cf(u):
        return np.exp(1j * u * (rate - 0.5 * vol**2) * T - 0.5 * vol**2 * u**2 * T)

    c1, c2 = _bs_call_cumulants(rate, vol, T)
    price = FourierCOS().price_european(bs_cf, S0, K, rate, T, c1=c1, c2=c2, option_type="call")
    assert abs(price - 10.45058) < 1e-4


def test_fourier_cos_requires_cumulants():
    S0, K, rate, T, vol = 100.0, 100.0, 0.05, 1.0, 0.2

    def bs_cf(u):
        return np.exp(1j * u * (rate - 0.5 * vol**2) * T - 0.5 * vol**2 * u**2 * T)

    with pytest.raises(TypeError):
        FourierCOS().price_european(bs_cf, S0, K, rate, T, option_type="call")


def test_malliavin_greeks():
    engine = MalliavinGreeks(S0=100.0, r=0.05, sigma=0.2, T=1.0, seed=11)

    def call_payoff(S):
        return np.maximum(S - 100.0, 0.0)

    delta, gamma, stats = engine.compute_greeks(call_payoff, num_paths=5000)
    assert 0.0 < delta < 1.0
    assert gamma > 0.0
    assert "delta_se" in stats
