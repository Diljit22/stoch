import math

import numpy as np
import sympy as sp

from stochcalc import (
    BrownianMotion,
    CompoundPoissonProcess,
    FourierCOS,
    GammaProcess,
    GeometricBrownianMotion,
    MalliavinGreeks,
    MertonJumpDiffusion,
    PathAnalyzer,
    SDE,
    SDESolver,
    SymbolicSDE,
    TimeGrid,
    VarianceGammaProcess,
    feynman_kac_pde,
    fokker_planck_pde,
    girsanov_transform,
)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def test_fokker_planck_matches_ou_and_gbm():
    x, t = sp.symbols("x t")
    theta, mean, sigma = sp.symbols("theta m sigma", positive=True)
    ou = SymbolicSDE([x], [theta * (mean - x)], [[sigma]], time_var=t)
    density = sp.Function("p")(t, x)
    expected_ou = sp.Eq(
        sp.diff(density, t),
        -sp.diff(theta * (mean - x) * density, x) + sp.Rational(1, 2) * sigma**2 * sp.diff(density, x, 2),
    )
    assert sp.simplify(fokker_planck_pde(ou).rhs - expected_ou.rhs) == 0

    mu = sp.symbols("mu", positive=True)
    gbm = SymbolicSDE([x], [mu * x], [[sigma * x]], time_var=t)
    expected_gbm = sp.Eq(
        sp.diff(density, t),
        -sp.diff(mu * x * density, x) + sp.Rational(1, 2) * sp.diff(sigma**2 * x**2 * density, x, 2),
    )
    assert sp.simplify(fokker_planck_pde(gbm).rhs - expected_gbm.rhs) == 0


def test_feynman_kac_recovers_black_scholes_operator():
    x, t = sp.symbols("x t")
    mu, sigma, rate = sp.symbols("mu sigma r", positive=True)
    gbm = SymbolicSDE([x], [mu * x], [[sigma * x]], time_var=t)
    equation = feynman_kac_pde(gbm, rate)
    value = sp.Function("u")(t, x)
    expected = (
        sp.diff(value, t)
        + mu * x * sp.diff(value, x)
        + sp.Rational(1, 2) * sigma**2 * x**2 * sp.diff(value, x, 2)
        - rate * value
    )
    assert sp.simplify(equation.lhs - expected) == 0


def test_girsanov_removes_gbm_excess_drift():
    x, t = sp.symbols("x t")
    mu, sigma = sp.symbols("mu sigma", positive=True)
    gbm = SymbolicSDE([x], [mu * x], [[sigma * x]], time_var=t)
    risk_neutral = girsanov_transform(gbm, [mu / sigma])
    assert risk_neutral.a[0] == 0
    assert sp.simplify(risk_neutral.b[0, 0] - sigma * x) == 0


def test_gamma_and_variance_gamma_moments():
    grid = TimeGrid(start=0.0, end=1.0)
    gamma = GammaProcess(grid, mu=1.2, nu=0.3, seed=1)
    gamma_terminal = gamma.sample_marginal(1.0, 40_000)[:, 0]
    assert abs(float(np.mean(gamma_terminal)) - 1.2) < 0.03
    assert abs(float(np.var(gamma_terminal, ddof=1)) - 1.2**2 * 0.3) < 0.04

    vg = VarianceGammaProcess(grid, theta=-0.1, sigma=0.2, nu=0.15, seed=2)
    vg_terminal = vg.sample_marginal(1.0, 40_000)[:, 0]
    expected_var = ((-0.1) ** 2) * 0.15 + 0.2**2
    assert abs(float(np.mean(vg_terminal)) + 0.1) < 0.02
    assert abs(float(np.var(vg_terminal, ddof=1)) - expected_var) < 0.01


def test_compound_poisson_and_physical_merton_means():
    grid = TimeGrid(start=0.0, end=1.0)
    cpp = CompoundPoissonProcess(grid, lam=3.0, jump_mean=0.5, jump_std=0.2, seed=3)
    cpp_terminal = cpp.sample_marginal(1.0, 40_000)[:, 0]
    assert abs(float(np.mean(cpp_terminal)) - 1.5) < 0.04
    expected_var = 3.0 * (0.2**2 + 0.5**2)
    assert abs(float(np.var(cpp_terminal, ddof=1)) - expected_var) < 0.05

    merton = MertonJumpDiffusion(
        grid=grid,
        mu=0.05,
        sigma=0.2,
        S0=100.0,
        lam=1.0,
        jump_mean=-0.05,
        jump_std=0.1,
        measure="physical",
        seed=4,
    )
    terminal = merton.sample_marginal(1.0, 50_000)[:, 0]
    expected = 100.0 * np.exp(0.05 + merton.jump_compensator)
    assert abs(float(np.mean(terminal)) - expected) / expected < 0.02


def test_malliavin_delta_and_gamma_match_black_scholes():
    s0, strike, rate, maturity, vol = 100.0, 100.0, 0.05, 1.0, 0.2
    d1 = (math.log(s0 / strike) + (rate + 0.5 * vol**2) * maturity) / (vol * math.sqrt(maturity))
    bs_delta = _norm_cdf(d1)
    bs_gamma = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi) / (s0 * vol * math.sqrt(maturity))

    engine = MalliavinGreeks(s0, rate, vol, maturity, seed=7)
    delta, gamma, _ = engine.compute_greeks(lambda spot: np.maximum(spot - strike, 0.0), num_paths=200_000)
    assert abs(delta - bs_delta) < 0.01
    assert abs(gamma - bs_gamma) < 0.003


def test_cos_put_call_parity():
    s0, strike, rate, maturity, vol = 100.0, 90.0, 0.05, 1.0, 0.2

    def bs_cf(u):
        return np.exp(1j * u * (rate - 0.5 * vol**2) * maturity - 0.5 * vol**2 * u**2 * maturity)

    c1 = (rate - 0.5 * vol**2) * maturity
    c2 = vol**2 * maturity
    engine = FourierCOS()
    call = engine.price_european(bs_cf, s0, strike, rate, maturity, c1, c2, "call")
    put = engine.price_european(bs_cf, s0, strike, rate, maturity, c1, c2, "put")
    assert abs((call - put) - (s0 - strike * math.exp(-rate * maturity))) < 1e-8


def test_euler_correlated_two_dimensional_brownian_motion():
    grid = TimeGrid(start=0.0, end=1.0)
    rho = 0.5

    def drift(t, x):
        return np.zeros_like(x)

    def diffusion(t, x):
        out = np.zeros((x.shape[0], 2, 2))
        out[:, 0, 0] = 1.0
        out[:, 1, 0] = rho
        out[:, 1, 1] = math.sqrt(1.0 - rho**2)
        return out

    sde = SDE(drift, diffusion, np.array([0.0, 0.0]), grid, noise_dims=2)
    _, paths = SDESolver(sde, seed=1).euler_maruyama(num_paths=12_000, steps=40)
    terminal = paths[:, -1, :]
    assert abs(float(np.var(terminal[:, 0], ddof=1)) - 1.0) < 0.06
    assert abs(float(np.var(terminal[:, 1], ddof=1)) - 1.0) < 0.06
    assert abs(float(np.corrcoef(terminal[:, 0], terminal[:, 1])[0, 1]) - rho) < 0.05


def test_brownian_quadratic_variation_and_correlated_gbm():
    grid = TimeGrid(start=0.0, end=1.0)
    _, paths = BrownianMotion(grid, seed=5).simulate_paths(num_paths=2000, steps=250)
    quadratic_variation = PathAnalyzer.realized_quadratic_variation(paths)
    assert abs(float(np.mean(quadratic_variation)) - 1.0) < 0.03

    corr = np.array([[1.0, 0.6], [0.6, 1.0]])
    gbm = GeometricBrownianMotion(
        grid,
        mu=np.array([0.05, 0.03]),
        sigma=np.array([0.2, 0.25]),
        S0=np.array([100.0, 50.0]),
        correlation_matrix=corr,
        seed=8,
    )
    _, gbm_paths = gbm.simulate_paths(num_paths=20_000, steps=1)
    assert abs(float(np.mean(gbm_paths[:, -1, 0])) - 100.0 * np.exp(0.05)) / (100.0 * np.exp(0.05)) < 0.02
    log_corr = float(np.corrcoef(np.log(gbm_paths[:, -1, 0]), np.log(gbm_paths[:, -1, 1]))[0, 1])
    assert abs(log_corr - 0.6) < 0.03
