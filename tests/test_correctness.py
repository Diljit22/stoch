import numpy as np
import sympy as sp

from stochcalc import (
    BrownianMotion,
    FourierCOS,
    GeometricBrownianMotion,
    MertonJumpDiffusion,
    SDE,
    SDESolver,
    SymbolicSDE,
    TimeGrid,
    ito_to_stratonovich,
    stratonovich_to_ito,
    symbolic_ito,
)


def test_brownian_variance_at_one():
    grid = TimeGrid(start=0.0, end=1.0)
    bm = BrownianMotion(grid=grid, seed=42)
    _, paths = bm.simulate_paths(num_paths=20_000, steps=1)
    variance = float(np.var(paths[:, -1, 0], ddof=1))
    assert abs(variance - 1.0) < 0.05


def test_gbm_terminal_mean_matches_theory():
    s0, mu, sigma, T = 100.0, 0.05, 0.2, 1.0
    grid = TimeGrid(start=0.0, end=T)
    gbm = GeometricBrownianMotion(
        grid=grid,
        mu=np.array([mu]),
        sigma=np.array([sigma]),
        S0=np.array([s0]),
        seed=42,
    )
    _, paths = gbm.simulate_paths(num_paths=40_000, steps=1)
    sample_mean = float(np.mean(paths[:, -1, 0]))
    expected = s0 * np.exp(mu * T)
    assert abs(sample_mean - expected) / expected < 0.015


def test_ito_log_gbm_drift_and_diffusion():
    x, t = sp.symbols("x t")
    mu, sigma = sp.symbols("mu sigma")
    gbm = SymbolicSDE(state_vars=[x], drift=[mu * x], diffusion=[[sigma * x]], time_var=t)
    transformed = symbolic_ito(sp.log(x), [x], gbm)
    assert sp.simplify(transformed.a[0] - (mu - sp.Rational(1, 2) * sigma**2)) == 0
    assert sp.simplify(transformed.b[0, 0] - sigma) == 0


def test_ito_stratonovich_roundtrip_recovers_gbm_drift():
    x, t = sp.symbols("x t")
    mu, sigma = sp.symbols("mu sigma")
    ito_gbm = SymbolicSDE(state_vars=[x], drift=[mu * x], diffusion=[[sigma * x]], time_var=t)
    strato = ito_to_stratonovich(ito_gbm)
    recovered = stratonovich_to_ito(strato)
    assert sp.simplify(strato.a[0] - (mu - sp.Rational(1, 2) * sigma**2) * x) == 0
    assert sp.simplify(recovered.a[0] - mu * x) == 0
    assert "o_dW_1" in str(strato)


def test_fourier_cos_black_scholes_call():
    s0, k, rate, T, vol = 100.0, 100.0, 0.05, 1.0, 0.2

    def bs_cf(u):
        return np.exp(1j * u * (rate - 0.5 * vol**2) * T - 0.5 * vol**2 * u**2 * T)

    c1 = (rate - 0.5 * vol**2) * T
    c2 = (vol**2) * T
    price = FourierCOS().price_european(
        bs_cf, s0, k, rate, T, c1=c1, c2=c2, option_type="call"
    )
    assert abs(price - 10.45058) < 1e-4


def test_euler_maruyama_ornstein_uhlenbeck_finite_shape():
    grid = TimeGrid(start=0.0, end=1.0)

    def drift(t, x):
        return 1.5 * (0.1 - x)

    def diffusion(t, x):
        return 0.3 * np.ones_like(x)

    sde = SDE(drift=drift, diffusion=diffusion, x0=np.array([0.1]), grid=grid)
    times, paths = SDESolver(sde, seed=7).euler_maruyama(num_paths=32, steps=100)
    assert times.shape == (101,)
    assert paths.shape == (32, 101, 1)
    assert np.isfinite(paths).all()


def test_euler_maruyama_ornstein_uhlenbeck_moments():
    kappa, theta, sigma, x0, T = 1.5, 0.1, 0.3, 0.0, 1.0
    grid = TimeGrid(start=0.0, end=T)

    def drift(t, x):
        return kappa * (theta - x)

    def diffusion(t, x):
        return sigma * np.ones_like(x)

    sde = SDE(drift=drift, diffusion=diffusion, x0=np.array([x0]), grid=grid)
    _, paths = SDESolver(sde, seed=9).euler_maruyama(num_paths=20_000, steps=400)
    terminal = paths[:, -1, 0]
    expected_mean = theta + (x0 - theta) * np.exp(-kappa * T)
    expected_var = (sigma**2) / (2.0 * kappa) * (1.0 - np.exp(-2.0 * kappa * T))
    assert abs(float(np.mean(terminal)) - expected_mean) < 0.01
    assert abs(float(np.var(terminal, ddof=1)) - expected_var) / expected_var < 0.08


def test_milstein_is_closer_than_euler_on_gbm():
    s0, mu, sigma, T = 100.0, 0.05, 0.2, 1.0
    steps, num_paths = 32, 4000
    grid = TimeGrid(start=0.0, end=T)
    sde = SDE(
        drift=lambda t, x: mu * x,
        diffusion=lambda t, x: sigma * x,
        x0=np.array([s0]),
        grid=grid,
    )

    class CaptureRNG:
        def __init__(self, inner):
            self.inner = inner
            self.z = None

        def normal(self, size=None):
            self.z = self.inner.normal(size=size)
            return self.z

        def __getattr__(self, name):
            return getattr(self.inner, name)

    def strong_rmse(method_name: str) -> float:
        solver = SDESolver(sde, seed=1)
        capture = CaptureRNG(solver.rng)
        solver.rng = capture
        _, paths = getattr(solver, method_name)(num_paths, steps)
        dt = T / steps
        w_t = capture.z[:, :, 0].sum(axis=1) * np.sqrt(dt)
        exact = s0 * np.exp((mu - 0.5 * sigma**2) * T + sigma * w_t)
        return float(np.sqrt(np.mean((paths[:, -1, 0] - exact) ** 2)))

    euler_rmse = strong_rmse("euler_maruyama")
    milstein_rmse = strong_rmse("milstein")
    assert milstein_rmse < euler_rmse
    assert milstein_rmse < 0.1


def test_brownian_bridge_split_preserves_coarse_increment():
    dw = np.array([[0.4, -0.2], [0.1, 0.3]])
    z = np.array([[1.0, -0.5], [0.25, 0.75]])
    left, right = SDESolver.brownian_bridge_split(dw, dt=0.2, z=z)
    assert np.allclose(left + right, dw)
    expected_left = 0.5 * dw + np.sqrt(0.2 / 4.0) * z
    assert np.allclose(left, expected_left)


def test_adaptive_solver_refines_rejected_steps_and_keeps_bm_variance():
    grid = TimeGrid(start=0.0, end=1.0)
    drift_calls = {"n": 0}

    def drift(t, x):
        drift_calls["n"] += 1
        return np.zeros_like(x)

    def diffusion(t, x):
        # State-dependent diffusion makes Euler and Platen disagree.
        return 0.2 + 0.8 * np.abs(x)

    sde = SDE(drift=drift, diffusion=diffusion, x0=np.array([0.0]), grid=grid)
    times, paths = SDESolver(sde, seed=3).adaptive_solve(
        num_paths=400, tol=1e-5, dt_min=1e-4, dt_max=0.25
    )

    accepted_steps = len(times) - 1
    assert paths.shape[0] == 400
    assert accepted_steps >= 1
    assert drift_calls["n"] > accepted_steps
    assert np.isfinite(paths).all()
    assert abs(times[-1] - 1.0) < 1e-12

    bm = SDE(
        drift=lambda t, x: np.zeros_like(x),
        diffusion=lambda t, x: np.ones_like(x),
        x0=np.array([0.0]),
        grid=grid,
    )
    _, bm_paths = SDESolver(bm, seed=11).adaptive_solve(
        num_paths=3000, tol=1e-3, dt_min=1e-4, dt_max=0.1
    )
    variance = float(np.var(bm_paths[:, -1, 0], ddof=1))
    assert abs(variance - 1.0) < 0.08


def test_seed_makes_brownian_paths_reproducible():
    grid = TimeGrid(start=0.0, end=1.0)
    a = BrownianMotion(grid=grid, seed=99).simulate_paths(num_paths=4, steps=8)[1]
    b = BrownianMotion(grid=grid, seed=99).simulate_paths(num_paths=4, steps=8)[1]
    c = BrownianMotion(grid=grid, seed=100).simulate_paths(num_paths=4, steps=8)[1]
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_merton_risk_neutral_compensator_matches_forward():
    grid = TimeGrid(start=0.0, end=1.0)
    rate = 0.05
    mjd = MertonJumpDiffusion(
        grid=grid,
        mu=rate,
        sigma=0.2,
        S0=100.0,
        lam=1.0,
        jump_mean=-0.05,
        jump_std=0.1,
        measure="risk-neutral",
        seed=5,
    )
    terminal = mjd.sample_marginal(1.0, num_paths=50_000)[:, 0]
    expected = 100.0 * np.exp(rate * 1.0)
    assert abs(float(np.mean(terminal)) - expected) / expected < 0.02
