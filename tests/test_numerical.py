import pytest
import numpy as np
from stochcalc import TimeGrid, SDE, SDESolver

@pytest.fixture
def custom_sde():
    grid = TimeGrid(start=0.0, end=1.0)
    # Simple Ornstein-Uhlenbeck Process
    def drift(t, x): return 1.0 * (0.05 - x)
    def diff(t, x): return 0.2 * np.ones_like(x)
    return SDE(drift=drift, diffusion=diff, x0=np.array([0.05]), grid=grid)

def test_euler_maruyama_boundaries(custom_sde):
    solver = SDESolver(custom_sde, seed=1)
    
    # Test Reflective boundary
    _, paths_reflect = solver.euler_maruyama(num_paths=10, steps=10, boundary="reflect")
    assert np.all(paths_reflect >= 0.0)
    
    # Test Absorbing boundary
    _, paths_absorb = solver.euler_maruyama(num_paths=10, steps=10, boundary="absorb")
    assert np.all(paths_absorb >= 0.0)


def test_absorbing_barrier_is_sticky():
    grid = TimeGrid(start=0.0, end=1.0)

    def drift(t, x):
        return -4.0 * np.ones_like(x)

    def diffusion(t, x):
        return 0.8 * np.ones_like(x)

    sde = SDE(drift=drift, diffusion=diffusion, x0=np.array([0.05]), grid=grid)
    _, paths = SDESolver(sde, seed=2).euler_maruyama(
        num_paths=40, steps=80, boundary="absorb"
    )

    hit_any = False
    for path in paths[:, :, 0]:
        hits = np.where(path <= 0.0)[0]
        if hits.size == 0:
            continue
        hit_any = True
        after = path[hits[0] :]
        assert np.all(after == 0.0)
    assert hit_any

def test_milstein_and_platen(custom_sde):
    solver = SDESolver(custom_sde)
    _, paths_mil = solver.milstein(num_paths=5, steps=10)
    assert paths_mil.shape == (5, 11, 1)
    
    _, paths_plat = solver.platen_rk10(num_paths=5, steps=10)
    assert paths_plat.shape == (5, 11, 1)

def test_adaptive_solve(custom_sde):
    solver = SDESolver(custom_sde)
    times, paths = solver.adaptive_solve(num_paths=5, tol=1e-2)
    assert len(times) > 1
    assert paths.shape[0] == 5
    assert paths.shape[1] == len(times)


def test_scalar_x0_and_coefficient_shapes():
    grid = TimeGrid(start=0.0, end=1.0)
    sde = SDE(
        drift=lambda t, x: -0.5,
        diffusion=lambda t, x: 0.2,
        x0=0.1,
        grid=grid,
    )
    assert sde.dims == 1
    assert sde.x0.shape == (1,)

    times, paths = SDESolver(sde, seed=4).euler_maruyama(num_paths=16, steps=20)
    assert times.shape == (21,)
    assert paths.shape == (16, 21, 1)
    assert np.isfinite(paths).all()
    assert np.allclose(paths[:, 0, 0], 0.1)

    _, milstein_paths = SDESolver(sde, seed=4).milstein(num_paths=8, steps=10)
    assert milstein_paths.shape == (8, 11, 1)

    vector_sde = SDE(
        drift=lambda t, x: np.array([0.0, 0.1]),
        diffusion=lambda t, x: np.array([0.2, 0.3]),
        x0=np.array([1.0, -1.0]),
        grid=grid,
    )
    _, vector_paths = SDESolver(vector_sde, seed=5).euler_maruyama(num_paths=6, steps=12)
    assert vector_paths.shape == (6, 13, 2)
    assert np.isfinite(vector_paths).all()


def test_adaptive_solve_matrix_diffusion_correlated_brownian():
    grid = TimeGrid(start=0.0, end=1.0)
    rho = 0.5

    def drift(t, x):
        return np.zeros_like(x)

    def diffusion(t, x):
        out = np.zeros((x.shape[0], 2, 2))
        out[:, 0, 0] = 1.0
        out[:, 1, 0] = rho
        out[:, 1, 1] = np.sqrt(1.0 - rho**2)
        return out

    sde = SDE(drift=drift, diffusion=diffusion, x0=np.array([0.0, 0.0]), grid=grid, noise_dims=2)
    times, paths = SDESolver(sde, seed=12).adaptive_solve(
        num_paths=2500, tol=1e-3, dt_min=1e-3, dt_max=0.1
    )
    assert paths.shape[0] == 2500
    assert paths.shape[2] == 2
    assert np.isfinite(paths).all()
    assert abs(times[-1] - 1.0) < 1e-12
    terminal = paths[:, -1, :]
    assert abs(float(np.var(terminal[:, 0], ddof=1)) - 1.0) < 0.1
    assert abs(float(np.var(terminal[:, 1], ddof=1)) - 1.0) < 0.1
    corr = float(np.corrcoef(terminal[:, 0], terminal[:, 1])[0, 1])
    assert abs(corr - rho) < 0.08