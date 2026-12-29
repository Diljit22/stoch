from typing import Optional, Tuple
import numpy as np
from .base import StochasticProcess
from ..core.index import TimeGrid


def _sum_normal_jumps(
    rng: np.random.Generator,
    counts: np.ndarray,
    jump_mean: float,
    jump_std: float,
) -> np.ndarray:
    """Sum of ``n`` i.i.d. N(jump_mean, jump_std^2) draws, vectorized over ``counts``."""
    counts = np.asarray(counts)
    scale = np.sqrt(counts, dtype=np.float64) * jump_std
    return rng.normal(loc=counts * jump_mean, scale=scale)


class GammaProcess(StochasticProcess):
    def __init__(self, grid: TimeGrid, mu: float, nu: float, seed: Optional[int] = None):
        super().__init__(grid, dims=1, seed=seed)
        self.mu = mu
        self.nu = nu

    def sample_marginal(self, t: float, num_paths: int) -> np.ndarray:
        dt = t - self.grid.start
        shape = np.broadcast_to(dt / self.nu, (num_paths, 1))
        scale = self.mu * self.nu
        return self.rng.gamma(shape, scale)

    def simulate_paths(self, num_paths: int, steps: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        times, dts = self.grid.generate_steps(steps)
        n_steps = len(dts)

        paths = np.zeros((num_paths, n_steps + 1, self.dims))
        shape = np.broadcast_to(dts[np.newaxis, :, np.newaxis] / self.nu, (num_paths, n_steps, self.dims))
        scale = self.mu * self.nu

        increments = self.rng.gamma(shape, scale)
        paths[:, 1:, :] = np.cumsum(increments, axis=1)
        return times, paths


class VarianceGammaProcess(StochasticProcess):
    def __init__(self, grid: TimeGrid, theta: float, sigma: float, nu: float, seed: Optional[int] = None):
        super().__init__(grid, dims=1, seed=seed)
        self.theta = theta
        self.sigma = sigma
        self.nu = nu

    def sample_marginal(self, t: float, num_paths: int) -> np.ndarray:
        dt = t - self.grid.start
        shape = np.broadcast_to(dt / self.nu, (num_paths, 1))
        g = self.rng.gamma(shape, self.nu)
        z = self.rng.normal(size=(num_paths, 1))
        return self.theta * g + self.sigma * np.sqrt(g) * z

    def simulate_paths(self, num_paths: int, steps: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        times, dts = self.grid.generate_steps(steps)
        n_steps = len(dts)

        paths = np.zeros((num_paths, n_steps + 1, self.dims))
        shape = np.broadcast_to(dts[np.newaxis, :, np.newaxis] / self.nu, (num_paths, n_steps, self.dims))
        dg = self.rng.gamma(shape, self.nu)
        z = self.rng.normal(size=(num_paths, n_steps, self.dims))

        increments = self.theta * dg + self.sigma * np.sqrt(dg) * z
        paths[:, 1:, :] = np.cumsum(increments, axis=1)
        return times, paths


class CompoundPoissonProcess(StochasticProcess):
    def __init__(
        self,
        grid: TimeGrid,
        lam: float,
        jump_mean: float,
        jump_std: float,
        seed: Optional[int] = None,
    ):
        super().__init__(grid, dims=1, seed=seed)
        self.lam = lam
        self.jump_mean = jump_mean
        self.jump_std = jump_std

    def sample_marginal(self, t: float, num_paths: int) -> np.ndarray:
        dt = t - self.grid.start
        counts = self.rng.poisson(self.lam * dt, size=num_paths)
        samples = _sum_normal_jumps(self.rng, counts, self.jump_mean, self.jump_std)
        return samples.reshape(num_paths, 1)

    def simulate_paths(self, num_paths: int, steps: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        times, dts = self.grid.generate_steps(steps)
        n_steps = len(dts)

        counts = self.rng.poisson(self.lam * dts, size=(num_paths, n_steps))
        increments = _sum_normal_jumps(self.rng, counts, self.jump_mean, self.jump_std)

        paths = np.zeros((num_paths, n_steps + 1, self.dims))
        paths[:, 1:, 0] = np.cumsum(increments, axis=1)
        return times, paths


class MertonJumpDiffusion(StochasticProcess):
    """Merton jump-diffusion for a spot price.

    ``mu`` is the drift of the continuous part of ``dS/S``.

    * ``measure="physical"`` (default): log increments use ``mu - 0.5 sigma^2``
      and jumps are added with no compensator. The expected return is
      ``mu + lam * kappa``, where ``kappa = E[e^Y - 1]``.
    * ``measure="risk-neutral"``: ``mu`` is the risk-free rate. The compensator
      ``lam * kappa`` is subtracted so the discounted spot is a martingale
      (zero dividend yield).
    """

    def __init__(
        self,
        grid: TimeGrid,
        mu: float,
        sigma: float,
        S0: float,
        lam: float,
        jump_mean: float,
        jump_std: float,
        measure: str = "physical",
        seed: Optional[int] = None,
    ):
        super().__init__(grid, dims=1, seed=seed)
        if measure not in ("physical", "risk-neutral"):
            raise ValueError("measure must be 'physical' or 'risk-neutral'.")
        self.mu = mu
        self.sigma = sigma
        self.S0 = S0
        self.lam = lam
        self.jump_mean = jump_mean
        self.jump_std = jump_std
        self.measure = measure

    @property
    def jump_compensator(self) -> float:
        """kappa = E[e^Y - 1] for Y ~ Normal(jump_mean, jump_std^2)."""
        return float(np.exp(self.jump_mean + 0.5 * self.jump_std**2) - 1.0)

    def _log_drift(self) -> float:
        drift = self.mu - 0.5 * self.sigma**2
        if self.measure == "risk-neutral":
            drift -= self.lam * self.jump_compensator
        return drift

    def sample_marginal(self, t: float, num_paths: int) -> np.ndarray:
        dt = t - self.grid.start
        z = self.rng.normal(size=num_paths)
        continuous = self._log_drift() * dt + self.sigma * np.sqrt(dt) * z
        counts = self.rng.poisson(self.lam * dt, size=num_paths)
        jumps = _sum_normal_jumps(self.rng, counts, self.jump_mean, self.jump_std)
        return (self.S0 * np.exp(continuous + jumps)).reshape(num_paths, 1)

    def simulate_paths(self, num_paths: int, steps: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        times, dts = self.grid.generate_steps(steps)
        n_steps = len(dts)

        z = self.rng.normal(size=(num_paths, n_steps))
        counts = self.rng.poisson(self.lam * dts, size=(num_paths, n_steps))
        jumps = _sum_normal_jumps(self.rng, counts, self.jump_mean, self.jump_std)
        log_increments = (
            self._log_drift() * dts
            + self.sigma * np.sqrt(dts) * z
            + jumps
        )

        paths = np.empty((num_paths, n_steps + 1, self.dims))
        paths[:, 0, 0] = self.S0
        paths[:, 1:, 0] = self.S0 * np.exp(np.cumsum(log_increments, axis=1))
        return times, paths
