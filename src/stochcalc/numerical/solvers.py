from typing import List, Optional, Tuple
import numpy as np
from .sde import SDE
from ..core.rng import make_rng


class SDESolver:
    def __init__(self, sde: SDE, seed: Optional[int] = None):
        self.sde = sde
        self.seed = seed
        self.rng = make_rng(seed)

    def reseed(self, seed: Optional[int] = None) -> None:
        self.seed = seed
        self.rng = make_rng(seed)

    @staticmethod
    def _apply_boundary(
        x_next: np.ndarray,
        boundary: Optional[str],
        x_prev: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if boundary is None:
            return x_next
        if boundary == "reflect":
            # Instantaneous reflection through 0 via abs().
            return np.abs(x_next)
        if boundary == "absorb":
            # Clip at zero, then keep any coordinate that has already hit 0
            # frozen at 0 on later steps.
            clipped = np.maximum(x_next, 0.0)
            if x_prev is None:
                return clipped
            return np.where(x_prev <= 0.0, 0.0, clipped)
        raise ValueError("boundary must be None, 'reflect', or 'absorb'.")

    def _maybe_reseed(self, seed: Optional[int]) -> None:
        if seed is not None:
            self.reseed(seed)

    def euler_maruyama(
        self,
        num_paths: int,
        steps: Optional[int] = None,
        boundary: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        self._maybe_reseed(seed)
        times, dts = self.sde.grid.generate_steps(steps)
        n_steps = len(dts)

        paths = np.empty((num_paths, n_steps + 1, self.sde.dims))
        paths[:, 0, :] = self.sde.x0
        z = self.rng.normal(size=(num_paths, n_steps, self.sde.noise_dims))
        sqrt_dts = np.sqrt(dts)

        for n in range(n_steps):
            t = times[n]
            dt = dts[n]
            x = paths[:, n, :]
            dw = z[:, n, :] * sqrt_dts[n]

            drift = self.sde.drift(t, x)
            diffusion = self.sde.diffusion(t, x)

            if diffusion.ndim == 2:
                x_next = x + drift * dt + diffusion * dw
            else:
                x_next = x + drift * dt + np.einsum("pdm,pm->pd", diffusion, dw)

            paths[:, n + 1, :] = self._apply_boundary(x_next, boundary, paths[:, n, :])

        return times, paths

    def milstein(
        self,
        num_paths: int,
        steps: Optional[int] = None,
        h: float = 1e-5,
        boundary: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.sde.noise_dims != self.sde.dims:
            raise NotImplementedError("Milstein solver supports diagonal noise configurations.")

        self._maybe_reseed(seed)
        times, dts = self.sde.grid.generate_steps(steps)
        n_steps = len(dts)

        paths = np.empty((num_paths, n_steps + 1, self.sde.dims))
        paths[:, 0, :] = self.sde.x0
        z = self.rng.normal(size=(num_paths, n_steps, self.sde.dims))
        sqrt_dts = np.sqrt(dts)

        for n in range(n_steps):
            t = times[n]
            dt = dts[n]
            x = paths[:, n, :]
            dw = z[:, n, :] * sqrt_dts[n]

            drift = self.sde.drift(t, x)
            diffusion = self.sde.diffusion(t, x)

            db_dx = np.empty_like(diffusion)
            for i in range(self.sde.dims):
                perturb = np.zeros_like(x)
                perturb[:, i] = h
                b_high = self.sde.diffusion(t, x + perturb)
                b_low = self.sde.diffusion(t, x - perturb)
                db_dx[:, i] = (b_high[:, i] - b_low[:, i]) / (2 * h)

            milstein_corr = 0.5 * diffusion * db_dx * (dw**2 - dt)
            x_next = x + drift * dt + diffusion * dw + milstein_corr
            paths[:, n + 1, :] = self._apply_boundary(x_next, boundary, x)

        return times, paths

    def platen_rk10(
        self,
        num_paths: int,
        steps: Optional[int] = None,
        boundary: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.sde.noise_dims != self.sde.dims:
            raise NotImplementedError("Platen RK 1.0 supports diagonal noise configurations.")

        self._maybe_reseed(seed)
        times, dts = self.sde.grid.generate_steps(steps)
        n_steps = len(dts)

        paths = np.empty((num_paths, n_steps + 1, self.sde.dims))
        paths[:, 0, :] = self.sde.x0
        z = self.rng.normal(size=(num_paths, n_steps, self.sde.dims))
        sqrt_dts = np.sqrt(dts)

        for n in range(n_steps):
            t = times[n]
            dt = dts[n]
            x = paths[:, n, :]
            dw = z[:, n, :] * sqrt_dts[n]

            drift = self.sde.drift(t, x)
            diffusion = self.sde.diffusion(t, x)

            x_support = x + drift * dt + diffusion * sqrt_dts[n]
            b_support = self.sde.diffusion(t, x_support)

            platen_corr = (0.5 / sqrt_dts[n]) * (b_support - diffusion) * (dw**2 - dt)
            x_next = x + drift * dt + diffusion * dw + platen_corr
            paths[:, n + 1, :] = self._apply_boundary(x_next, boundary, x)

        return times, paths

    @staticmethod
    def brownian_bridge_split(
        dw: np.ndarray,
        dt: float,
        z: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Split a Brownian increment with a Brownian bridge.

        Given ``dw = W(t+dt) - W(t)``, the left increment over ``dt/2`` is
        ``dw/2 + sqrt(dt/4) * Z``. The right increment is the remainder, so
        the two halves sum to ``dw``.
        """
        dw_left = 0.5 * dw + np.sqrt(dt / 4.0) * z
        dw_right = dw - dw_left
        return dw_left, dw_right

    def adaptive_solve(
        self,
        num_paths: int,
        tol: float = 1e-3,
        dt_min: float = 1e-6,
        dt_max: float = 0.1,
        boundary: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Adaptive Euler/Platen stepper with Brownian-bridge refinement.

        A free candidate step draws ``dW ~ N(0, dt I)``. If the step is
        rejected, that increment is split by a Brownian bridge and the two
        half-steps are retried. The halves sum to the rejected increment, so
        the Wiener path stays consistent under refinement.
        """
        self._maybe_reseed(seed)
        t0 = self.sde.grid.start
        te = self.sde.grid.end
        t = t0
        free_dt = dt_max

        times: List[float] = [t]
        paths: List[np.ndarray] = [np.repeat(self.sde.x0[np.newaxis, :], num_paths, axis=0)]
        constrained: List[Tuple[float, np.ndarray]] = []

        while t < te - 1e-15:
            if constrained:
                dt, dw = constrained.pop(0)
            else:
                dt = min(free_dt, te - t)
                z = self.rng.normal(size=(num_paths, self.sde.noise_dims))
                dw = z * np.sqrt(dt)

            x = paths[-1]
            drift = self.sde.drift(t, x)
            diffusion = self.sde.diffusion(t, x)

            x_em = x + drift * dt + diffusion * dw

            sqrt_dt = np.sqrt(dt)
            x_support = x + drift * dt + diffusion * sqrt_dt
            b_support = self.sde.diffusion(t, x_support)
            corr = (0.5 / sqrt_dt) * (b_support - diffusion) * (dw**2 - dt)
            x_rk = x + drift * dt + diffusion * dw + corr

            error = np.linalg.norm(x_rk - x_em, axis=1)
            max_error = np.max(error)

            if max_error <= tol or dt <= dt_min:
                t += dt
                times.append(t)
                paths.append(self._apply_boundary(x_rk, boundary, paths[-1]))
                if not constrained:
                    factor = 0.85 * (tol / (max_error + 1e-16))**0.25
                    free_dt = float(np.clip(dt * factor, dt_min, dt_max))
            else:
                z_bridge = self.rng.normal(size=(num_paths, self.sde.noise_dims))
                dw_left, dw_right = self.brownian_bridge_split(dw, dt, z_bridge)
                half = 0.5 * dt
                constrained = [(half, dw_left), (half, dw_right)] + constrained

        times[-1] = te
        return np.array(times), np.swapaxes(np.array(paths), 0, 1)
