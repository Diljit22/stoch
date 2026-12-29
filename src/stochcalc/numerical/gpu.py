from typing import Callable, Optional, Tuple

try:
    import torch
except ImportError as exc:
    raise ImportError(
        "TorchSDESolver requires PyTorch. Install it with: pip install 'stochcalc[gpu]'"
    ) from exc

import numpy as np


class TorchSDESolver:
    def __init__(
        self,
        drift_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        diff_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        x0: torch.Tensor,
        t_span: Tuple[float, float] = (0.0, 1.0),
        seed: Optional[int] = None,
    ):
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.drift = drift_fn
        self.diff = diff_fn
        self.seed = seed
        if seed is not None:
            torch.manual_seed(seed)

        if isinstance(x0, torch.Tensor):
            self.x0 = x0.clone().detach().to(dtype=torch.float32, device=self.device)
        else:
            self.x0 = torch.tensor(x0, dtype=torch.float32, device=self.device)

        self.t_span = t_span
        self.dims = len(self.x0)

    def solve_euler_maruyama(
        self,
        num_paths: int,
        steps: int,
        seed: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if seed is not None:
            torch.manual_seed(seed)
            self.seed = seed

        t0, te = self.t_span
        dt = (te - t0) / steps
        times = torch.linspace(t0, te, steps + 1, device=self.device)

        paths = torch.empty((num_paths, steps + 1, self.dims), device=self.device)
        paths[:, 0, :] = self.x0

        dw = torch.normal(
            mean=0.0,
            std=float(np.sqrt(dt)),
            size=(num_paths, steps, self.dims),
            device=self.device,
        )
        dt_tensor = torch.tensor(dt, device=self.device)

        for n in range(steps):
            t = times[n]
            x = paths[:, n, :]

            drift = self.drift(t, x)
            diffusion = self.diff(t, x)

            paths[:, n + 1, :] = x + drift * dt_tensor + diffusion * dw[:, n, :]

        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()

        return times.cpu(), paths.cpu()
