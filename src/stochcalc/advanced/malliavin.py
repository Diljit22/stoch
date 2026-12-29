from typing import Callable, Dict, Optional, Tuple
import numpy as np
from ..core.rng import make_rng


class MalliavinGreeks:
    """Black-Scholes pathwise Delta and Gamma via Malliavin weights.

    This is a Monte Carlo illustration. Production Greeks live in optpricing.
    """

    def __init__(self, S0: float, r: float, sigma: float, T: float, seed: Optional[int] = None):
        self.S0 = S0
        self.r = r
        self.sigma = sigma
        self.T = T
        self.seed = seed
        self.rng = make_rng(seed)

    def compute_greeks(
        self,
        payoff_fn: Callable[[np.ndarray], np.ndarray],
        num_paths: int = 500_000,
        seed: Optional[int] = None,
    ) -> Tuple[float, float, Dict[str, float]]:
        if seed is not None:
            self.seed = seed
            self.rng = make_rng(seed)

        w_t = self.rng.normal(loc=0.0, scale=np.sqrt(self.T), size=num_paths)
        drift = (self.r - 0.5 * self.sigma**2) * self.T
        s_t = self.S0 * np.exp(drift + self.sigma * w_t)

        payoffs = payoff_fn(s_t)
        discount = np.exp(-self.r * self.T)

        weight_delta = w_t / (self.S0 * self.sigma * self.T)
        weight_gamma = (w_t**2 - self.sigma * self.T * w_t - self.T) / (
            self.S0**2 * self.sigma**2 * self.T**2
        )

        delta_estimates = discount * payoffs * weight_delta
        gamma_estimates = discount * payoffs * weight_gamma

        delta = float(np.mean(delta_estimates))
        gamma = float(np.mean(gamma_estimates))

        delta_se = float(np.std(delta_estimates) / np.sqrt(num_paths))
        gamma_se = float(np.std(gamma_estimates) / np.sqrt(num_paths))

        return delta, gamma, {
            "delta_se": delta_se,
            "gamma_se": gamma_se,
            "delta_95_lower": delta - 1.96 * delta_se,
            "delta_95_upper": delta + 1.96 * delta_se,
            "gamma_95_lower": gamma - 1.96 * gamma_se,
            "gamma_95_upper": gamma + 1.96 * gamma_se,
        }
