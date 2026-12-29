# stochcalc

[![CI](https://github.com/Diljit22/stoch/actions/workflows/ci.yml/badge.svg)](https://github.com/Diljit22/stoch/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

`stochcalc` is a Python library for stochastic processes, SDE solvers, and symbolic stochastic calculus.

It sits next to [optpricing](https://github.com/Diljit22/optpricing). This repository simulates paths and applies Ito calculus. Option pricing, calibration, and production Greeks live in `optpricing`.

---

## Features

- **Time grids:** continuous intervals and discrete event schedules.
- **Path simulators:** Brownian motion (with correlation), geometric Brownian motion, fractional Brownian motion, Gamma, Variance Gamma, compound Poisson, and Merton jump-diffusion. Uniform-grid fractional Brownian motion uses Davies-Harte; non-uniform grids use Cholesky. Continuous models and the Gaussian-jump models are vectorized over paths and steps.
- **SDE solvers:** Euler-Maruyama, Milstein, and Platen RK 1.0. An adaptive stepper refines a rejected Brownian increment with a Brownian bridge, including matrix diffusion.
- **Boundary maps:** `boundary="reflect"` applies `abs()`. `boundary="absorb"` clips at zero and holds a hit path at zero.
- **Symbolic calculus:** Ito's lemma, the infinitesimal generator, Ito-Stratonovich conversion, Girsanov transforms, the Doléans-Dade exponential, Lamperti transforms, Fokker-Planck, and Feynman-Kac. The Doléans-Dade map returns the closed system `(X, Y)` with `dY = Y dX`. Ito and Lamperti rewrite coefficients in the new state when the map inverts; otherwise Ito keeps the joint `(X, Y)` system.
- **Optional GPU solver:** `TorchSDESolver` is available after `pip install 'stochcalc[gpu]'`.
- **Small COS helper:** a Fang-Oosterlee expansion that takes the characteristic function and the cumulants from the caller. Use `optpricing` for pricing work.

Every simulator and solver accepts `seed=` so examples and tests are reproducible.

---

## Conventions

**Reflecting and absorbing barriers.** Reflection is `np.abs(x)`. Absorption clips at zero and then holds that coordinate at zero: once `x <= 0`, later steps stay at 0. First-passage times are a separate calculation.

**Merton drift.** `mu` is the drift of the continuous part of `dS/S`.

- `measure="physical"` (default) uses log-drift `mu - 0.5 sigma^2` and adds jumps with no compensator. The expected return is `mu + lam * kappa`, with `kappa = E[e^Y - 1]`.
- `measure="risk-neutral"` treats `mu` as the risk-free rate and subtracts the compensator `lam * kappa`, so the discounted spot is a martingale when the dividend yield is zero.

**Pricing.** The COS and Malliavin helpers illustrate characteristic functions and pathwise weights. Production pricing lives in `optpricing`.

---

## Installation

```bash
pip install -e .
```

GPU support is optional:

```bash
pip install -e ".[gpu]"
```

---

## Quick Start Examples

### 1. Merton jump-diffusion simulation

`TimeGrid(start=0.0, end=1.0)` is a continuous interval. `simulate_paths(..., steps=250)` builds the uniform mesh.

```python
import numpy as np
import matplotlib.pyplot as plt
from stochcalc import TimeGrid, MertonJumpDiffusion

# Continuous interval on [0, 1]; discretized below with steps=250
grid = TimeGrid(start=0.0, end=1.0)

# mu is the physical drift of the continuous part of dS/S
mjd = MertonJumpDiffusion(
    grid=grid,
    mu=0.05,
    sigma=0.2,
    S0=100.0,
    lam=2.0,            # 2 jumps per year on average
    jump_mean=-0.05,    # Jump mean size (log scale)
    jump_std=0.1,       # Jump volatility
    seed=42,
)

# Simulate 100 paths over 250 steps
times, paths = mjd.simulate_paths(num_paths=100, steps=250)

# Plot sample paths
plt.figure(figsize=(10, 5))
plt.plot(times, paths[:, :, 0].T, alpha=0.6)
plt.title("Merton Jump-Diffusion Path Simulation")
plt.xlabel("Time (t)")
plt.ylabel("Asset Price")
plt.grid(True)
plt.show()
```
>>> ![Figure 1](docs/Figure_1.png)

### 2. Symbolic Ito's Lemma & Stratonovich Conversion

```python
import sympy as sp
from stochcalc import SymbolicSDE, symbolic_ito, ito_to_stratonovich

# Define symbols
x, t = sp.symbols('x t')
mu, sigma = sp.symbols('mu sigma')

# 1. Initialize an Ito SDE (Geometric Brownian Motion)
gbm_ito = SymbolicSDE(
    state_vars=[x],
    drift=[mu * x],
    diffusion=[[sigma * x]],
    time_var=t
)

# 2. Apply Ito's Lemma to f(x) = log(x)
f = sp.log(x)
transformed = symbolic_ito(f, [x], gbm_ito)
print("Ito transformation of log(x):")
print(transformed)  # dY_1 = (mu - 0.5*sigma**2)*dt + (sigma)*dW_1

# 3. Convert original Ito SDE to its equivalent Stratonovich representation
gbm_strato = ito_to_stratonovich(gbm_ito)
print("\nEquivalent Stratonovich SDE:")
print(gbm_strato)  # dx = (x*(mu - 0.5*sigma**2))*dt + (sigma*x)*o_dW_1
```
>>> Ito transformation of log(x):
>>> dY_1 = (mu - 0.5*sigma**2)*dt + (sigma)*dW_1

>>> Equivalent Stratonovich SDE:
>>> dx = (x*(mu - 0.5*sigma**2))*dt + (sigma*x)*o_dW_1

### 3. COS expansion with caller-supplied cumulants

The helper needs the first two cumulants of `log(S_T / S0)`. For Black-Scholes those are `(r - 0.5 vol^2) T` and `vol^2 T`. For any other characteristic function, pass that model's cumulants.

```python
import numpy as np
from stochcalc import FourierCOS

# Market parameters
S0, K, rate, T, vol = 100.0, 100.0, 0.05, 1.0, 0.2

# Define Black-Scholes log-characteristic function
def bs_characteristic_function(u):
    return np.exp(1j * u * (rate - 0.5 * vol**2) * T - 0.5 * vol**2 * u**2 * T)

c1 = (rate - 0.5 * vol**2) * T
c2 = (vol**2) * T

# Initialize calculation engine
cos_engine = FourierCOS()
call_price = cos_engine.price_european(
    char_func=bs_characteristic_function,
    S0=S0, K=K, r=rate, T=T,
    c1=c1, c2=c2,
    option_type="call"
)

print(f"Fourier COS European Call Price: {call_price:.5f}")
```
>>> Fourier COS European Call Price: 10.45058

---

## Validation

Measured on the current tree with the seeds and path counts below. Monte Carlo rows are sampling results, not closed-form identities. The COS call matches the Black-Scholes value `10.45058357`. Reprint the Monte Carlo rows by running the same constructors with those seeds.

| Check | Setup | Reference | Measured | Abs. error |
| --- | --- | ---: | ---: | ---: |
| BM variance at `t=1` | 20,000 paths, `steps=1`, seed 42 | 1 | 1.009483 | 0.009483 |
| GBM terminal mean | `S0=100`, `mu=0.05`, `T=1`, 40,000 paths, seed 42 | 105.127110 | 105.240221 | 0.113112 |
| OU terminal mean | `kappa=1.5`, `theta=0.1`, `x0=0`, 20,000 paths, 400 steps, seed 9 | 0.077687 | 0.079441 | 0.001754 |
| OU terminal variance | same OU run | 0.028506 | 0.028877 | 0.000371 |
| Merton risk-neutral mean | `r=0.05`, 50,000 paths, seed 5 | 105.127110 | 105.266464 | 0.139354 |
| fBM variance at `t=1` | `H=0.7`, 4,000 paths, 64 steps, seed 21 | 1 | 0.975434 | 0.024566 |
| COS European call | `S=K=100`, `r=0.05`, `T=1`, `vol=0.2` | 10.450584 | 10.450584 | 0.000000 |
| Euler strong RMSE on GBM | 4,000 paths, 32 steps, seed 1, same Brownian path | exact terminal | 0.535829 | — |
| Milstein strong RMSE on GBM | same paths and seed | exact terminal | 0.037084 | — |
| Malliavin call delta | 200,000 paths, seed 7 | 0.636831 | 0.636398 | 0.000433 |
| Malliavin call gamma | same run | 0.018762 | 0.018693 | 0.000069 |
| Ito of `log` GBM | symbolic | `mu - sigma^2/2`, diffusion `sigma` | exact | 0 |

Milstein is closer to the exact GBM terminal value than Euler-Maruyama on the shared Brownian path. Ito's lemma on `log` of GBM returns drift `mu - 0.5 sigma^2` and diffusion `sigma`.

---

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The suite checks the validation table, Ito and Stratonovich identities, Doléans-Dade and Lamperti identities, Euler-Maruyama on Ornstein-Uhlenbeck, Brownian-bridge refinement of a rejected adaptive increment, and that the README examples print the lines above.

---

## License

MIT. See [LICENSE](LICENSE).
