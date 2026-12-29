import pytest
import sympy as sp
from stochcalc import (
    SymbolicSDE, symbolic_ito, infinitesimal_generator, 
    quadratic_covariation, stochastic_product_rule, 
    stratonovich_to_ito, ito_to_stratonovich, girsanov_density_process,
    doleans_dade_exponential,
    lamperti_transform,
)

@pytest.fixture
def geometric_sde():
    x, t = sp.symbols('x t')
    mu, sigma = sp.symbols('mu sigma')
    return SymbolicSDE(state_vars=[x], drift=[mu * x], diffusion=[[sigma * x]], time_var=t)

def test_symbolic_representation(geometric_sde):
    rep = str(geometric_sde)
    assert "dx = (mu*x)*dt + (sigma*x)*dW_1" in rep
    latex_rep = geometric_sde.to_latex()
    assert "left" in latex_rep or "right" in latex_rep

def test_ito_transformation(geometric_sde):
    x = sp.Symbol('x')
    f = sp.log(x)
    transformed = symbolic_ito(f, [x], geometric_sde)
    # d(log(X)) = (mu - 0.5 * sigma^2)*dt + sigma * dW
    assert sp.simplify(transformed.a[0] - (sp.Symbol('mu') - 0.5 * sp.Symbol('sigma')**2)) == 0
    assert transformed.b[0, 0] == sp.Symbol('sigma')
    assert not transformed.a[0].has(x)
    assert list(transformed.x) == [sp.Symbol("Y_1")]


def test_ito_square_gbm_is_written_in_y(geometric_sde):
    x = sp.Symbol("x")
    mu, sigma = sp.symbols("mu sigma")
    transformed = symbolic_ito(x**2, [x], geometric_sde)
    y = sp.Symbol("Y_1")
    # d(X^2) = (2 mu + sigma^2) X^2 dt + 2 sigma X^2 dW
    assert list(transformed.x) == [y]
    assert not transformed.a[0].has(x)
    assert sp.simplify(transformed.a[0] - (2 * mu + sigma**2) * y) == 0
    assert sp.simplify(transformed.b[0, 0] - 2 * sigma * y) == 0


def test_ito_product_of_independent_bms_keeps_closed_system():
    x1, x2, t = sp.symbols("x1 x2 t")
    sde = SymbolicSDE(
        state_vars=[x1, x2],
        drift=[0, 0],
        diffusion=[[1, 0], [0, 1]],
        time_var=t,
    )
    transformed = symbolic_ito(x1 * x2, [x1, x2], sde)
    y = sp.Symbol("Y_1")
    # Inversion of Y = x1 x2 is not unique, so the joint system is returned.
    assert list(transformed.x) == [x1, x2, y]
    assert transformed.a[2] == 0
    assert sp.simplify(transformed.b[2, 0] - x2) == 0
    assert sp.simplify(transformed.b[2, 1] - x1) == 0

def test_infinitesimal_generator(geometric_sde):
    x = sp.Symbol('x')
    f = x**2
    gen = infinitesimal_generator(f, [x], geometric_sde)
    mu, sigma = sp.symbols('mu sigma')
    expected = 2 * mu * x**2 + sigma**2 * x**2
    assert sp.simplify(gen - expected) == 0

def test_stratonovich_conversions():
    x, t = sp.symbols('x t')
    mu, sigma = sp.symbols('mu sigma')
    # Let's create an Ito Gbm: dx = mu*x dt + sigma*x dW
    ito_gbm = SymbolicSDE(state_vars=[x], drift=[mu * x], diffusion=[[sigma * x]], time_var=t)
    
    # Convert Ito to Stratonovich: a_strato = a_ito - 0.5 * b * db_dx = mu*x - 0.5 * sigma*x * sigma = (mu - 0.5*sigma^2)*x
    strato_sde = ito_to_stratonovich(ito_gbm)
    assert sp.simplify(strato_sde.a[0] - (mu - 0.5 * sigma**2) * x) == 0
    
    # Converting it back should yield the original drift mu*x
    back_to_ito = stratonovich_to_ito(strato_sde)
    assert sp.simplify(back_to_ito.a[0] - mu * x) == 0
    assert "o_dW_1" in str(strato_sde)
    assert "dW_1" in str(back_to_ito)

def test_girsanov_density(geometric_sde):
    theta = sp.Symbol('theta')
    density_sde = girsanov_density_process(geometric_sde, [theta])
    # dZ = -Z * theta * dW
    Z = sp.Symbol('Z')
    assert density_sde.a[0] == 0
    assert density_sde.b[0, 0] == -Z * theta


def test_doleans_dade_brownian_motion_is_driftless():
    x, t = sp.symbols("x t")
    bm = SymbolicSDE(state_vars=[x], drift=[0], diffusion=[[1]], time_var=t)
    system = doleans_dade_exponential(bm)
    y = sp.Symbol("Y_1")

    assert list(system.x) == [x, y]
    # dX = dW, dY = Y dW. The stochastic exponential of BM is driftless.
    assert system.a[0] == 0
    assert system.b[0, 0] == 1
    assert system.a[1] == 0
    assert sp.simplify(system.b[1, 0] - y) == 0

    ordinary = symbolic_ito(sp.exp(x), [x], bm)
    # Ordinary exponential of BM: dY = (1/2) Y dt + Y dW, with Y = exp(x).
    assert list(ordinary.x) == [y]
    assert sp.simplify(ordinary.a[0] - sp.Rational(1, 2) * y) == 0
    assert sp.simplify(ordinary.b[0, 0] - y) == 0


def test_doleans_dade_gbm_keeps_closed_coefficients(geometric_sde):
    system = doleans_dade_exponential(geometric_sde)
    x = sp.Symbol("x")
    y = sp.Symbol("Y_1")
    mu, sigma = sp.symbols("mu sigma")

    assert list(system.x) == [x, y]
    assert sp.simplify(system.a[0] - mu * x) == 0
    assert sp.simplify(system.a[1] - y * mu * x) == 0
    assert sp.simplify(system.b[1, 0] - y * sigma * x) == 0
    assert system.a[1].has(x)
    assert system.a[1].has(y)


def test_doleans_dade_avoids_state_name_collision():
    y, t = sp.symbols("Y_1 t")
    sde = SymbolicSDE(state_vars=[y], drift=[0], diffusion=[[1]], time_var=t)
    system = doleans_dade_exponential(sde)
    names = [str(var) for var in system.x]
    assert names[0] == "Y_1"
    assert names[1] != "Y_1"
    assert len(set(names)) == 2
    exp_state = system.x[1]
    assert system.a[1] == 0
    assert sp.simplify(system.b[1, 0] - exp_state) == 0


def test_lamperti_gbm_drift_is_constant():
    x, t = sp.symbols("x t")
    mu, sigma = sp.symbols("mu sigma", positive=True)
    gbm = SymbolicSDE(state_vars=[x], drift=[mu * x], diffusion=[[sigma * x]], time_var=t)
    transformed = lamperti_transform(gbm)
    y = sp.Symbol("Y_1")
    assert transformed.x[0] == y
    assert not transformed.a[0].has(x)
    assert sp.simplify(transformed.a[0] - (mu / sigma - sigma / 2)) == 0
    assert transformed.b[0, 0] == 1


def test_lamperti_ou_drift_is_written_in_y():
    x, t = sp.symbols("x t")
    theta, mean, sigma = sp.symbols("theta m sigma", positive=True)
    ou = SymbolicSDE(
        state_vars=[x],
        drift=[theta * (mean - x)],
        diffusion=[[sigma]],
        time_var=t,
    )
    transformed = lamperti_transform(ou)
    y = sp.Symbol("Y_1")
    expected = theta * (mean - sigma * y) / sigma
    assert not transformed.a[0].has(x)
    assert sp.simplify(transformed.a[0] - expected) == 0
    assert transformed.b[0, 0] == 1


def test_lamperti_cir_drift_uses_positive_y():
    x, t = sp.symbols("x t", positive=True)
    kappa, mean, sigma = sp.symbols("kappa m sigma", positive=True)
    cir = SymbolicSDE(
        state_vars=[x],
        drift=[kappa * (mean - x)],
        diffusion=[[sigma * sp.sqrt(x)]],
        time_var=t,
    )
    transformed = lamperti_transform(cir)
    y = sp.Symbol("Y_1")
    expected = -y * kappa / 2 + 2 * kappa * mean / (y * sigma**2) - sp.Rational(1, 2) / y
    assert not transformed.a[0].has(x)
    assert "sqrt(Y_1**2)" not in str(transformed.a[0])
    assert sp.simplify(transformed.a[0] - expected) == 0
    assert transformed.b[0, 0] == 1