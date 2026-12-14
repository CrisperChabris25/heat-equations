"""Tests for the heat-equation solvers and exact solutions.

The main checks are convergence tests: halving dx should cut the error by the
factor predicted by the method's order of accuracy.
"""

import numpy as np
import pytest

from pdes import exact, heat
from pdes.convergence import fitted_order, pairwise_orders
from pdes.grid import make_time_steps

L, K, T = 1.0, 1.0, 0.1
NX_LIST = [11, 21, 41, 81]


def max_errors(solver, f, b, dt_rule):
    dxs, errs = [], []
    for nx in NX_LIST:
        dx = L / (nx - 1)
        x, _, U = solver(f, L, K, nx, dt_rule(dx), T)
        errs.append(np.abs(U[-1] - exact.heat_exact(x, T, L, K, b)).max())
        dxs.append(dx)
    return np.array(dxs), np.array(errs)


# ---------------------------------------------------------------- helpers ---

def test_thomas_matches_dense_solve():
    rng = np.random.default_rng(0)
    m = 30
    lower, upper = rng.normal(size=m - 1), rng.normal(size=m - 1)
    diag = 4 + rng.random(m)  # diagonally dominant
    rhs = rng.normal(size=m)
    A = np.diag(diag) + np.diag(lower, -1) + np.diag(upper, 1)
    np.testing.assert_allclose(heat.thomas_solve(lower, diag, upper, rhs),
                               np.linalg.solve(A, rhs), rtol=1e-12)


def test_time_steps_land_on_t_final():
    dt, nt, steps = make_time_steps(0.03, 0.1, [0.0, 0.05, 0.1])
    assert nt * dt == pytest.approx(0.1)
    assert dt <= 0.03
    assert steps[0] == 0 and steps[-1] == nt


# ---------------------------------------------------------- exact solution --

def test_hat_coefficients_match_numerical_integration():
    analytic = exact.hat_coefficients(L, 50, peak=0.3)
    numeric = exact.sine_coefficients(exact.hat(L, peak=0.3), L, 50)
    np.testing.assert_allclose(numeric, analytic, atol=1e-7)


def test_exact_series_reproduces_initial_hat():
    x = np.linspace(0, L, 101)
    b = exact.hat_coefficients(L, 2000)
    # Truncation error for a kink is O(1/N), so allow a small tolerance.
    assert np.abs(exact.heat_exact(x, 0.0, L, K, b) - exact.hat(L)(x)).max() < 1e-3


def test_single_mode_decays_at_the_right_rate():
    x = np.linspace(0, L, 21)
    u = exact.heat_exact(x, T, L, K, exact.single_mode_coefficients(1))
    np.testing.assert_allclose(u, np.exp(-K * np.pi**2 * T) * np.sin(np.pi * x),
                               atol=1e-14)


# ------------------------------------------------------------- convergence --

@pytest.mark.parametrize("case", ["sine", "hat"])
def test_ftcs_is_second_order_in_dx(case):
    f, b = ((exact.sine_mode(L), exact.single_mode_coefficients(1)) if case == "sine"
            else (exact.hat(L), exact.hat_coefficients(L, 400)))
    dxs, errs = max_errors(heat.solve_ftcs, f, b, lambda dx: 0.4 * dx**2 / K)
    assert np.all(np.diff(errs) < 0), "error must decrease as the grid is refined"
    assert pairwise_orders(dxs, errs)[-1] == pytest.approx(2.0, abs=0.1)
    assert fitted_order(dxs, errs) == pytest.approx(2.0, abs=0.1)


def test_crank_nicolson_is_second_order_with_dt_proportional_to_dx():
    dxs, errs = max_errors(heat.solve_crank_nicolson, exact.sine_mode(L),
                           exact.single_mode_coefficients(1), lambda dx: 0.5 * dx)
    assert np.all(np.diff(errs) < 0)
    assert pairwise_orders(dxs, errs)[-1] == pytest.approx(2.0, abs=0.1)


def test_crank_nicolson_order_drops_for_hat_with_large_r():
    """Documented behaviour, not a bug: with a kink and r = k dt/dx² -> ∞,
    the barely-damped high modes reduce CN to first order (see README)."""
    dxs, errs = max_errors(heat.solve_crank_nicolson, exact.hat(L),
                           exact.hat_coefficients(L, 400), lambda dx: 0.5 * dx)
    assert fitted_order(dxs, errs) == pytest.approx(1.0, abs=0.15)


# --------------------------------------------------------------- stability --

def test_ftcs_stable_below_half_unstable_above():
    nx = 41
    dx = L / (nx - 1)
    f = exact.hat(L)
    _, _, U_ok = heat.solve_ftcs(f, L, K, nx, 0.48 * dx**2 / K, T)
    with pytest.warns(RuntimeWarning, match="unstable"):
        _, _, U_bad = heat.solve_ftcs(f, L, K, nx, 0.52 * dx**2 / K, T)
    assert np.abs(U_ok).max() <= 1.0
    assert np.abs(U_bad).max() > 1e3


def test_crank_nicolson_stable_for_large_r():
    nx = 41
    dx = L / (nx - 1)
    _, _, U = heat.solve_crank_nicolson(exact.hat(L), L, K, nx, 50 * dx**2 / K, T)
    assert np.abs(U).max() <= 1.0
