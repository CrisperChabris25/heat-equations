"""Tests for the wave-equation solver and exact solutions."""

import numpy as np
import pytest

from pdes import exact, wave
from pdes.convergence import fitted_order, pairwise_orders

L, C_SPEED, T = 1.0, 1.0, 0.75
NX_LIST = [21, 41, 81, 161]


def max_errors(f, g, u_exact, courant=0.5, first_step="taylor", nx_list=NX_LIST):
    dxs, errs = [], []
    for nx in nx_list:
        dx = L / (nx - 1)
        x, _, U = wave.solve_leapfrog(f, g, L, C_SPEED, nx, courant * dx / C_SPEED, T,
                                      first_step=first_step)
        errs.append(np.abs(U[-1] - u_exact(x, T)).max())
        dxs.append(dx)
    return np.array(dxs), np.array(errs)


# A standing mode with both an initial displacement and an initial velocity:
#   u = sin(πx) cos(πt) + sin(2πx) sin(2πt) / (2π)
f_mixed = exact.sine_mode(L, 1)
g_mixed = exact.sine_mode(L, 2)


def u_mixed(x, t):
    return exact.wave_exact(x, t, L, C_SPEED, disp_coeffs=[1.0, 0.0], vel_coeffs=[0.0, 1.0])


# ---------------------------------------------------------- exact solution --

def test_wave_exact_matches_hand_formula():
    x = np.linspace(0, L, 31)
    t = 0.3
    by_hand = (np.sin(np.pi * x) * np.cos(np.pi * t)
               + np.sin(2 * np.pi * x) * np.sin(2 * np.pi * t) / (2 * np.pi))
    np.testing.assert_allclose(u_mixed(x, t), by_hand, atol=1e-14)


def test_fourier_series_agrees_with_dalembert():
    x = np.linspace(0, L, 201)
    pluck = exact.hat(L, peak=0.3)
    b = exact.hat_coefficients(L, 4000, peak=0.3)
    for t in [0.0, 0.2, 0.7, 1.3]:
        diff = exact.wave_exact(x, t, L, C_SPEED, b) - exact.wave_dalembert(x, t, L, C_SPEED, pluck)
        assert np.abs(diff).max() < 1e-3  # truncation error ~ 1/N


# ------------------------------------------------------------- convergence --

def test_leapfrog_is_second_order_with_initial_velocity():
    dxs, errs = max_errors(f_mixed, g_mixed, u_mixed)
    assert np.all(np.diff(errs) < 0)
    assert pairwise_orders(dxs, errs)[-1] == pytest.approx(2.0, abs=0.1)
    assert fitted_order(dxs, errs) == pytest.approx(2.0, abs=0.1)


def test_naive_first_step_is_only_first_order():
    dxs, errs = max_errors(f_mixed, g_mixed, u_mixed, first_step="naive")
    assert np.all(np.diff(errs) < 0)
    assert pairwise_orders(dxs, errs)[-1] == pytest.approx(1.0, abs=0.1)


def test_plucked_string_converges_at_reduced_rate():
    """Kinks reduce leapfrog to roughly order 2/3 in the max norm (see README)."""
    pluck = exact.hat(L)
    dxs, errs = max_errors(pluck, None,
                           lambda x, t: exact.wave_dalembert(x, t, L, C_SPEED, pluck),
                           nx_list=[41, 81, 161, 321, 641])
    assert np.all(np.diff(errs) < 0)
    assert 0.5 < fitted_order(dxs, errs) < 0.85


def test_magic_time_step_is_exact():
    pluck = exact.hat(L)
    nx = 41
    x, _, U = wave.solve_leapfrog(pluck, None, L, C_SPEED, nx, L / (nx - 1), T)
    np.testing.assert_allclose(U[-1], exact.wave_dalembert(x, T, L, C_SPEED, pluck),
                               atol=1e-13)


# -------------------------------------------------------- stability/energy --

def test_cfl_condition():
    pluck = exact.hat(L)
    nx = 41
    dx = L / (nx - 1)
    _, _, U_ok = wave.solve_leapfrog(pluck, None, L, C_SPEED, nx, 0.95 * dx, 1.0)
    with pytest.warns(RuntimeWarning, match="CFL"):
        _, _, U_bad = wave.solve_leapfrog(pluck, None, L, C_SPEED, nx, 1.05 * dx, 1.0)
    assert np.abs(U_ok).max() <= 1.0 + 1e-12
    assert np.abs(U_bad).max() > 1e3


def test_leapfrog_energy_is_conserved_exactly():
    nx = 101
    dx = L / (nx - 1)
    x, t, U = wave.solve_leapfrog(exact.hat(L), None, L, C_SPEED, nx, 0.9 * dx, 4.0,
                                  save_times="all")
    _, E = wave.energy_conserved(U, dx, t[1] - t[0], C_SPEED)
    assert (E.max() - E.min()) / E.mean() < 1e-12


def test_simple_energy_is_approximately_conserved():
    nx = 101
    dx = L / (nx - 1)
    x, t, U = wave.solve_leapfrog(f_mixed, g_mixed, L, C_SPEED, nx, 0.9 * dx, 4.0,
                                  save_times="all")
    _, E = wave.energy_simple(U, dx, t[1] - t[0], C_SPEED)
    # Exact energy: ½ Σ (ω_n² a_n² + b_n²) L/2 with ω_n = nπc/L.
    E_exact = 0.5 * (np.pi**2 * 1.0 + 1.0) * L / 2
    assert np.abs(E - E_exact).max() / E_exact < 1e-3
