"""Exact solutions via Fourier sine series (separation of variables).

On [0, L] with u(0, t) = u(L, t) = 0, separation of variables gives the
eigenfunctions  sin(n π x / L),  n = 1, 2, ...  Expanding the initial condition

    f(x) = Σ b_n sin(n π x / L),     b_n = (2/L) ∫_0^L f(x) sin(n π x / L) dx,

each mode then evolves independently in time:

    heat:  u(x, t) = Σ b_n exp(-k λ_n² t) sin(λ_n x),   λ_n = n π / L.

In practice we truncate the series to N terms. For the heat equation the factor
exp(-k λ_n² t) kills high modes very quickly, so for any t > 0 a modest N is
essentially exact. At t = 0 a non-smooth f converges slowly (for a triangle,
b_n ~ 1/n², so the truncation error is ~ 1/N).
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Initial conditions
# --------------------------------------------------------------------------

def sine_mode(L: float, n: int = 1, amplitude: float = 1.0):
    """Return the initial condition f(x) = amplitude * sin(n π x / L) as a callable."""
    def f(x):
        return amplitude * np.sin(n * np.pi * np.asarray(x) / L)
    return f


def hat(L: float, peak: float | None = None, height: float = 1.0):
    """Return a triangle ("hat") function on [0, L] as a callable.

    It rises linearly from 0 at x = 0 to ``height`` at x = ``peak`` and falls
    linearly back to 0 at x = L. Its derivative jumps at the peak, so it is a
    good non-smooth test case. ``peak`` defaults to L/2.
    """
    a = L / 2 if peak is None else peak
    if not 0 < a < L:
        raise ValueError("peak must lie strictly inside (0, L)")

    def f(x):
        x = np.asarray(x, dtype=float)
        return height * np.where(x <= a, x / a, (L - x) / (L - a))
    return f


# --------------------------------------------------------------------------
# Fourier sine coefficients
# --------------------------------------------------------------------------

def sine_coefficients(f, L: float, n_terms: int, n_quad: int = 20001) -> np.ndarray:
    """Numerically compute b_1, ..., b_N of the Fourier sine series of ``f``.

    Uses the trapezoidal rule on ``n_quad`` points, which is plenty accurate as
    long as there are many quadrature points per wavelength of the highest mode.
    """
    x = np.linspace(0.0, L, n_quad)
    w = np.full(n_quad, x[1] - x[0])  # trapezoid weights
    w[[0, -1]] *= 0.5
    n = np.arange(1, n_terms + 1)
    modes = np.sin(np.outer(n, np.pi * x / L))  # shape (N, n_quad)
    # Explicit sum instead of `@` (see the note in heat_exact).
    return (2.0 / L) * np.sum(modes * (w * f(x)), axis=1)


def hat_coefficients(L: float, n_terms: int, peak: float | None = None,
                     height: float = 1.0) -> np.ndarray:
    """Exact Fourier sine coefficients of :func:`hat` (computed by hand).

        b_n = 2 h L² sin(n π a / L) / (n² π² a (L - a))

    They decay like 1/n², the signature of a function that is continuous but
    has a kink.
    """
    a = L / 2 if peak is None else peak
    n = np.arange(1, n_terms + 1)
    return 2 * height * L**2 * np.sin(n * np.pi * a / L) / (n**2 * np.pi**2 * a * (L - a))


def single_mode_coefficients(n: int = 1, amplitude: float = 1.0) -> np.ndarray:
    """Coefficients of a single sine mode: b_n = amplitude, all others zero."""
    b = np.zeros(n)
    b[n - 1] = amplitude
    return b


# --------------------------------------------------------------------------
# Heat equation
# --------------------------------------------------------------------------

def heat_exact(x, t: float, L: float, k: float, coeffs) -> np.ndarray:
    """Exact solution of u_t = k u_xx with zero Dirichlet BCs at time ``t``.

    Parameters
    ----------
    x : array_like
        Points at which to evaluate.
    t : float
        Time (t >= 0).
    L, k : float
        Domain length and diffusivity.
    coeffs : array_like
        Fourier sine coefficients b_1, ..., b_N of the initial condition
        (e.g. from :func:`hat_coefficients` or :func:`sine_coefficients`).
    """
    b = np.asarray(coeffs, dtype=float)
    lam = np.arange(1, len(b) + 1) * np.pi / L
    weights = b * np.exp(-k * lam**2 * t)  # each mode decays at its own rate
    # Drop modes that have decayed to nothing; they cannot affect the sum.
    keep = np.abs(weights) > 1e-30 * max(np.abs(weights).max(), 1e-300)
    modes = np.sin(np.outer(lam[keep], np.asarray(x, dtype=float)))
    # Sum Σ w_n sin(λ_n x). (An explicit sum rather than `@`: on some macOS
    # NumPy builds the BLAS matmul emits spurious floating-point warnings.)
    return np.sum(weights[keep, None] * modes, axis=0)
