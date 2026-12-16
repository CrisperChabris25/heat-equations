"""Exact solutions via Fourier sine series (separation of variables).

On [0, L] with u(0, t) = u(L, t) = 0, separation of variables gives the
eigenfunctions  sin(n π x / L),  n = 1, 2, ...  Expanding the initial condition

    f(x) = Σ b_n sin(n π x / L),     b_n = (2/L) ∫_0^L f(x) sin(n π x / L) dx,

each mode then evolves independently in time:

    heat:  u(x, t) = Σ b_n exp(-k λ_n² t) sin(λ_n x),   λ_n = n π / L,
    wave:  u(x, t) = Σ [a_n cos(ω_n t) + (b_n / ω_n) sin(ω_n t)] sin(λ_n x),
           ω_n = c λ_n,  with a_n from u(x,0) and b_n from u_t(x,0).

In practice we truncate the series to N terms. For the heat equation the factor
exp(-k λ_n² t) kills high modes very quickly, so for any t > 0 a modest N is
essentially exact. At t = 0 a non-smooth f converges slowly (for a triangle,
b_n ~ 1/n², so the truncation error is ~ 1/N).

The wave equation has no damping: the 1/n² tail of a plucked string never
dies out, so the truncation error stays ~ 1/N for all time. For that case we
also provide d'Alembert's closed-form solution (:func:`wave_dalembert`), which
is what the infinite series sums to.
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


# --------------------------------------------------------------------------
# Wave equation
# --------------------------------------------------------------------------

def wave_exact(x, t: float, L: float, c: float, disp_coeffs,
               vel_coeffs=None) -> np.ndarray:
    """Exact solution of u_tt = c² u_xx with fixed ends at time ``t``.

    Each mode sin(λ_n x) is a standing wave oscillating at frequency
    ω_n = c λ_n:

        u = Σ [a_n cos(ω_n t) + (b_n / ω_n) sin(ω_n t)] sin(λ_n x).

    Parameters
    ----------
    x : array_like
        Points at which to evaluate.
    t : float
        Time.
    L, c : float
        String length and wave speed.
    disp_coeffs : array_like
        Sine coefficients a_1..a_N of the initial displacement u(x, 0).
    vel_coeffs : array_like, optional
        Sine coefficients b_1..b_N of the initial velocity u_t(x, 0)
        (default: zero velocity).
    """
    a = np.asarray(disp_coeffs, dtype=float)
    b = np.zeros_like(a) if vel_coeffs is None else np.asarray(vel_coeffs, dtype=float)
    n_terms = max(len(a), len(b))
    a = np.pad(a, (0, n_terms - len(a)))
    b = np.pad(b, (0, n_terms - len(b)))
    lam = np.arange(1, n_terms + 1) * np.pi / L
    omega = c * lam
    weights = a * np.cos(omega * t) + (b / omega) * np.sin(omega * t)
    modes = np.sin(np.outer(lam, np.asarray(x, dtype=float)))
    return np.sum(weights[:, None] * modes, axis=0)


def odd_periodic_extension(f, L: float):
    """Extend f on [0, L] to an odd, 2L-periodic function on the whole line.

    This is exactly the function the Fourier sine series of f represents.
    """
    def F(s):
        s = np.mod(np.asarray(s, dtype=float), 2 * L)  # now in [0, 2L)
        right = s > L
        out = np.empty_like(s)
        out[~right] = f(s[~right])
        out[right] = -f(2 * L - s[right])  # odd reflection about x = L
        return out
    return F


def wave_dalembert(x, t: float, L: float, c: float, f) -> np.ndarray:
    """d'Alembert's solution for zero initial velocity:

        u(x, t) = ½ [F(x - ct) + F(x + ct)],

    where F is the odd 2L-periodic extension of the initial displacement f.
    The initial shape splits into two half-height copies travelling left and
    right; the odd reflection makes them flip sign when they hit a fixed end.
    This equals the *infinite* Fourier series, so it has no truncation error.
    """
    F = odd_periodic_extension(f, L)
    x = np.asarray(x, dtype=float)
    return 0.5 * (F(x - c * t) + F(x + c * t))
