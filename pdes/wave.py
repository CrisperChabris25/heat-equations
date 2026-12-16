"""Finite-difference solver for the wave equation.

    u_tt = c² u_xx,   0 < x < L,  t > 0
    u(0, t) = u(L, t) = 0          (fixed ends)
    u(x, 0) = f(x),   u_t(x, 0) = g(x)

Leapfrog (explicit centered) scheme
-----------------------------------
Replace *both* second derivatives by centered second differences:

    (u_j^{n+1} - 2u_j^n + u_j^{n-1}) / dt² = c² (u_{j+1}^n - 2u_j^n + u_{j-1}^n) / dx²,

and solve for the newest value:

    u_j^{n+1} = 2u_j^n - u_j^{n-1} + C² (u_{j+1}^n - 2u_j^n + u_{j-1}^n),

where C = c dt / dx is the *Courant number*. Each step needs the two previous
time levels, so the scheme "leaps" over the middle one (hence the name).
Accuracy: O(dt²) + O(dx²).

Stability (CFL condition): C = c dt / dx <= 1. Information in the PDE moves
at speed c; in one step the scheme only lets it move one grid cell. If c dt
> dx, the true solution at a point depends on data the scheme never sees, and
the scheme blows up.

Fun fact: at exactly C = 1 the scheme reproduces d'Alembert's solution exactly
at the grid points (the "magic time step"), so the convergence study uses C < 1.
"""

from __future__ import annotations

import warnings

import numpy as np

from .grid import initial_values, make_space_grid, make_time_steps


def courant_number(c: float, dt: float, dx: float) -> float:
    """Return C = c dt / dx, the number that controls leapfrog stability."""
    return c * dt / dx


def _second_difference(u: np.ndarray) -> np.ndarray:
    """δ²u_j = u_{j+1} - 2u_j + u_{j-1} at the interior points."""
    return u[2:] - 2 * u[1:-1] + u[:-2]


def solve_leapfrog(f, g, L: float, c: float, nx: int, dt: float, t_final: float,
                   save_times=None, first_step: str = "taylor"):
    """Solve the wave equation with the leapfrog scheme.

    The first step
    --------------
    Leapfrog needs u^{n-1} and u^n to make u^{n+1}, but at the start we only
    know u^0 = f. To get u^1 we Taylor-expand in time and use the PDE to
    replace u_tt by c² u_xx:

        u(x, dt) = u + dt u_t + (dt²/2) u_tt + O(dt³)
                 ≈ f_j + dt g_j + (C²/2) (f_{j+1} - 2 f_j + f_{j-1}).

    This keeps the whole scheme second order. The tempting shortcut
    u^1 = f + dt g (``first_step="naive"``) drops the dt² term; that O(dt²)
    error in u^1 acts like an O(dt) error in the initial *velocity*, which
    degrades the entire run to first order.

    Parameters
    ----------
    f, g : callable or array
        Initial displacement u(x, 0) and initial velocity u_t(x, 0).
        ``g=None`` means zero initial velocity.
    L, c : float
        String length and wave speed.
    nx : int
        Number of grid points including the two fixed ends.
    dt, t_final : float
        Time step and final time (dt may be shrunk slightly to hit t_final).
    save_times : sequence of float or "all", optional
        Times at which to return snapshots (default: just ``t_final``).
    first_step : {"taylor", "naive"}
        How to compute u^1 (see above). Use "taylor" except to demonstrate
        why it matters.

    Returns
    -------
    x : ndarray, shape (nx,)
    t : ndarray, shape (n_save,)    actual snapshot times
    U : ndarray, shape (n_save, nx)  solution snapshots
    """
    x, dx = make_space_grid(L, nx)
    dt, nt, save_steps = make_time_steps(dt, t_final, save_times)
    C = courant_number(c, dt, dx)
    if C > 1:
        warnings.warn(f"leapfrog violates the CFL condition: C = c dt/dx = {C:.3f} > 1",
                      RuntimeWarning, stacklevel=2)

    u_prev = initial_values(f, x)       # u^0
    u_prev[0] = u_prev[-1] = 0.0
    v0 = np.zeros(nx) if g is None else initial_values(g, x)

    # First step: u^1 from u^0 and the initial velocity.
    u = u_prev.copy()
    if first_step == "taylor":
        u[1:-1] += dt * v0[1:-1] + 0.5 * C**2 * _second_difference(u_prev)
    elif first_step == "naive":
        u[1:-1] += dt * v0[1:-1]
    else:
        raise ValueError('first_step must be "taylor" or "naive"')

    U = np.empty((len(save_steps), nx))
    U[save_steps == 0] = u_prev
    U[save_steps == 1] = u

    # Main leapfrog loop: u^{n+1} = 2u^n - u^{n-1} + C² δ²u^n.
    for n in range(1, nt):
        u_next = np.zeros(nx)  # ends stay at 0 (fixed ends)
        u_next[1:-1] = 2 * u[1:-1] - u_prev[1:-1] + C**2 * _second_difference(u)
        u_prev, u = u, u_next
        U[save_steps == n + 1] = u

    return x, save_steps * dt, U


# --------------------------------------------------------------------------
# Energy
# --------------------------------------------------------------------------
# The continuous energy  E(t) = ½ ∫ (u_t² + c² u_x²) dx  (kinetic + potential)
# is exactly constant in time for the wave equation with fixed ends.
# Two discrete versions are provided; both expect U to hold *every* time step
# (solve with save_times="all").

def energy_simple(U: np.ndarray, dx: float, dt: float, c: float):
    """Straightforward discrete energy at the time levels n = 1 .. N-1.

    u_t ≈ (u^{n+1} - u^{n-1}) / (2 dt)    (centered in time)
    u_x ≈ (u_{j+1}^n - u_j^n) / dx         (one value per grid cell)

    This is a consistent approximation of E(t), so it is *approximately*
    conserved: it wobbles by O(dt²) + O(dx²) around a constant.

    Returns
    -------
    n : ndarray of int   time-level indices the energies belong to
    E : ndarray          energies
    """
    ut = (U[2:] - U[:-2]) / (2 * dt)
    ux = np.diff(U[1:-1], axis=1) / dx
    E = 0.5 * dx * np.sum(ut**2, axis=1) + 0.5 * c**2 * dx * np.sum(ux**2, axis=1)
    return np.arange(1, len(U) - 1), E


def energy_conserved(U: np.ndarray, dx: float, dt: float, c: float):
    """The discrete energy that leapfrog conserves *exactly* (up to round-off).

    Defined at the half steps t_{n+1/2}:

        E^{n+½} = ½ Σ dx ((u^{n+1} - u^n)/dt)²
                + ½ c² Σ dx (D u^{n+1}) (D u^n) / dx²,

    with D u_j = u_{j+1} - u_j. Multiplying the scheme by (u^{n+1} - u^{n-1})
    and summing over j (summation by parts) shows E^{n+½} = E^{n-½}. For
    C <= 1 this quantity is positive, which is another way to prove stability.

    Returns
    -------
    n_half : ndarray     half-step indices (n + ½)
    E : ndarray          energies
    """
    ut = np.diff(U, axis=0) / dt
    Du = np.diff(U, axis=1)
    E = (0.5 * dx * np.sum(ut**2, axis=1)
         + 0.5 * c**2 / dx * np.sum(Du[1:] * Du[:-1], axis=1))
    return np.arange(len(U) - 1) + 0.5, E
