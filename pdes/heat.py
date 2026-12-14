"""Finite-difference solvers for the heat equation.

    u_t = k u_xx,   0 < x < L,  t > 0
    u(0, t) = u(L, t) = 0          (Dirichlet boundary conditions)
    u(x, 0) = f(x)

Both solvers use the same spatial discretisation. On the grid x_j = j dx we
replace u_xx by the *centered second difference*

    u_xx(x_j) ≈ (u_{j+1} - 2 u_j + u_{j-1}) / dx²,

which comes from adding the Taylor expansions of u(x ± dx); the error is
O(dx²). The two methods differ only in how they step forward in time.

The key dimensionless number is the *mesh ratio*

    r = k dt / dx².

Notation: u_j^n ≈ u(x_j, t_n) with t_n = n dt.
"""

from __future__ import annotations

import warnings

import numpy as np

from .grid import initial_values, make_space_grid, make_time_steps


def mesh_ratio(k: float, dt: float, dx: float) -> float:
    """Return r = k dt / dx², the number that controls FTCS stability."""
    return k * dt / dx**2


# --------------------------------------------------------------------------
# 1. Explicit FTCS
# --------------------------------------------------------------------------

def solve_ftcs(f, L: float, k: float, nx: int, dt: float, t_final: float,
               save_times=None):
    """Solve the heat equation with the explicit FTCS scheme.

    FTCS = Forward in Time, Centered in Space. Replace u_t by a forward
    difference (u_j^{n+1} - u_j^n) / dt and u_xx by the centered difference:

        u_j^{n+1} = u_j^n + r (u_{j+1}^n - 2 u_j^n + u_{j-1}^n).

    The new value is an explicit formula in old values, so each step is
    trivially cheap. Accuracy: O(dt) in time + O(dx²) in space.

    Stability: the scheme is stable only if  r = k dt / dx² <= 1/2.
    (Von Neumann analysis: the grid mode sin(θ j) is multiplied by
    G = 1 - 4 r sin²(θ/2) each step; the worst mode θ = π gives G = 1 - 4r,
    and |G| <= 1 requires r <= 1/2.) Halving dx therefore forces dt to drop
    by a factor of 4.

    Parameters
    ----------
    f : callable or array
        Initial condition u(x, 0); boundary values are forced to 0.
    L, k : float
        Domain length and diffusivity.
    nx : int
        Number of grid points including the two boundary points.
    dt, t_final : float
        Time step and final time (dt may be shrunk slightly to hit t_final).
    save_times : sequence of float, optional
        Times at which to return snapshots (default: just ``t_final``).

    Returns
    -------
    x : ndarray, shape (nx,)
    t : ndarray, shape (n_save,)   actual snapshot times
    U : ndarray, shape (n_save, nx) solution snapshots
    """
    x, dx = make_space_grid(L, nx)
    dt, nt, save_steps = make_time_steps(dt, t_final, save_times)
    r = mesh_ratio(k, dt, dx)
    if r > 0.5:
        warnings.warn(f"FTCS is unstable for r = k dt/dx^2 = {r:.3f} > 1/2",
                      RuntimeWarning, stacklevel=2)

    u = initial_values(f, x)
    u[0] = u[-1] = 0.0
    U = np.empty((len(save_steps), nx))

    for n in range(nt + 1):
        U[save_steps == n] = u
        if n == nt:
            break
        # Vectorised update of all interior points at once. The right-hand
        # side is evaluated fully (using old values) before assignment.
        u[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
        # u[0] and u[-1] stay 0: the boundary conditions.

    return x, save_steps * dt, U


# --------------------------------------------------------------------------
# 2. Crank–Nicolson
# --------------------------------------------------------------------------

def thomas_solve(lower, diag, upper, rhs) -> np.ndarray:
    """Solve a tridiagonal linear system with the Thomas algorithm.

    The system is

        diag[0] x0 + upper[0] x1                       = rhs[0]
        lower[i-1] x_{i-1} + diag[i] x_i + upper[i] x_{i+1} = rhs[i]
        lower[-1] x_{m-2} + diag[-1] x_{m-1}           = rhs[-1]

    with ``len(diag) = m`` and ``len(lower) = len(upper) = m - 1``.

    This is just Gaussian elimination that exploits the band structure:
    a forward sweep eliminates the sub-diagonal, then back substitution
    recovers x. It costs O(m) operations instead of O(m³) for a dense solve.
    It is safe without pivoting when the matrix is diagonally dominant,
    which the Crank–Nicolson matrix always is.
    """
    m = len(diag)
    c = np.empty(m - 1)  # modified upper diagonal
    d = np.empty(m)      # modified right-hand side

    # Forward sweep: turn row i into  x_i + c_i x_{i+1} = d_i.
    c[0] = upper[0] / diag[0]
    d[0] = rhs[0] / diag[0]
    for i in range(1, m):
        denom = diag[i] - lower[i - 1] * c[i - 1]
        if i < m - 1:
            c[i] = upper[i] / denom
        d[i] = (rhs[i] - lower[i - 1] * d[i - 1]) / denom

    # Back substitution.
    x = np.empty(m)
    x[-1] = d[-1]
    for i in range(m - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x


def solve_crank_nicolson(f, L: float, k: float, nx: int, dt: float,
                         t_final: float, save_times=None):
    """Solve the heat equation with the Crank–Nicolson scheme.

    Idea: evaluate u_xx at the *midpoint* in time, t_{n+1/2}, by averaging
    the centered difference at the old and new time levels (the trapezoidal
    rule in time):

        (u_j^{n+1} - u_j^n)/dt = (k/2) [δ²u_j^{n+1} + δ²u_j^n] / dx²,

    where δ²u_j = u_{j+1} - 2u_j + u_{j-1}. Collecting unknowns on the left:

        -r/2 u_{j-1}^{n+1} + (1+r) u_j^{n+1} - r/2 u_{j+1}^{n+1}
            =  r/2 u_{j-1}^n + (1-r) u_j^n + r/2 u_{j+1}^n.

    The new values are coupled, so each step requires solving a tridiagonal
    linear system — the scheme is *implicit*. In return:

    * Accuracy is O(dt²) + O(dx²): centering in time gains an order over FTCS.
    * It is unconditionally stable: the amplification factor
      G = (1 - 2r sin²(θ/2)) / (1 + 2r sin²(θ/2)) satisfies |G| <= 1 for every r.

    Caveat: as r → ∞, G → -1 for the highest grid modes, so they are barely
    damped and flip sign every step. With non-smooth data and large r this
    shows up as small, slowly-decaying wiggles near the kink.

    Parameters and return values are the same as :func:`solve_ftcs`.
    """
    x, dx = make_space_grid(L, nx)
    dt, nt, save_steps = make_time_steps(dt, t_final, save_times)
    r = mesh_ratio(k, dt, dx)

    u = initial_values(f, x)
    u[0] = u[-1] = 0.0
    U = np.empty((len(save_steps), nx))

    # The matrix on the left acts on the m = nx - 2 interior unknowns. It is
    # the same every step; only the right-hand side changes. (Because the
    # boundary values are 0 they add nothing to the right-hand side.)
    m = nx - 2
    lower = np.full(m - 1, -r / 2)
    diag = np.full(m, 1 + r)
    upper = np.full(m - 1, -r / 2)

    for n in range(nt + 1):
        U[save_steps == n] = u
        if n == nt:
            break
        rhs = (1 - r) * u[1:-1] + (r / 2) * (u[:-2] + u[2:])
        u[1:-1] = thomas_solve(lower, diag, upper, rhs)

    return x, save_steps * dt, U
