"""Grid helpers shared by the finite-difference solvers.

Conventions used throughout the project
---------------------------------------
* ``nx`` is the number of grid points *including* both boundary points, so the
  spatial grid is ``x_j = j * dx`` for ``j = 0, ..., nx-1`` with
  ``dx = L / (nx - 1)``.
* Time steps are uniform. If ``t_final`` is not an exact multiple of the
  requested ``dt``, the step is shrunk slightly so that the last step lands
  exactly on ``t_final``. (Shrinking ``dt`` never hurts stability.)
"""

from __future__ import annotations

import numpy as np


def make_space_grid(L: float, nx: int) -> tuple[np.ndarray, float]:
    """Return the uniform grid on [0, L] with ``nx`` points and its spacing ``dx``."""
    if nx < 3:
        raise ValueError("nx must be at least 3 (two boundary points + one interior)")
    x = np.linspace(0.0, L, nx)
    return x, x[1] - x[0]


def make_time_steps(dt: float, t_final: float, save_times=None):
    """Work out the time stepping for a run from t = 0 to ``t_final``.

    Parameters
    ----------
    dt : float
        Requested time step.
    t_final : float
        Final time.
    save_times : sequence of float or "all", optional
        Times at which the caller wants snapshots of the solution. Each is
        rounded to the nearest time step. ``"all"`` saves every time step.
        Defaults to ``[t_final]``.

    Returns
    -------
    dt : float
        Actual time step used (``<=`` the requested one).
    nt : int
        Number of time steps.
    save_steps : ndarray of int
        Step indices at which to store snapshots (0 means the initial condition).
    """
    if dt <= 0 or t_final <= 0:
        raise ValueError("dt and t_final must be positive")
    nt = max(1, int(np.ceil(t_final / dt - 1e-9)))
    dt = t_final / nt
    if isinstance(save_times, str):
        if save_times != "all":
            raise ValueError('save_times must be a sequence of times or "all"')
        return dt, nt, np.arange(nt + 1)
    if save_times is None:
        save_times = [t_final]
    save_steps = np.rint(np.asarray(save_times, dtype=float) / dt).astype(int)
    if save_steps.min() < 0 or save_steps.max() > nt:
        raise ValueError("save_times must lie in [0, t_final]")
    return dt, nt, save_steps


def initial_values(f, x: np.ndarray) -> np.ndarray:
    """Evaluate an initial condition on the grid.

    ``f`` may be a callable ``f(x)`` or an array already sampled on ``x``.
    A copy is always returned so solvers can modify it in place.
    """
    u = f(x) if callable(f) else np.asarray(f, dtype=float)
    u = np.array(u, dtype=float)  # copy
    if u.shape != x.shape:
        raise ValueError("initial condition has the wrong shape for the grid")
    return u
