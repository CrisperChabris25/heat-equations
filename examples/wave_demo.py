"""Generate every wave-equation figure in figures/.

Run from the repository root:

    python examples/wave_demo.py

Produces
    figures/wave_comparison.png    numerical vs exact at several times
    figures/wave_convergence.png   log-log error vs dx, with observed orders
    figures/wave_cfl.png           leapfrog with Courant number below / above 1
    figures/wave_energy.png        discrete energy over time
    figures/wave_pluck.gif         animation of the plucked string
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

# Make the `pdes` package importable when this file is run as a script.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pdes import exact, wave  # noqa: E402
from pdes.convergence import fitted_order, pairwise_orders  # noqa: E402
from plot_style import COLORS, TEXT_SECONDARY, apply_style, time_colors  # noqa: E402

FIG_DIR = ROOT / "figures"

# Physical parameters shared by all experiments.
L = 1.0        # string length
C_SPEED = 1.0  # wave speed c  (period of the fundamental mode: 2L/c = 2)
N_TERMS = 2000  # Fourier terms for the plucked string (truncation error ~ 1e-4)

standing = exact.sine_mode(L)  # u(x,0) = sin(πx/L), u_t(x,0) = 0
pluck = exact.hat(L)           # plucked at the middle, released from rest


def standing_exact(x, t):
    return exact.wave_exact(x, t, L, C_SPEED, exact.single_mode_coefficients(1))


def pluck_exact_fourier(x, t):
    return exact.wave_exact(x, t, L, C_SPEED, exact.hat_coefficients(L, N_TERMS))


def pluck_exact_dalembert(x, t):
    return exact.wave_dalembert(x, t, L, C_SPEED, pluck)


# --------------------------------------------------------------------------
# 1. Numerical vs exact at several times
# --------------------------------------------------------------------------

def plot_comparison():
    nx = 81
    dx = L / (nx - 1)
    courant = 0.8  # dt = 0.01, so the snapshot times fall exactly on time steps
    dt = courant * dx / C_SPEED
    cases = [
        ("Standing mode  u(x,0) = sin(πx/L)", standing, standing_exact,
         [0.0, 0.25, 0.5, 0.75, 1.0]),
        ("Plucked string (triangle, released from rest)", pluck, pluck_exact_fourier,
         [0.0, 0.1, 0.25, 0.4, 0.5]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    print("\n[1] Numerical vs exact   (nx = %d, Courant number C = %.2f)" % (nx, courant))
    for ax, (title, f, u_exact, times) in zip(axes, cases):
        x, t, U = wave.solve_leapfrog(f, None, L, C_SPEED, nx, dt, times[-1], times)
        x_fine = np.linspace(0, L, 600)
        colors = time_colors(len(times))
        print("    " + title)
        for i, ti in enumerate(t):
            ax.plot(x_fine, u_exact(x_fine, ti), color=colors[i], lw=2, zorder=1,
                    label=f"t = {ti:g}")
            ax.plot(x[::2], U[i, ::2], "o", ms=4.5, mfc="white", mec=colors[i],
                    mew=1.4, zorder=2)
            print("      t = %.2f   max error %.2e"
                  % (ti, np.abs(U[i] - u_exact(x, ti)).max()))
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.legend(fontsize=9, loc="lower left", framealpha=0.95, edgecolor="none")
    axes[0].set_ylabel("u(x, t)")

    handles = [
        Line2D([], [], color=TEXT_SECONDARY, lw=2, label="exact (Fourier series)"),
        Line2D([], [], ls="", marker="o", mfc="white", mec=TEXT_SECONDARY, mew=1.4,
               label="leapfrog"),
    ]
    fig.legend(handles=handles, loc="upper right", frameon=False, ncol=2)
    fig.suptitle("Wave equation: numerical vs exact solution", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "wave_comparison.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 2. Convergence study
# --------------------------------------------------------------------------

def convergence_errors(f, u_exact, nx_list, courant, t_final, first_step="taylor"):
    """Max error at t_final for each grid size, at a fixed Courant number."""
    dxs, errs = [], []
    for nx in nx_list:
        dx = L / (nx - 1)
        x, _, U = wave.solve_leapfrog(f, None, L, C_SPEED, nx, courant * dx / C_SPEED,
                                      t_final, first_step=first_step)
        errs.append(np.abs(U[-1] - u_exact(x, t_final)).max())
        dxs.append(dx)
    return np.array(dxs), np.array(errs)


def report(label, dxs, errs):
    p = fitted_order(dxs, errs)
    print(f"      {label}")
    print("        dx        max error    observed order")
    orders = [np.nan] + list(pairwise_orders(dxs, errs))
    for dx, e, o in zip(dxs, errs, orders):
        print(f"        {dx:.5f}   {e:.3e}    {'' if np.isnan(o) else f'{o:.3f}'}")
    print(f"        least-squares order: {p:.3f}")
    return p


def plot_convergence():
    t_final = 0.75
    courant = 0.5  # not 1: at C = 1 leapfrog is exact, which hides the error
    nx_list = [21, 41, 81, 161, 321, 641]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    print("\n[2] Convergence study (max error at t = %g, C = %g)" % (t_final, courant))

    # Left: smooth standing mode, correct vs naive first step.
    ax = axes[0]
    print("    Standing mode")
    for color, (fs, name) in zip(COLORS, [("taylor", "Taylor first step"),
                                          ("naive", "naive first step u¹ = f + dt·g")]):
        dxs, errs = convergence_errors(standing, standing_exact, nx_list, courant,
                                       t_final, first_step=fs)
        p = report(name, dxs, errs)
        ax.loglog(dxs, errs, "o-", color=color, lw=2, ms=7, label=f"{name}: order {p:.2f}")
    ax.set_title("Standing mode  u(x,0) = sin(πx/L)")

    # Right: plucked string. The exact solution here is d'Alembert's formula:
    # the truncated Fourier series has its own ~1e-4 error, which would
    # pollute the finest grids.
    ax = axes[1]
    print("    Plucked string (exact = d'Alembert)")
    dxs, errs = convergence_errors(pluck, pluck_exact_dalembert, nx_list, courant, t_final)
    p = report("Taylor first step", dxs, errs)
    ax.loglog(dxs, errs, "o-", color=COLORS[0], lw=2, ms=7,
              label=f"Taylor first step: order {p:.2f}")
    ax.set_title("Plucked string (kinks)")

    for ax in axes:
        line = ax.get_lines()[0]
        h, e = line.get_xdata(), line.get_ydata()
        ends = np.array([h[0], h[-1]])
        for order, ls in [(2, "--"), (1, ":")]:
            ax.loglog(ends, 0.5 * e[0] * (ends / ends[0])**order, ls,
                      color=TEXT_SECONDARY, lw=1.2, label=f"slope {order} reference")
        ax.set_xlabel("grid spacing dx")
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    axes[0].set_ylabel("max |u_numerical − u_exact|")
    fig.suptitle("Wave equation: convergence (log-log), Courant number C = 0.5",
                 x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "wave_convergence.png", dpi=150)
    plt.close(fig)

    # The magic time step: at C = 1 the scheme is exact at the grid points.
    nx = 41
    x, _, U = wave.solve_leapfrog(pluck, None, L, C_SPEED, nx, L / (nx - 1) / C_SPEED,
                                  t_final)
    print("    Magic time step C = 1: max error %.1e (exact up to round-off)"
          % np.abs(U[-1] - pluck_exact_dalembert(x, t_final)).max())


# --------------------------------------------------------------------------
# 3. CFL condition
# --------------------------------------------------------------------------

def plot_cfl():
    nx = 41
    dx = L / (nx - 1)
    t_final = 1.0
    track_times = np.linspace(0, t_final, 81)
    snap_times = [0.0, 0.1, 0.2, 0.3, 0.4]  # shown at the nearest time step
    colors = time_colors(len(snap_times))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    print("\n[3] CFL demo (plucked string, nx = %d)" % nx)
    growth = {}
    for ax, courant in zip(axes[:2], [0.95, 1.05]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # we know C > 1 is unstable
            x, t, U = wave.solve_leapfrog(pluck, None, L, C_SPEED, nx,
                                          courant * dx / C_SPEED, t_final, track_times)
        growth[courant] = (t, np.abs(U).max(axis=1))
        idx = [int(np.argmin(np.abs(t - s))) for s in snap_times]
        for col, i in zip(colors, idx):
            ax.plot(x, U[i], "o-", color=col, lw=1.6, ms=3.5, label=f"t = {t[i]:.2f}")
        ax.set_title(f"Leapfrog, C = {courant}  ({'stable' if courant <= 1 else 'unstable'})")
        ax.set_xlabel("x")
        print(f"    C = {courant}:  max|u| at t = {t_final} is {growth[courant][1][-1]:.3e}")
    axes[0].set_ylabel("u(x, t)")
    axes[0].legend(frameon=False, fontsize=9)

    ax = axes[2]
    for color, courant in zip(COLORS, [0.95, 1.05]):
        t, m = growth[courant]
        ax.semilogy(t, m, color=color, lw=2, label=f"C = {courant}")
    ax.set_title("max |u| over time")
    ax.set_xlabel("t")
    ax.legend(frameon=False)
    fig.suptitle("CFL condition: Courant number C = c·dt/dx just below and just above 1",
                 x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "wave_cfl.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 4. Energy
# --------------------------------------------------------------------------

def plot_energy():
    nx = 101
    dx = L / (nx - 1)
    courant = 0.9
    t_final = 8.0  # four periods of the fundamental
    x, t, U = wave.solve_leapfrog(pluck, None, L, C_SPEED, nx, courant * dx / C_SPEED,
                                  t_final, save_times="all")
    dt = t[1] - t[0]
    n_s, E_s = wave.energy_simple(U, dx, dt, C_SPEED)
    n_c, E_c = wave.energy_conserved(U, dx, dt, C_SPEED)
    # Exact energy of the plucked string: E = ½ c² ∫ f'(x)² dx = ½ c² h² (1/a + 1/(L-a)).
    a = L / 2
    E_exact = 0.5 * C_SPEED**2 * (1 / a + 1 / (L - a))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.axhline(E_exact, color=TEXT_SECONDARY, lw=1.2, ls="--", label="exact PDE energy")
    ax.plot(n_s * dt, E_s, color=COLORS[0], lw=1.5, label="simple discrete energy")
    ax.plot(n_c * dt, E_c, color=COLORS[1], lw=2, label="leapfrog-conserved energy")
    ax.set_title("Total energy  E = ½∫(u_t² + c²u_x²) dx")
    ax.set_xlabel("t")
    ax.set_ylabel("E")
    ax.set_ylim(E_exact * 0.985, E_exact * 1.005)
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    ax = axes[1]
    for color, (n, E, name) in zip(COLORS, [(n_s, E_s, "simple discrete energy"),
                                            (n_c, E_c, "leapfrog-conserved energy")]):
        rel = np.maximum(np.abs(E - E[0]) / E[0], 1e-17)  # avoid log(0)
        ax.semilogy(n * dt, rel, color=color, lw=1.2, label=name)
    ax.set_title("Relative drift  |E(t) − E(0)| / E(0)")
    ax.set_xlabel("t")
    ax.legend(frameon=False, fontsize=9, loc="center right")
    fig.suptitle(f"Wave equation: energy of the plucked string  (nx = {nx}, C = {courant})",
                 x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "wave_energy.png", dpi=150)
    plt.close(fig)

    print("\n[4] Energy over %g periods (plucked string, nx = %d, C = %g)"
          % (t_final / 2, nx, courant))
    print("    exact PDE energy:              %.6f" % E_exact)
    print("    simple discrete energy:        min %.6f  max %.6f  (relative spread %.1e)"
          % (E_s.min(), E_s.max(), (E_s.max() - E_s.min()) / E_s.mean()))
    print("    leapfrog-conserved energy:     min %.6f  max %.6f  (relative spread %.1e)"
          % (E_c.min(), E_c.max(), (E_c.max() - E_c.min()) / E_c.mean()))


# --------------------------------------------------------------------------
# 5. Animation
# --------------------------------------------------------------------------

def make_animation():
    nx = 101
    dx = L / (nx - 1)
    courant = 0.9
    t_final = 2 * L / C_SPEED  # one full period
    frame_times = np.linspace(0, t_final, 101)
    x, t, U = wave.solve_leapfrog(pluck, None, L, C_SPEED, nx, courant * dx / C_SPEED,
                                  t_final, frame_times)
    x_fine = np.linspace(0, L, 801)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    (line_num,) = ax.plot([], [], "o", color=COLORS[0], ms=4, label="leapfrog")
    (line_exact,) = ax.plot([], [], color=TEXT_SECONDARY, lw=1.5, label="exact")
    title = ax.set_title("")
    ax.set_xlim(0, L)
    ax.set_ylim(-1.1, 1.1)
    ax.set_xlabel("x")
    ax.set_ylabel("u(x, t)")
    ax.legend(frameon=False, loc="upper right")
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.13, top=0.9)

    def update(i):
        line_exact.set_data(x_fine, pluck_exact_dalembert(x_fine, t[i]))
        line_num.set_data(x[::2], U[i, ::2])  # every other point, so the exact curve shows
        title.set_text(f"Plucked string   t = {t[i]:.2f}   (C = {courant})")
        return line_exact, line_num, title

    anim = FuncAnimation(fig, update, frames=len(t), blit=False)
    anim.save(FIG_DIR / "wave_pluck.gif", writer=PillowWriter(fps=20), dpi=90)
    plt.close(fig)
    print("\n[5] Saved animation figures/wave_pluck.gif")


def main():
    FIG_DIR.mkdir(exist_ok=True)
    apply_style()
    plot_comparison()
    plot_convergence()
    plot_cfl()
    plot_energy()
    make_animation()
    print("\nFigures written to", FIG_DIR)


if __name__ == "__main__":
    main()
