"""Generate every heat-equation figure in figures/.

Run from the repository root:

    python examples/heat_demo.py

Produces
    figures/heat_comparison.png    numerical vs exact at several times
    figures/heat_convergence.png   log-log error vs dx, with observed orders
    figures/heat_stability.png     FTCS with r just below / above 1/2
    figures/heat_diffusion.gif     animation of the hat function diffusing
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

from pdes import exact, heat  # noqa: E402
from pdes.convergence import fitted_order, pairwise_orders  # noqa: E402
from plot_style import COLORS, TEXT_SECONDARY, apply_style, time_colors  # noqa: E402

FIG_DIR = ROOT / "figures"

# Physical parameters shared by all experiments.
L = 1.0   # domain length
K = 1.0   # diffusivity
N_TERMS = 400  # Fourier terms in the exact hat solution


def test_cases():
    """The two initial conditions, as (title, f, Fourier coefficients)."""
    return [
        ("Single sine mode  u(x,0) = sin(πx/L)",
         exact.sine_mode(L), exact.single_mode_coefficients(1)),
        ("Hat function (kink at x = L/2)",
         exact.hat(L), exact.hat_coefficients(L, N_TERMS)),
    ]


# --------------------------------------------------------------------------
# 1. Numerical vs exact at several times
# --------------------------------------------------------------------------

def plot_comparison():
    nx = 41
    dx = L / (nx - 1)
    dt_ftcs = 0.4 * dx**2 / K   # r = 0.4  (FTCS needs r <= 1/2)
    dt_cn = 0.0025              # r = 4    (CN is stable for any r)
    times = [0.0, 0.01, 0.03, 0.1, 0.2]
    colors = time_colors(len(times))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    print("\n[1] Numerical vs exact   (nx = %d, FTCS r = %.2f, CN r = %.2f)"
          % (nx, heat.mesh_ratio(K, dt_ftcs, dx), heat.mesh_ratio(K, dt_cn, dx)))

    for ax, (title, f, b) in zip(axes, test_cases()):
        x, t, U_ftcs = heat.solve_ftcs(f, L, K, nx, dt_ftcs, times[-1], times)
        _, _, U_cn = heat.solve_crank_nicolson(f, L, K, nx, dt_cn, times[-1], times)
        x_fine = np.linspace(0, L, 400)
        print("    " + title)
        for i, ti in enumerate(t):
            # At t = 0 plot f itself: the truncated series is only approximate there.
            u_ex = f(x_fine) if ti == 0 else exact.heat_exact(x_fine, ti, L, K, b)
            ax.plot(x_fine, u_ex, color=colors[i], lw=2, zorder=1)
            ax.plot(x[::2], U_ftcs[i, ::2], "o", ms=5, mfc="white", mec=colors[i],
                    mew=1.4, zorder=2)
            ax.plot(x[1::2], U_cn[i, 1::2], "x", ms=6, color=colors[i], mew=1.6,
                    zorder=2)
            u_grid = f(x) if ti == 0 else exact.heat_exact(x, ti, L, K, b)
            print("      t = %.2f   max error  FTCS %.2e   CN %.2e"
                  % (ti, np.abs(U_ftcs[i] - u_grid).max(), np.abs(U_cn[i] - u_grid).max()))
        ax.set_title(title)
        ax.set_xlabel("x")
    axes[0].set_ylabel("u(x, t)")

    handles = [Line2D([], [], color=c, lw=2, label=f"t = {ti:g}")
               for c, ti in zip(colors, times)]
    handles += [
        Line2D([], [], color=TEXT_SECONDARY, lw=2, label="exact (Fourier series)"),
        Line2D([], [], ls="", marker="o", mfc="white", mec=TEXT_SECONDARY, mew=1.4,
               label="FTCS"),
        Line2D([], [], ls="", marker="x", color=TEXT_SECONDARY, mew=1.6,
               label="Crank–Nicolson"),
    ]
    fig.legend(handles=handles, loc="center right", frameon=False)
    fig.suptitle("Heat equation: numerical vs exact solution", x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 0.83, 1))
    fig.savefig(FIG_DIR / "heat_comparison.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 2. Convergence study
# --------------------------------------------------------------------------

def convergence_errors(solver, f, b, nx_list, dt_rule, t_final):
    """Max error at t_final for each grid size; dt is chosen by dt_rule(dx)."""
    dxs, errs = [], []
    for nx in nx_list:
        dx = L / (nx - 1)
        x, _, U = solver(f, L, K, nx, dt_rule(dx), t_final)
        errs.append(np.abs(U[-1] - exact.heat_exact(x, t_final, L, K, b)).max())
        dxs.append(dx)
    return np.array(dxs), np.array(errs)


def plot_convergence():
    t_final = 0.1
    nx_list = [11, 21, 41, 81, 161, 321]
    # How dt shrinks with dx. FTCS: fixed r = 0.4, so dt ∝ dx² (the error is
    # then O(dt) + O(dx²) = O(dx²)). CN: dt ∝ dx, which is fine because CN
    # is second order in time as well, so the error is O(dt²) + O(dx²) = O(dx²).
    methods = [
        ("FTCS  (r = 0.4, dt ∝ dx²)", heat.solve_ftcs, lambda dx: 0.4 * dx**2 / K),
        ("Crank–Nicolson  (dt = dx/2)", heat.solve_crank_nicolson, lambda dx: 0.5 * dx),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    print("\n[2] Convergence study (max error at t = %g)" % t_final)
    for ax, (title, f, b) in zip(axes, test_cases()):
        print("    " + title)
        for color, (label, solver, dt_rule) in zip(COLORS, methods):
            dxs, errs = convergence_errors(solver, f, b, nx_list, dt_rule, t_final)
            p = fitted_order(dxs, errs)
            ax.loglog(dxs, errs, "o-", color=color, lw=2, ms=7,
                      label=f"{label}: order {p:.2f}")
            print(f"      {label}")
            print("        dx        max error    observed order")
            orders = [np.nan] + list(pairwise_orders(dxs, errs))
            for dx, e, o in zip(dxs, errs, orders):
                print(f"        {dx:.5f}   {e:.3e}    {'' if np.isnan(o) else f'{o:.3f}'}")
            print(f"        least-squares order: {p:.3f}")

        # Reference slopes, anchored near the data.
        h = np.array([dxs[0], dxs[-1]])
        for order, ls in [(2, "--"), (1, ":")]:
            ax.loglog(h, 0.5 * errs[0] * (h / h[0])**order, ls, color=TEXT_SECONDARY,
                      lw=1.2, label=f"slope {order} reference")
        ax.set_title(title)
        ax.set_xlabel("grid spacing dx")
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    axes[0].set_ylabel("max |u_numerical − u_exact|")
    fig.suptitle("Heat equation: convergence (log-log)", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "heat_convergence.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 3. Stability of FTCS
# --------------------------------------------------------------------------

def plot_stability():
    nx = 41
    dx = L / (nx - 1)
    f = exact.hat(L)
    t_final = 0.1
    track_times = np.linspace(0, t_final, 41)
    snap_times = [0.0, 0.01, 0.02, 0.03, 0.04]
    colors = time_colors(len(snap_times))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    print("\n[3] FTCS stability (hat initial condition, nx = %d)" % nx)
    growth = {}
    for ax, r in zip(axes[:2], [0.48, 0.52]):
        dt = r * dx**2 / K
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # we know r > 1/2 is unstable
            x, t, U = heat.solve_ftcs(f, L, K, nx, dt, t_final, track_times)
        growth[r] = (t, np.abs(U).max(axis=1))
        idx = [int(np.argmin(np.abs(t - s))) for s in snap_times]
        for c, i in zip(colors, idx):
            ax.plot(x, U[i], "o-", color=c, lw=1.6, ms=3.5, label=f"t = {t[i]:.2f}")
        ax.set_title(f"FTCS, r = {r}  ({'stable' if r <= 0.5 else 'unstable'})")
        ax.set_xlabel("x")
        print(f"    r = {r}:  max|u| at t = {t_final} is {growth[r][1][-1]:.3e}")
    axes[0].set_ylabel("u(x, t)")
    axes[0].legend(frameon=False, fontsize=9)

    ax = axes[2]
    for color, r in zip(COLORS, [0.48, 0.52]):
        t, m = growth[r]
        ax.semilogy(t, m, color=color, lw=2, label=f"r = {r}")
    ax.set_title("max |u| over time")
    ax.set_xlabel("t")
    ax.legend(frameon=False)
    fig.suptitle("FTCS stability: r = k·dt/dx² just below and just above 1/2",
                 x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "heat_stability.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 4. Animation
# --------------------------------------------------------------------------

def make_animation():
    nx = 51
    dt = 0.0005
    t_final = 0.25
    frame_times = np.linspace(0, t_final, 76)
    f = exact.hat(L)
    b = exact.hat_coefficients(L, N_TERMS)
    x, t, U = heat.solve_crank_nicolson(f, L, K, nx, dt, t_final, frame_times)
    x_fine = np.linspace(0, L, 400)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    (line_exact,) = ax.plot([], [], color=TEXT_SECONDARY, lw=2, label="exact")
    (line_num,) = ax.plot([], [], "o", color=COLORS[0], ms=4, label="Crank–Nicolson")
    title = ax.set_title("")
    ax.set_xlim(0, L)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("x")
    ax.set_ylabel("u(x, t)")
    ax.legend(frameon=False, loc="upper right")
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.13, top=0.9)

    def update(i):
        u_ex = f(x_fine) if t[i] == 0 else exact.heat_exact(x_fine, t[i], L, K, b)
        line_exact.set_data(x_fine, u_ex)
        line_num.set_data(x, U[i])
        title.set_text(f"Heat diffusion of a hat function   t = {t[i]:.3f}")
        return line_exact, line_num, title

    anim = FuncAnimation(fig, update, frames=len(t), blit=False)
    anim.save(FIG_DIR / "heat_diffusion.gif", writer=PillowWriter(fps=15), dpi=90)
    plt.close(fig)
    print("\n[4] Saved animation figures/heat_diffusion.gif")


def main():
    FIG_DIR.mkdir(exist_ok=True)
    apply_style()
    plot_comparison()
    plot_convergence()
    plot_stability()
    make_animation()
    print("\nFigures written to", FIG_DIR)


if __name__ == "__main__":
    main()
