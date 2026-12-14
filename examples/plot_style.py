"""Shared Matplotlib styling for the example scripts."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"

# Categorical colours, always used in this order (method 1, method 2, ...).
COLORS = ["#257de0", "#f47230", "#00b894"]

# Single-hue sequential ramp (light -> dark blue) for "time" encodings.
_TIME_CMAP = LinearSegmentedColormap.from_list("time", ["#9cc7f4", "#0b3d78"])


def time_colors(n: int):
    """n colours from light (early time) to dark (late time)."""
    return [_TIME_CMAP(v) for v in np.linspace(0, 1, n)]


def apply_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": TEXT_SECONDARY,
        "axes.labelcolor": TEXT_PRIMARY,
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "text.color": TEXT_PRIMARY,
        "legend.labelcolor": TEXT_PRIMARY,
        "font.size": 10,
    })
