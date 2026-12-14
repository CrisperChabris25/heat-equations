"""Measuring the order of accuracy of a numerical method.

If a method is of order p, its error behaves like  E(h) ≈ C h^p  for small grid
spacing h. Taking logs,

    log E = log C + p log h,

so on a log-log plot the errors lie on a straight line of slope p. Two ways to
estimate p from data are provided:

* ``pairwise_orders``: between consecutive refinements,
  p_i = log(E_i / E_{i+1}) / log(h_i / h_{i+1}).  Halving h for a 2nd-order
  method should divide the error by about 4, giving p ≈ 2.
* ``fitted_order``: the least-squares slope of log E against log h.
"""

from __future__ import annotations

import numpy as np


def pairwise_orders(h, errors) -> np.ndarray:
    """Observed order between each pair of consecutive refinements."""
    h = np.asarray(h, dtype=float)
    e = np.asarray(errors, dtype=float)
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])


def fitted_order(h, errors) -> float:
    """Least-squares slope of log(error) vs log(h)."""
    slope, _ = np.polyfit(np.log(h), np.log(errors), 1)
    return float(slope)
