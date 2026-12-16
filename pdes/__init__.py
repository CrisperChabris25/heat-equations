"""waves-and-solitons: finite-difference solvers for classic PDEs.

Modules
-------
grid        spatial/temporal grid helpers shared by all solvers
exact       exact (Fourier-series) solutions used for validation
heat        solvers for the heat equation  u_t = k u_xx
wave        leapfrog solver for the wave equation  u_tt = c² u_xx
convergence helpers for measuring the observed order of accuracy
"""
