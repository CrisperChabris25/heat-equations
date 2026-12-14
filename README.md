# waves-and-solitons

Finite-difference methods for classic PDEs, written to be read and learned from.
Each solver is validated against an exact Fourier-series solution, with
convergence and stability experiments.

Only **NumPy**, **Matplotlib** and **pytest** are used.

| Part | Equation | Status |
|------|----------|--------|
| 1 | Heat equation $u_t = k\,u_{xx}$ | ✅ FTCS, Crank–Nicolson |
| 2 | Wave equation $u_{tt} = c^2 u_{xx}$ | 🚧 next |

![Heat diffusion of a hat function](figures/heat_diffusion.gif)

---

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python examples/heat_demo.py   # writes every heat figure into figures/
pytest                         # runs the convergence / stability tests
```

## Repository layout

```
pdes/
  grid.py         grid + time-step helpers shared by all solvers
  exact.py        exact solutions (Fourier sine series) and initial conditions
  heat.py         heat-equation solvers: FTCS, Crank–Nicolson (+ Thomas algorithm)
  convergence.py  observed order of accuracy from error data
examples/
  heat_demo.py    generates every heat-equation figure
  plot_style.py   shared plot styling
tests/            pytest suite (error decreases at the expected rate, etc.)
figures/          generated PNGs and GIFs
```

The main functions all take the problem's parameters, so nothing is hard-coded:

```python
from pdes import heat, exact

x, t, U = heat.solve_crank_nicolson(
    f=exact.hat(L=1.0),         # initial condition: a callable or an array
    L=1.0, k=1.0,               # domain length, diffusivity
    nx=81,                      # grid points, including both boundaries
    dt=1e-3, t_final=0.2,       # time step, final time
    save_times=[0, 0.05, 0.2],  # snapshots to return (rows of U)
)
```

---

## Part 1: the heat equation

$$
u_t = k\,u_{xx}, \qquad 0<x<L,\quad t>0, \qquad u(0,t)=u(L,t)=0, \qquad u(x,0)=f(x).
$$

### Exact solution (what we compare against)

Separation of variables gives the modes $\sin(n\pi x/L)$, and each mode decays
at its own rate:

$$
u(x,t) = \sum_{n=1}^{\infty} b_n\, e^{-k(n\pi/L)^2 t}\,\sin\frac{n\pi x}{L},
\qquad b_n = \frac{2}{L}\int_0^L f(x)\sin\frac{n\pi x}{L}\,dx .
$$

We truncate this series to $N$ terms (`pdes/exact.py`). There are two test cases:

* **Single sine mode** $f(x)=\sin(\pi x/L)$: only $b_1=1$ is non-zero, so
  $u = e^{-k\pi^2 t/L^2}\sin(\pi x/L)$ exactly.
* **Hat function** (peak height $h$ at $x=a$), worked out by hand:
  $b_n = \dfrac{2hL^2}{n^2\pi^2 a(L-a)}\sin\dfrac{n\pi a}{L}$.
  The $1/n^2$ decay is the signature of a kink. At $t=0$ the truncation error
  is about $1/N$. For any $t>0$, the factor $e^{-kn^2\pi^2t/L^2}$ makes a few
  hundred terms exact to machine precision.

### Discretising space

On the grid $x_j = j\,\Delta x$ with $\Delta x = L/(n_x-1)$, adding the Taylor
expansions of $u(x\pm\Delta x)$ gives the **centered second difference**

$$
u_{xx}(x_j) \approx \frac{u_{j+1}-2u_j+u_{j-1}}{\Delta x^2} + O(\Delta x^2).
$$

Both solvers use this. They differ only in how they step forward in time. Write
$u_j^n \approx u(x_j, t_n)$ and define the **mesh ratio**

$$
r = \frac{k\,\Delta t}{\Delta x^2}.
$$

### Method 1: FTCS (explicit)

**F**orward difference in **T**ime, **C**entered in **S**pace:

$$
\frac{u_j^{n+1}-u_j^n}{\Delta t} = k\,\frac{u_{j+1}^n-2u_j^n+u_{j-1}^n}{\Delta x^2}
\quad\Longrightarrow\quad
u_j^{n+1} = u_j^n + r\left(u_{j+1}^n - 2u_j^n + u_{j-1}^n\right).
$$

Each new value comes straight from old values, so a step is cheap.
**Accuracy:** $O(\Delta t) + O(\Delta x^2)$.
**Stability:** only when $r \le \tfrac12$ (see below).

### Method 2: Crank–Nicolson (implicit)

Average the spatial difference over the old and new time levels. This is the
trapezoidal rule in time, centered at $t_{n+1/2}$:

$$
\frac{u_j^{n+1}-u_j^n}{\Delta t} = \frac{k}{2}\left[\frac{\delta^2 u_j^{n+1}}{\Delta x^2} + \frac{\delta^2 u_j^{n}}{\Delta x^2}\right],
\qquad \delta^2 u_j = u_{j+1}-2u_j+u_{j-1}.
$$

Moving the unknowns to the left-hand side gives a **tridiagonal linear system**
for each step:

$$
-\tfrac{r}{2}u_{j-1}^{n+1} + (1+r)\,u_j^{n+1} - \tfrac{r}{2}u_{j+1}^{n+1}
= \tfrac{r}{2}u_{j-1}^{n} + (1-r)\,u_j^{n} + \tfrac{r}{2}u_{j+1}^{n}.
$$

It is solved with the **Thomas algorithm** (`heat.thomas_solve`). That is
Gaussian elimination specialised to three diagonals, and it costs $O(n_x)$
instead of $O(n_x^3)$.
**Accuracy:** $O(\Delta t^2) + O(\Delta x^2)$.
**Stability:** unconditional, for any $r>0$.

### Stability conditions (von Neumann analysis)

This is the Fourier-series idea applied to the *discrete* scheme. Substitute a
single grid mode $u_j^n = G^n e^{i\theta j}$ (with $\theta\in[0,\pi]$) and
solve for the **amplification factor** $G$, the factor that multiplies the
mode on each step. The scheme is stable when $|G|\le 1$ for every $\theta$.

| Scheme | Amplification factor $G(\theta)$ | Stable when |
|---|---|---|
| FTCS | $1 - 4r\sin^2(\theta/2)$ | $r = \dfrac{k\Delta t}{\Delta x^2} \le \dfrac12$ |
| Crank–Nicolson | $\dfrac{1-2r\sin^2(\theta/2)}{1+2r\sin^2(\theta/2)}$ | always |

**Why FTCS blows up for $r>\tfrac12$.** The worst mode is the grid sawtooth
$\theta=\pi$, where $u_j = (-1)^j$. For that mode $G = 1-4r$. At $r=0.52$,
$G=-1.08$, so the sawtooth flips sign and grows by 8% every step. Any initial
condition with even a tiny sawtooth component (or just round-off) gets
amplified exponentially. In the exact PDE, high modes decay fastest. FTCS
*overshoots* them: the step is so large that it subtracts too much and lands on
the other side of zero with a bigger magnitude.

The practical cost is that $\Delta t \le \Delta x^2/(2k)$. Halving $\Delta x$
forces four times as many time steps. Crank–Nicolson has no such limit.

**Crank–Nicolson's catch.** As $r\to\infty$, $G(\pi)\to -1$, so the
highest modes are barely damped and flip sign each step. For smooth data this
doesn't matter. For data with a kink, such as the hat, it leaves slowly
decaying wiggles and drops the observed order to 1 when $\Delta t\propto\Delta x$
(see the convergence plot). A standard fix is to take a few backward-Euler
steps first ("Rannacher smoothing"), or simply to keep $r$ moderate.

### Results

All figures come from `python examples/heat_demo.py` with $L=1$ and $k=1$.

**Numerical vs exact.** Here $n_x=41$, FTCS uses $r=0.4$, and CN uses
$r=4$ (a time step 10× larger). Lines show the exact solution; markers show
the numerical solution (alternating grid points, for readability).

![Numerical vs exact](figures/heat_comparison.png)

**Convergence.** This plots the max error at $t=0.1$ against $\Delta x$ on
log-log axes. A method of order $p$ gives a straight line of slope $p$.

![Convergence](figures/heat_convergence.png)

| Case | Method | Observed order (least squares) |
|---|---|---|
| sine mode | FTCS, $r=0.4$ | 2.00 |
| sine mode | Crank–Nicolson, $\Delta t=\Delta x/2$ | 2.00 |
| hat | FTCS, $r=0.4$ | 2.02 |
| hat | Crank–Nicolson, $\Delta t=\Delta x/2$ | 0.99 (see "Crank–Nicolson's catch") |

FTCS shows order 2 in $\Delta x$ even though it is only first order in time.
That is because holding $r$ fixed makes $\Delta t\propto\Delta x^2$, so the
$O(\Delta t)$ error is also $O(\Delta x^2)$.

**Stability demo.** FTCS on the hat with $r=0.48$ (stable) and $r=0.52$
(unstable). The unstable run develops exactly the predicted sawtooth and grows
to about $5\times10^{6}$ by $t=0.1$.

![FTCS stability](figures/heat_stability.png)

---

## Running the tests

```bash
pytest -v
```

The suite checks that:

* the Thomas solver matches a dense solve;
* the analytic hat coefficients match numerical integration;
* FTCS errors fall at order 2 (sine and hat);
* Crank–Nicolson errors fall at order 2 (smooth data), and the documented
  first-order behaviour holds for the hat at large $r$;
* FTCS is stable at $r=0.48$ and blows up at $r=0.52$, while Crank–Nicolson
  stays stable at $r=50$.
