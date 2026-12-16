# waves-and-solitons

Finite-difference methods for classic PDEs, written to be read and learned from.
Each solver is validated against an exact Fourier-series solution, with
convergence and stability experiments.

Only **NumPy**, **Matplotlib** and **pytest** are used.

| Part | Equation | Status |
|------|----------|--------|
| 1 | Heat equation $u_t = k\,u_{xx}$ | ✅ FTCS, Crank–Nicolson |
| 2 | Wave equation $u_{tt} = c^2 u_{xx}$ | ✅ leapfrog |

| Heat diffusion of a hat function | Plucked string |
|---|---|
| ![Heat diffusion](figures/heat_diffusion.gif) | ![Plucked string](figures/wave_pluck.gif) |

---

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python examples/heat_demo.py   # writes every heat figure into figures/
python examples/wave_demo.py   # writes every wave figure into figures/
pytest                         # runs the convergence / stability tests
```

## Repository layout

```
pdes/
  grid.py         grid + time-step helpers shared by all solvers
  exact.py        exact solutions (Fourier sine series) and initial conditions
  heat.py         heat-equation solvers: FTCS, Crank–Nicolson (+ Thomas algorithm)
  wave.py         wave-equation solver: leapfrog, plus discrete energies
  convergence.py  observed order of accuracy from error data
examples/
  heat_demo.py    generates every heat-equation figure
  wave_demo.py    generates every wave-equation figure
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

from pdes import wave
x, t, U = wave.solve_leapfrog(
    f=exact.hat(L=1.0), g=None,     # initial displacement and velocity
    L=1.0, c=1.0, nx=101, dt=0.009, t_final=2.0,
    save_times="all",               # every step (needed for the energy)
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

## Part 2: the wave equation

$$
u_{tt} = c^2 u_{xx}, \qquad 0<x<L, \qquad u(0,t)=u(L,t)=0, \qquad u(x,0)=f(x),\quad u_t(x,0)=g(x).
$$

### Exact solution

Separation of variables again gives the modes $\sin(\lambda_n x)$ with
$\lambda_n = n\pi/L$. This time each mode **oscillates** at frequency
$\omega_n = c\lambda_n$ instead of decaying:

$$
u(x,t) = \sum_{n=1}^{\infty}\left[a_n\cos(\omega_n t) + \frac{b_n}{\omega_n}\sin(\omega_n t)\right]\sin(\lambda_n x),
$$

where $a_n$ are the sine coefficients of $f$ and $b_n$ those of $g$
(`exact.wave_exact`). The test cases:

* **Standing mode** $f=\sin(\pi x/L)$, $g=0$, so $u=\sin(\pi x/L)\cos(\pi c t/L)$.
* **Plucked string**: $f$ is the hat function from Part 1 and $g=0$.

Nothing damps the $1/n^2$ tail of the plucked string, so the truncated series
has error $\sim 1/N$ *at every time*, unlike the heat equation. That is why
`exact.wave_dalembert` also provides d'Alembert's closed form, which is what
the infinite series sums to:

$$
u(x,t) = \tfrac12\left[F(x-ct) + F(x+ct)\right],
$$

where $F$ is the odd, $2L$-periodic extension of $f$. The hat splits into two
half-height copies that travel in opposite directions and flip sign when they
reflect off the fixed ends. The tests check that the two forms agree. The
convergence study uses d'Alembert, so that series truncation does not pollute
the finest grids.

### Method: leapfrog (explicit centered differences)

Replace *both* second derivatives by centered second differences:

$$
\frac{u_j^{n+1}-2u_j^n+u_j^{n-1}}{\Delta t^2} = c^2\,\frac{u_{j+1}^n-2u_j^n+u_{j-1}^n}{\Delta x^2}
\quad\Longrightarrow\quad
u_j^{n+1} = 2u_j^n - u_j^{n-1} + C^2\left(u_{j+1}^n-2u_j^n+u_{j-1}^n\right),
$$

with the **Courant number** $C = c\,\Delta t/\Delta x$. Each step uses the two
previous levels. **Accuracy:** $O(\Delta t^2)+O(\Delta x^2)$.

**The first step.** To compute $u^1$ we would need $u^{-1}$, which doesn't
exist. Instead, Taylor-expand in time and use the PDE to replace $u_{tt}$:

$$
u(x,\Delta t) = f + \Delta t\, g + \frac{\Delta t^2}{2}\,\underbrace{u_{tt}}_{=c^2 f''} + O(\Delta t^3)
\quad\Longrightarrow\quad
u_j^1 = f_j + \Delta t\, g_j + \frac{C^2}{2}\left(f_{j+1}-2f_j+f_{j-1}\right).
$$

The shortcut $u^1 = f + \Delta t\,g$ looks harmless, but its $O(\Delta t^2)$
error in $u^1$ is an $O(\Delta t)$ error in the *initial velocity*. It
degrades the whole simulation to first order (see the convergence plot, where
`first_step="naive"` is shown for comparison).

### Stability: the CFL condition

Substituting $u_j^n = G^n e^{i\theta j}$ gives a quadratic for the
amplification factor:

$$
G^2 - 2\left(1 - 2C^2\sin^2\tfrac{\theta}{2}\right)G + 1 = 0 .
$$

The two roots multiply to 1. If they are complex they are conjugates with
$|G|=1$: the scheme neither grows nor decays, just like the PDE. They are
complex exactly when $\left|1-2C^2\sin^2(\theta/2)\right|\le 1$. For the worst
mode $\theta=\pi$, that is

$$
\boxed{\,C = \frac{c\,\Delta t}{\Delta x} \le 1\,}\qquad\text{(Courant–Friedrichs–Lewy condition).}
$$

If $C>1$, one root is real with $|G|>1$ and the sawtooth mode grows
exponentially. The physical picture is the **domain of dependence**. The true
solution at $(x_j, t_{n+1})$ depends on initial data within distance
$c\,t_{n+1}$. The scheme can only "see" $\Delta x$ further per step. If
$c\,\Delta t > \Delta x$, the scheme is missing information the true solution
depends on, and it cannot converge.

**The magic time step.** At exactly $C=1$, the leapfrog solution equals
d'Alembert's solution *exactly* at the grid points. The demo prints an error
of $3\times10^{-16}$. That is why the convergence study uses $C=0.5$.

### Energy

Multiply the PDE by $u_t$ and integrate by parts (the fixed ends kill the
boundary terms):

$$
E(t) = \frac12\int_0^L \left(u_t^2 + c^2 u_x^2\right)dx \quad\text{is constant.}
$$

`wave.py` provides two discrete versions:

* `energy_simple`: $u_t$ by a centered difference in time, $u_x$ by a
  difference across each cell. It approximates $E$ and is **approximately**
  conserved: it wobbles by about $0.3\%$ here.
* `energy_conserved`: the quantity leapfrog conserves **exactly** (up to round-off),
  $E^{n+\frac12} = \frac12\sum \Delta x\left(\frac{u^{n+1}_j-u^n_j}{\Delta t}\right)^2 + \frac{c^2}{2}\sum \Delta x\,\frac{(u^{n+1}_{j+1}-u^{n+1}_j)(u^{n}_{j+1}-u^{n}_j)}{\Delta x^2}.$
  The proof is a discrete integration by parts. For $C\le1$ this quantity is
  positive, which gives a second proof of stability.

Both differ slightly from the exact value $E=2$. They measure the energy of
the *discrete* string, which approaches $E$ as $\Delta x\to0$.

### Results

All figures come from `python examples/wave_demo.py` with $L=1$ and $c=1$
(the fundamental period is $2L/c=2$).

**Numerical vs exact** ($n_x=81$, $C=0.8$). The exact curves are the Fourier
series with $N=2000$ terms. For the plucked string, look closely near the
corners of the trapezoid: there are small ripples.

![Wave numerical vs exact](figures/wave_comparison.png)

**Convergence** (max error at $t=0.75$, $C=0.5$):

![Wave convergence](figures/wave_convergence.png)

| Case | Observed order (least squares) |
|---|---|
| standing mode, Taylor first step | 2.00 |
| standing mode, naive first step | 1.01 |
| plucked string, Taylor first step | 0.63 (≈ 0.65 between the finest grids) |

Why is the plucked string slower? Leapfrog is **dispersive**: on the grid,
short waves travel slower than $c$. A smooth mode is unaffected to
$O(\Delta x^2)$. A kink, however, contains every wavelength, down to the grid
scale, so the corners smear into a trail of ripples. The max-norm error then
decays like roughly $\Delta x^{2/3}$, which matches the classical theory for
second-order schemes applied to data with a kink. Order 2 still holds for
smooth data, and the accuracy is perfect at $C=1$.

**CFL demo.** $C=0.95$ (stable) and $C=1.05$ (unstable). The unstable run
develops the sawtooth predicted by the von Neumann analysis and reaches about
$2\times10^{4}$ by $t=1$.

![CFL demo](figures/wave_cfl.png)

**Energy** over four periods ($n_x=101$, $C=0.9$). The simple discrete energy
fluctuates at the $10^{-3}$ level. The leapfrog energy is constant to about
$10^{-14}$, which is round-off.

![Wave energy](figures/wave_energy.png)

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
  stays stable at $r=50$;
* the wave Fourier series matches d'Alembert's formula;
* leapfrog is order 2 with an initial velocity when the Taylor first step is
  used, and order 1 with the naive first step;
* the plucked string converges at the reduced rate (about 2/3), and $C=1$
  is exact;
* leapfrog is stable at $C=0.95$ and blows up at $C=1.05$;
* the leapfrog energy is conserved to round-off, and the simple energy to
  $10^{-3}$.
