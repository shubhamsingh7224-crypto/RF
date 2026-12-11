# 12 · Catenary curve in Python with JAX

**Source article:** [FerumLab, 5 May 2026](https://www.ferumlab.com/blog/catenary-jax)
**Status:** ✅ Independent implementation, tested.

## Theory
An inextensible chain of weight w per unit length, hanging between two fixed points, minimises its potential energy

$$U=\int w\,y\,\sqrt{1+y'^2}\,dx\quad\text{subject to}\quad \int\sqrt{1+y'^2}\,dx=L_0 .$$

The Euler–Lagrange equation with a Lagrange multiplier gives the catenary `y = a cosh((x−x_c)/a) + c`. The parameter `a` follows from `2a sinh(d/2a) = √(L₀² − h²)` (d = horizontal span, h = height difference). After that, `x_c` and `c` follow in closed form, so no 3×3 nonlinear solve is needed.

## Discretisation
N nodes on a uniform x-grid with the end points fixed. Each segment has length `L_e = √(Δx² + Δy_e²)` and contributes `w·ȳ_e·L_e` to U, using the midpoint height. The length constraint is a quadratic penalty with k = 100, following the article: `loss = U + k/2 (Len − L₀)²`.

## Code
* `analytic_catenary` gives the closed-form reference (Brent root for `a`).
* `gradient_descent` follows the article: plain GD, `jax.grad`, 70 000 steps, fused into one `jax.lax.fori_loop`.
* A **converged penalty optimum** from L-BFGS on the same loss shows what GD is trying to reach.
* `augmented_lagrangian` is an **exact-length** reference: multiplier updates drive `Len − L₀` to 1e-12.
* Two cases from the article: symmetric (0,5)→(1,5) with L₀ = 2, and asymmetric (0,5)→(1,10) with L₀ = 7. Each runs at N = 10 and N = 50.

## Run
```bash
pip install "jax[cpu]" numpy scipy matplotlib
python main.py               # N = 10 and 50
```

## Results (test run): max |y − y_catenary| at the nodes
| case | N | GD, 70 000 its | penalty optimum | exact length (AL) |
|---|---|---|---|---|
| symmetric | 10 | 0.019 | 0.019 | 0.0032 |
| asymmetric | 10 | **2.72** | 0.016 | 0.022 |
| symmetric | 50 | 0.248 | 0.022 | **0.0001** |
| asymmetric | 50 | 3.37 | 0.024 | **0.0008** |

**Observations**
* The exact-length solution converges to the analytic catenary as N grows (0.022 → 0.0008 for the asymmetric case).
* **The penalty is biased.** At k = 100 the chain ends up about 2 % short (1.960 instead of 2.000), because the chain tension balances `k(Len − L₀)`. The shape is still close, but not exact.
* **Plain GD with the article's settings had not converged** for the steep asymmetric case: its loss is 46.56, against 46.48 at the optimum. The loss is very ill-conditioned there, and a step of 1e-2 diverges to NaN. Quasi-Newton (L-BFGS) converges in milliseconds. The article reports a visual match for its own run; the specific initial guess and step size matter.
