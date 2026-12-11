# 11 · The impact of Gaussian quadrature on the brachistochrone problem

**Source article:** [FerumLab, 7 Apr 2026](https://www.ferumlab.com/blog/gauss-quadrature-for-brachistochrone)
**Status:** ✅ Independent implementation, tested.

## Theory
For a piecewise-linear curve, the travel time is a sum of element integrals

$$T_e=\int_{x_e}^{x_{e+1}}\frac{\sqrt{1+s_e^2}}{\sqrt{2g\,(y_A-y(x))}}\,dx \approx \frac h2\sum_q w_q\frac{\sqrt{1+s_e^2}}{\sqrt{2g\,(y_A-y(x_q))}} .$$

The integrand is smooth in every element except the **first**. There it behaves like `1/√(x−x_A)`, because the particle starts from rest. Gauss–Legendre rules assume smoothness and converge only algebraically, roughly O(n_q^(−1)), on this singular integral. A 1-point (midpoint) rule is what project 03 used, and it underestimates the time in the first element. The optimiser then exploits that error and produces a curve that is too shallow near A. Spending more Gauss points in the first element only is the cheap fix.

## Code
* `make_T(x, yA, yB, nq_first, nq_rest)` returns a JIT-compiled JAX objective that uses separate rules for the first element and the rest (`jax.vmap` over elements).
* `exact_polyline_time` gives the closed-form time on a polyline, which is the n_q → ∞ limit of the objective.
* Part (a) checks quadrature accuracy on a fixed curve (the cycloid sampled at the nodes).
* Part (b) optimises the 10 interior heights with L-BFGS-B, with JAX value-and-gradient, for several (first, other) rule pairs.

## Run
```bash
pip install "jax[cpu]" numpy scipy matplotlib
python main.py            # N = 11 elements
python main.py --N 31
```

## Results (test run, A=(0,0), B=(5,−1), cycloid 1.38766 s, N=11)
**(a) Quadrature error on a fixed polyline (exact 1.403937 s):**
n_q = 1: 9.9 %; 2: 5.8 %; 5: 2.7 %; 20: 0.71 %; 100: 0.15 %. The error falls only as about 1/n_q, which is the signature of the endpoint singularity.

**(b) Optimised curves:**
| Gauss pts (first / others) | objective value | true time of curve | max \|y − y_cycloid\| |
|---|---|---|---|
| 1 / 1 (midpoint) | 1.25198 | 1.41122 | 0.439 |
| 2 / 2 | 1.31504 | 1.40502 | 0.280 |
| 5 / 5 | 1.36340 | 1.40288 | 0.179 |
| 20 / 2 | 1.39205 | 1.40247 | 0.129 |
| 200 / 10 | 1.40138 | **1.40244** | 0.114 |

* Concentrating points in the first element (20/2) beats a uniform 5/5 rule at lower total cost, which is the article's key observation.
* The 1/1 result (1.25198) reproduces project 03's naive midpoint objective exactly. That is a consistency check between the two independent codes.
* As n_q → ∞ the result converges to the **best 11-segment polyline** (1.40244 s, the same value project 03 found by a different route). Its nodes do *not* lie on the cycloid (max deviation 0.114), because a polyline's optimum is not the interpolant of the smooth optimum. Project 03's 20 % heuristic lands closer to the cycloid nodes but is slightly slower (1.40331 s).
