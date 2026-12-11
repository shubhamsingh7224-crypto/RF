# 01 · When the shortest path is not the fastest

**Source article:** [FerumLab, 17 Jan 2026](https://www.ferumlab.com/blog/when-the-shortest-path-is-not-the-fastest)
**Status:** ✅ Independent re-implementation, tested.
**Original:** a browser demo using the Matter.js rigid-body engine. No source code is licensed for reuse, and none was copied. This is a Python re-implementation of the same experiment.

## Scientific background
The brachistochrone problem was posed by Johann Bernoulli in 1696. A bead slides without friction from rest at A to a lower point B. Which curve gives the shortest travel time? Energy conservation gives the speed at depth `h` below A as

$$v = \sqrt{2 g h},$$

so the travel time along a curve is

$$T = \int_A^B \frac{ds}{\sqrt{2 g\,(y_A - y)}} .$$

A straight line minimises the length ∫ds. It does not minimise T. A curve that drops steeply at the start gains speed early, and that early speed outweighs its extra length. The exact minimiser is a cycloid,
`x = R(θ − sin θ)`, `y = −R(1 − cos θ)`, with travel time `T = θ_B √(R/g)`.

## What the code does
| Section | Purpose |
|---|---|
| `cycloid_params` | Solves `(θ − sin θ)/(1 − cos θ) = x_B/(−y_B)` for θ_B with Brent's method, then gets R. |
| `make_tracks` | Builds three parametrised tracks r(u), u∈[0,1], with first and second derivatives: a straight line, a circular arc with a vertical tangent at A, and the cycloid. The cycloid uses `2 sin²(θ/2)` in place of `1 − cos θ` to avoid cancellation. |
| `simulate` | Integrates Newton's equation for motion constrained to the track, derived from `L = ½|r'|²u̇² − g y(u)`: `ü = −(g y'(u) + (r'·r'') u̇²)/|r'|²`. Uses `solve_ivp` (RK45, rtol 1e-11) with a terminal event at u = 1. |
| `time_by_quadrature` | Independent check: evaluates T with the substitution u = s² to remove the 1/√h singularity at A. |
| `polyline_time` | Exact time on a *piecewise-linear* track (each segment has uniform acceleration, `t = 2L/(v₀+v₁)`). This models the segmented tracks of the Matter.js demo. |
| rolling sphere | Uses `g_eff = 5/7·g` for a solid ball rolling without slipping, one of the non-ideal effects the article mentions. |

## Run
```bash
pip install numpy scipy matplotlib
python main.py                  # default A=(0,0), B=(3,-1.5)
python main.py --xb 5 --yb -1   # any other end point
```
Outputs: `outputs/tracks_and_times.png` and `outputs/results.json`.

## Verification (test run)
| Track | Length | T (ODE) [s] | T (quadrature) [s] | T, rolling sphere [s] |
|---|---|---|---|---|
| straight line | 3.3541 | 1.23655 | 1.23655 | 1.46310 |
| circular arc | 4.1518 | 1.01692 | 1.01692 | 1.20324 |
| cycloid | 3.6691 | **0.98661** | 0.98661 | 1.16737 |

* The analytic cycloid time `θ_B√(R/g)` = 0.98661 s and the analytic straight-line time `√(2L²/(g|y_B|))` = 1.23655 s. Both match the ODE to better than 1e-5 s, and the script asserts this.
* Ranking: the cycloid is fastest, even though the circular arc is 13 % longer than the cycloid and the straight line is shortest.
* A cycloid built from n straight segments takes 1.0276 s (n=2), 0.9955 s (n=4), 0.9871 s (n=16) and 0.98662 s (n=128). It converges to the smooth value, which is why the segmented physics-engine tracks are only approximate.
