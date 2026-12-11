# 03 · Solving the brachistochrone numerically with JAX

**Source article:** [FerumLab, 21 Jan 2026](https://www.ferumlab.com/blog/brachistochrone-discrete-num-python-jax)
**Status:** ✅ Independent implementation, tested.

## Theory
The curve from A=(0,0) to B=(5,−1) is a piecewise-linear function `y(x)` on a uniform x-grid with N segments. The end points are fixed, and the N−1 interior heights are the unknowns. Energy conservation gives the speed `v = √(2g(y_A − y))`, so the travel time is approximated by

$$T(\mathbf y) \approx \sum_{i} \frac{L_i}{v(y_{\text{eval},i})},\qquad L_i=\sqrt{\Delta x^2+\Delta y_i^2}.$$

With `y_eval` at the segment midpoint, the first segment gets a speed that is too high, because the true speed starts at zero. The optimiser then makes the first segment too shallow. The article's fix evaluates the first segment's speed at **20 %** of its length.

The analytic reference is the cycloid through A and B: θ_B = 4.5946, R = 0.89483, `T = θ_B√(R/g) = 1.38766 s`. Because x_B/|y_B| > π/2, the cycloid dips below B and rises again.

## Code walkthrough
* `make_time_fn` returns a JIT-compiled JAX function T(y_interior). The `first_frac` argument selects the midpoint rule or the 20 % rule.
* `solve` runs plain gradient descent with `jax.grad`, starting from a straight line. The step is 0.1 for N=11 and 0.05 for N=51, because the problem gets stiffer as N grows. It stops when ‖∇T‖ < 1e-7.
* `exact_polyline_time` gives the *true* physical travel time on the resulting polyline (uniform acceleration per segment). The discrete objective is only a model of this time.
* `best_polyline_time` is an extra reference that is not in the article. It minimises the exact polyline time with L-BFGS, which gives the best possible N-segment track.

## Run
```bash
pip install "jax[cpu]" numpy scipy matplotlib
python main.py                 # N = 11 and 51
python main.py --N 11 --lr 0.1 --iters 5000   # article settings
```

## Results (test run)
| N | rule | GD iterations | discrete T | **true polyline T** | max \|y − cycloid\| |
|---|---|---|---|---|---|
| 11 | midpoint | 5453 | 1.25198 | 1.41122 | 0.439 |
| 11 | 20 % first segment | 3752 | 1.45815 | **1.40331** | **0.028** |
| 51 | midpoint | 52020 | 1.28525 | 1.41772 | 0.668 |
| 51 | 20 % first segment | 33053 | 1.42068 | **1.39275** | **0.063** |

Best achievable polyline time: 1.40244 s (N=11) and 1.39046 s (N=51). Cycloid: 1.38766 s.

**Observations**
* The 20 % rule moves the optimised curve much closer to the cycloid (0.44 → 0.03 for N=11), which matches the article's qualitative finding.
* The *discrete* objective itself is biased. The midpoint rule underestimates T by about 10 %, so its value should not be quoted as the travel time. The true time of the 20 % solution is within 0.2 % of the best polyline of the same N.
* Plain gradient descent needs about 10× more iterations at N=51. A quasi-Newton method would be far faster.
