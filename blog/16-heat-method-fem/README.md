# 16 · The heat method: distance computation with finite elements

**Source article:** [FerumLab, 21 Jul 2026](https://www.ferumlab.com/blog/the-heat-method-fem)
**Status:** ✅ Independent implementation, tested.

## Theory
The heat method (Crane, Weischedel & Wardetzky, 2013) is based on Varadhan's formula, `d(x,y) = lim_{t→0} √(−4t log k_t(x,y))`. The direction of the heat gradient after a short diffusion time is an accurate estimate of the distance gradient, even though the heat values themselves are not. The method has three steps:

1. **Diffuse.** Take one implicit Euler step, `(M + Δt K) u = M u₀`, with `u₀ = 1` on the source nodes and homogeneous Neumann boundaries. Here M and K are the Q1 mass and stiffness matrices.
2. **Normalise.** `X = −∇u / |∇u|`, evaluated at each element centre.
3. **Integrate.** Solve the Poisson problem `K φ = ∫ X·∇N` with φ = 0 on the sources, then take |φ| to remove small negative artefacts.

The recommended time step is `Δt = m h²` with m of order 1.

## Code
* `heat_method.py`
  * `element_matrices` gives the exact 2×2-Gauss Q1 mass and stiffness of a square element.
  * `Q1Grid` is a uniform grid with an **element activity mask** (walls and obstacles). It runs vectorised COO→CSR assembly over active elements only.
  * `gradient_at_centres` and `divergence_rhs` use a one-point rule, consistent with each other.
  * `heat_method(...)` implements the three steps with SciPy sparse direct solves. It optionally runs float32 or explicit sub-steps, which project 17 uses.
* `fmm.py` is the Fast Marching solver from project 08. It provides the **geodesic reference** around obstacles.
* `main.py`
  * Case A: a free 111×111 grid with a source at the centre, compared with the exact Euclidean distance for m = 1, 5, 10, 50.
  * Case B: a wall with a gap, compared with the FMM geodesic distance.

## Run
```bash
pip install numpy scipy matplotlib
python main.py              # n = 111 (article)
python main.py --n 301 --m 1 2
```

## Results (test run)
**Case A (free domain), error against Euclidean distance:**
| Δt | mean \|err\| | max \|err\| | max \|err\|, r < 0.4 |
|---|---|---|---|
| 1 h² | **0.0013** | 0.0071 | 0.0032 |
| 5 h² | 0.0026 | 0.0198 | 0.0033 |
| 10 h² | 0.0037 | 0.0252 | 0.0049 |
| 50 h² | 0.0077 | 0.0387 | 0.0108 |

Larger Δt smooths more. The largest errors are at the outer boundary, where the Neumann condition bends the iso-lines. The article noted the same distortion qualitatively.

**Case B (wall with a gap):** the mean |heat method − FMM geodesic| is 0.0070, and 0.0083 behind the wall. Plain Euclidean distance would be off by 0.288 there. The heat method correctly routes the distance through the gap (`outputs/heat_method.png`). The remaining 0.007 is of the same order as the first-order FMM reference error.
