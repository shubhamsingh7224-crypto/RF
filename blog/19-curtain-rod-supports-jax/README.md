# 19 · Best support positions for a curtain rod (JAX)

**Source article:** [FerumLab, 4 Aug 2026](https://www.ferumlab.com/blog/best-support-pos-curtain-rod-jax)
**Status:** ✅ Independent implementation, tested.

## Model
* A 4 m rod with 4 supports, symmetric about its centre. This reduces to a **half model** on [0, 2 m] with rotation θ = 0 at the symmetry plane. The two support positions x₀ < x₁ are the design variables. Supports restrain vertical displacement only.
* **Euler–Bernoulli beam FEM** with two-node Hermite elements (v, θ per node). The nodes are `0, x₀, Lq, x₁, L`, so element lengths, and with them K, are smooth functions of the design variables. A node at `Lq` makes the partial load exactly representable. Consistent nodal loads give exact nodal results for uniform loads.
* Normalised `EI = 1` and curtain weight `Q = 1`. The optimum positions do not depend on these values.
* **Load cases**, following the article:
  * day (weight 16/24): curtain bunched on the first `Lq = 0.7 m`, `q = 1.1·Q/Lq`
  * night (weight 8/24): curtain spread uniformly, `q = Q/L`
* **Objective:** expected strain energy `E[U] = Σ w_c · ½ F_cᵀ u_c`, which is compliance minimisation.

## Optimiser
Newton's method with the gradient and Hessian from `jax.grad` and `jax.hessian`, in 64-bit precision.
*Finding:* **plain** Newton from the article's start point (0.2, 1.5) diverged in our model. The Hessian there is indefinite, the second iterate jumps to x₁ < Lq, and the iteration converges to a meaningless saddle outside the rod. The script therefore uses a **safeguarded Newton**: the Newton step only when H is positive definite, otherwise steepest descent, with an Armijo backtracking line search that keeps the node ordering valid. It converges quadratically once near the optimum.

## Verification
1. FEM check: the midspan deflection of a simply supported beam under uniform load matches `5ql⁴/384EI` to 3.5e-18.
2. A brute-force evaluation of E[U] on a 121×241 grid confirms the optimum.
3. The Hessian at the optimum is positive definite (eigenvalues 0.013 and 0.201).

## Run
```bash
pip install "jax[cpu]" numpy matplotlib
python main.py
```

## Results (test run)
| | x₀ | x₁ |
|---|---|---|
| **Newton (this code)** | **0.316 m** | **1.393 m** |
| brute-force grid | 0.315 m | 1.390 m |
| article | ≈ 0.30 m | ≈ 1.40 m |

**Full rod supports:** 0.32, 1.39, 2.61 and 3.68 m from the left end. These are *not* evenly spaced, in agreement with the article. Compared with even spacing (0.5, 1.5, 2.5, 3.5 m), the expected strain energy is **89.5 % lower**. The small difference from the article's 0.30 m probably comes from how the bunched-curtain load is placed. The article gives Lq and γ but not every detail of the load model.

Plot: `outputs/curtain_rod.png` (energy landscape and deflection lines at the optimum).
