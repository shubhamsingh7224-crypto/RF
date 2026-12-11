# 26 · When PINNs beat finite elements: the 10-D Poisson equation

**Source article:** [FerumLab, 8 Dec 2026](https://www.ferumlab.com/blog/when-pinns-beat-finite-elements)
**Status:** ✅ Tested with a reduced network. The FEM memory analysis is exact. The PINN was trained with width 128 instead of the article's 1024 because the run was CPU-only. The 1024-wide network (2,111,489 parameters, the same count as the article) was checked to *run* for 5 steps, but it was not trained to convergence.

## Problem
`−Δu = f` on (0,1)¹⁰, with u = 0 on all faces, `f = 10π² ∏ sin(πxᵢ)`, and exact solution `u = ∏ sin(πxᵢ)`.

## Part 1: why FEM cannot do this
A Q1 basis function on a tensor grid couples with every node in its surrounding 3¹⁰ = 59 049-node block. For m unknowns per direction, each axis contributes `3m − 2` neighbour pairs, so

$$\text{nnz} = (3m-2)^{d}, \qquad \text{memory}_{CSR} \approx 12\,\text{bytes}\times\text{nnz}\quad(\text{float64 value} + \text{int32 column index}).$$

| nodes / direction | BC | unknowns | nnz | CSR memory | article |
|---|---|---|---|---|---|
| 5 | Dirichlet | 59 049 | 282 475 249 | **3.39 GB** | 3.39 GB ✔ |
| 6 | Dirichlet | 1 048 576 | 1.0e10 | **120 GB** | 120 GB ✔ |
| 10 | Dirichlet | 1.07e9 | 2.66e13 | **319 TB** | 319 TB ✔ |
| 5 | Neumann | 9 765 625 | 1.38e11 | **1.65 TB** | 1.65 TB ✔ |

With only 3 interior nodes per direction, which cannot resolve anything, the matrix already needs 3.39 GB. The article's 3×1024 network needs 16.9 MB.

## Part 2: PINN
* `MLP`: 10 → 3 tanh layers of width w → 1.
* `laplacian`: Δu by automatic differentiation, one gradient and then 10 second derivatives.
* Training: random interior mini-batches of 256 points, Adam at lr 1e-3, then 1e-5 for the last 20 % of steps (the article's fine-tuning stage), 3000 steps.
* Boundary conditions, two options:
  * `--bc penalty` is the article's approach: random boundary batches plus a weighted penalty (λ = 10).
  * `--bc hard` (default) multiplies the network output by `g(x) = ∏ 4xᵢ(1−xᵢ)`, so u = 0 on every face exactly. The network then only has to learn the smooth ratio u/g.
* Evaluation: relative L² error on 20 000 uniform random points, the value at the centre (exact 1), and 2D slices through the centre, as in the article.

## Run
```bash
pip install torch numpy matplotlib
python main.py                        # width 128, hard BC, 3000 steps (~3 min on 2 cores)
python main.py --bc penalty           # article's boundary penalty
python main.py --width 1024 --steps 20000   # article-size network (GPU recommended; not run here)
```

## Results (test run, width 128, 34 561 parameters, 3000 steps)
| BC treatment | relative L² error | u(centre) | max \|u\| on the boundary | time |
|---|---|---|---|---|
| **hard ansatz** | **0.046** | 0.967 | 0 (exact) | 160 s |
| penalty (article) | 0.895 | 0.688 | 0.150 | 122 s |

* With the exact BC ansatz, a 35k-parameter network reaches 4.6 % relative error in 10 dimensions within 3 minutes on a laptop-class CPU. A FEM on the same domain is out of reach.
* With the boundary penalty, the same budget is far from converged (`outputs/run_log_penalty_bc.txt`). The boundary error (0.15) is large compared with the solution, which is about 0.01 at typical random points. Like the article, we see this as an illustrative experiment, not a benchmark.

Plot: `outputs/pinn_10d_slices.png` (PINN vs exact on the x0–x1, x1–x2 and x2–x3 slices).
