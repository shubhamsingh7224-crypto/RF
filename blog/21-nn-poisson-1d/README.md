# 21 · Neural network basics: solving Poisson's equation

**Source article:** [FerumLab, 12 Oct 2026](https://www.ferumlab.com/blog/nn-poisson-1d)
**Status:** ✅ Independent implementation, tested.

## Problem
`−u″ = f` on (0,1) with `u(0) = u(1) = 0`. The article leaves f generic. Here `f = π² sin(πx)` is used, so the exact solution `u = sin(πx)` gives a quantitative error.

## Two loss functions for the same network (1 → 3 tanh → 1)
| | loss | derivatives needed |
|---|---|---|
| **PINN (strong form)** | `mean_i (u″(xᵢ) + f(xᵢ))² + k(u(0)² + u(1)²)` | second, via `torch.autograd.grad` twice |
| **Deep Ritz (energy)** | `mean_i (½u′(xᵢ)² − f(xᵢ)u(xᵢ)) + k(u(0)² + u(1)²)` | first only |

The Ritz loss approximates the energy functional `E[u] = ∫ ½u′² − fu`, whose minimiser solves the PDE. Both use a boundary penalty k = 100, 100 uniform collocation points, and Adam with lr = 0.1, the article's settings. The mean over points is only an approximate quadrature, as the article notes. To avoid drawing conclusions from one lucky initialisation, each setting is trained with **5 random seeds**.

## Run
```bash
pip install torch numpy matplotlib
python main.py      # ~12 s
```

## Results (test run, RMS error against sin(πx))
| method | 100 iterations (median of 5) | 1000 iterations (median of 5) | spread over seeds (1000 its) |
|---|---|---|---|
| PINN | 1.1e-2 | **7.5e-4** | 3.8e-4 … 2.1e-2 |
| Deep Ritz | 6.9e-1 (barely started) | 5.7e-3 | 4.7e-3 … 2.8e-2 |

This agrees with the article: the PDE-residual loss converges faster and ends more accurate for this smooth problem. With only three tanh neurons, the result depends noticeably on the seed: one PINN run stays at 2e-2. The Ritz loss also carries a bias, because its minimiser depends on the penalty and on the crude mean-value quadrature of the energy. Plot: `outputs/poisson_nn.png`.
