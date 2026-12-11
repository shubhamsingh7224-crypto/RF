# 24 · Can machine learning rediscover Gaussian quadrature?

**Source article:** [FerumLab, 10 Nov 2026](https://www.ferumlab.com/blog/learn-quadrature-rule)
**Status:** ✅ Independent implementation, tested.

## Theory
An m-point rule `Σ wⱼ p(xⱼ)` has 2m free parameters. Gauss–Legendre is the **unique** rule that integrates all polynomials up to degree 2m−1 exactly on [−1,1]. If nodes and weights are learned by minimising the integration error over random polynomials of degree 2m−1, the only zero-loss solution is therefore Gauss–Legendre. When the training degree is *lower* than 2m−1 (for example 3 nodes for quadratics), the problem is under-determined. There is then a whole family of exact rules, and training finds one of them depending on the initialisation.

Because the error is linear in the moment errors `eₖ = Σwⱼxⱼᵏ − ∫xᵏ`, the MSE over random coefficients is essentially `Σₖ eₖ²`. The loss has a zero exactly where the first d moments are matched.

## Code
* `make_data`: 10 000 random polynomials with coefficients from U(−1000, 1000), and exact integrals from the moments (2/(k+1) for even k, 0 for odd k).
* Parametrisation: `x = tanh(s)` keeps the nodes in (−1,1), and `w = exp(r)` keeps the weights positive. These are the article's constraints, implemented smoothly.
* `adam`: a hand-written Adam in JAX with the learning rate decaying exponentially from 2e-2 to 1e-5 over 20 000 steps. This is followed by an **L-BFGS polish** (not in the article) to reach machine precision.
* Validation: absolute integration error on 2000 fresh polynomials.

## Run
```bash
pip install "jax[cpu]" numpy scipy matplotlib
python main.py      # ~40 s
```

## Results (test run)
| training degree | nodes | learned nodes | max \|x − x_GL\| | max \|w − w_GL\| | validation error |
|---|---|---|---|---|---|
| 1 | 1 | 0 | 5e-21 | 0 | 0 |
| 3 | 2 | ±0.57735027 (weights 1, 1) | 0 | 0 | 0 |
| 9 | 5 | ±0.90617985, ±0.53846931, 0 | **1.4e-13** | **1.1e-13** | 5.9e-12 |
| 2 | 3 | three different solutions (3 seeds) | 0.18 – 0.53 | 0.31 – 0.53 | < 5e-13 |

* For 1, 2 and 5 nodes, the learned rules **are** Gauss–Legendre to near machine precision. The article reports differences of about 1e-15 for 5 nodes.
* For 3 nodes on quadratics, every seed finds a *different*, non-symmetric rule. All of them integrate quadratics exactly, but none is the 3-point Gauss rule, which would be exact up to degree 5. This matches the article's observation.
* Adam alone reaches a loss of 2e-9 for the 5-node case. The L-BFGS polish brings it to 5e-30.
