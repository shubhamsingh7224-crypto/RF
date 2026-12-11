# 06 · Equidistant vs Lobatto nodes in high-order FEM

**Source article:** [FerumLab, 11 Feb 2026](https://www.ferumlab.com/blog/higher-order-fem-equi-vs-lobatto)
**Status:** ✅ Independent implementation, tested.

## Problem
`−u″ = f` on (0,1), with `u(0)=u(1)=0`, discretised with **a single element** of degree p = 2…20. Using one element isolates the effect of the node distribution from mesh refinement.
The exact solution is the Runge-type function `1/(1+25(2x−1)²)`, shifted by −1/26 so that the homogeneous boundary conditions hold exactly. The source `f = −u″` is derived with SymPy.

## Why the node choice matters
Both node sets span **the same polynomial space** P_p. The Galerkin solution is therefore identical in exact arithmetic, so accuracy is not what changes. What changes is the *basis*. Equidistant Lagrange bases are nearly linearly dependent at high p, because their Lebesgue constant grows like 2ᵖ. That makes the stiffness matrix very ill-conditioned. LGL bases are close to orthogonal-like and keep κ(K) growing only polynomially. Since CG convergence scales roughly with √κ, conditioning drives the iteration count.

## Code
* `fem1d.py` is the same p-FEM module as project 05. It supports `kind="equidistant"|"lobatto"` and returns the reduced system when asked.
* `main.py` loops over p. For each node set it computes the L² error, `κ = λmax/λmin` from a dense eigen-decomposition, and the number of unpreconditioned CG iterations to reach rtol = 1e-10 (`scipy.sparse.linalg.cg`).

## Run
```bash
pip install numpy scipy sympy matplotlib
python main.py
```

## Results (test run)
| p | L² error (both) | κ equidistant | κ Lobatto | CG its equi | CG its Lobatto |
|---|---|---|---|---|---|
| 4 | 1.45e-1 | 1.8e1 | 6.3 | 2 | 2 |
| 8 | 6.50e-2 | 1.5e3 | 3.5e1 | 5 | 4 |
| 12 | 2.93e-2 | 2.2e5 | 1.0e2 | 8 | 6 |
| 16 | 1.32e-2 | 4.2e7 | 2.3e2 | 19 | 8 |
| 20 | **5.95e-3** | **8.8e9** | **4.4e2** | **72** | **11** |

* The errors are identical to all printed digits, which confirms the "same space" argument.
* κ grows about 4× per degree for equidistant nodes and only about p² for Lobatto nodes.
* At p = 20, Lobatto needs about 6.5× fewer CG iterations at this tolerance. The article reports roughly 2× at its own settings. Both show a clear win for Lobatto, and the exact ratio depends on the tolerance.

**Extra finding: load-vector quadrature.** With the article's rule of 3(p+1) Gauss points, the low-p solutions are dominated by *quadrature error in the load vector*. The source has a sharp peak of height 200 at x = ½. At p = 2 the L² error is 3.0 with 9 points but 0.22 with 80 points. The main table uses 80 points; the gray curve in `outputs/equi_vs_lobatto.png` shows the 3(p+1) rule.
