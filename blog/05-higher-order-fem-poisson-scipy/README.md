# 05 · Higher-order finite elements for the Poisson equation (SciPy)

**Source article:** [FerumLab, 4 Feb 2026](https://www.ferumlab.com/blog/higher-order-fem-poisson-scipy)
**Status:** ✅ Independent implementation, tested.

## Problem
`−u″ = f` on (0,1), with `u(0)=u(1)=0`, and

* exact solution: `u = sin(2πx) + 0.2 sin(20πx)`. The second term is a high-frequency component that tests resolution.
* source: `f = π²(4 sin 2πx + 80 sin 20πx)`. SymPy checks this inside the script.

## Method
* **Reference element** [−1,1] with p+1 Lagrange nodes. These are equidistant here; project 06 compares them with Lobatto nodes.
* **Element matrices:** `K_e = ∫ N′N′ᵀ dx`, `F_e = ∫ N f dx` using Gauss–Legendre with 3(p+1) points, the article's choice, and the Jacobian `J = h/2`.
* **Assembly** into a SciPy CSR matrix. Element e owns global DOFs `e·p … e·p+p`, so neighbouring elements share one vertex DOF.
* **Dirichlet BCs** by removing the first and last DOF. The reduced system is solved with `scipy.sparse.linalg.spsolve`.
* **Errors:** L² and H¹-seminorm, computed by element-wise 20-point Gauss quadrature.

Files: `fem1d.py` holds the reusable solver: the basis with derivatives, assembly, `evaluate` and `errors`. `main.py` holds the study. `sympy_shape_functions` derives the basis symbolically, as the article does, and checks it against the numeric basis (difference 9e-16).

## Run
```bash
pip install numpy scipy sympy matplotlib
python main.py
```

## Results (test run)
**Article example (3 quadratic elements):** mean |e| = 0.131 and max |e| = 0.282. Three elements are far too coarse to resolve `sin(20πx)`.

**h-convergence (L² error, last three meshes fitted):**

| p | 4 el | 16 el | 128 el | observed rate | theory p+1 |
|---|---|---|---|---|---|
| 1 | 2.1e-1 | 1.4e-1 | 3.1e-3 | 1.94 | 2 |
| 2 | 1.5e-1 | 3.9e-2 | 9.6e-5 | 2.96 | 3 |
| 3 | 1.4e-1 | 9.3e-3 | 2.7e-6 | 3.97 | 4 |
| 4 | 1.5e-1 | 1.8e-3 | 6.4e-8 | 4.97 | 5 |
| 5 | 1.5e-1 | 3.0e-4 | 1.3e-9 | 5.98 | 6 |

The H¹ rates are 0.96, 1.96, 2.97, 3.97 and 4.98 (theory: p).

**Same number of unknowns (119 interior DOFs), higher order:** the L² error drops from 3.5e-3 (p=1) to 1.7e-8 (p=12). For this smooth solution, p-refinement is far more efficient than h-refinement. Plots: `outputs/convergence.png`.
