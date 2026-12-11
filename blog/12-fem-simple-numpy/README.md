# 12 · Finite elements made simple with NumPy

**Source article:** [FerumLab, 21 Jun 2026](https://www.ferumlab.com/blog/fem-simple-numpy)
**Status:** ✅ Independent implementation, tested.

## Problem
Steady 2D heat conduction, `−k ΔT = f` on `[0,Lx]×[0,Ly]` with Dirichlet data `T = g`. The article's example is the unit square on an 80×60 mesh, with k = 1, `f = sin(πx)` and g = 0.

## Method
* **Uniform Q1 mesh.** Every element is the same a×b rectangle, so the closed-form element matrix from project 02 is computed once and reused.
* **Vectorised assembly.** A connectivity array `conn` (n_el × 4) generates all `(row, col, value)` triplets at once. `scipy.sparse.coo_matrix(...).tocsr()` sums the duplicates. There are no Python loops over elements.
* **Load vector:** two options.
  * `"center"` (article): f at the element centre, distributed equally to the 4 nodes with `np.add.at`.
  * `"consistent"`: 2×2 Gauss quadrature with the shape functions.
* **Dirichlet BCs** by elimination, `K_ff T_f = F_f − K_fb g_b`, solved with `scipy.sparse.linalg.cg` (rtol 1e-10). An error is raised if CG does not converge.

## Verification
* **Exact reference:** for `f = sin(πx)` on the unit square, expanding `1 = Σ_{n odd} 4/(nπ) sin(nπy)` gives
  `T = Σ_{n odd} 4 sin(πx) sin(nπy) / (nπ · kπ²(1+n²))`. This series is evaluated with 400 terms.
* **Patch test:** a linear field `1 + 2x + 3y` must be reproduced exactly.
* **Harmonic Dirichlet data** `x² − y²` with f = 0.

## Run
```bash
pip install numpy scipy matplotlib
python main.py                  # 80 x 60 (article)
python main.py --nx 400 --ny 400
```

## Results (test run)
* 80×60 mesh: 40 CG iterations in 0.009 s. max T = 0.060947 (series: 0.060941), max nodal error 6.5e-6.
* Convergence on n×n meshes (max nodal error):

| n | centre load | consistent load |
|---|---|---|
| 10 | 2.27e-4 | 4.83e-4 |
| 40 | 1.42e-5 | 2.99e-5 |
| 160 | 8.90e-7 | 1.87e-6 |
| rate | **2.00** | **2.00** |

* Patch test error 7.5e-11 and harmonic test error 8.6e-11. Both sit at the CG tolerance.
* Both load rules are second-order. The centre rule happens to have a smaller constant for this f.
