# 14 · CG convergence and floating-point precision

**Source article:** [FerumLab, 1 Jul 2026](https://www.ferumlab.com/blog/cg-convergence-floating-number)
**Status:** ✅ Independent implementation, tested.

## Theory
In exact arithmetic, the Conjugate Gradient method builds A-orthogonal search directions. It therefore terminates after at most **m iterations, where m is the number of distinct eigenvalues of A present in the right-hand side**. In floating point, the orthogonality is gradually lost: Lanczos "ghost" eigenvalues appear and the search repeats directions. Convergence is then delayed, and the attainable accuracy is limited by the working precision.

For the 7-point Laplacian on an N³ grid with Dirichlet boundaries, the discrete sine modes are *exact* eigenvectors:

$$\lambda_{klm}=\frac4{h^2}\Big[\sin^2\tfrac{k\pi h}2+\sin^2\tfrac{l\pi h}2+\sin^2\tfrac{m\pi h}2\Big].$$

A right-hand side built from a few modes therefore gives an exactly known exact-arithmetic iteration count. The article used continuous eigenvalues (−π²(k²+l²+m²)), which are only approximate for the discrete operator. Using the discrete ones makes the prediction exact.

## Code
* `build_rhs` sums sine modes with weights 1/c. For mpmath, the modes are built **in 80-digit arithmetic**, so the rhs really is an exact eigen-combination.
* `lap` is a matrix-free 7-point stencil that works for NumPy float32, float64 and `object` arrays of `mpmath.mpf`.
* `cg` is a textbook CG that records the recursive residual. The script also reports the **true** residual `‖b − Ax‖/‖b‖`.
* Problem f₁ has 8 modes and 7 distinct eigenvalues ((1,1,2) and (1,2,1) coincide). Problem f₂ has 10 modes and 8 distinct eigenvalues. N = 20.

## Run
```bash
pip install numpy mpmath matplotlib
python main.py      # ~5 s
```

## Results (test run)
| problem | distinct λ | float32, tol 1e-6 | float64, tol 1e-12 | mpmath 80 digits |
|---|---|---|---|---|
| f₁ (8 modes) | 7 | 25 | 18 | **7** |
| f₂ (10 modes) | 8 | 30 | 22 | **8** |

These agree closely with the article (23/16/7 and 25/19/8). The high-precision counts match **exactly** the number of distinct discrete eigenvalues, with a final residual of about 1e-70.

**Extra findings**
* In float32, pushing the tolerance to 1e-12 takes 71–74 iterations, and the *recursive* residual does reach 1e-12. The **true** residual stalls at about 9e-6, the float32 attainable accuracy. The recursive residual can lie in finite precision.
* float64 at a matched tolerance of 1e-6 needs only 8–10 iterations, against 25–30 for float32. The article compared different tolerances; this shows the precision effect alone.

Plot: `outputs/cg_precision.png` (the dotted line marks the number of distinct eigenvalues).
