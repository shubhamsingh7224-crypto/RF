# 02 · Symbolic stiffness matrix for the 2D heat equation (SymPy)

**Source article:** [FerumLab, 19 Jan 2026](https://www.ferumlab.com/blog/sym-stiffness-matrix-2d-heat-equation-sympy)
**Status:** ✅ Independent implementation, tested.

## Theory
Steady heat conduction `−∇·(k∇T) = f` has the weak form `∫ k ∇v·∇T dΩ = ∫ v f dΩ`. On an axis-aligned rectangle `[0,a]×[0,b]` the four bilinear shape functions

```
N1 = (1−x/a)(1−y/b)   N2 = (x/a)(1−y/b)   N3 = (x/a)(y/b)   N4 = (1−x/a)(y/b)
```

can be integrated exactly in global coordinates, because the Jacobian is constant. This means no isoparametric map and no quadrature are needed. The element stiffness matrix is `K = ∫∫ k Bᵀ B dx dy`, where `B = ∂N/∂(x,y)` is a 2×4 matrix.

Closed-form entries:

| Entry | Value |
|---|---|
| K₁₁ = K₂₂ = K₃₃ = K₄₄ | k(a² + b²)/(3ab) |
| K₁₂ = K₃₄ (x-neighbours) | ak/(6b) − bk/(3a) |
| K₁₃ = K₂₄ (opposite corners) | −k(a² + b²)/(6ab) |
| K₁₄ = K₂₃ (y-neighbours) | −ak/(3b) + bk/(6a) |

Exact matrices like this are useful in voxel and cut-cell FEM, where every element is an axis-aligned box.

## Code walkthrough (`main.py`)
1. `derive()` declares the symbols, builds `N`, gets `B` through `N.jacobian([x,y])`, then integrates and simplifies `k·BᵀB`. It also derives the consistent mass matrix `∫NNᵀ`.
2. The checks compare every entry with the closed forms above. They also check symmetry and zero row sums: a constant temperature carries no flux, so `K·1 = 0`.
3. `gauss_numeric()` is an independent numeric 2×2 Gauss–Legendre integration. It is exact for this integrand, and it is compared with the lambdified symbolic K on five random elements.
4. LaTeX is exported to `outputs/stiffness_matrix.tex` and `outputs/mass_matrix.tex`.

## Run
```bash
pip install sympy numpy
python main.py
```

## Verification (test run)
* All eight symbolic checks passed.
* `max |K_sympy − K_gauss| = 3.6e-15`, which is round-off level.
* The unit square (a=b=k=1) has eigenvalues `[0, 2/3, 1, 1]`. The single zero is the constant mode, as expected for a pure-Neumann element.
* Note: an inline snippet in the article writes `N4 = (1−y/a)·y/b`. The correct `N4 = (1−x/a)·y/b` is used here, which matches the article's full code and its matrix.
