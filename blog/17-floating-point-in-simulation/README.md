# 17 · Why floating-point precision matters in numerical simulations

**Source article:** [FerumLab, 27 Jul 2026](https://www.ferumlab.com/blog/floating-point-in-numerical-simulation)
**Status:** ✅ Independent implementation, tested.

## The issue
Step 1 of the heat method (project 16) diffuses heat for a *short* time Δt = m·h². Far from the source, the exact heat is positive but astronomically small, roughly `exp(−d²/4t)`. Step 2 only needs the **direction** of ∇u, so tiny values are fine, *as long as they are not exactly zero or negative*. Wherever u collapses to 0, the direction is undefined and the recovered distance is corrupted. The article reports exact-zero regions at small Δt on a 110×110 grid, removes them with explicit sub-stepping, sees them return on a 300×300 grid, and fixes them with arbitrary precision.

This project isolates **three distinct mechanisms**, each tested separately:

| # | mechanism | when it bites |
|---|---|---|
| 1 | **Krylov support.** CG started from x₀ = 0, with a right-hand side supported at the source, can only "reach" k grid nodes after k iterations. For small Δt the system `M + ΔtK` is well conditioned, so CG converges in a few iterations and every node farther away stays exactly 0. | implicit step solved with CG, as in the article |
| 2 | **Loss of positivity.** With the *consistent* Q1 mass matrix, `M + ΔtK` has positive off-diagonal entries when m < 1/3, so it is not an M-matrix, and the solution oscillates negative. | consistent mass, very small Δt |
| 3 | **Underflow (exponent range).** With explicit sub-steps, the front value after k steps is about (τ/h²)ᵏ/k!. On 300 steps this is about 1e-500, below float64's smallest subnormal (5e-324). | fine grids and many small explicit steps |

Mechanism 3 is about the **exponent range**, not the number of significant digits. x87 80-bit `long double` (`np.longdouble`) reaches 1e-4951, so it fixes mechanism 3 at almost no cost. The article instead used mpmath/Decimal arbitrary precision, which it estimates at tens to hundreds of times slower.

## Code
* `heat_method.py` is the project-16 module, extended with `mass="consistent"|"lumped"`, `solver="direct"|"cg"`, a precision argument `dtype` (float32, float64 or longdouble), and explicit sub-stepping. Step 2 normalises the gradient **in the working precision**. An earlier version cast to float64 first, which silently underflowed again.
* `main.py` runs all variants and counts zero and non-positive heat nodes. It reports the minimum heat (as log10, which survives longdouble) and the mean distance error against the exact Euclidean distance.

## Run
```bash
pip install numpy scipy matplotlib
python main.py       # ~6 s
```
`np.longdouble` is 80-bit on x86-64 Linux. On Windows/MSVC and Apple Silicon it equals float64, and the longdouble case will then show the float64 behaviour.

## Results (test run)
| variant | zero nodes | heat ≤ 0 | min heat | mean distance error |
|---|---|---|---|---|
| 110², implicit **CG**, Δt = 0.1h² | 11011 | 11567 | −9.3e-3 | 0.374 |
| 110², implicit **CG**, Δt = 1h² | 9891 | 9891 | 0 | 0.156 |
| 110², implicit **CG**, Δt = 5h² | 1075 | 1075 | 0 | 0.0039 |
| 110², implicit **CG**, Δt = 10h² | 0 | 0 | 1e-15 | 0.0037 |
| 110², implicit **LU**, consistent M, 0.1h² | 0 | **6052** | −9.3e-3 | 0.372 |
| 110², implicit **LU**, lumped M, 0.1h² | 0 | 0 | 1e-78 | 0.0039 |
| 110², explicit ×110, float64, 0.1h² | 0 | 0 | 1e-161 | 0.0057 |
| 300², explicit ×300, **float64**, 0.1h² | **40215** | 40215 | 0 | 0.158 |
| 300², explicit ×300, **longdouble**, 0.1h² | **0** | 0 | **1e-503** | **0.0055** |
| 300², explicit ×300, float32, 0.1h² | 88587 | 88587 | 0 | 0.312 |

* The CG rows reproduce the article's observation (zeros at small Δt, a clean field at Δt = 10h²). They also show the cause: CG performs only 16–23 iterations, far fewer than the 55 nodes from the source to the boundary.
* The explicit rows reproduce the article's remedy on 110² and its failure on 300².
* `longdouble` removes the 300² zeros at about 1.15× the float64 run time (1.4 s against 1.2 s).
* A *direct* solve with a *lumped* mass is the cheapest robust choice at 110²: all values are positive and the smallest is 1e-78.
