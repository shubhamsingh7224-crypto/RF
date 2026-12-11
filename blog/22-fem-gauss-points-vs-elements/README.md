# 22 · FEM accuracy: more elements or more Gauss points?

**Source article:** [FerumLab, 27 Oct 2026](https://www.ferumlab.com/blog/fem-gp-vs-num-elements)
**Status:** ✅ Independent implementation, tested. It **reproduces the article's published numbers**.

## Problem
An axially loaded elastic bar with a variable cross-section:

* `−(E A(x) u′)′ = 0` on (0, L), with `u(0) = 0` and `E A(L) u′(L) = F`
* `A(x) = A₀[1 + 0.5(1−t)⁹ + 0.12 t(1−t)(2t−1)(4t−3)(4t−1)]`, with t = x/L, a degree-9 polynomial
* L = 10 m, E = 200 GPa, A₀ = 1 m², F = 1 MN
* exact tip displacement `u(L) = (F/E) ∫₀ᴸ ds/A(s)`, evaluated with adaptive `scipy.integrate.quad`

## Discretisation
Two-node linear bar elements. The element stiffness is `k_e = (E/l_e²) ∫_e A dx`, evaluated with **M Gauss–Legendre points**. M ≥ 5 integrates the degree-9 area exactly, since 2M − 1 ≥ 9.

**Why mesh refinement still matters.** For this problem, each linear element acts as a spring of stiffness `E·mean(A)/l_e`. The exact element compliance, however, is `(1/E)∫ds/A`, which involves the *harmonic* mean. Even with exact integration the tip error therefore decreases only as O(h²). Fewer Gauss points sometimes *help*: with 1 element, 3 points give a smaller error than 5. This is an accidental cancellation between integration error and discretisation error.

## Run
```bash
pip install numpy scipy matplotlib
python main.py
```

## Results (test run): relative tip error in %
Exact tip displacement: **0.0479671969 mm**, the same as the article.

| N \\ M | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|---|
| 1 | 4.136 | 1.25 | **0.5156** | 0.721 | 0.7258 | 0.7258 | 0.7258 | 0.7258 |
| 3 | 1.088 | 0.3112 | 0.3604 | 0.3608 | 0.3608 | 0.3608 | 0.3608 | 0.3608 |
| 10 | 0.0802 | 0.0480 | 0.0484 | 0.0484 | 0.0484 | 0.0484 | 0.0484 | 0.0484 |
| 100 | 7.8e-4 | 4.968e-4 | 4.968e-4 | 4.968e-4 | 4.968e-4 | 4.968e-4 | 4.968e-4 | 4.968e-4 |
| 1000 | 7.8e-6 | 4.97e-6 | 4.97e-6 | 4.97e-6 | 4.97e-6 | 4.97e-6 | 4.97e-6 | 4.97e-6 |

* Every value the article quotes (4.14 %, 0.516 %, 0.726 %, 0.361 %, 0.048 %, 0.000497 % and 0.000004969 %) is reproduced. The script asserts each one within 1 %.
* The observed rate at 5 Gauss points is **e ∝ N^−1.99**.
* For N ≥ 10, 2 Gauss points are as good as any higher rule. Element count, not quadrature order, controls the accuracy once the mesh is moderately fine.
