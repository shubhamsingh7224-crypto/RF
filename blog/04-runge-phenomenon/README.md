# 04 · Runge's phenomenon: why interpolation nodes matter

**Source article:** [FerumLab, 28 Jan 2026](https://www.ferumlab.com/blog/runge-phenomenon)
**Status:** ✅ Independent implementation, tested.

## Theory
The interpolation error of a degree n−1 polynomial through n nodes is

$$f(x)-p(x)=\frac{f^{(n)}(\xi)}{n!}\prod_{j}(x-x_j).$$

For the Runge function `f(x)=1/(1+25x²)` on [−1,1], the derivatives grow faster than n!. With **equidistant** nodes, the node polynomial ∏(x−x_j) is huge near ±1. The result is boundary oscillations that *grow* with n. **Legendre–Gauss–Lobatto (LGL)** nodes (±1 plus the roots of P′ₙ₋₁) cluster near the ends. That keeps the Lebesgue constant small, and the error then decays exponentially. This matters directly for high-order FEM (projects 05 and 06).

## Code walkthrough
* `lgl_nodes(n)` builds the LGL nodes from the roots of the derivative of the Legendre polynomial (`numpy.polynomial.legendre`).
* `chebyshev_nodes(n)` gives Chebyshev–Lobatto nodes, an extra comparison not in the article.
* `lagrange_eval` uses the plain Lagrange product formula, the same basis the article builds.
* `sympy_basis_check` builds the Lagrange basis symbolically with SymPy, as the article does, and checks that Σℓⱼ = 1.
* The main loop plots n = 5, 9, 11, 21, then runs a convergence study for n = 3…41.

## Run
```bash
pip install numpy sympy matplotlib
python main.py
```

## Results (test run): max error on [−1,1]
| nodes | equidistant | LGL | Chebyshev |
|---|---|---|---|
| 5 | 0.438 | 0.439 | 0.460 |
| 9 | 1.045 | 0.189 | 0.205 |
| 11 | 1.916 | 0.121 | 0.132 |
| 21 | **59.8** | **0.0166** | 0.0177 |

The equidistant error grows by more than two orders of magnitude, while the LGL error falls steadily. See `outputs/runge_interpolation.png` and `outputs/runge_convergence.png`. The SymPy partition-of-unity residual is 1e-31.
