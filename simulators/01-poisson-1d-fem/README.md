# S01 · Poisson's equation 1D simulator (FEM)

**Original:** [FerumLab online simulator](https://www.ferumlab.com/calc/calc-poisson-eq-1d-online-simulator), 8 Feb 2026, a browser tool.
**Status:** ✅ Independent offline re-implementation as a Python command-line tool, tested.

## Model
`−u″(x) = f(x)` on (0, L). Each end takes a **Dirichlet** (`u = value`) or **Neumann** (`u′ = value`) condition. The source is any expression in x, such as `sin(pi*x) + x^2` (the original's example). `^` is accepted for powers.

## Method
* Linear (P1) finite elements on a uniform mesh. The load vector uses 3-point Gauss quadrature per element.
* Weak form `∫u′v′ = ∫fv + [u′v]₀ᴸ`, so a Neumann value enters the load vector directly. Dirichlet values are imposed by lifting: the column moves to the right-hand side and the row is replaced by the identity.
* Sparse solve with `scipy.sparse.linalg.spsolve`.
* **Reference solution:** SymPy integrates f twice and fits the two constants to the BCs, so every run reports its own exact error. Pass `--no-exact` for sources SymPy cannot integrate.

## Usage
```bash
pip install numpy scipy sympy matplotlib
python poisson1d.py                                           # the original's default example
python poisson1d.py --f "exp(x)" --L 1 --left neumann:2 --right dirichlet:3 --elements 10
python test_poisson1d.py                                      # verification suite (or: pytest)
```
Outputs: `outputs/poisson1d.png` (u and f) and `outputs/poisson1d.json` (nodes, values, exact expression, error).

## Verification (test run, all 6 tests pass)
| test | result |
|---|---|
| default `sin(πx)+x²`, Dirichlet 0/0, 20 elements | max nodal error 3.8e-12 |
| mixed Dirichlet/Neumann on L=2; Neumann on the left | < 1e-3 |
| f = 0 (linear exact solution) | exact to 1e-12 |
| nodal superconvergence | 1D P1 FEM is exact at the nodes, up to load-quadrature error |
| convergence at element midpoints | rate ≥ 1.8, i.e. O(h²) |

A pure-Neumann problem is singular and is rejected with a clear message.
