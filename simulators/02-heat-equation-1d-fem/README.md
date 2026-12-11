# S02 · Heat equation 1D simulator (FEM)

**Original:** [FerumLab online simulator](https://www.ferumlab.com/calc/heat-equation-1d-simulation), 22 Feb 2026.
**Status:** ✅ Independent offline re-implementation, tested.

## Model
`ρc ∂T/∂t − ∂/∂x(k ∂T/∂x) = q(x)` on (0, L). The inputs mirror the original tool:

* source q(x) and initial temperature T(x,0), as expressions
* L, ρ, c and k
* Dirichlet or Neumann condition at each end. The Neumann value is the flux `k ∂T/∂x`.
* number of elements, simulation time, and number of steps (Δt = time/steps)

## Method
* Linear finite elements with a consistent mass matrix `M` (ρc) and stiffness `K` (k). The load vector uses 3-point Gauss quadrature.
* The original does not specify its time scheme. Here the **θ-method** is used: `(M + θΔtK)Tⁿ⁺¹ = (M − (1−θ)ΔtK)Tⁿ + ΔtF`. The default θ = 0.5 (Crank–Nicolson) is second order; θ = 1 (backward Euler) is first order and L-stable. The matrix is factorised once (`scipy.sparse.linalg.factorized`).
* Snapshots are saved to `outputs/heat1d.png` and the full history to `outputs/heat1d.json`.

## Usage
```bash
pip install numpy scipy sympy matplotlib
python heat1d.py                                            # sin(pi x) decaying between T=0 walls
python heat1d.py --q "10*exp(-100*(x-0.5)^2)" --T0 "0" --left dirichlet:0 --right neumann:0 --time 0.5 --steps 200
python test_heat1d.py
```

## Verification (test run, 5/5 tests pass)
| test | expectation | result |
|---|---|---|
| decaying mode `sin(πx/L)` with ρ, c, k ≠ 1 | Crank–Nicolson second order in Δt | rate > 1.8 ✓ |
| same, backward Euler | first order | rate in (0.8, 1.2) ✓ |
| steady state with q = 2 | T = x(1−x) | error < 1e-8 ✓ |
| Dirichlet plus Neumann flux | linear steady profile | error < 1e-6 ✓ |
| both ends insulated | total heat conserved | drift < 1e-10 ✓ |

Default run: the analytic peak at t = 0.1 is `e^(−π²·0.1)` = 0.37271. The FEM gives 0.37258 with 50 elements and 100 steps.
