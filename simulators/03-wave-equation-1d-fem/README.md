# S03 · Wave equation 1D simulator (FEM)

**Original:** [FerumLab online simulator](https://www.ferumlab.com/calc/wave-equation-1d-simulator), 20 Apr 2026.
**Status:** ✅ Independent offline re-implementation, tested.

## Model
`∂²u/∂t² = c² ∂²u/∂x² + f(x)` on (0, L), with initial displacement u₀(x), initial velocity v₀(x), and Dirichlet or Neumann conditions at each end. These are the same inputs as the original tool: f, u(t=0), v(t=0), L, c², BC types, elements, final time and steps.

## Method
* Linear FEM: `M ü + K u = F`, with consistent mass and `K` scaled by c².
* The original does not name its time scheme. Here **Newmark average acceleration** (β = ¼, γ = ½) is used. It is unconditionally stable, second order, and **exactly conserves** the discrete energy `½vᵀMv + ½uᵀKu` when f = 0. Non-zero Dirichlet values are handled by lifting.
* Outputs: a space–time image and snapshots (`outputs/wave1d.png`), plus u, v and energy history (`outputs/wave1d.json`).

## Usage
```bash
pip install numpy scipy sympy matplotlib
python wave1d.py                                         # Gaussian pulse, fixed left end, free right end
python wave1d.py --u0 "sin(pi*x)" --c2 4 --right dirichlet:0 --time 1 --steps 200
python test_wave1d.py
```

## Verification (test run, 4/4 tests pass)
| test | result |
|---|---|
| standing wave `sin(πx)cos(2πt)` (c² = 4) | error < 1e-2 on 50 elements; **second-order** convergence (rate > 1.8) |
| energy conservation | relative drift < 1e-10 (default run: 1.4e-15) |
| free–free bar: pulse returns after one period 2L/c | max \|u(T) − u(0)\| < 0.1 on 400 elements; the remainder is FEM dispersion |
| static load f = 2 starting from equilibrium x(1−x) | stays at rest to 1e-10 |
