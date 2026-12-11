# S07 · Interactive 2D beam solver (Euler–Bernoulli FEM)

**Original:** [FerumLab online simulator](https://www.ferumlab.com/calc/interactive-beam-solver), 23 Aug 2026.
**Status:** ✅ Independent offline re-implementation, tested. It runs from the command line or a JSON file, not as a drag-and-drop UI.

## Model
Euler–Bernoulli beam: linear-elastic, small deflections, constant EI, no shear deformation. These are the same assumptions as the original.
* **Supports:** `pin` (vertical restraint), `rotation` (rotation restraint), `fixed` (both). Configurations that allow rigid-body motion are rejected.
* **Loads:** point force, distributed force (constant or linearly varying between a and b), point moment, distributed moment.
* **Outputs:** shear force Q(x), bending moment M(x), deflection v(x), support reactions, and JSON export.

Sign conventions: forces and v are positive **upward**, moments are positive **counter-clockwise**, and M is positive when sagging (`EI v″ = M`).

## Method
* Nodes are generated automatically at the beam ends, supports, point loads, and the start and end of distributed loads, then each segment is refined (`--refine`). Cubic Hermite elements have two DOFs per node (v, θ).
* Distributed loads become consistent nodal loads by 4-point Gauss quadrature, which is exact for linear q. A distributed moment works on the rotation v′, so its nodal load is `∫ m N′ dx`.
* Reactions come from `R = K u − F` at the constrained DOFs.
* **Q and M are computed from equilibrium** of the left free body, using reactions plus loads, so they are exact. They are not differentiated from the FE displacement field. The deflection uses Hermite interpolation.

## Usage
```bash
pip install numpy matplotlib
python beam.py --preset mixed            # fixed + pin, trapezoidal load, overhang, moments
python beam.py --preset simply_supported_udl
python beam.py --model my_beam.json      # format in the docstring of beam.py
python test_beam.py
```

## Verification (test run, 7/7 tests pass)
| case | checked against |
|---|---|
| simply supported, uniform load | `v_mid = 5qL⁴/384EI`, `M_mid = qL²/8`, reactions qL/2 |
| cantilever, tip force / tip moment | `PL³/3EI`, wall reactions, `M(x) = P(L−x)`; `M₀L²/2EI`, constant M |
| propped cantilever, uniform load | reactions 5qL/8 and 3qL/8, wall moment qL²/8 |
| two-span continuous beam | reactions 3/8, 10/8, 3/8 · ql |
| triangular load | reactions W/3 and 2W/3; equilibrium M agrees with FE curvature EI·v″ |
| distributed moment + point load | global force and moment equilibrium; M = 0 at the pinned end |
| single pin support | rejected as a mechanism |

`mixed` preset: the reactions sum to the total applied load (2825 + 3675 = 6500 N). Diagrams: `outputs/beam.png`.
