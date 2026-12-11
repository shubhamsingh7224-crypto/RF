# S04 · Eikonal equation 2D simulator (Fast Marching)

**Original:** [FerumLab online simulator](https://www.ferumlab.com/calc/eikonal-equation-2d-simulation), 2 Mar 2026.
**Status:** ✅ Independent offline re-implementation, tested.

## Model
`|∂T/∂x|² + |∂T/∂y|² = 1/v²` on a W × H rectangle with Nx × Ny nodes, solved with the **Fast Marching Method**, as in the original. The inputs use the original tool's conventions:
* `s(x,y) ≥ 0` marks source nodes (T = 0)
* `v(x,y) > 0` is the speed, and `v ≤ 0` marks walls
* shape helpers: `RECT(x0,y0,x1,y1)`, `CIRCLE(cx,cy,r)`, `ELLIPSE(cx,cy,a,b)` (1 inside, 0 outside), plus `step`, `sign` and the usual math functions

Expressions are evaluated with NumPy in a restricted namespace with no Python builtins. Treat the input fields as code you run locally.

## Files
* `fmm.py` is the FMM solver and gradient-descent path tracer, shared with blog project 08.
* `eikonal2d.py` is the CLI. It plots the arrival time, walls, sources and shortest paths (`--path x y`, repeatable) and exports JSON.
* `test_eikonal2d.py` holds the verification tests.

## Usage
```bash
pip install numpy scipy matplotlib
python eikonal2d.py           # point source, wall with a gap, circular obstacle, path from (0.85, 0.5)
python eikonal2d.py --s=-x --v="1 + 2*step(x-0.5)" --nx 301 --ny 151 --width 2 --path 1.8 0.5   # plane wave into a faster medium
# note: write --s=EXPR (with "=") when the expression starts with "-"
python test_eikonal2d.py
```

## Verification (test run, 4/4 tests pass)
| test | result |
|---|---|
| point source at constant speed vs Euclidean distance | error decreases with refinement and is < 0.01 at 201² |
| speed scaling | T(v = 2.5) = T(v = 1)/2.5 exactly |
| line source (plane wave) | exact to 1e-12. First-order FMM is exact for planar fronts. |
| detour around a wall: target time vs the geometric shortest path over the wall corners | within 2 % at 301² |

Default example: the arrival time at (0.85, 0.5) is 0.775 and the traced path length 0.785. The path goes over the wall tip (`outputs/eikonal2d.png`).
