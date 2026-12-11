# S08 · Interactive 2D topology optimisation (SIMP)

**Original:** [FerumLab online tool](https://www.ferumlab.com/calc/topo-2d), 16 Nov 2026.
**Status:** ✅ Independent offline re-implementation, tested. It runs from the command line, not as an interactive UI.

## Method
Compliance minimisation with a volume constraint, using SIMP (Solid Isotropic Material with Penalization):

$$\min_x\ c(x)=F^Tu\quad\text{s.t.}\quad K(x)u=F,\ \ \tfrac1{N}\textstyle\sum x_e = V_f,\ \ 0\le x_e\le1,\qquad E_e=E_{min}+x_e^p(E_0-E_{min}).$$

* **FEA:** bilinear Q4 plane-stress elements (2×2 Gauss) on an nx × ny grid over a W × H domain. Rectangular elements are allowed. The solver is either a sparse direct solve or Jacobi-preconditioned CG with a chosen tolerance and warm start, mirroring the original's PCG tolerance setting.
* **Sensitivity:** `∂c/∂x_e = −p x_e^(p−1) (E₀−E_min) u_eᵀ k₀ u_e`, passed through the **density filter** of radius r_min (chain rule).
* **Update:** Optimality Criteria with bisection on the volume multiplier and a move limit of 0.2.
* **Outputs:** density, |u|, von Mises stress and stress components per element, and the compliance history.

The inputs mirror the original: W, H, nx, ny (capped at 45 000 elements), E, ν ∈ [0, 0.4], V_f ∈ [0.1, 0.9], filter radius, penalty p, max iterations and solver tolerance. Boundary conditions use the original's **index syntax**: `--support "ix,iy,d"` (d = 0 for x, 1 for y, 2 for both) and `--force "ix,iy,Fx,Fy"`, with exact, negative, `:` and `a:b` indices.

**Presets:** cantilever, MBB beam (half model), bridge (distributed deck load), Michell-type cantilever (load carried to a short support segment), and twin-load portal frame.

## Usage
```bash
pip install numpy scipy matplotlib
python topopt2d.py --preset mbb
python topopt2d.py --preset cantilever --volfrac 0.3 --rmin 2.5 --solver 1e-6
python topopt2d.py --W 2 --H 1 --nx 100 --ny 50 --support "0,:,2" --force "-1,0,0,-1"
python test_topopt2d.py
```

## Verification (test run, 4/4 tests pass)
| test | result |
|---|---|
| element stiffness | symmetric, positive semi-definite, exactly 3 rigid-body modes |
| patch test: uniform tension of a block | displacements `u = x`, `v = −νy` reproduced to 1e-9 |
| sensitivity vs central finite differences | agree to 1e-6 relative to max \|∂c/∂x\| |
| MBB optimisation | volume = V_f, compliance falls by more than 2×, PCG (1e-8) and direct agree to 0.1 % |

**Preset runs (V_f = 0.4):**

| preset | grid | iterations | compliance start → end |
|---|---|---|---|
| cantilever | 80×40 | 200 | 620.97 → 86.64 |
| mbb | 90×30 | 200 | 1989.8 → 269.2 |
| bridge | 90×30 | 179 | 201.1 → 24.42 |
| michell | 80×48 | 105 | 6777.8 → 488.1 |
| portal | 80×40 | 29 | 323.9 → 25.36 |

Images: `outputs/topopt_<preset>.png`.
