"""Why floating-point limits matter in the heat method's first step.

Independent study inspired by FerumLab's article
"Why Floating-Point Precision Matters in Numerical Simulations".

The heat method (project 17) needs the direction of grad u everywhere, where
u is heat diffused for a *short* time dt = m h^2. Far from the source the exact
u is positive but astronomically small. We test which numerical choices make it
collapse to exactly 0 (direction undefined -> corrupted distance):

  1. implicit Euler solved by CG (as in the article)   -> Krylov support limit
  2. implicit Euler solved directly (SuperLU)           -> consistent mass can go negative
  3. explicit sub-stepping, n = max(Nx, Ny) steps        -> article's remedy
  4. the same on a 300x300 grid                          -> underflow in float64
  5. ... in x87 extended precision (np.longdouble)       -> exponent range fixes it
"""
import json
import os
import time

import numpy as np

from heat_method import Q1Grid, heat_method

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def run(grid, n, label, **kw):
    c = n // 2
    X, Y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    exact = np.hypot(X - X[c, c], Y - Y[c, c])
    t0 = time.time()
    r = heat_method(grid, [c * n + c], return_heat=True, **kw)
    r["seconds"] = time.time() - t0
    r["mean_dist_err"] = float(np.nanmean(np.abs(r["distance"] - exact)))
    r["label"] = label
    print(f"{label:52s} zero heat nodes {r['zero_heat_nodes']:6d} | heat<=0 {r['nonpositive_heat_nodes']:6d} | "
          f"min heat {('1e%+.0f' % r['min_heat_log10']) if r['min_heat_log10'] is not None else '%+.1e' % r['min_heat']:>9s} | mean dist err {r['mean_dist_err']:.4f}"
          + (f" | CG its {r['cg_iterations']}" if "cg_iterations" in r else "") + f" | {r['seconds']:.1f}s")
    return r


def main():
    os.makedirs(OUT, exist_ok=True)
    results = []
    n = 110
    g = Q1Grid(n)
    print(f"--- {n} x {n} grid, implicit Euler ---")
    for m in [0.1, 1, 5, 10]:
        results.append(run(g, n, f"implicit, CG rtol 1e-10, consistent M, dt={m}h^2", m=m, solver="cg"))
    for m in [0.1, 1]:
        results.append(run(g, n, f"implicit, direct LU, consistent M, dt={m}h^2", m=m))
        results.append(run(g, n, f"implicit, direct LU, lumped M, dt={m}h^2", m=m, mass="lumped"))
    print(f"--- {n} x {n} grid, explicit sub-steps (lumped M), n = {n} ---")
    for m in [0.1, 1]:
        results.append(run(g, n, f"explicit x{n}, float64, dt={m}h^2", m=m, explicit_substeps=n))
    n3 = 300
    g3 = Q1Grid(n3)
    print(f"--- {n3} x {n3} grid, explicit sub-steps, dt = 0.1 h^2 ---")
    results.append(run(g3, n3, f"explicit x{n3}, float64, dt=0.1h^2", m=0.1, explicit_substeps=n3))
    results.append(run(g3, n3, f"explicit x{n3}, longdouble (x87 80-bit), dt=0.1h^2", m=0.1,
                       explicit_substeps=n3, dtype=np.longdouble))
    results.append(run(g3, n3, f"explicit x{n3}, float32, dt=0.1h^2", m=0.1, explicit_substeps=n3, dtype=np.float32))
    # plots of the problematic heat fields
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [results[0], results[3], results[8], results[10], results[11]]
    fig, ax = plt.subplots(2, len(show), figsize=(4.2 * len(show), 8))
    for k, r in enumerate(show):
        u = np.asarray(r["heat"])
        with np.errstate(divide="ignore", invalid="ignore"):
            lu = np.where(u > 0, np.log10(np.where(u > 0, u, 1)), np.nan).astype(np.float64)
        u = u.astype(np.float64) if u.dtype != np.longdouble else np.where(np.asarray(r["heat"]) > 0, 1.0, 0.0)
        im = ax[0, k].imshow(lu, origin="lower", cmap="magma"); fig.colorbar(im, ax=ax[0, k], shrink=0.7)
        ax[0, k].imshow(np.where(u <= 0, 1.0, np.nan), origin="lower", cmap="cool", vmin=0, vmax=1)
        ax[0, k].set_title(r["label"].replace(", ", "\n", 2), fontsize=8)
        im2 = ax[1, k].imshow(r["distance"], origin="lower", cmap="viridis"); fig.colorbar(im2, ax=ax[1, k], shrink=0.7)
        ax[1, k].set_title(f"distance, mean err {r['mean_dist_err']:.3f}", fontsize=8)
    ax[0, 0].set_ylabel("log10(heat); cyan = heat <= 0"); ax[1, 0].set_ylabel("recovered distance")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "precision_effects.png"), dpi=110)
    slim = [{k: v for k, v in r.items() if k not in ("heat", "distance")} for r in results]
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(slim, f, indent=2)
    by = {r["label"]: r for r in slim}
    assert by["implicit, CG rtol 1e-10, consistent M, dt=0.1h^2"]["zero_heat_nodes"] > 0
    assert by["implicit, CG rtol 1e-10, consistent M, dt=10h^2"]["zero_heat_nodes"] == 0
    assert by["explicit x110, float64, dt=0.1h^2"]["zero_heat_nodes"] == 0
    assert by["explicit x300, float64, dt=0.1h^2"]["zero_heat_nodes"] > 0
    assert by["explicit x300, longdouble (x87 80-bit), dt=0.1h^2"]["zero_heat_nodes"] == 0
    assert by["explicit x300, longdouble (x87 80-bit), dt=0.1h^2"]["mean_dist_err"] < 0.02
    print("VERIFIED: zero regions appear/disappear exactly as predicted for each mechanism")


if __name__ == "__main__":
    main()
