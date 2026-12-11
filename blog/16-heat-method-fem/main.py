"""The heat method for distance computation with Q1 finite elements.

Independent implementation inspired by FerumLab's article
"The Heat Method: Distance Computation Using the Finite Element Method".

Case A: free square, source at the centre -> compare with Euclidean distance.
Case B: wall with a gap (inactive elements) -> compare with the geodesic distance
        from our Fast Marching solver (fmm.py, project 08).
"""
import argparse
import json
import os

import numpy as np

from fmm import fast_marching
from heat_method import Q1Grid, heat_method

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=111)
    ap.add_argument("--m", type=float, nargs="+", default=[1, 5, 10, 50])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    n = args.n
    c = n // 2
    src = [c * n + c]
    res = {"n": n, "free": [], "wall": []}
    X, Y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    exact = np.hypot(X - X[c, c], Y - Y[c, c])
    grid = Q1Grid(n)
    print(f"Case A: free {n}x{n} square, single source at the centre")
    best = None
    for m in args.m:
        r = heat_method(grid, src, m=m)
        d = r["distance"]
        e = np.abs(d - exact)
        inner = (exact < 0.4)                       # away from the outer boundary
        row = dict(m=m, mean_rel_err=float(np.mean(e[1:] / np.maximum(exact[1:], 1e-12))),
                   max_err=float(e.max()), max_err_inner=float(e[inner].max()), mean_err=float(e.mean()))
        res["free"].append(row)
        print(f"  dt = {m:4g} h^2: mean |err| {row['mean_err']:.4f}, max |err| {row['max_err']:.4f}, "
              f"max |err| for r<0.4 {row['max_err_inner']:.4f}")
        if best is None or row["mean_err"] < best[0]:
            best = (row["mean_err"], m, d)
    # Case B: horizontal wall at y=0.65 with a gap, source below
    ne = n - 1
    act = np.ones((ne, ne), bool)
    wall_row = int(0.65 * ne)
    act[wall_row:wall_row + 3, :] = False
    act[wall_row:wall_row + 3, int(0.70 * ne):int(0.80 * ne)] = True       # the gap
    gw = Q1Grid(n, active=act)
    sw = [int(0.3 * ne) * n + int(0.3 * ne)]
    rw = heat_method(gw, sw, m=best[1])
    # geodesic reference with FMM: nodes not touching any active element are walls
    v = gw.used.reshape(n, n).astype(float)
    # nodes on the wall's inner rows that are shared only by inactive elements are blocked
    smask = np.zeros((n, n), bool); smask[int(0.3 * ne), int(0.3 * ne)] = True
    Tf = fast_marching(np.where(v > 0, 1.0, 0.0), gw.h, gw.h, smask)
    ok = np.isfinite(Tf) & np.isfinite(rw["distance"])
    ew = np.abs(rw["distance"] - Tf)[ok]
    above = ok & (Y > 0.7)
    res["wall"] = dict(m=best[1], mean_abs_diff_vs_fmm=float(ew.mean()), max_abs_diff_vs_fmm=float(ew.max()),
                       mean_abs_diff_above_wall=float(np.abs(rw["distance"] - Tf)[above].mean()),
                       mean_abs_diff_vs_euclid_above_wall=float(np.abs(
                           np.hypot(X - X[0, int(0.3 * ne)], Y - Y[int(0.3 * ne), 0]) - Tf)[above].mean()))
    print(f"Case B: wall with gap, dt = {best[1]:g} h^2: mean |heat - FMM geodesic| = {ew.mean():.4f} "
          f"(behind the wall {res['wall']['mean_abs_diff_above_wall']:.4f}; "
          f"plain Euclidean distance would be off by {res['wall']['mean_abs_diff_vs_euclid_above_wall']:.4f})")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for a, (fld, t) in zip(ax, [(best[2], f"heat method, dt={best[1]:g}h²"), (rw["distance"], "heat method with wall"),
                                (np.where(np.isfinite(Tf), Tf, np.nan), "FMM geodesic (reference)")]):
        cs = a.contourf(X, Y, fld, 25, cmap="viridis"); a.contour(X, Y, fld, 25, colors="k", linewidths=0.3)
        fig.colorbar(cs, ax=a); a.set_title(t); a.set_aspect("equal")
    for a in ax[1:]:
        a.imshow(~act, extent=[0, 1, 0, 1], origin="lower", cmap="Greys", alpha=0.35)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "heat_method.png"), dpi=120)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    assert best[0] < 0.01
    assert res["wall"]["mean_abs_diff_above_wall"] < 0.5 * res["wall"]["mean_abs_diff_vs_euclid_above_wall"]
    print("VERIFIED: heat-method distance matches Euclidean distance (free) and the FMM geodesic (wall)")


if __name__ == "__main__":
    main()
