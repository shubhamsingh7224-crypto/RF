"""Brachistochrone from the eikonal equation.

Independent implementation inspired by FerumLab's article
"Eikonal Solution to the Brachistochrone Problem".

The minimum travel time from A to any point (x,y) under gravity satisfies
    |grad T| = 1 / v(x,y),     v = sqrt(2 g (y_A - y)) + 1e-3
(isotropic slowness that depends on depth only). We solve it with our own
Fast Marching Method, then trace the fastest path from B back to A by
following -grad T, and compare with the analytic cycloid.
Domain: x in [0,5], y in [-2,0], A=(0,0), B=(5,-1).
"""
import argparse
import json
import math
import os
import time

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq

from fmm import backtrack, fast_marching

G = 9.81
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def cycloid(xb, yb):
    th = brentq(lambda t: (t - np.sin(t)) / (1 - np.cos(t)) - xb / (-yb), 1e-4, 2 * np.pi - 1e-6)
    R = -yb / (1 - np.cos(th))
    t = np.linspace(0, th, 800)
    return R * (t - np.sin(t)), -R * (1 - np.cos(t)), th * np.sqrt(R / G)


def polyline_time(xs, ys):
    t, v0 = 0.0, 0.0
    for k in range(len(xs) - 1):
        L = math.hypot(xs[k + 1] - xs[k], ys[k + 1] - ys[k])
        v1 = math.sqrt(max(v0 ** 2 + 2 * G * (ys[k] - ys[k + 1]), 0.0))
        if v0 + v1 > 0:
            t += 2 * L / (v0 + v1)
        v0 = v1
    return t


def verify_constant_speed():
    """FMM sanity check: constant speed -> Euclidean distance (first-order accurate)."""
    errs = []
    for n in [51, 101, 201]:
        x = np.linspace(0, 1, n); y = np.linspace(0, 1, n)
        src = np.zeros((n, n), bool); src[n // 2, n // 2] = True
        T = fast_marching(np.ones((n, n)), x[1] - x[0], y[1] - y[0], src)
        X, Y = np.meshgrid(x, y)
        errs.append(float(np.abs(T - np.hypot(X - 0.5, Y - 0.5)).max()))
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[51, 101, 201, 401])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cerr = verify_constant_speed()
    print("FMM constant-speed check, max |T - distance| for n=51,101,201:", ["%.4f" % e for e in cerr])
    cx, cy, Tc = cycloid(5.0, -1.0)
    print(f"analytic cycloid time A->B: {Tc:.5f} s")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
    rows = []
    for n in args.sizes:
        x = np.linspace(0, 5, n); y = np.linspace(-2, 0, n)
        X, Y = np.meshgrid(x, y)
        v = np.sqrt(2 * G * np.maximum(-Y, 0)) + 1e-3
        src = np.zeros_like(v, bool); src[-1, 0] = True      # A = (0,0) is the top-left node
        t0 = time.time()
        T = fast_marching(v, x[1] - x[0], y[1] - y[0], src)
        tfmm = time.time() - t0
        TB = float(RegularGridInterpolator((y, x), T)((-1.0, 5.0)))
        path = backtrack(T, x, y, (5.0, -1.0), lambda p: p[0] <= 0 or p[1] >= 0 or math.hypot(p[0], p[1]) < 2 * (x[1] - x[0]))
        path = np.vstack([path, [0.0, 0.0]])[::-1]
        Tpath = polyline_time(path[:, 0], path[:, 1])
        # max distance from cycloid points to the traced path (robust near the vertical tangent at A)
        dev = float(np.sqrt(((cx[:, None] - path[None, :, 0]) ** 2 + (cy[:, None] - path[None, :, 1]) ** 2)
                            .min(axis=1)).max())
        rows.append(dict(n=n, T_B_eikonal=TB, T_path_exact=Tpath, max_dev=dev, fmm_seconds=tfmm))
        print(f"n={n:4d}: T(B) from eikonal = {TB:.5f} ({100 * (TB / Tc - 1):+.2f}%),"
              f" exact time of traced path = {Tpath:.5f} ({100 * (Tpath / Tc - 1):+.2f}%), "
              f"max dist to cycloid = {dev:.4f}, FMM {tfmm:.1f}s")
        ax[1].plot(path[:, 0], path[:, 1], label=f"n={n}")
        if n == args.sizes[-1]:
            cs = ax[0].contourf(X, Y, T, 30, cmap="viridis"); fig.colorbar(cs, ax=ax[0], label="T [s]")
            ax[0].plot(path[:, 0], path[:, 1], "w-", lw=2); ax[0].set_title(f"arrival time T, n={n}")
    ax[1].plot(cx, cy, "k--", lw=2, label="cycloid"); ax[1].set_aspect("equal"); ax[1].legend()
    ax[1].set_title("traced fastest paths"); ax[0].set_aspect("equal")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "eikonal_brachistochrone.png"), dpi=120)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(dict(T_cycloid=Tc, constant_speed_errors=cerr, runs=rows), f, indent=2)
    assert cerr[2] < cerr[0]
    assert abs(rows[-1]["T_B_eikonal"] - Tc) < abs(rows[0]["T_B_eikonal"] - Tc)
    assert rows[-1]["max_dev"] < rows[0]["max_dev"] and rows[-1]["T_path_exact"] < 1.01 * Tc
    print("VERIFIED: eikonal travel time converges toward the cycloid value under grid refinement")


if __name__ == "__main__":
    main()
