"""2D eikonal equation simulator (Fast Marching) - offline counterpart of FerumLab's
"Eikonal Equation - 2D Simulator" (independent implementation).

    |dT/dx|^2 + |dT/dy|^2 = 1 / v(x,y)^2
Inputs are expressions in x and y:
    s(x,y) >= 0  -> source node (T = 0);   s < 0 -> not a source
    v(x,y) > 0   -> propagation speed;     v <= 0 -> wall / obstacle
Helper functions: RECT(x0,y0,x1,y1), CIRCLE(cx,cy,r), ELLIPSE(cx,cy,a,b) return 1 inside, 0 outside;
step(z) = 1 for z>=0 else 0;  sign, sqrt, sin, cos, exp, abs, min/max (element-wise: minimum/maximum).

Example (source at a point, wall with a gap):
    python eikonal2d.py --s="-(x-0.2)**2-(y-0.5)**2+1e-4" \
        --v="1 - RECT(0.48,0,0.52,0.7)" --path 0.85 0.5
(use the --s=... form: values starting with "-" would otherwise be read as options)
"""
import argparse
import json
import os

import numpy as np

from fmm import backtrack, fast_marching


def namespace(X, Y):
    inside = lambda c: np.where(c, 1.0, 0.0)
    return {
        "x": X, "y": Y, "pi": np.pi, "e": np.e,
        "sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
        "abs": np.abs, "sign": np.sign, "minimum": np.minimum, "maximum": np.maximum,
        "min": np.minimum, "max": np.maximum,
        "step": lambda z: inside(np.asarray(z) >= 0),
        "RECT": lambda x0, y0, x1, y1: inside((X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)),
        "CIRCLE": lambda cx, cy, r: inside((X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2),
        "ELLIPSE": lambda cx, cy, a, b: inside(((X - cx) / a) ** 2 + ((Y - cy) / b) ** 2 <= 1),
    }


def evaluate(expr, X, Y):
    """Evaluate a field expression with a restricted namespace (no builtins)."""
    val = eval(expr.replace("^", "**"), {"__builtins__": {}}, namespace(X, Y))
    return np.broadcast_to(np.asarray(val, float), X.shape).copy()


def solve(width, height, nx, ny, s_expr, v_expr):
    x = np.linspace(0, width, nx); y = np.linspace(0, height, ny)
    X, Y = np.meshgrid(x, y)
    s = evaluate(s_expr, X, Y); v = evaluate(v_expr, X, Y)
    src = (s >= 0) & (v > 0)
    if not src.any():
        raise ValueError("no source node: s(x,y) >= 0 nowhere (inside the free region)")
    T = fast_marching(v, x[1] - x[0], y[1] - y[0], src)
    return x, y, X, Y, s, v, src, T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--height", type=float, default=1.0)
    ap.add_argument("--nx", type=int, default=201)
    ap.add_argument("--ny", type=int, default=201)
    ap.add_argument("--s", default="-(x-0.2)**2-(y-0.5)**2+1e-4", help="source field")
    ap.add_argument("--v", default="1 - RECT(0.48,0,0.52,0.7) - CIRCLE(0.7,0.75,0.1)", help="speed field")
    ap.add_argument("--path", type=float, nargs=2, action="append", default=None,
                    help="trace the shortest path from this point back to the source (repeatable)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    x, y, X, Y, s, v, src, T = solve(a.width, a.height, a.nx, a.ny, a.s, a.v)
    paths = []
    hstop = 1.5 * max(x[1] - x[0], y[1] - y[0])
    srcpts = np.stack([X[src], Y[src]], 1)
    for p in (a.path or [[0.85, 0.5]]):
        pth = backtrack(T, x, y, p, lambda q: np.min(np.hypot(srcpts[:, 0] - q[0], srcpts[:, 1] - q[1])) < hstop)
        paths.append(pth)
        print(f"path from {tuple(p)}: arrival time T = {np.interp(p[0], x, T[np.argmin(abs(y - p[1]))]):.5f}, "
              f"path length {np.sum(np.hypot(*np.diff(pth, axis=0).T)):.5f}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    Tm = np.where(np.isfinite(T), T, np.nan)
    cs = ax.contourf(X, Y, Tm, 40, cmap="viridis"); fig.colorbar(cs, label="arrival time T")
    ax.contour(X, Y, Tm, 20, colors="k", linewidths=0.3)
    ax.contourf(X, Y, (v <= 0).astype(float), levels=[0.5, 1.5], colors=["#444444"])
    ax.plot(X[src], Y[src], "r.", ms=3)
    for pth in paths:
        ax.plot(pth[:, 0], pth[:, 1], "w-", lw=2)
    ax.set_aspect("equal"); ax.set_title("eikonal arrival time (FMM)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "eikonal2d.png"), dpi=120)
    with open(os.path.join(a.out, "eikonal2d.json"), "w") as fh:
        json.dump(dict(x=x.tolist(), y=y.tolist(), T=np.where(np.isfinite(T), T, -1).tolist(),
                       paths=[p.tolist() for p in paths], s=a.s, v=a.v), fh)
    print(f"saved eikonal2d.png / eikonal2d.json in {a.out}")


if __name__ == "__main__":
    main()
