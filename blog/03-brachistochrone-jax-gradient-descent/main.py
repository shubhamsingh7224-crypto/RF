"""Discrete brachistochrone solved by gradient descent with JAX autodiff.

Independent implementation inspired by FerumLab's article
"Solving the Brachistochrone Problem Numerically with Python-JAX".

Unknowns: interior heights y_1..y_{N-1} of a piecewise-linear curve on a
uniform x-grid from A=(0,0) to B=(5,-1). Objective = discrete travel time
    T(y) = sum_i  L_i / v_i,   v_i = sqrt(2 g (y_A - y_eval,i))
with y_eval the segment midpoint. Because v=0 at A, the first segment is
optionally evaluated at 20% of its length (the article's singularity fix).
"""
import argparse
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

jax.config.update("jax_enable_x64", True)
G = 9.81
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def cycloid(xb, yb, n=400):
    th = brentq(lambda t: (t - np.sin(t)) / (1 - np.cos(t)) - xb / (-yb), 1e-4, 2 * np.pi - 1e-6)
    R = -yb / (1 - np.cos(th))
    t = np.linspace(0, th, n)
    return R * (t - np.sin(t)), -R * (1 - np.cos(t)), th * np.sqrt(R / G), R, th


def exact_polyline_time(x, y):
    """Physical time on the polyline (uniform acceleration per segment)."""
    t, v0 = 0.0, 0.0
    for i in range(len(x) - 1):
        L = np.hypot(x[i + 1] - x[i], y[i + 1] - y[i])
        v1 = np.sqrt(max(v0 ** 2 + 2 * G * (y[i] - y[i + 1]), 0.0))
        t += 2 * L / (v0 + v1)
        v0 = v1
    return t


def best_polyline_time(N, xb=5.0, yb=-1.0):
    """Reference: minimise the *exact* polyline time with L-BFGS (JAX gradient).
    This is the best any N-segment piecewise-linear track can do."""
    from scipy.optimize import minimize
    x = jnp.linspace(0.0, xb, N + 1)
    dx = jnp.diff(x)

    def T(yint):
        y = jnp.concatenate([jnp.array([0.0]), yint, jnp.array([yb])])
        L = jnp.sqrt(dx ** 2 + jnp.diff(y) ** 2)
        v = jnp.sqrt(2 * G * jnp.maximum(-y, 0.0) + 1e-300)
        return jnp.sum(2 * L / (v[:-1] + v[1:]))

    f = jax.jit(jax.value_and_grad(T))
    _, _, _, R, th = cycloid(xb, yb)
    tt = np.linspace(0, th, 4000)
    y0 = np.interp(np.asarray(x), R * (tt - np.sin(tt)), -R * (1 - np.cos(tt)))[1:-1]
    r = minimize(lambda z: [np.asarray(v, float) for v in f(jnp.asarray(z))], y0, jac=True,
                 method="L-BFGS-B", bounds=[(None, -1e-9)] * (N - 1), options=dict(gtol=1e-12, maxiter=5000))
    return float(r.fun)


def make_time_fn(x, yA, yB, first_frac):
    dx = jnp.diff(x)

    @jax.jit
    def T(yint):
        y = jnp.concatenate([jnp.array([yA]), yint, jnp.array([yB])])
        dy = jnp.diff(y)
        L = jnp.sqrt(dx ** 2 + dy ** 2)
        frac = jnp.full(L.shape, 0.5).at[0].set(first_frac)
        y_eval = y[:-1] + frac * dy
        v = jnp.sqrt(2 * G * jnp.maximum(yA - y_eval, 1e-14))
        return jnp.sum(L / v)

    return T


def solve(N, first_frac, lr=0.1, iters=5000, tol=1e-7, xb=5.0, yb=-1.0):
    x = jnp.linspace(0.0, xb, N + 1)
    T = make_time_fn(x, 0.0, yb, first_frac)
    g = jax.jit(jax.grad(T))
    y = jnp.linspace(0.0, yb, N + 1)[1:-1]  # straight-line initial guess
    hist = []
    for it in range(iters):
        d = g(y)
        gn = float(jnp.linalg.norm(d))
        if it % 500 == 0:
            hist.append((it, float(T(y)), gn))
        if gn < tol:
            break
        y = y - lr * d
    yfull = np.concatenate([[0.0], np.asarray(y), [yb]])
    return np.asarray(x), yfull, float(T(y)), it, gn, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, nargs="+", default=[11, 51])
    ap.add_argument("--iters", type=int, default=100000)
    ap.add_argument("--lr", type=float, default=0.1)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cx, cy, Tc, R, th = cycloid(5.0, -1.0)
    print(f"analytic cycloid: R={R:.5f}, theta_B={th:.5f}, T={Tc:.6f} s")
    results = {"T_cycloid": Tc, "runs": []}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(args.N), figsize=(6 * len(args.N), 4))
    axes = np.atleast_1d(axes)
    best = {}
    for ax, N in zip(axes, args.N):
        best[N] = best_polyline_time(N)
        print(f"N={N:3d} best achievable polyline time (L-BFGS on exact time) = {best[N]:.6f} s")
        ax.plot(cx, cy, "k-", lw=2, label=f"cycloid T={Tc:.4f}s")
        for frac, lab in [(0.5, "midpoint (naive)"), (0.2, "first segment at 20%")]:
            lr = args.lr if N <= 20 else args.lr / 2  # finer grids need a smaller step for stability
            x, y, Tdisc, it, gn, hist = solve(N, frac, lr=lr, iters=args.iters)
            Tphys = exact_polyline_time(x, y)
            ycyc = np.interp(x, cx, cy)
            err = np.abs(y - ycyc).max()
            print(f"N={N:3d} {lab:22s} iters={it:5d} |grad|={gn:.1e}  T_discrete={Tdisc:.6f}  "
                  f"T_physical(polyline)={Tphys:.6f}  max|y-y_cycloid|={err:.4f}")
            results["runs"].append(dict(N=N, first_frac=frac, lr=lr, iterations=it, grad_norm=gn,
                                        T_discrete=Tdisc, T_polyline_exact=Tphys, max_dev_from_cycloid=err))
            ax.plot(x, y, "o-", ms=3, label=f"{lab}: T={Tphys:.4f}s")
        ax.set_title(f"N = {N} segments"); ax.legend(fontsize=8); ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "brachistochrone_gd.png"), dpi=120)
    results["T_best_polyline"] = best
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    # verification: with the 20% fix the curve is closer to the cycloid, and physical time within 1% of optimum
    for N in args.N:
        r = {x["first_frac"]: x for x in results["runs"] if x["N"] == N}
        assert r[0.2]["max_dev_from_cycloid"] < r[0.5]["max_dev_from_cycloid"]
        assert r[0.2]["T_polyline_exact"] < 1.01 * best[N]
        assert best[N] > Tc
    print("VERIFIED: 20% rule moves the solution toward the cycloid; its true time is within 1% of the best N-segment polyline")


if __name__ == "__main__":
    main()
