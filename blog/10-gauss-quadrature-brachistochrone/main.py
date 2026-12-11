"""Effect of Gauss-Legendre quadrature on the discrete brachistochrone.

Independent implementation inspired by FerumLab's article
"The Impact of Gaussian Quadrature on the Brachistochrone Problem".

Curve: piecewise linear y(x) with N elements between A=(0,0) and B=(5,-1).
Travel time per element e = [x_e, x_{e+1}]:
    T_e = int sqrt(1 + y'^2) / sqrt(2 g (y_A - y(x))) dx
        ~ (h/2) sum_q w_q sqrt(1 + s_e^2) / sqrt(2 g (y_A - y(x_q)))
with s_e the element slope. The integrand ~ 1/sqrt(x) in the first element,
so low-order rules are inaccurate there. The limit nq -> inf is the exact
polyline time, which we also compute in closed form.
Interior heights are optimised with L-BFGS using JAX gradients.
"""
import argparse
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq, minimize

jax.config.update("jax_enable_x64", True)
G = 9.81
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def cycloid(xb, yb):
    th = brentq(lambda t: (t - np.sin(t)) / (1 - np.cos(t)) - xb / (-yb), 1e-4, 2 * np.pi - 1e-6)
    R = -yb / (1 - np.cos(th))
    t = np.linspace(0, th, 2000)
    return R * (t - np.sin(t)), -R * (1 - np.cos(t)), th * np.sqrt(R / G)


def make_T(x, yA, yB, nq_first, nq_rest):
    h = float(x[1] - x[0])
    g1, w1 = (jnp.asarray(a) for a in np.polynomial.legendre.leggauss(nq_first))
    g2, w2 = (jnp.asarray(a) for a in np.polynomial.legendre.leggauss(nq_rest))

    def elem(y0, y1, gp, gw):
        s = (y1 - y0) / h
        yq = y0 + (gp + 1) / 2 * (y1 - y0)            # linear interpolation at Gauss points
        v = jnp.sqrt(2 * G * jnp.maximum(yA - yq, 1e-300))
        return h / 2 * jnp.sum(gw * jnp.sqrt(1 + s ** 2) / v)

    @jax.jit
    def T(yint):
        y = jnp.concatenate([jnp.array([yA]), yint, jnp.array([yB])])
        first = elem(y[0], y[1], g1, w1)
        rest = jax.vmap(lambda a, b: elem(a, b, g2, w2))(y[1:-1], y[2:])
        return first + jnp.sum(rest)

    return T


def exact_polyline_time(x, y):
    dy = np.diff(y); L = np.hypot(np.diff(x), dy)
    v = np.sqrt(2 * G * np.maximum(-(y - y[0]), 0))
    return float(np.sum(2 * L / (v[:-1] + v[1:])))


def optimise(N, nq_first, nq_rest, xb=5.0, yb=-1.0):
    x = np.linspace(0, xb, N + 1)
    T = make_T(jnp.asarray(x), 0.0, yb, nq_first, nq_rest)
    fg = jax.jit(jax.value_and_grad(T))
    cx, cy, _ = cycloid(xb, yb)
    y0 = np.linspace(0, yb, N + 1)[1:-1]
    r = minimize(lambda z: [np.asarray(v, float) for v in fg(jnp.asarray(z))], y0, jac=True, method="L-BFGS-B",
                 bounds=[(None, -1e-8)] * (N - 1), options=dict(maxiter=20000, gtol=1e-12, ftol=1e-15))
    y = np.concatenate([[0.0], r.x, [yb]])
    dev = float(np.abs(np.interp(x, cx, cy) - y).max())
    return x, y, float(r.fun), exact_polyline_time(x, y), dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=11)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cx, cy, Tc = cycloid(5.0, -1.0)
    N = args.N
    print(f"cycloid time {Tc:.6f} s, N={N} elements")
    # (a) quadrature accuracy on a fixed curve: the cycloid sampled at the nodes
    x = np.linspace(0, 5, N + 1)
    yc = np.interp(x, cx, cy)
    Tex = exact_polyline_time(x, yc)
    acc = []
    for nq in [1, 2, 3, 5, 10, 20, 50, 100]:
        Tq = float(make_T(jnp.asarray(x), 0.0, -1.0, nq, nq)(jnp.asarray(yc[1:-1])))
        acc.append(dict(nq=nq, T=Tq, rel_err=abs(Tq - Tex) / Tex))
    print("Quadrature on fixed polyline (exact %.6f):" % Tex,
          ", ".join(f"nq={a['nq']}: {a['rel_err']:.1e}" for a in acc))
    # (b) optimisation with different rules
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(cx, cy, "k-", lw=2.5, label=f"cycloid T={Tc:.4f}")
    runs = []
    for nf, nr in [(1, 1), (2, 2), (5, 5), (20, 2), (50, 5), (200, 10)]:
        xo, yo, Td, Tp, dev = optimise(N, nf, nr)
        runs.append(dict(nq_first=nf, nq_rest=nr, T_objective=Td, T_exact_of_curve=Tp, max_dev=dev))
        print(f"first elem {nf:3d} pts, others {nr:2d} pts: objective {Td:.6f}, true time {Tp:.6f}, "
              f"max|y-y_cyc| {dev:.4f}")
        ax.plot(xo, yo, "o-", ms=3, label=f"{nf}/{nr} pts: T={Tp:.4f}")
    ax.set_aspect("equal"); ax.legend(fontsize=8); ax.set_title(f"N={N} elements, Gauss points first/other elements")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "quadrature_brachistochrone.png"), dpi=120)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(dict(T_cycloid=Tc, quadrature_accuracy=acc, optimisation=runs), f, indent=2)
    assert acc[-1]["rel_err"] < acc[0]["rel_err"]
    assert runs[-1]["max_dev"] < runs[0]["max_dev"] and runs[3]["max_dev"] < runs[1]["max_dev"]
    print("VERIFIED: more Gauss points in the singular first element bring the optimum to the cycloid")


if __name__ == "__main__":
    main()
