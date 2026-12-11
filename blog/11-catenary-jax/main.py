"""Hanging chain (catenary) by energy minimisation with JAX.

Independent implementation inspired by FerumLab's article
"Catenary curve in python with JAX".

Discrete model: N nodes on a uniform x-grid between fixed end points,
interior heights y_i are unknown.
    U(y)   = sum_e w * y_mid,e * L_e          (gravitational potential, w = 1)
    Len(y) = sum_e L_e,   L_e = sqrt(dx^2 + dy_e^2)
    loss   = U + k/2 (Len - L0)^2             (quadratic length penalty)
Minimised with plain gradient descent (as in the article, jax.lax.fori_loop)
and, as a reference, with an augmented-Lagrangian L-BFGS that enforces the
length exactly. Compared with y = a cosh((x - xc)/a) + c.
"""
import argparse
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq, minimize

jax.config.update("jax_enable_x64", True)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def analytic_catenary(x0, y0, x1, y1, L):
    """Return a, xc, c with y = a cosh((x-xc)/a) + c through both points, arc length L."""
    d, h = x1 - x0, y1 - y0
    assert L > np.hypot(d, h), "chain must be longer than the chord"
    r = np.sqrt(L ** 2 - h ** 2)
    a = brentq(lambda a: 2 * a * np.sinh(d / (2 * a)) - r, 1e-3 * d, 1e6 * d)
    # midpoint shift: h = 2a sinh(d/2a) sinh((xm - xc)/a) with xm=(x0+x1)/2
    xc = (x0 + x1) / 2 - a * np.arcsinh(h / (2 * a * np.sinh(d / (2 * a))))
    c = y0 - a * np.cosh((x0 - xc) / a)
    return a, xc, c


def make_fns(x, yA, yB, L0, k, w=1.0):
    dx = jnp.diff(x)

    def full(yi):
        return jnp.concatenate([jnp.array([yA]), yi, jnp.array([yB])])

    def length(yi):
        y = full(yi)
        return jnp.sum(jnp.sqrt(dx ** 2 + jnp.diff(y) ** 2))

    def potential(yi):
        y = full(yi)
        Le = jnp.sqrt(dx ** 2 + jnp.diff(y) ** 2)
        return jnp.sum(w * 0.5 * (y[1:] + y[:-1]) * Le)

    def loss(yi):
        return potential(yi) + 0.5 * k * (length(yi) - L0) ** 2

    return full, length, potential, loss


def gradient_descent(loss, y0, lr, iters):
    g = jax.grad(loss)
    body = lambda i, y: y - lr * g(y)
    return jax.jit(lambda y: jax.lax.fori_loop(0, iters, body, y))(y0)


def augmented_lagrangian(potential, length, y0, L0):
    """Exact-length reference: minimise U + lam (Len-L0) + mu/2 (Len-L0)^2, update lam."""
    lam, mu, y = 0.0, 10.0, np.asarray(y0)
    for _ in range(30):
        f = jax.jit(jax.value_and_grad(lambda z: potential(z) + lam * (length(z) - L0)
                                       + 0.5 * mu * (length(z) - L0) ** 2))
        r = minimize(lambda z: [np.asarray(v, float) for v in f(jnp.asarray(z))], y, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=5000, gtol=1e-12, ftol=1e-15))
        y = r.x
        c = float(length(jnp.asarray(y)) - L0)
        lam += mu * c
        if abs(c) < 1e-12:
            break
    return jnp.asarray(y)


def run_case(name, A, B, L0, N, k, lr, iters, ax):
    x = jnp.linspace(A[0], B[0], N)
    full, length, potential, loss = make_fns(x, A[1], B[1], L0, k)
    # initial guess: a parabola sagging below the chord (keeps the curve a graph)
    t = np.linspace(0, 1, N)
    y0 = jnp.asarray((A[1] + (B[1] - A[1]) * t - 2.0 * t * (1 - t))[1:-1])
    y_gd = gradient_descent(loss, y0, lr, iters)
    f = jax.jit(jax.value_and_grad(loss))
    y_pen = jnp.asarray(minimize(lambda z: [np.asarray(v, float) for v in f(jnp.asarray(z))], np.asarray(y0),
                                 jac=True, method="L-BFGS-B",
                                 options=dict(maxiter=20000, gtol=1e-12, ftol=1e-15)).x)
    y_al = augmented_lagrangian(potential, length, y0, L0)
    a, xc, c = analytic_catenary(A[0], A[1], B[0], B[1], L0)
    xs = np.asarray(x)
    yex = a * np.cosh((xs - xc) / a) + c
    out = {}
    for lab, yi in [(f"gradient descent, {iters} its", y_gd), ("converged penalty optimum (L-BFGS)", y_pen),
                    ("augmented Lagrangian (exact length)", y_al)]:
        yf = np.asarray(full(yi))
        out[lab] = dict(length=float(length(yi)), potential=float(potential(yi)), loss=float(loss(yi)),
                        max_dev_from_cosh=float(np.abs(yf - yex).max()))
        ax.plot(xs, yf, "o-", ms=3, label=f"{lab}: len={float(length(yi)):.4f}")
    xf = np.linspace(A[0], B[0], 400)
    ax.plot(xf, a * np.cosh((xf - xc) / a) + c, "k--", lw=1.5, label="analytic cosh")
    ax.set_title(f"{name}: L0={L0}, N={N}"); ax.legend(fontsize=7)
    print(f"[{name}] analytic a={a:.5f}, xc={xc:.5f}, c={c:.5f}, lowest y={c + a:.5f}")
    for lab, r in out.items():
        print(f"   {lab:38s} loss {r['loss']:.5f}  length {r['length']:.5f}  U {r['potential']:.5f}  max|y - cosh| {r['max_dev_from_cosh']:.4f}")
    return dict(analytic=dict(a=a, xc=xc, c=c), **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, nargs="+", default=[10, 50])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cases = [("symmetric", (0.0, 5.0), (1.0, 5.0), 2.0), ("asymmetric", (0.0, 5.0), (1.0, 10.0), 7.0)]
    fig, axes = plt.subplots(len(args.N), 2, figsize=(13, 4.5 * len(args.N)))
    axes = np.atleast_2d(axes)
    res = {}
    for row, N in enumerate(args.N):
        for col, (name, A, B, L0) in enumerate(cases):
            # step size must shrink with N (segment length ~ 1/N stiffens the penalty Hessian)
            lr = 1e-3 * (10 / N) ** 2
            res[f"{name}_N{N}"] = run_case(name, A, B, L0, N, k=100.0, lr=lr, iters=70000, ax=axes[row, col])
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "catenary.png"), dpi=120)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    for key, r in res.items():
        al = r["augmented Lagrangian (exact length)"]
        assert al["max_dev_from_cosh"] < (0.05 if "N50" in key else 0.6), key
    d10 = res["asymmetric_N10"]["augmented Lagrangian (exact length)"]["max_dev_from_cosh"]
    d50 = res["asymmetric_N50"]["augmented Lagrangian (exact length)"]["max_dev_from_cosh"]
    assert d50 < d10
    print("VERIFIED: discrete chain converges to the analytic catenary as N grows")


if __name__ == "__main__":
    main()
