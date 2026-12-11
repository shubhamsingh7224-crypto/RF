"""Can machine learning rediscover Gaussian quadrature?

Independent implementation inspired by FerumLab's article
"Can Machine Learning Rediscover Gaussian Quadrature?".

Trainable nodes x_j in [-1,1] and positive weights w_j. Training data: 10 000
random polynomials of degree d with coefficients ~ U(-1000, 1000) and exact
integrals over [-1,1] (odd powers -> 0, even powers k -> 2/(k+1)).
Loss: MSE between sum_j w_j p(x_j) and the exact integral.
Optimiser: Adam with exponentially decaying learning rate (JAX), then an
L-BFGS polish (SciPy). Constraints: x = tanh(s) keeps nodes inside (-1,1),
w = exp(r) keeps weights positive.
"""
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def make_data(degree, n, rng, scale=1000.0):
    C = rng.uniform(-scale, scale, (n, degree + 1))
    k = np.arange(degree + 1)
    mom = np.where(k % 2 == 0, 2.0 / (k + 1), 0.0)
    return C, C @ mom


def unpack(theta, m):
    return jnp.tanh(theta[:m]), jnp.exp(theta[m:])


def make_loss(C, I, m):
    Cj, Ij = jnp.asarray(C / 1000.0), jnp.asarray(I / 1000.0)   # rescaled for conditioning (same minimiser)
    deg = C.shape[1] - 1

    def loss(theta):
        x, w = unpack(theta, m)
        V = x[None, :] ** jnp.arange(deg + 1)[:, None]          # (deg+1, m) Vandermonde
        est = Cj @ (V @ w)
        return jnp.mean((est - Ij) ** 2)

    return jax.jit(loss)


def adam(loss, theta, steps=20000, lr0=2e-2, lr1=1e-5):
    g = jax.jit(jax.grad(loss))
    m = jnp.zeros_like(theta); v = jnp.zeros_like(theta)
    b1, b2, eps = 0.9, 0.999, 1e-12
    for t in range(1, steps + 1):
        lr = lr0 * (lr1 / lr0) ** (t / steps)
        gr = g(theta)
        m = b1 * m + (1 - b1) * gr; v = b2 * v + (1 - b2) * gr ** 2
        theta = theta - lr * (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + eps)
    return theta


def learn(degree, m, seed):
    rng = np.random.default_rng(seed)
    C, I = make_data(degree, 10000, rng)
    loss = make_loss(C, I, m)
    x0 = np.sort(rng.uniform(-0.9, 0.9, m))
    theta = jnp.asarray(np.concatenate([np.arctanh(x0), np.log(np.full(m, 2.0 / m))]))
    theta = adam(loss, theta)
    loss_adam = float(loss(theta))
    vg = jax.jit(jax.value_and_grad(loss))
    r = minimize(lambda z: [np.asarray(a, float) for a in vg(jnp.asarray(z))], np.asarray(theta), jac=True,
                 method="L-BFGS-B", options=dict(maxiter=5000, gtol=1e-30, ftol=1e-30))
    theta = jnp.asarray(r.x)
    x, w = map(np.asarray, unpack(theta, m))
    order = np.argsort(x)
    x, w = x[order], w[order]
    # validation on fresh polynomials: absolute error of the integral
    Cv, Iv = make_data(degree, 2000, np.random.default_rng(seed + 100))
    est = Cv @ (np.vander(x, degree + 1, increasing=True).T @ w)
    return x, w, loss_adam, float(r.fun), float(np.abs(est - Iv).max())


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = [(1, 1), (3, 2), (9, 5), (2, 3)]
    res = []
    for degree, m in cases:
        gx, gw = np.polynomial.legendre.leggauss(m)
        sols = []
        for seed in ([0] if (degree, m) != (2, 3) else [0, 1, 2]):
            x, w, la, lf, verr = learn(degree, m, seed)
            dx, dw = np.abs(x - gx).max(), np.abs(w - gw).max()
            sols.append(dict(seed=seed, nodes=x.tolist(), weights=w.tolist(), loss_adam=la, loss_final=lf,
                             max_validation_abs_err=verr, max_dx_vs_gauss=float(dx), max_dw_vs_gauss=float(dw)))
            print(f"degree {degree}, {m} nodes, seed {seed}: nodes {np.round(x, 12)}, weights {np.round(w, 12)}")
            print(f"     |x - x_GL| {dx:.1e}, |w - w_GL| {dw:.1e}, validation max |err| {verr:.1e}, "
                  f"loss Adam {la:.1e} -> L-BFGS {lf:.1e}")
        res.append(dict(degree=degree, nodes=m, runs=sols))
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for k, r in enumerate(res):
        for s in r["runs"]:
            ax.plot(s["nodes"], [k] * len(s["nodes"]), "o", ms=8, alpha=0.6)
        gx, _ = np.polynomial.legendre.leggauss(r["nodes"])
        ax.plot(gx, [k] * len(gx), "kx", ms=10)
    ax.set_yticks(range(len(res))); ax.set_yticklabels([f"deg {r['degree']}, {r['nodes']} nodes" for r in res])
    ax.set_xlabel("x  (o learned, x Gauss-Legendre)"); ax.grid(True)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "learned_nodes.png"), dpi=120)
    for r in res[:3]:
        assert r["runs"][0]["max_dx_vs_gauss"] < 1e-8 and r["runs"][0]["max_dw_vs_gauss"] < 1e-8
    q = res[3]["runs"]
    assert all(s["max_validation_abs_err"] < 1e-8 for s in q)
    print("VERIFIED: learned rules equal Gauss-Legendre for 1, 2, 5 nodes; 3-node quadratic rules are exact but not unique")


if __name__ == "__main__":
    main()
