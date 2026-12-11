"""Optimal support positions for a curtain rod (Euler-Bernoulli FEM + JAX Newton).

Independent implementation inspired by FerumLab's article
"Finding the Best Support Positions for a Curtain Rod: Using Jax".

4 m rod, 4 supports, symmetric -> half model on [0, L=2] with symmetry
(rotation = 0) at x = L and two supports at x0 < x1 (vertical restraint only).
Normalised EI = 1, curtain weight Q = 1 per half rod.
Load cases (weighted expected compliance):
  day   (16/24): curtain bunched on [0, Lq=0.7], q = gamma_d * Q / Lq, gamma_d = 1.1
  night ( 8/24): curtain spread over [0, L],    q = Q / L
Objective: E[U] = sum_c w_c * 1/2 F_c^T u_c  (elastic strain energy = compliance/2).
"""
import json
import os

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
L, LQ, GAMMA, Q, EI = 2.0, 0.7, 1.1, 1.0, 1.0
CASES = [(16 / 24, GAMMA * Q / LQ, LQ), (8 / 24, Q / L, L)]   # (weight, q, loaded length from x=0)


def beam_k(le):
    c = EI / le ** 3
    return c * jnp.array([[12, 6 * le, -12, 6 * le], [6 * le, 4 * le ** 2, -6 * le, 2 * le ** 2],
                          [-12, -6 * le, 12, -6 * le], [6 * le, 2 * le ** 2, -6 * le, 4 * le ** 2]])


def udl_f(q, le):
    """Consistent nodal loads of a uniform load q (downward) on an element: exact for cubic Hermite."""
    return -q * jnp.array([le / 2, le ** 2 / 12, le / 2, -le ** 2 / 12])


def energy(xs):
    """Expected strain energy as a function of support positions xs=(x0, x1). Nodes: 0, x0, LQ, x1, L."""
    x0, x1 = xs
    nodes = jnp.array([0.0, x0, LQ, x1, L])
    nn = 5
    total = 0.0
    for w, q, lq in CASES:
        K = jnp.zeros((2 * nn, 2 * nn)); F = jnp.zeros(2 * nn)
        for e in range(nn - 1):
            le = nodes[e + 1] - nodes[e]
            d = jnp.arange(2 * e, 2 * e + 4)
            K = K.at[jnp.ix_(d, d)].add(beam_k(le))
            # element is loaded if it lies inside [0, lq] (node LQ guarantees no partial overlap)
            loaded = (nodes[e + 1] <= lq + 1e-12)
            F = F.at[d].add(jnp.where(loaded, 1.0, 0.0) * udl_f(q, le))
        fixed = jnp.array([2, 6, 9])   # v at x0 (node1), v at x1 (node3), theta at L (node4)
        free = jnp.array([i for i in range(2 * nn) if i not in (2, 6, 9)])
        Kf = K[jnp.ix_(free, free)]
        u = jnp.linalg.solve(Kf, F[free])
        total = total + w * 0.5 * F[free] @ u
    return total


def deflection_profile(xs, case, npts=400):
    """Recover v(x) by Hermite interpolation for plotting."""
    x0, x1 = xs
    nodes = np.array([0.0, x0, LQ, x1, L])
    w, q, lq = case
    K = np.zeros((10, 10)); F = np.zeros(10)
    for e in range(4):
        le = nodes[e + 1] - nodes[e]; d = np.arange(2 * e, 2 * e + 4)
        K[np.ix_(d, d)] += np.asarray(beam_k(le)); F[d] += (nodes[e + 1] <= lq + 1e-12) * np.asarray(udl_f(q, le))
    free = [i for i in range(10) if i not in (2, 6, 9)]
    u = np.zeros(10); u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    xs_, vs = [], []
    for e in range(4):
        le = nodes[e + 1] - nodes[e]; s = np.linspace(0, 1, 60)
        H = [1 - 3 * s ** 2 + 2 * s ** 3, le * (s - 2 * s ** 2 + s ** 3), 3 * s ** 2 - 2 * s ** 3, le * (-s ** 2 + s ** 3)]
        xs_.append(nodes[e] + s * le); vs.append(sum(h * u[2 * e + k] for k, h in enumerate(H)))
    return np.concatenate(xs_), np.concatenate(vs)


def verify_fem():
    """Simply supported beam of length 1 under UDL q=1: midspan deflection 5 q l^4 / (384 EI)."""
    nodes = np.linspace(0, 1, 3)
    K = np.zeros((6, 6)); F = np.zeros(6)
    for e in range(2):
        d = np.arange(2 * e, 2 * e + 4); K[np.ix_(d, d)] += np.asarray(beam_k(0.5)); F[d] += np.asarray(udl_f(1.0, 0.5))
    free = [1, 2, 3, 5]
    u = np.zeros(6); u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    return abs(-u[2] - 5 / 384)


def main():
    os.makedirs(OUT, exist_ok=True)
    e_fem = verify_fem()
    print(f"FEM check, simply supported UDL midspan deflection error: {e_fem:.1e}")
    f = jax.jit(energy); g = jax.jit(jax.grad(energy)); H = jax.jit(jax.hessian(energy))
    x = jnp.array([0.2, 1.5])
    hist = []
    for it in range(50):
        # safeguarded Newton: use the Newton direction only if the Hessian is positive definite,
        # otherwise steepest descent; backtracking line search keeps E decreasing.
        Hx, gx = np.asarray(H(x)), np.asarray(g(x))
        if np.all(np.linalg.eigvalsh(Hx) > 0):
            d = -np.linalg.solve(Hx, gx)
        else:
            d = -gx / np.linalg.norm(gx) * 0.05
        t, f0 = 1.0, float(f(x))
        while t > 1e-8:
            xn = x + t * d
            ok = 0 < float(xn[0]) < LQ and LQ < float(xn[1]) < L   # keep node ordering valid
            if ok and float(f(xn)) <= f0 + 1e-4 * t * float(gx @ d):
                break
            t *= 0.5
        step = t * jnp.asarray(d)
        x = x + step
        hist.append((it, float(x[0]), float(x[1]), float(f(x)), float(jnp.linalg.norm(step))))
        print(f"Newton {it} (step {t:g}): x0={float(x[0]):.6f}  x1={float(x[1]):.6f}  E[U]={float(f(x)):.8f}  |step|={hist[-1][-1]:.2e}")
        if hist[-1][-1] < 1e-6:
            break
    xo = np.asarray(x)
    eig = np.linalg.eigvalsh(np.asarray(H(x)))
    # brute-force check on a grid
    gx0 = np.linspace(0.05, 0.65, 121); gx1 = np.linspace(0.75, 1.95, 241)
    vf = jax.jit(jax.vmap(jax.vmap(lambda a, b: energy(jnp.array([a, b])), (None, 0)), (0, None)))
    E = np.asarray(vf(jnp.asarray(gx0), jnp.asarray(gx1)))
    i, j = np.unravel_index(np.argmin(E), E.shape)
    print(f"optimum (Newton): x0 = {xo[0]:.4f} m, x1 = {xo[1]:.4f} m; Hessian eigenvalues {eig}")
    print(f"brute-force grid minimum: x0 = {gx0[i]:.4f}, x1 = {gx1[j]:.4f}")
    full = [xo[0], xo[1], 4 - xo[1], 4 - xo[0]]
    print("full 4 m rod supports at: " + ", ".join(f"{p:.2f} m" for p in full))
    even = jnp.array([0.5, 1.5])  # naive: evenly spaced 0.5, 1.5, 2.5, 3.5
    print(f"E[U] optimum {float(f(x)):.6e} vs naive even spacing (0.5,1.5) {float(f(even)):.6e} "
          f"-> {100 * (1 - float(f(x)) / float(f(even))):.1f}% lower")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    cs = ax[0].contourf(gx1, gx0, np.log10(E), 30, cmap="viridis"); fig.colorbar(cs, ax=ax[0], label="log10 E[U]")
    ax[0].plot(xo[1], xo[0], "r*", ms=14); ax[0].set_xlabel("x1 [m]"); ax[0].set_ylabel("x0 [m]")
    ax[0].set_title("expected strain energy (half model)")
    for c, lab in zip(CASES, ["day (curtain bunched)", "night (curtain spread)"]):
        xx, vv = deflection_profile(xo, c); ax[1].plot(xx, vv, label=lab)
    ax[1].plot(xo, [0, 0], "k^", ms=10); ax[1].legend(); ax[1].set_xlabel("x [m] (symmetry plane at 2 m)")
    ax[1].set_ylabel("deflection v (EI=1)"); ax[1].set_title("deflection at optimum")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "curtain_rod.png"), dpi=120)
    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(dict(x_opt=xo.tolist(), full_rod_supports=full, E_opt=float(f(x)), E_even=float(f(even)),
                       hessian_eigs=eig.tolist(), grid_min=[gx0[i], gx1[j]], newton=hist, fem_check=e_fem), fh, indent=2)
    assert e_fem < 1e-12 and np.all(eig > 0)
    assert abs(xo[0] - 0.30) < 0.02 and abs(xo[1] - 1.40) < 0.02
    assert abs(gx0[i] - xo[0]) < 0.01 and abs(gx1[j] - xo[1]) < 0.01
    print("VERIFIED: Newton optimum ~ (0.30, 1.40) m, confirmed by brute force; Hessian positive definite")


if __name__ == "__main__":
    main()
