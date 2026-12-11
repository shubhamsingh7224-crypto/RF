"""1D wave equation (linear FEM + Newmark average-acceleration) - offline counterpart of
FerumLab's "Wave equation - 1D Simulator" (independent implementation).

    u_tt = c2 u_xx + f(x)   on (0, L)
    u(x,0) = u0(x),  u_t(x,0) = v0(x)
Boundary at each end: dirichlet:<u>  or  neumann:<du/dx>.
Newmark (beta=1/4, gamma=1/2) is unconditionally stable and conserves the discrete
energy 1/2 v^T M v + 1/2 u^T K u exactly for f=0 and homogeneous BCs.
"""
import argparse
import json
import os

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
import sympy as sp

X = sp.symbols("x")


def parse_function(expr):
    e = sp.sympify(expr.replace("^", "**"), locals={"x": X, "pi": sp.pi, "e": sp.E})
    f = sp.lambdify(X, e, "numpy")
    return lambda x: np.broadcast_to(np.asarray(f(x), float), np.shape(x)).copy()


def parse_bc(s):
    kind, val = s.split(":")
    return kind.strip().lower(), float(val)


def simulate(L=1.0, c2=1.0, f=lambda x: 0 * x, u0=lambda x: np.sin(np.pi * x), v0=lambda x: 0 * x,
             left=("dirichlet", 0.0), right=("dirichlet", 0.0), n_el=100, t_end=2.0, steps=400, n_snapshots=21):
    x = np.linspace(0, L, n_el + 1); h = L / n_el; n = n_el + 1
    Kd = np.zeros(n); Md = np.zeros(n)
    Kd[:-1] += c2 / h; Kd[1:] += c2 / h; Md[:-1] += h / 3; Md[1:] += h / 3
    K = sps.diags([Kd, -c2 / h * np.ones(n - 1), -c2 / h * np.ones(n - 1)], [0, -1, 1], format="csr")
    M = sps.diags([Md, h / 6 * np.ones(n - 1), h / 6 * np.ones(n - 1)], [0, -1, 1], format="csr")
    gp, gw = np.polynomial.legendre.leggauss(3)
    F = np.zeros(n)
    for e in range(n_el):
        xq = x[e] + (gp + 1) * h / 2; fq = f(xq) * gw * h / 2
        F[e] += fq @ ((1 - gp) / 2); F[e + 1] += fq @ ((1 + gp) / 2)
    if left[0] == "neumann":
        F[0] -= c2 * left[1]
    if right[0] == "neumann":
        F[-1] += c2 * right[1]
    dirs = [(i, bc[1]) for i, bc in [(0, left), (n - 1, right)] if bc[0] == "dirichlet"]
    free = np.setdiff1d(np.arange(n), [i for i, _ in dirs])
    u = u0(x).astype(float); v = v0(x).astype(float)
    for i, val in dirs:
        u[i] = val; v[i] = 0.0
    dt = t_end / steps
    Mf, Kf = M[free][:, free], K[free][:, free]
    ub = np.zeros(n); [ub.__setitem__(i, val) for i, val in dirs]
    Fd = F - K @ ub                            # lift constant Dirichlet values
    a = np.zeros(n); a[free] = spla.spsolve(Mf.tocsc(), (Fd - K @ (u - ub))[free])
    eff = spla.factorized((Mf + 0.25 * dt ** 2 * Kf).tocsc())
    energy = lambda u, v: 0.5 * v[free] @ (Mf @ v[free]) + 0.5 * (u - ub)[free] @ (Kf @ (u - ub)[free])
    every = max(1, steps // (n_snapshots - 1))
    times, U, V, E = [0.0], [u.copy()], [v.copy()], [energy(u, v)]
    for s in range(1, steps + 1):
        up = u + dt * v + 0.25 * dt ** 2 * a           # predictor (beta = 1/4)
        vp = v + 0.5 * dt * a                          # (gamma = 1/2)
        an = np.zeros(n)
        an[free] = eff(Fd[free] - Kf @ (up - ub)[free])
        u = up + 0.25 * dt ** 2 * an; v = vp + 0.5 * dt * an; a = an
        if s % every == 0 or s == steps:
            times.append(s * dt); U.append(u.copy()); V.append(v.copy()); E.append(energy(u, v))
    return x, np.array(times), np.array(U), np.array(V), np.array(E)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--f", default="0")
    ap.add_argument("--u0", default="exp(-200*(x-0.3)^2)")
    ap.add_argument("--v0", default="0")
    ap.add_argument("--L", type=float, default=1.0)
    ap.add_argument("--c2", type=float, default=1.0)
    ap.add_argument("--left", default="dirichlet:0")
    ap.add_argument("--right", default="neumann:0")
    ap.add_argument("--elements", type=int, default=200)
    ap.add_argument("--time", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    x, t, U, V, E = simulate(a.L, a.c2, parse_function(a.f), parse_function(a.u0), parse_function(a.v0),
                             parse_bc(a.left), parse_bc(a.right), a.elements, a.time, a.steps)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ext = [x[0], x[-1], t[-1], t[0]]
    im = ax[0].imshow(U, aspect="auto", extent=ext, cmap="RdBu_r"); fig.colorbar(im, ax=ax[0])
    ax[0].set_xlabel("x"); ax[0].set_ylabel("t"); ax[0].set_title("displacement u(x,t)")
    for i in range(0, len(t), max(1, len(t) // 6)):
        ax[1].plot(x, U[i], label=f"t={t[i]:.2f}")
    ax[1].legend(fontsize=7); ax[1].set_title(f"snapshots; energy drift {abs(E[-1] - E[0]) / E[0]:.1e}")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "wave1d.png"), dpi=120)
    with open(os.path.join(a.out, "wave1d.json"), "w") as fh:
        json.dump(dict(x=x.tolist(), t=t.tolist(), u=U.tolist(), v=V.tolist(), energy=E.tolist()), fh)
    print(f"relative energy drift {abs(E[-1] - E[0]) / E[0]:.2e}; saved wave1d.png / wave1d.json in {a.out}")


if __name__ == "__main__":
    main()
