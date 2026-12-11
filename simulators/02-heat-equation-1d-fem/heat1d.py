"""1D transient heat equation (linear FEM + theta time stepping) - offline counterpart of
FerumLab's "Heat Equation 1D-Simulator" (independent implementation).

    rho c dT/dt - d/dx (k dT/dx) = q(x)   on (0, L),  t in (0, t_end]
    T(x, 0) = T0(x)
Boundary at each end:  dirichlet:<T>   or   neumann:<k dT/dx>   (heat flux into the bar at
x=L is +k T'(L); at x=0 the inward flux is -k T'(0); we take the value as k*dT/dx itself).
Time stepping: theta-method (theta=0.5 Crank-Nicolson default, 1.0 backward Euler).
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


def assemble(n_el, L, rho, c, k, q):
    x = np.linspace(0, L, n_el + 1); h = L / n_el
    n = n_el + 1
    Kd = np.zeros(n); Md = np.zeros(n)
    Kd[:-1] += k / h; Kd[1:] += k / h
    Md[:-1] += rho * c * h / 3; Md[1:] += rho * c * h / 3
    K = sps.diags([Kd, -k / h * np.ones(n - 1), -k / h * np.ones(n - 1)], [0, -1, 1], format="csr")
    M = sps.diags([Md, rho * c * h / 6 * np.ones(n - 1), rho * c * h / 6 * np.ones(n - 1)], [0, -1, 1], format="csr")
    gp, gw = np.polynomial.legendre.leggauss(3)
    F = np.zeros(n)
    for e in range(n_el):
        xq = x[e] + (gp + 1) * h / 2
        fq = q(xq) * gw * h / 2
        F[e] += fq @ ((1 - gp) / 2); F[e + 1] += fq @ ((1 + gp) / 2)
    return x, M, K, F


def simulate(L=1.0, rho=1.0, c=1.0, k=1.0, q=lambda x: 0 * x, T0=lambda x: np.sin(np.pi * x),
             left=("dirichlet", 0.0), right=("dirichlet", 0.0), n_el=50, t_end=0.1, steps=100, theta=0.5,
             n_snapshots=11):
    x, M, K, F = assemble(n_el, L, rho, c, k, q)
    if left[0] == "neumann":
        F[0] -= left[1]
    if right[0] == "neumann":
        F[-1] += right[1]
    dt = t_end / steps
    A = (M + theta * dt * K).tolil()
    B = (M - (1 - theta) * dt * K).tocsr()
    dir_nodes = [(0, left[1]) if left[0] == "dirichlet" else None, (len(x) - 1, right[1]) if right[0] == "dirichlet" else None]
    dir_nodes = [d for d in dir_nodes if d]
    for i, _ in dir_nodes:
        A[i, :] = 0; A[i, i] = 1
    solver = spla.factorized(A.tocsc())
    T = T0(x).astype(float)
    for i, v in dir_nodes:
        T[i] = v
    snap_every = max(1, steps // (n_snapshots - 1))
    times, snaps = [0.0], [T.copy()]
    for s in range(1, steps + 1):
        rhs = B @ T + dt * F
        for i, v in dir_nodes:
            rhs[i] = v
        T = solver(rhs)
        if s % snap_every == 0 or s == steps:
            times.append(s * dt); snaps.append(T.copy())
    return x, np.array(times), np.array(snaps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--q", default="0", help="source q(x)")
    ap.add_argument("--T0", default="sin(pi*x)", help="initial temperature T(x,0)")
    ap.add_argument("--L", type=float, default=1.0)
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--c", type=float, default=1.0)
    ap.add_argument("--k", type=float, default=1.0)
    ap.add_argument("--left", default="dirichlet:0")
    ap.add_argument("--right", default="dirichlet:0")
    ap.add_argument("--elements", type=int, default=50)
    ap.add_argument("--time", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    x, t, S = simulate(a.L, a.rho, a.c, a.k, parse_function(a.q), parse_function(a.T0), parse_bc(a.left),
                       parse_bc(a.right), a.elements, a.time, a.steps, a.theta)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cmap = plt.get_cmap("plasma")
    for i, (ti, Ti) in enumerate(zip(t, S)):
        ax.plot(x, Ti, color=cmap(i / max(1, len(t) - 1)), label=f"t={ti:.3g}")
    ax.set_xlabel("x"); ax.set_ylabel("T"); ax.legend(fontsize=7, ncol=2); ax.set_title("temperature evolution")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "heat1d.png"), dpi=120)
    with open(os.path.join(a.out, "heat1d.json"), "w") as f:
        json.dump(dict(x=x.tolist(), t=t.tolist(), T=S.tolist(), params=vars(a)), f)
    print(f"final max T = {S[-1].max():.6f}; saved heat1d.png / heat1d.json in {a.out}")


if __name__ == "__main__":
    main()
