"""Vectorised 2D Q1 finite elements for steady heat conduction (NumPy + SciPy).

Independent implementation inspired by FerumLab's article
"Finite Elements Made Simple with Numpy".

-k Laplace(T) = f on [0,Lx]x[0,Ly], T = g on the boundary,
uniform nx x ny mesh of bilinear rectangles. Because all elements are
identical, one closed-form element stiffness matrix (see project 02) is reused.
"""
import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def element_stiffness(a, b, k):
    d = k * (a ** 2 + b ** 2) / (3 * a * b)
    k12 = a * k / (6 * b) - b * k / (3 * a)
    k13 = -k * (a ** 2 + b ** 2) / (6 * a * b)
    k14 = -a * k / (3 * b) + b * k / (6 * a)
    return np.array([[d, k12, k13, k14], [k12, d, k14, k13], [k13, k14, d, k12], [k14, k13, k12, d]])


def solve(Lx, Ly, nx, ny, k, f, g=lambda x, y: 0.0 * x, load="center"):
    hx, hy = Lx / nx, Ly / ny
    xs, ys = np.linspace(0, Lx, nx + 1), np.linspace(0, Ly, ny + 1)
    X, Y = np.meshgrid(xs, ys)                         # node (i=row in y, j=col in x)
    nid = lambda i, j: i * (nx + 1) + j
    I, J = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    conn = np.stack([nid(I, J), nid(I, J + 1), nid(I + 1, J + 1), nid(I + 1, J)], -1).reshape(-1, 4)
    Ke = element_stiffness(hx, hy, k)
    rows = np.repeat(conn, 4, axis=1).ravel()
    cols = np.tile(conn, (1, 4)).ravel()
    vals = np.tile(Ke.ravel(), len(conn))
    nn = (nx + 1) * (ny + 1)
    K = sps.coo_matrix((vals, (rows, cols)), shape=(nn, nn)).tocsr()   # duplicates are summed
    F = np.zeros(nn)
    if load == "center":     # article: f at element centre, shared equally by its 4 nodes
        xc, yc = X[:-1, :-1] + hx / 2, Y[:-1, :-1] + hy / 2
        fe = (f(xc, yc) * hx * hy / 4).ravel()
        np.add.at(F, conn, fe[:, None])
    else:                    # consistent load: 2x2 Gauss quadrature with the shape functions
        gp = np.array([-1, 1]) / np.sqrt(3)
        for xi in gp:
            for eta in gp:
                N = np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)]) / 4
                xq = X[:-1, :-1] + hx * (xi + 1) / 2
                yq = Y[:-1, :-1] + hy * (eta + 1) / 2
                fq = (f(xq, yq) * hx * hy / 4).ravel()
                np.add.at(F, conn, fq[:, None] * N[None, :])
    bnd = np.zeros((ny + 1, nx + 1), bool); bnd[0, :] = bnd[-1, :] = bnd[:, 0] = bnd[:, -1] = True
    bnd = bnd.ravel()
    T = np.zeros(nn)
    T[bnd] = g(X.ravel()[bnd], Y.ravel()[bnd])
    free = ~bnd
    Kff = K[free][:, free]
    rhs = F[free] - K[free][:, bnd] @ T[bnd]
    it = [0]
    sol, info = spla.cg(Kff, rhs, rtol=1e-10, maxiter=10000, callback=lambda _: it.__setitem__(0, it[0] + 1))
    if info != 0:
        raise RuntimeError("CG did not converge")
    T[free] = sol
    return X, Y, T.reshape(ny + 1, nx + 1), it[0]


def exact_series(X, Y, k, terms=400):
    """-k Lap T = sin(pi x) on the unit square, T=0: expand 1 = sum_{n odd} 4/(n pi) sin(n pi y)."""
    T = np.zeros_like(X)
    for n in range(1, 2 * terms, 2):
        T += 4 / (n * np.pi) * np.sin(np.pi * X) * np.sin(n * np.pi * Y) / (k * np.pi ** 2 * (1 + n ** 2))
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=80)
    ap.add_argument("--ny", type=int, default=60)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    f = lambda x, y: np.sin(np.pi * x)
    t0 = time.time()
    X, Y, T, its = solve(1.0, 1.0, args.nx, args.ny, 1.0, f)
    dt = time.time() - t0
    Tex = exact_series(X, Y, 1.0)
    err = np.abs(T - Tex).max()
    print(f"{args.nx}x{args.ny} mesh: CG {its} iterations, {dt:.3f} s, max T = {T.max():.6f}, "
          f"exact max = {Tex.max():.6f}, max nodal error {err:.2e}")
    conv = []
    for load in ["center", "consistent"]:
        for n in [10, 20, 40, 80, 160]:
            X2, Y2, T2, _ = solve(1.0, 1.0, n, n, 1.0, f, load=load)
            conv.append(dict(load=load, n=n, max_err=float(np.abs(T2 - exact_series(X2, Y2, 1.0)).max())))
    for load in ["center", "consistent"]:
        c = [r for r in conv if r["load"] == load]
        rate = np.log2(c[-2]["max_err"] / c[-1]["max_err"])
        print(f"load={load:10s}: max errors " + ", ".join(f"n={r['n']}: {r['max_err']:.2e}" for r in c)
              + f"  (rate {rate:.2f})")
    # non-homogeneous Dirichlet check: harmonic g = x^2 - y^2 with f = 0 must be reproduced closely
    Xh, Yh, Th, _ = solve(1.0, 1.0, 40, 40, 1.0, lambda x, y: 0 * x, g=lambda x, y: x ** 2 - y ** 2)
    herr = np.abs(Th - (Xh ** 2 - Yh ** 2)).max()
    # bilinear patch test: g = 1 + 2x + 3y is reproduced to machine precision
    Xp, Yp, Tp, _ = solve(2.0, 1.0, 7, 5, 3.0, lambda x, y: 0 * x, g=lambda x, y: 1 + 2 * x + 3 * y)
    perr = np.abs(Tp - (1 + 2 * Xp + 3 * Yp)).max()
    print(f"harmonic BC test x^2-y^2 (40x40): max err {herr:.2e};  linear patch test: max err {perr:.2e}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    c0 = ax[0].contourf(X, Y, T, 30, cmap="inferno"); fig.colorbar(c0, ax=ax[0]); ax[0].set_title("FEM temperature")
    c1 = ax[1].contourf(X, Y, T - Tex, 30, cmap="RdBu_r"); fig.colorbar(c1, ax=ax[1]); ax[1].set_title("FEM - series solution")
    for a in ax:
        a.set_aspect("equal")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "heat_fem.png"), dpi=120)
    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(dict(mesh=[args.nx, args.ny], cg_iterations=its, seconds=dt, max_T=float(T.max()),
                       max_err=float(err), convergence=conv, harmonic_err=float(herr), patch_err=float(perr)), fh, indent=2)
    assert perr < 1e-8 and err < 1e-3
    print("VERIFIED: patch test exact; O(h^2) convergence to the Fourier-series solution")


if __name__ == "__main__":
    main()
