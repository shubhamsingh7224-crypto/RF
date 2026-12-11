"""Equidistant vs Gauss-Lobatto nodes in a single high-order 1D finite element.

Independent implementation inspired by FerumLab's article
"Equidistant vs Lobatto Nodes in High-Order FEM for Poisson's Equation".

-u'' = f on (0,1), u(0)=u(1)=0, exact u = 1/(1+25(2x-1)^2) - 1/26
(the article's Runge-type solution shifted by its boundary value 1/26 so the
homogeneous Dirichlet conditions hold exactly).
"""
import json
import os

import numpy as np
import scipy.sparse.linalg as spla
import sympy as sp

from fem1d import errors, solve_poisson

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

X = sp.symbols("x")
U = 1 / (1 + 25 * (2 * X - 1) ** 2) - sp.Rational(1, 26)
u_ex = sp.lambdify(X, U, "numpy")
du_ex = sp.lambdify(X, sp.diff(U, X), "numpy")
f = sp.lambdify(X, -sp.diff(U, X, 2), "numpy")


def cg_iterations(K, F, rtol=1e-10):
    it = [0]
    def cb(_):
        it[0] += 1
    x, info = spla.cg(K, F, rtol=rtol, maxiter=10000, callback=cb)
    return it[0], info


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for p in range(2, 21):
        row = {"p": p}
        for kind in ["equidistant", "lobatto"]:
            # 80 Gauss points: the sharp source f (peak 200 at x=0.5) needs far more points than
            # the stiffness matrix (2p suffice). See `L2_article_quadrature` for the 3(p+1) rule.
            sol = solve_poisson(f, 1, p, kind=kind, n_gauss=80, return_system=True)
            sol_q = solve_poisson(f, 1, p, kind=kind, n_gauss=3 * (p + 1))
            K = sol["K"].toarray()
            ev = np.linalg.eigvalsh(K)
            iters, info = cg_iterations(sol["K"], sol["F"])
            l2, _ = errors(sol, u_ex, du_ex, nq=60)
            row[kind] = dict(L2=l2, L2_article_quadrature=errors(sol_q, u_ex, du_ex, nq=60)[0],
                             cond=ev[-1] / ev[0], cg_iters=iters, cg_info=info)
        rows.append(row)
        print(f"p={p:2d}  L2 equi={row['equidistant']['L2']:.3e} lob={row['lobatto']['L2']:.3e} | "
              f"cond equi={row['equidistant']['cond']:.3e} lob={row['lobatto']['cond']:.3e} | "
              f"CG its equi={row['equidistant']['cg_iters']:3d} lob={row['lobatto']['cg_iters']:3d} | "
              f"L2 with 3(p+1) GP={row['lobatto']['L2_article_quadrature']:.3e}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ps = [r["p"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].semilogy(ps, [r["lobatto"]["L2_article_quadrature"] for r in rows], "x--", c="gray",
                   label="3(p+1) Gauss pts for f")
    for kind, m in [("equidistant", "o-"), ("lobatto", "s-")]:
        ax[0].semilogy(ps, [r[kind]["L2"] for r in rows], m, label=kind)
        ax[1].semilogy(ps, [r[kind]["cond"] for r in rows], m, label=kind)
        ax[2].plot(ps, [r[kind]["cg_iters"] for r in rows], m, label=kind)
    for a, t in zip(ax, ["L2 error", "condition number of K", "CG iterations (rtol 1e-10)"]):
        a.set_xlabel("polynomial degree p"); a.set_title(t); a.legend(); a.grid(True, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "equi_vs_lobatto.png"), dpi=120)
    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(rows, fh, indent=2)
    r20 = rows[-1]
    assert r20["equidistant"]["cond"] > 100 * r20["lobatto"]["cond"]
    assert r20["lobatto"]["cg_iters"] < r20["equidistant"]["cg_iters"]
    assert abs(np.log10(r20["equidistant"]["L2"]) - np.log10(r20["lobatto"]["L2"])) < 1
    print("VERIFIED: similar accuracy, Lobatto far better conditioned and needs fewer CG iterations")


if __name__ == "__main__":
    main()
