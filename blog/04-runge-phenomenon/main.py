"""Runge's phenomenon: equidistant vs Legendre-Gauss-Lobatto interpolation nodes.

Independent implementation inspired by FerumLab's article
"Why Are Interpolation Nodes Important? A Look at Runge's Phenomenon".
"""
import json
import os

import numpy as np
import sympy as sp

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def runge(x):
    return 1.0 / (1.0 + 25.0 * x ** 2)


def lgl_nodes(n):
    """n Legendre-Gauss-Lobatto nodes on [-1,1]: +-1 and the roots of P'_{n-1}."""
    if n == 2:
        return np.array([-1.0, 1.0])
    c = np.zeros(n); c[-1] = 1.0                   # P_{n-1} in Legendre basis
    inner = np.polynomial.legendre.Legendre(c).deriv().roots()
    return np.concatenate([[-1.0], np.sort(inner.real), [1.0]])


def chebyshev_nodes(n):
    """Chebyshev-Lobatto (extrema) nodes, a further comparison."""
    return -np.cos(np.pi * np.arange(n) / (n - 1))


def lagrange_eval(nodes, values, x):
    """Plain Lagrange form  p(x) = sum_j f_j prod_{m != j} (x - x_m)/(x_j - x_m)."""
    p = np.zeros_like(x)
    for j, xj in enumerate(nodes):
        lj = np.ones_like(x)
        for m, xm in enumerate(nodes):
            if m != j:
                lj *= (x - xm) / (xj - xm)
        p += values[j] * lj
    return p


def sympy_basis_check(nodes):
    """Build the Lagrange basis symbolically (as in the article) and check partition of unity."""
    X = sp.symbols("x")
    pts = [sp.nsimplify(v, rational=True) if abs(v) in (0, 1) else sp.Float(v, 30) for v in nodes]
    basis = []
    for j, xj in enumerate(pts):
        lj = sp.Integer(1)
        for m, xm in enumerate(pts):
            if m != j:
                lj *= (X - xm) / (xj - xm)
        basis.append(sp.expand(lj))
    return float(abs(sp.N(sum(basis) - 1, 25).subs(X, sp.Rational(1, 3))))


def main():
    os.makedirs(OUT, exist_ok=True)
    xf = np.linspace(-1, 1, 4001)
    fx = runge(xf)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    counts = [5, 9, 11, 21]
    fig, axes = plt.subplots(1, len(counts), figsize=(18, 4))
    table = []
    for ax, n in zip(axes, counts):
        row = {"nodes": n, "degree": n - 1}
        ax.plot(xf, fx, "k", lw=2, label="f(x)")
        for name, nd in [("equidistant", np.linspace(-1, 1, n)), ("LGL", lgl_nodes(n)),
                         ("Chebyshev", chebyshev_nodes(n))]:
            p = lagrange_eval(nd, runge(nd), xf)
            row[name] = float(np.abs(p - fx).max())
            if name != "Chebyshev":
                ax.plot(xf, p, label=f"{name} (max err {row[name]:.2g})")
                ax.plot(nd, runge(nd), "o", ms=4)
        ax.set_ylim(-1, 2); ax.set_title(f"{n} nodes"); ax.legend(fontsize=7)
        table.append(row)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "runge_interpolation.png"), dpi=120)
    # convergence study
    ns = np.arange(3, 42, 2)
    eq = [np.abs(lagrange_eval(np.linspace(-1, 1, n), runge(np.linspace(-1, 1, n)), xf) - fx).max() for n in ns]
    lg = [np.abs(lagrange_eval(lgl_nodes(n), runge(lgl_nodes(n)), xf) - fx).max() for n in ns]
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.semilogy(ns, eq, "o-", label="equidistant"); ax2.semilogy(ns, lg, "s-", label="LGL")
    ax2.set_xlabel("number of nodes"); ax2.set_ylabel("max |p - f|"); ax2.legend(); ax2.grid(True, which="both")
    fig2.tight_layout(); fig2.savefig(os.path.join(OUT, "runge_convergence.png"), dpi=120)
    pu = sympy_basis_check(lgl_nodes(9))
    print(f"{'nodes':>5s} {'equidistant':>12s} {'LGL':>10s} {'Chebyshev':>10s}")
    for r in table:
        print(f"{r['nodes']:5d} {r['equidistant']:12.4e} {r['LGL']:10.4e} {r['Chebyshev']:10.4e}")
    print(f"SymPy Lagrange basis partition-of-unity residual (9 LGL nodes): {pu:.1e}")
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump({"table": table, "convergence": {"n": ns.tolist(), "equidistant": eq, "LGL": lg},
                   "sympy_partition_of_unity_residual": pu}, f, indent=2)
    assert eq[-1] > eq[0] and lg[-1] < lg[0] / 100
    print("VERIFIED: equidistant error grows with n, LGL error decays")


if __name__ == "__main__":
    main()
