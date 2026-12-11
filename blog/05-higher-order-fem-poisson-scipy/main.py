"""Higher-order finite elements for the 1D Poisson equation (NumPy/SciPy/SymPy).

Independent implementation inspired by FerumLab's article
"Higher-Order Finite Elements for the Poisson Equation with SciPy".

Problem:  -u'' = f on (0,1), u(0)=u(1)=0,
          u(x) = sin(2 pi x) + 0.2 sin(20 pi x),
          f(x) = pi^2 (4 sin(2 pi x) + 80 sin(20 pi x)).
"""
import json
import os

import numpy as np
import sympy as sp

from fem1d import errors, evaluate, lagrange_basis, solve_poisson

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
u_ex = lambda x: np.sin(2 * np.pi * x) + 0.2 * np.sin(20 * np.pi * x)
du_ex = lambda x: 2 * np.pi * np.cos(2 * np.pi * x) + 4 * np.pi * np.cos(20 * np.pi * x)
f = lambda x: np.pi ** 2 * (4 * np.sin(2 * np.pi * x) + 80 * np.sin(20 * np.pi * x))


def sympy_shape_functions(p):
    """Symbolic Lagrange shape functions on [-1,1] with equidistant nodes (as in the article)."""
    s = sp.symbols("s")
    nodes = [sp.Rational(-1) + sp.Rational(2 * i, p) for i in range(p + 1)]
    Ns = []
    for j in range(p + 1):
        e = sp.Integer(1)
        for m in range(p + 1):
            if m != j:
                e *= (s - nodes[m]) / (nodes[j] - nodes[m])
        Ns.append(sp.expand(e))
    return s, Ns


def main():
    os.makedirs(OUT, exist_ok=True)
    # 1) verify numeric basis against SymPy-derived basis
    s, Ns = sympy_shape_functions(4)
    pts = np.linspace(-1, 1, 7)
    Nsym = np.array([[float(N.subs(s, v)) for v in pts] for N in Ns])
    dNsym = np.array([[float(sp.diff(N, s).subs(s, v)) for v in pts] for N in Ns])
    Nnum, dNnum = lagrange_basis(np.linspace(-1, 1, 5), pts)
    basis_err = max(np.abs(Nsym - Nnum).max(), np.abs(dNsym - dNnum).max())
    print(f"SymPy vs numeric shape functions (p=4): max diff {basis_err:.1e}")
    # verify -u'' = f symbolically
    X = sp.symbols("x")
    uS = sp.sin(2 * sp.pi * X) + sp.Rational(1, 5) * sp.sin(20 * sp.pi * X)
    fS = sp.pi ** 2 * (4 * sp.sin(2 * sp.pi * X) + 80 * sp.sin(20 * sp.pi * X))
    assert sp.simplify(-sp.diff(uS, X, 2) - fS) == 0

    # 2) the article's example: 3 quadratic elements
    sol = solve_poisson(f, 3, 2)
    xx = np.linspace(0, 1, 1000)
    uh = evaluate(sol, xx)
    print(f"3 elements, p=2: mean |err| = {np.abs(uh - u_ex(xx)).mean():.3e}, max |err| = {np.abs(uh - u_ex(xx)).max():.3e}")

    # 3) convergence study: h-refinement for p = 1..5
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    study = {}
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for p in range(1, 6):
        hs, eL2, eH1 = [], [], []
        for ne in [4, 8, 16, 32, 64, 128]:
            so = solve_poisson(f, ne, p)
            a, b = errors(so, u_ex, du_ex)
            hs.append(1 / ne); eL2.append(a); eH1.append(b)
        rate = np.polyfit(np.log(hs[-3:]), np.log(eL2[-3:]), 1)[0]
        rate_h1 = np.polyfit(np.log(hs[-3:]), np.log(eH1[-3:]), 1)[0]
        study[p] = dict(h=hs, L2=eL2, H1=eH1, L2_rate=rate, H1_rate=rate_h1)
        ax[1].loglog(hs, eL2, "o-", label=f"p={p}, rate {rate:.2f}")
        print(f"p={p}: L2 errors {['%.2e' % e for e in eL2]}  observed rate {rate:.2f} (theory {p + 1}),"
              f" H1 rate {rate_h1:.2f} (theory {p})")
    # 4) same number of DOFs, different p (p-refinement efficiency)
    dof_study = []
    for p, ne in [(1, 120), (2, 60), (3, 40), (4, 30), (6, 20), (8, 15), (12, 10)]:
        so = solve_poisson(f, ne, p)
        dof_study.append(dict(p=p, n_el=ne, dofs=ne * p - 1, L2=errors(so, u_ex, du_ex)[0]))
    print("Fixed 119 interior DOFs:", [(d["p"], f"{d['L2']:.2e}") for d in dof_study])
    ax[0].plot(xx, u_ex(xx), "k", lw=2, label="exact")
    for ne, p in [(3, 2), (10, 2), (10, 4)]:
        ax[0].plot(xx, evaluate(solve_poisson(f, ne, p), xx), label=f"{ne} el, p={p}")
    ax[0].legend(); ax[0].set_title("solutions")
    ax[1].set_xlabel("h"); ax[1].set_ylabel("L2 error"); ax[1].legend(); ax[1].grid(True, which="both")
    ax[1].set_title("h-convergence")
    ax[2].semilogy([d["p"] for d in dof_study], [d["L2"] for d in dof_study], "o-")
    ax[2].set_xlabel("p (119 interior DOFs)"); ax[2].set_ylabel("L2 error"); ax[2].grid(True, which="both")
    ax[2].set_title("same DOFs, higher order")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "convergence.png"), dpi=120)
    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump({"basis_err": basis_err, "h_study": study, "fixed_dof_study": dof_study}, fh, indent=2)
    for p in range(1, 6):
        assert abs(study[p]["L2_rate"] - (p + 1)) < 0.3, p
    print("VERIFIED: optimal L2 convergence rates p+1 for p=1..5")


if __name__ == "__main__":
    main()
