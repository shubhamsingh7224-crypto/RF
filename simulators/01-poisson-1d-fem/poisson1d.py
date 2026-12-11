"""1D Poisson equation solver (linear finite elements) - offline counterpart of
FerumLab's "Poisson's equation 1D online simulator" (independent implementation).

    -u''(x) = f(x)  on (0, L)
Boundary conditions at each end, either
    dirichlet:<value>   u = value
    neumann:<value>     du/dx = value   (outward derivative convention: the given value is u'(x) itself)

Example:
    python poisson1d.py --f "sin(pi*x) + x^2" --L 1 --left dirichlet:0 --right dirichlet:0 --elements 20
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
    """Parse a user expression in x (allows ^ for powers, pi, e, sin, exp, ...)."""
    e = sp.sympify(expr.replace("^", "**"), locals={"x": X, "pi": sp.pi, "e": sp.E})
    if e.free_symbols - {X}:
        raise ValueError(f"only the variable x is allowed, got {e.free_symbols}")
    return e, sp.lambdify(X, e, "numpy")


def parse_bc(s):
    kind, val = s.split(":")
    kind = kind.strip().lower()
    if kind not in ("dirichlet", "neumann"):
        raise ValueError("boundary type must be dirichlet or neumann")
    return kind, float(val)


def solve(f, L, left, right, n_el):
    if left[0] == "neumann" and right[0] == "neumann":
        raise ValueError("pure Neumann problem is singular (solution defined up to a constant)")
    x = np.linspace(0, L, n_el + 1)
    h = np.diff(x)
    gp, gw = np.polynomial.legendre.leggauss(3)
    main = np.zeros(n_el + 1); off = -1.0 / h
    main[:-1] += 1 / h; main[1:] += 1 / h
    F = np.zeros(n_el + 1)
    for e in range(n_el):
        xq = x[e] + (gp + 1) * h[e] / 2
        fq = np.broadcast_to(f(xq), xq.shape) * gw * h[e] / 2
        N0, N1 = (1 - gp) / 2, (1 + gp) / 2
        F[e] += fq @ N0; F[e + 1] += fq @ N1
    K = sps.diags([main, off, off], [0, -1, 1], format="lil")
    # natural (Neumann) terms from integration by parts: [u' v]_0^L
    if left[0] == "neumann":
        F[0] -= left[1]
    if right[0] == "neumann":
        F[-1] += right[1]
    for idx, bc in [(0, left), (n_el, right)]:
        if bc[0] == "dirichlet":
            F -= K[:, idx].toarray().ravel() * bc[1]
            K[idx, :] = 0; K[:, idx] = 0; K[idx, idx] = 1; F[idx] = bc[1]
    u = spla.spsolve(K.tocsr(), F)
    return x, u


def exact_solution(fexpr, L, left, right):
    """Symbolic solution: integrate twice, fit the two constants to the BCs."""
    c1, c2 = sp.symbols("c1 c2")
    s = sp.symbols("s")
    inner = sp.integrate(fexpr.subs(X, s), (s, 0, X))
    u = -sp.integrate(inner.subs(X, s), (s, 0, X)) + c1 * X + c2
    eqs = []
    for x0, (kind, val) in [(0, left), (L, right)]:
        eqs.append(sp.Eq((u if kind == "dirichlet" else sp.diff(u, X)).subs(X, x0), val))
    sol = sp.solve(eqs, [c1, c2], dict=True)[0]
    ue = sp.simplify(u.subs(sol))
    return ue, sp.lambdify(X, ue, "numpy")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--f", default="sin(pi*x) + x^2")
    ap.add_argument("--L", type=float, default=1.0)
    ap.add_argument("--left", default="dirichlet:0")
    ap.add_argument("--right", default="dirichlet:0")
    ap.add_argument("--elements", type=int, default=20)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    ap.add_argument("--no-exact", action="store_true", help="skip the symbolic reference solution")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fexpr, f = parse_function(args.f)
    left, right = parse_bc(args.left), parse_bc(args.right)
    x, u = solve(f, args.L, left, right, args.elements)
    result = {"f": str(fexpr), "L": args.L, "left": left, "right": right, "elements": args.elements,
              "x": x.tolist(), "u": u.tolist()}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(x, u, "o-", ms=3, label=f"FEM, {args.elements} elements")
    xf = np.linspace(0, args.L, 500)
    if not args.no_exact:
        ue_expr, ue = exact_solution(fexpr, args.L, left, right)
        err = float(np.abs(u - ue(x)).max())
        result.update(exact=str(ue_expr), max_nodal_error=err)
        ax[0].plot(xf, ue(xf), "k--", label="exact (SymPy)")
        print(f"exact solution: u(x) = {ue_expr}")
        print(f"max nodal error: {err:.3e}")
    ax[0].legend(); ax[0].set_title("u(x)")
    ax[1].plot(xf, np.broadcast_to(f(xf), xf.shape)); ax[1].set_title(f"f(x) = {fexpr}")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "poisson1d.png"), dpi=120)
    with open(os.path.join(args.out, "poisson1d.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"saved {os.path.join(args.out, 'poisson1d.png')} and poisson1d.json")


if __name__ == "__main__":
    main()
