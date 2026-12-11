"""Closed-form stiffness matrix of a bilinear rectangle for 2D heat conduction.

Independent SymPy implementation inspired by FerumLab's article
"Symbolic Stiffness Matrix for 2D Heat Equation with Sympy".

Weak form of -div(k grad T) = f on one element [0,a]x[0,b]:
    K_ij = int_0^b int_0^a k * grad(N_i) . grad(N_j) dx dy
Node numbering (counter-clockwise): 1=(0,0), 2=(a,0), 3=(a,b), 4=(0,b).
"""
import json
import os

import numpy as np
import sympy as sp

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def derive():
    x, y = sp.symbols("x y", real=True)
    a, b, k = sp.symbols("a b k", positive=True)
    N = sp.Matrix([
        (1 - x / a) * (1 - y / b),
        (x / a) * (1 - y / b),
        (x / a) * (y / b),
        (1 - x / a) * (y / b),
    ])
    B = N.jacobian([x, y]).T              # 2 x 4 "B operator": rows d/dx, d/dy
    K = sp.integrate(sp.integrate(k * B.T * B, (x, 0, a)), (y, 0, b))
    K = sp.simplify(K)
    M = sp.simplify(sp.integrate(sp.integrate(N * N.T, (x, 0, a)), (y, 0, b)))  # bonus: mass matrix
    return (x, y, a, b, k), N, B, K, M


def gauss_numeric(a, b, k, order=2):
    """Numerical reference: tensor Gauss-Legendre on the same element."""
    gp, gw = np.polynomial.legendre.leggauss(order)
    K = np.zeros((4, 4))
    for xi, wx in zip(gp, gw):
        for eta, wy in zip(gp, gw):
            X, Y = a * (xi + 1) / 2, b * (eta + 1) / 2
            dN = np.array([
                [-(1 - Y / b) / a, -(1 - X / a) / b],
                [(1 - Y / b) / a, -(X / a) / b],
                [(Y / b) / a, (X / a) / b],
                [-(Y / b) / a, (1 - X / a) / b],
            ])
            K += k * dN @ dN.T * wx * wy * a * b / 4
    return K


def main():
    os.makedirs(OUT, exist_ok=True)
    (x, y, a, b, k), N, B, K, M = derive()
    print("Element stiffness matrix K =")
    sp.pprint(K)
    # Expected closed forms (as stated in the article)
    diag = k * (a ** 2 + b ** 2) / (3 * a * b)
    k12 = a * k / (6 * b) - b * k / (3 * a)
    k13 = -k * (a ** 2 + b ** 2) / (6 * a * b)
    k14 = -a * k / (3 * b) + b * k / (6 * a)
    checks = {
        "diag": sp.simplify(K[0, 0] - diag) == 0,
        "K12 (neighbours along x)": sp.simplify(K[0, 1] - k12) == 0,
        "K34": sp.simplify(K[2, 3] - k12) == 0,
        "K13 (opposite corners)": sp.simplify(K[0, 2] - k13) == 0,
        "K14 (neighbours along y)": sp.simplify(K[0, 3] - k14) == 0,
        "K23": sp.simplify(K[1, 2] - k14) == 0,
        "symmetric": sp.simplify(K - K.T) == sp.zeros(4, 4),
        "rows sum to zero (constant field has no flux)": all(sp.simplify(sum(K.row(i))) == 0 for i in range(4)),
    }
    for c, ok in checks.items():
        print(f"  {c:45s} {'OK' if ok else 'FAIL'}")
    # numeric cross-check with Gauss quadrature
    f = sp.lambdify((a, b, k), K, "numpy")
    rng = np.random.default_rng(0)
    max_err = 0.0
    for _ in range(5):
        av, bv, kv = rng.uniform(0.1, 3, 3)
        max_err = max(max_err, np.abs(np.array(f(av, bv, kv), float) - gauss_numeric(av, bv, kv)).max())
    print(f"max |K_sympy - K_gauss2x2| over 5 random elements: {max_err:.2e}")
    # eigenvalues of the square element (a=b=1,k=1)
    ev = np.linalg.eigvalsh(np.array(f(1.0, 1.0, 1.0), float))
    print("eigenvalues for a=b=k=1:", np.round(ev, 6))
    latex = sp.latex(K)
    with open(os.path.join(OUT, "stiffness_matrix.tex"), "w") as fh:
        fh.write(latex + "\n")
    with open(os.path.join(OUT, "mass_matrix.tex"), "w") as fh:
        fh.write(sp.latex(M) + "\n")
    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump({"checks": {c: bool(v) for c, v in checks.items()}, "max_err_vs_gauss": max_err,
                   "eigs_unit_square": ev.tolist(), "K_latex": latex}, fh, indent=2)
    assert all(checks.values()) and max_err < 1e-12
    print("VERIFIED: closed form matches article entries and 2x2 Gauss quadrature")


if __name__ == "__main__":
    main()
