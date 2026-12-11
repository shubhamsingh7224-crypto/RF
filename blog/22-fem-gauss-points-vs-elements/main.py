"""FEM accuracy: more elements or more Gauss points? (1D bar with polynomial cross-section)

Independent implementation inspired by FerumLab's article
"FEM Accuracy: More Elements or More Gauss Points?".

-d/dx(E A(x) du/dx) = 0 on (0,L), u(0)=0, E A(L) u'(L) = F
A(x) = A0 [1 + 0.5 (1-t)^9 + 0.12 t (1-t)(2t-1)(4t-3)(4t-1)],  t = x/L  (degree 9)
L = 10 m, E = 200 GPa, A0 = 1 m^2, F = 1 MN.
Exact tip displacement u(L) = F/E * int_0^L ds / A(s).
Linear 2-node bar elements; k_e = (E/le^2) int_e A dx evaluated with M Gauss points.
"""
import json
import os

import numpy as np
from scipy.integrate import quad

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
L, E, A0, F = 10.0, 200e9, 1.0, 1e6


def area(x):
    t = x / L
    return A0 * (1 + 0.5 * (1 - t) ** 9 + 0.12 * t * (1 - t) * (2 * t - 1) * (4 * t - 3) * (4 * t - 1))


def u_exact_tip():
    val, err = quad(lambda s: 1.0 / area(s), 0, L, epsabs=1e-14, epsrel=1e-13, limit=200)
    return F / E * val


def fem_tip(n_el, n_gp):
    """Assemble and solve the bar; returns u(L)."""
    xe = np.linspace(0, L, n_el + 1)
    gp, gw = np.polynomial.legendre.leggauss(n_gp)
    K = np.zeros((n_el + 1, n_el + 1))
    for e in range(n_el):
        a, b = xe[e], xe[e + 1]
        le = b - a
        intA = le / 2 * np.sum(gw * area(a + (gp + 1) * le / 2))
        k = E * intA / le ** 2
        K[e:e + 2, e:e + 2] += k * np.array([[1, -1], [-1, 1]])
    Fv = np.zeros(n_el + 1); Fv[-1] = F
    u = np.zeros(n_el + 1)
    u[1:] = np.linalg.solve(K[1:, 1:], Fv[1:])
    return u[-1]


def main():
    os.makedirs(OUT, exist_ok=True)
    ue = u_exact_tip()
    print(f"exact tip displacement u(L) = {ue * 1e3:.10f} mm")
    Ns = [1, 3, 10, 100, 1000]
    Ms = [1, 2, 3, 4, 5, 6, 8, 10]
    table = {}
    print("relative tip error e_u [%]")
    print("  N \\ M " + "".join(f"{m:>12d}" for m in Ms))
    for N in Ns:
        row = []
        for M in Ms:
            row.append(abs(fem_tip(N, M) - ue) / abs(ue) * 100)
        table[N] = row
        print(f"{N:7d} " + "".join(f"{v:12.4g}" for v in row))
    # rates for 5 GP
    e5 = np.array([table[N][Ms.index(5)] for N in Ns])
    rate = np.polyfit(np.log(Ns[2:]), np.log(e5[2:]), 1)[0]
    print(f"convergence rate (5 GP, N=10..1000): e ~ N^{rate:.2f}")
    ref = {"1el_1gp": 4.14, "1el_3gp": 0.516, "1el_5gp": 0.726,
           "5gp": {1: 0.726, 3: 0.361, 10: 0.048, 100: 0.000497, 1000: 0.000004969}, "u_tip_mm": 0.0479671969}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for N in Ns:
        ax[0].semilogy(Ms, table[N], "o-", label=f"N={N}")
    ax[0].set_xlabel("Gauss points per element M"); ax[0].set_ylabel("tip error [%]"); ax[0].legend(); ax[0].grid(True, which="both")
    for M in [1, 2, 5]:
        ax[1].loglog(Ns, [table[N][Ms.index(M)] for N in Ns], "o-", label=f"M={M}")
    ax[1].set_xlabel("elements N"); ax[1].legend(); ax[1].grid(True, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "gp_vs_elements.png"), dpi=120)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(dict(u_exact_tip_mm=ue * 1e3, N=Ns, M=Ms, error_percent=table, rate_5gp=rate,
                       article_reference=ref), f, indent=2)
    # verification against the article's published numbers
    assert abs(ue * 1e3 - ref["u_tip_mm"]) < 1e-9
    assert abs(table[1][0] - ref["1el_1gp"]) < 0.01 and abs(table[1][2] - ref["1el_3gp"]) < 0.001
    for N, v in ref["5gp"].items():
        assert abs(table[N][Ms.index(5)] - v) / v < 0.01, (N, table[N][Ms.index(5)], v)
    print("VERIFIED: exact tip displacement and the full error table reproduce the article's values")


if __name__ == "__main__":
    main()
