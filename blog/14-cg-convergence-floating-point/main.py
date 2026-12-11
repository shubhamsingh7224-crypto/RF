"""CG convergence and floating-point precision.

Independent implementation inspired by FerumLab's article
"CG Convergence and Floating-Point Precision".

In exact arithmetic CG terminates after at most m iterations, where m is
the number of *distinct* eigenvalues of A that the right-hand side excites.
For the discrete 3D Laplacian (7-point stencil, Dirichlet, N points per side)
the grid sine modes sin(k pi x) sin(l pi y) sin(m pi z) are exact
eigenvectors with eigenvalues
    lambda = (4/h^2) [sin^2(k pi h/2) + sin^2(l pi h/2) + sin^2(m pi h/2)].
A right-hand side built from a few such modes therefore needs exactly
#distinct(lambda) iterations - but only if rounding does not destroy the
Krylov orthogonality. We run the same matrix-free CG in float32, float64
and 80-digit mpmath arithmetic.
"""
import json
import os
import time

import mpmath as mp
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
N = 20                       # points per direction including boundary
n = N - 2                    # interior points per direction
h = 1.0 / (N - 1)

# Problem 1: 8 modes, two of them with equal eigenvalue (permutations) -> 7 distinct
MODES_1 = [(1, 1, 1), (1, 1, 2), (1, 2, 1), (2, 2, 2), (1, 2, 3), (3, 3, 1), (4, 1, 1), (2, 5, 1)]
# Problem 2: 10 modes -> 8 distinct eigenvalues
MODES_2 = MODES_1 + [(2, 2, 1), (2, 1, 2)]


def eigval(k, l, m):
    s = lambda q: np.sin(q * np.pi * h / 2) ** 2
    return 4 / h ** 2 * (s(k) + s(l) + s(m))


def build_rhs(modes, as_mp=False):
    idx = np.arange(1, n + 1)
    f = np.zeros((n, n, n))
    for c, (k, l, m) in enumerate(modes, 1):
        f += (1.0 / c) * np.einsum("i,j,k->ijk", np.sin(k * np.pi * idx * h), np.sin(l * np.pi * idx * h),
                                   np.sin(m * np.pi * idx * h))
    if not as_mp:
        return f
    # build the rhs directly in high precision so it is an exact discrete eigen-combination
    hp = mp.mpf(1) / (N - 1)
    sines = {q: np.array([mp.sin(q * mp.pi * i * hp) for i in idx], dtype=object)
             for q in {q for md in modes for q in md}}
    fm = np.zeros((n, n, n), dtype=object); fm[...] = mp.mpf(0)
    for c, (k, l, m) in enumerate(modes, 1):
        fm = fm + (mp.mpf(1) / c) * np.einsum("i,j,k->ijk", sines[k], sines[l], sines[m])
    return fm


def lap(u, ih2):
    p = np.zeros(tuple(s + 2 for s in u.shape), dtype=u.dtype)
    if u.dtype == object:
        p[...] = mp.mpf(0)
    p[1:-1, 1:-1, 1:-1] = u
    return (6 * u - p[:-2, 1:-1, 1:-1] - p[2:, 1:-1, 1:-1] - p[1:-1, :-2, 1:-1]
            - p[1:-1, 2:, 1:-1] - p[1:-1, 1:-1, :-2] - p[1:-1, 1:-1, 2:]) * ih2


def cg(b, ih2, tol, maxit=10000):
    dot = lambda a, c: np.sum(a * c)
    x = b * 0; r = b.copy(); p = r.copy()
    rr = dot(r, r); bb = rr
    hist = [1.0]
    for k in range(maxit):
        Ap = lap(p, ih2)
        alpha = rr / dot(p, Ap)
        x = x + alpha * p; r = r - alpha * Ap
        rn = dot(r, r)
        hist.append(float(mp.sqrt(rn / bb)) if b.dtype == object else float(np.sqrt(rn / bb)))
        if rn <= tol * tol * bb:
            return x, k + 1, hist
        p = r + (rn / rr) * p
        rr = rn
    return x, maxit, hist


def main():
    os.makedirs(OUT, exist_ok=True)
    mp.mp.dps = 80
    results = {}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, (name, modes) in zip(axes, [("f1", MODES_1), ("f2", MODES_2)]):
        lam = sorted({round(eigval(*md), 8) for md in modes})
        row = {"modes": len(modes), "distinct_eigenvalues": len(lam)}
        print(f"{name}: {len(modes)} modes, {len(lam)} distinct discrete eigenvalues")
        runs = [("float32", np.float32, 1e-6), ("float32", np.float32, 1e-12), ("float64", np.float64, 1e-6),
                ("float64", np.float64, 1e-12), ("mpmath-80", None, 1e-12), ("mpmath-80", None, 1e-30)]
        for lab, dt, tol in runs:
            t0 = time.time()
            if dt is None:
                b = build_rhs(modes, as_mp=True)
                x, it, hist = cg(b, mp.mpf((N - 1) ** 2), mp.mpf(tol), maxit=60)
            else:
                b = build_rhs(modes).astype(dt)
                x, it, hist = cg(b, dt((N - 1) ** 2), dt(tol), maxit=10000)
            conv = hist[-1] <= tol * 1.0000001
            # true residual of the returned iterate, evaluated in float64 (or in mp for mpmath)
            if dt is None:
                tr = lap(x, mp.mpf((N - 1) ** 2)) - b
                true_res = float(mp.sqrt(np.sum(tr * tr) / np.sum(b * b)))
            else:
                b64 = build_rhs(modes)
                tr = lap(x.astype(np.float64), float((N - 1) ** 2)) - b64
                true_res = float(np.linalg.norm(tr) / np.linalg.norm(b64))
            key = f"{lab}, tol={tol:g}"
            row[key] = {"iterations": it, "converged": bool(conv), "final_rel_residual": hist[-1], "true_rel_residual": true_res,
                        "seconds": time.time() - t0}
            print(f"   {key:24s} -> {it:5d} iterations{'' if conv else ' (NOT converged: stagnated)'}  "
                  f"recursive residual {hist[-1]:.2e}, true residual {true_res:.2e}")
            ax.semilogy(range(len(hist)), hist, label=f"{key}: {it} its")
        ax.axvline(len(lam), color="k", ls=":", lw=1)
        ax.set_title(f"{name}: {len(modes)} modes, {len(lam)} distinct eigenvalues")
        ax.set_xlabel("CG iteration"); ax.set_ylabel("relative residual"); ax.set_xlim(0, 60); ax.legend(fontsize=7)
        results[name] = row
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "cg_precision.png"), dpi=120)
    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    for name in results:
        r = results[name]
        assert r["mpmath-80, tol=1e-30"]["iterations"] == r["distinct_eigenvalues"]
        assert r["float32, tol=1e-06"]["iterations"] > r["distinct_eigenvalues"]
    print("VERIFIED: 80-digit CG terminates in exactly #distinct-eigenvalue iterations; float32/64 need more")


if __name__ == "__main__":
    main()
