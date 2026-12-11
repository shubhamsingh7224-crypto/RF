"""3D Poisson benchmark: matrix-free Conjugate Gradient in NumPy, Numba, SciPy, JAX (and CuPy).

Independent implementation inspired by FerumLab's article
"NumPy vs JAX vs Cuda: Solving a 3D Poisson Problem at Scale".

-Lap u = f on the unit cube, u = 0 on the boundary, N points per direction
(including boundary), 7-point stencil, h = 1/(N-1).
f = 3 pi^2 sin(pi x) sin(pi y) sin(pi z) + 0.1 x
All backends run the same unpreconditioned CG to the same relative tolerance.
The CuPy backend is included for GPU machines; it is skipped where CuPy/CUDA
is unavailable (it was NOT executed in our test environment).
"""
import argparse
import json
import os
import time

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def rhs(N):
    x = np.linspace(0, 1, N)[1:-1]
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    f = 3 * np.pi ** 2 * np.sin(np.pi * X) * np.sin(np.pi * Y) * np.sin(np.pi * Z) + 0.1 * X
    return f, 1.0 / (N - 1)


# ---------------------------------------------------------------- NumPy
def lap_numpy(u, h):
    p = np.pad(u, 1)
    return (6 * u - p[:-2, 1:-1, 1:-1] - p[2:, 1:-1, 1:-1] - p[1:-1, :-2, 1:-1]
            - p[1:-1, 2:, 1:-1] - p[1:-1, 1:-1, :-2] - p[1:-1, 1:-1, 2:]) / h ** 2


def cg_generic(A, b, tol, maxit, dot=lambda a, c: float(np.vdot(a, c))):
    x = np.zeros_like(b); r = b.copy(); p = r.copy()
    rr = dot(r, r); bb = rr
    for k in range(maxit):
        Ap = A(p)
        alpha = rr / dot(p, Ap)
        x += alpha * p; r -= alpha * Ap
        rr_new = dot(r, r)
        if rr_new < tol ** 2 * bb:
            return x, k + 1
        p = r + (rr_new / rr) * p
        rr = rr_new
    return x, maxit


def solve_numpy(f, h, tol, maxit):
    return cg_generic(lambda v: lap_numpy(v, h), f, tol, maxit)


# ---------------------------------------------------------------- Numba
def solve_numba(f, h, tol, maxit):
    import numba as nb

    @nb.njit(parallel=True, cache=True)
    def lap(u, out, ih2):
        n0, n1, n2 = u.shape
        for i in nb.prange(n0):
            for j in range(n1):
                for k in range(n2):
                    s = 6.0 * u[i, j, k]
                    if i > 0: s -= u[i - 1, j, k]
                    if i < n0 - 1: s -= u[i + 1, j, k]
                    if j > 0: s -= u[i, j - 1, k]
                    if j < n1 - 1: s -= u[i, j + 1, k]
                    if k > 0: s -= u[i, j, k - 1]
                    if k < n2 - 1: s -= u[i, j, k + 1]
                    out[i, j, k] = s * ih2

    @nb.njit(parallel=True, cache=True)
    def cg(b, ih2, tol, maxit):
        x = np.zeros_like(b); r = b.copy(); p = r.copy(); Ap = np.empty_like(b)
        rr = np.sum(r * r); bb = rr
        for it in range(maxit):
            lap(p, Ap, ih2)
            alpha = rr / np.sum(p * Ap)
            x += alpha * p; r -= alpha * Ap
            rn = np.sum(r * r)
            if rn < tol * tol * bb:
                return x, it + 1
            p = r + (rn / rr) * p
            rr = rn
        return x, maxit

    cg(f, 1.0 / h ** 2, tol, 1)  # JIT warm-up (one iteration) excluded from timing
    t0 = time.perf_counter()
    x, it = cg(f, 1.0 / h ** 2, tol, maxit)
    return x, it, time.perf_counter() - t0


# ---------------------------------------------------------------- SciPy (assembled sparse matrix)
def solve_scipy(f, h, tol, maxit):
    import scipy.sparse as sps
    import scipy.sparse.linalg as spla
    n = f.shape[0]
    T = sps.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]) / h ** 2
    I = sps.identity(n)
    A = (sps.kron(sps.kron(T, I), I) + sps.kron(sps.kron(I, T), I) + sps.kron(sps.kron(I, I), T)).tocsr()
    it = [0]
    x, info = spla.cg(A, f.ravel(), rtol=tol, maxiter=maxit, callback=lambda _: it.__setitem__(0, it[0] + 1))
    return x.reshape(f.shape), it[0]


# ---------------------------------------------------------------- JAX (jit-compiled CG, CPU here)
def solve_jax(f, h, tol, maxit):
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)

    def lap(u):
        p = jnp.pad(u, 1)
        return (6 * u - p[:-2, 1:-1, 1:-1] - p[2:, 1:-1, 1:-1] - p[1:-1, :-2, 1:-1]
                - p[1:-1, 2:, 1:-1] - p[1:-1, 1:-1, :-2] - p[1:-1, 1:-1, 2:]) / h ** 2

    @jax.jit
    def cg(b):
        def cond(s):
            x, r, p, rr, k = s
            return (rr >= tol ** 2 * bb) & (k < maxit)

        def body(s):
            x, r, p, rr, k = s
            Ap = lap(p)
            alpha = rr / jnp.vdot(p, Ap)
            x = x + alpha * p; r = r - alpha * Ap
            rn = jnp.vdot(r, r)
            return x, r, r + (rn / rr) * p, rn, k + 1

        bb = jnp.vdot(b, b)
        x, r, p, rr, k = jax.lax.while_loop(cond, body, (jnp.zeros_like(b), b, b, bb, 0))
        return x, k

    fj = jnp.asarray(f)
    cg(fj)[0].block_until_ready()  # compile (excluded from timing)
    t0 = time.perf_counter()
    x, k = cg(fj)
    x.block_until_ready()
    return np.asarray(x), int(k), time.perf_counter() - t0


# ---------------------------------------------------------------- CuPy (GPU) -- untested here
def solve_cupy(f, h, tol, maxit):
    import cupy as cp
    fg = cp.asarray(f)

    def lap(u):
        p = cp.pad(u, 1)
        return (6 * u - p[:-2, 1:-1, 1:-1] - p[2:, 1:-1, 1:-1] - p[1:-1, :-2, 1:-1]
                - p[1:-1, 2:, 1:-1] - p[1:-1, 1:-1, :-2] - p[1:-1, 1:-1, 2:]) / h ** 2

    t0 = time.perf_counter()
    x, it = cg_generic(lap, fg, tol, maxit, dot=lambda a, c: float(cp.vdot(a, c)))
    cp.cuda.Stream.null.synchronize()
    return cp.asnumpy(x), it, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--backends", nargs="+", default=["numpy", "numba", "scipy", "jax", "cupy"])
    ap.add_argument("--tol", type=float, default=1e-8)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    table = []
    for N in args.sizes:
        f, h = rhs(N)
        row = {"N": N, "dofs_total": N ** 3, "unknowns": (N - 2) ** 3}
        ref = None
        for be in args.backends:
            try:
                if be in ("numba", "jax", "cupy"):
                    x, it, t = {"numba": solve_numba, "jax": solve_jax, "cupy": solve_cupy}[be](f, h, args.tol, 20000)
                else:
                    t0 = time.perf_counter()
                    x, it = {"numpy": solve_numpy, "scipy": solve_scipy}[be](f, h, args.tol, 20000)
                    t = time.perf_counter() - t0
            except Exception as e:  # e.g. CuPy / CUDA not available
                row[be] = {"status": f"skipped: {type(e).__name__}: {str(e)[:80]}"}
                print(f"N={N:4d} {be:6s} SKIPPED ({type(e).__name__})")
                continue
            if ref is None:
                ref = x
            diff = float(np.abs(x - ref).max())
            row[be] = {"seconds": t, "iterations": it, "max_diff_vs_first": diff}
            print(f"N={N:4d} {be:6s} {t:9.3f} s  {it:5d} CG its  max|x - x_ref| {diff:.1e}")
        # accuracy of the sine part: solve with the pure-sine rhs using the fastest CPU backend
        x = np.linspace(0, 1, N)[1:-1]
        X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
        s = np.sin(np.pi * X) * np.sin(np.pi * Y) * np.sin(np.pi * Z)
        us, _, _ = solve_jax(3 * np.pi ** 2 * s, h, 1e-12, 20000)
        row["sine_part_max_error"] = float(np.abs(us - s).max())
        print(f"N={N:4d} discretisation error for u = sin sin sin: {row['sine_part_max_error']:.2e}")
        table.append(row)
    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(table, fh, indent=2)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for be in args.backends:
        pts = [(r["unknowns"], r[be]["seconds"]) for r in table if "seconds" in r.get(be, {})]
        if pts:
            ax.loglog(*zip(*pts), "o-", label=be)
    ax.set_xlabel("unknowns"); ax.set_ylabel("CG solve time [s]"); ax.grid(True, which="both"); ax.legend()
    ax.set_title("3D Poisson, matrix-free CG (2-core CPU)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "timings.png"), dpi=120)
    errs = [r["sine_part_max_error"] for r in table]
    assert all(e2 < e1 for e1, e2 in zip(errs, errs[1:]))
    for r in table:
        for be in args.backends:
            if "max_diff_vs_first" in r.get(be, {}):
                assert r[be]["max_diff_vs_first"] < 1e-6
    print("VERIFIED: all executed backends agree; discretisation error decreases with N")


if __name__ == "__main__":
    main()
