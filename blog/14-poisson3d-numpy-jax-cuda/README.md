# 14 · NumPy vs Numba vs SciPy vs JAX (vs CuPy): a 3D Poisson problem at scale

**Source article:** [FerumLab, 28 Jun 2026](https://www.ferumlab.com/blog/poisson3d-numpy-jax-cuda)
**Status:** ⚠️ Partially tested. The NumPy, Numba, SciPy and JAX (CPU) backends were run and verified. The **CuPy (CUDA) backend is included but was not executed**, because the test machine has no GPU. The script skips it automatically when CuPy is missing.

## Problem
`−Δu = f` on the unit cube with u = 0 on all faces, and
`f = 3π² sin(πx) sin(πy) sin(πz) + 0.1x`, following the article's description: a sinusoidal term scaled by 3π² plus a small linear term.
There are N points per direction including the boundary, h = 1/(N−1), and a **7-point stencil**. The unknowns are the (N−2)³ interior values.

## Solver
Unpreconditioned **Conjugate Gradient** with relative residual tolerance 1e-8. Every backend runs the *same* algorithm and stops at the same criterion, so all of them report identical iteration counts. That makes the timings a like-for-like comparison.

| backend | how the Laplacian is applied |
|---|---|
| NumPy | matrix-free: `np.pad` plus six shifted slices |
| Numba | matrix-free triple loop, `@njit(parallel=True)`, whole CG compiled (warm-up excluded) |
| SciPy | **assembled** CSR matrix from Kronecker products, `scipy.sparse.linalg.cg` |
| JAX | matrix-free, whole CG inside `jax.lax.while_loop` under `jax.jit` (compile excluded), float64 |
| CuPy | matrix-free on the GPU (**untested**) |

## Run
```bash
pip install numpy scipy numba "jax[cpu]" matplotlib
python main.py                         # N = 32, 64, 128  (~1 min on 2 cores)
python main.py --sizes 256             # ~16.6M unknowns; several minutes, ~2 GB RAM
python main.py --backends jax numba    # subset
# On an NVIDIA machine additionally: pip install cupy-cuda12x
```

## Results (test run, 2-core cloud CPU, float64)
| grid | unknowns | CG its | NumPy | Numba | SciPy | JAX |
|---|---|---|---|---|---|---|
| 32³ | 27 000 | 82 | 0.018 s | 0.028 s | 0.047 s | **0.010 s** |
| 64³ | 238 328 | 172 | 0.418 s | 0.143 s | 0.395 s | **0.112 s** |
| 128³ | 2 000 376 | 353 | 8.74 s | **3.03 s** | 12.1 s | 3.07 s |

* **All backends agree** to ≤ 1.3e-13 (max difference of the solution vectors).
* Discretisation error for the pure-sine part (`u = sin sin sin`): 8.5e-4, 2.1e-4 and 5.1e-5. It falls 4× per halving of h, so it is **second order**.
* JAX and Numba are fastest and roughly tied at 128³, followed by NumPy and then SciPy. Timings vary by 10–40 % between runs on this shared machine. The article's CPU ranking was JAX < SciPy < Numba < NumPy. The article's 128³ times on a 16-core laptop were 36.9, 16.3, 11.9 and 3.5 s for NumPy, Numba, SciPy and JAX. The GPU result (CuPy 1.6 s at 128³ in the article) could not be checked here.
* CG iterations grow like N (82 → 172 → 353), as expected for κ ~ h⁻² without preconditioning.
