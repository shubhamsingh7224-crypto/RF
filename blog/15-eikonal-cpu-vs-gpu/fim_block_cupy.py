"""Block Fast Iterative Method for the eikonal equation on an NVIDIA GPU (CuPy RawKernel).

STATUS: UNTESTED. Our test machine has no GPU/CUDA, so this file was written
but never executed. It mirrors `fim_block` in eikonal.cpp (8x8 blocks, shared
memory tile with a one-cell halo, a few local Jacobi sweeps, per-block
activity flags). Run on a CUDA machine with:  pip install cupy-cuda12x
                                               python fim_block_cupy.py 4096
"""
import sys
import time

import numpy as np

KERNEL = r"""
extern "C" __global__
void fim_block(float* T, const float* slow, const unsigned char* active, unsigned char* next,
               const unsigned char* fixedsrc, int n, int nb, float h, int inner, float eps)
{
    const int B = 8;
    int bi = blockIdx.y, bj = blockIdx.x;
    int bk = bi * nb + bj;
    if (!active[bk]) return;
    __shared__ float tile[B + 2][B + 2];
    __shared__ int changed;
    int li = threadIdx.y, lj = threadIdx.x;
    int i = bi * B + li, j = bj * B + lj;
    const float INF = __int_as_float(0x7f800000);
    // load tile + halo
    tile[li + 1][lj + 1] = (i < n && j < n) ? T[i * n + j] : INF;
    if (li == 0)     tile[0][lj + 1]     = (i > 0 && j < n) ? T[(i - 1) * n + j] : INF;
    if (li == B - 1) tile[B + 1][lj + 1] = (i + 1 < n && j < n) ? T[(i + 1) * n + j] : INF;
    if (lj == 0)     tile[li + 1][0]     = (j > 0 && i < n) ? T[i * n + j - 1] : INF;
    if (lj == B - 1) tile[li + 1][B + 1] = (j + 1 < n && i < n) ? T[i * n + j + 1] : INF;
    if (li == 0 && lj == 0) changed = 0;
    __syncthreads();
    for (int it = 0; it < inner; ++it) {
        float tnew = tile[li + 1][lj + 1];
        if (i < n && j < n && !fixedsrc[i * n + j]) {
            float a = fminf(tile[li + 1][lj], tile[li + 1][lj + 2]);
            float b = fminf(tile[li][lj + 1], tile[li + 2][lj + 1]);
            if (a > b) { float c = a; a = b; b = c; }
            float s = slow[i * n + j];
            float t = a + h * s;
            if (t > b) {
                float d = 2.f * h * h * s * s - (a - b) * (a - b);
                if (d >= 0.f) t = 0.5f * (a + b + sqrtf(d));
            }
            if (t < tnew - eps * t) { tnew = t; changed = 1; }
        }
        __syncthreads();
        tile[li + 1][lj + 1] = tnew;
        __syncthreads();
    }
    if (i < n && j < n) T[i * n + j] = tile[li + 1][lj + 1];
    if (li == 0 && lj == 0 && changed) {
        next[bk] = 1;
        if (bi > 0) next[bk - nb] = 1;
        if (bi < nb - 1) next[bk + nb] = 1;
        if (bj > 0) next[bk - 1] = 1;
        if (bj < nb - 1) next[bk + 1] = 1;
    }
}
"""


def solve(n, sources, inner=4, eps=0.0):
    import cupy as cp
    kern = cp.RawKernel(KERNEL, "fim_block")
    B, nb = 8, (n + 7) // 8
    h = np.float32(1.0 / (n - 1))
    T = cp.full((n, n), cp.inf, dtype=cp.float32)
    slow = cp.ones((n, n), dtype=cp.float32)
    fixed = cp.zeros((n, n), dtype=cp.uint8)
    active = cp.zeros((nb, nb), dtype=cp.uint8)
    for i, j in sources:
        T[i, j] = 0; fixed[i, j] = 1; active[i // B, j // B] = 1
    rounds = 0
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    while True:
        nxt = cp.zeros_like(active)
        kern((nb, nb), (B, B), (T, slow, active, nxt, fixed, np.int32(n), np.int32(nb), h, np.int32(inner),
                                np.float32(eps)))
        rounds += 1
        active = nxt
        if not bool(active.any()):
            break
    cp.cuda.Stream.null.synchronize()
    return cp.asnumpy(T), rounds, time.perf_counter() - t0


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    src = [(n // 4, n // 4), (3 * n // 4, 2 * n // 3)]
    T, rounds, secs = solve(n, src)
    h = 1.0 / (n - 1)
    I, J = np.mgrid[0:n, 0:n]
    ex = np.minimum(*[np.hypot((I - a) * h, (J - b) * h) for a, b in src])
    print(f"n={n}: {secs:.3f} s, {rounds} rounds, max err {np.abs(T - ex).max():.3e}")
