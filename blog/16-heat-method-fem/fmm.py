"""First-order Fast Marching Method for |grad T| = 1/v on a 2D Cartesian grid.

Pure Python + heapq, written for clarity (fine up to ~500x500 nodes).
Shared by blog project 08 and simulator S04 (each keeps a copy).

Arrays are indexed T[i, j] with i along y (rows) and j along x (columns).
Nodes with v <= 0 are obstacles (T = inf).
"""
import heapq
import math

import numpy as np

FAR, TRIAL, KNOWN = 0, 1, 2


def _solve_local(Ta, Tb, ha, hb, s):
    """Godunov upwind update with neighbour values Ta (x-dir) and Tb (y-dir), slowness s=1/v."""
    if Ta == math.inf and Tb == math.inf:
        return math.inf
    if Ta == math.inf:
        return Tb + hb * s
    if Tb == math.inf:
        return Ta + ha * s
    # solve ((T-Ta)/ha)^2 + ((T-Tb)/hb)^2 = s^2
    a = 1 / ha ** 2 + 1 / hb ** 2
    b = -2 * (Ta / ha ** 2 + Tb / hb ** 2)
    c = Ta ** 2 / ha ** 2 + Tb ** 2 / hb ** 2 - s ** 2
    disc = b * b - 4 * a * c
    if disc >= 0:
        T = (-b + math.sqrt(disc)) / (2 * a)
        if T >= max(Ta, Tb):
            return T
    return min(Ta + ha * s, Tb + hb * s)


def fast_marching(v, dx, dy, source_mask, source_values=None):
    ny, nx = v.shape
    T = np.full((ny, nx), math.inf)
    state = np.zeros((ny, nx), dtype=np.int8)
    heap = []
    src = np.argwhere(source_mask)
    for i, j in src:
        T[i, j] = 0.0 if source_values is None else source_values[i, j]
        state[i, j] = KNOWN
    blocked = v <= 0
    Tl = T.tolist()  # python lists are much faster to index in the inner loop
    st = state.tolist()
    vl = v.tolist()
    bl = blocked.tolist()

    def update(i, j):
        if bl[i][j] or st[i][j] == KNOWN:
            return
        tx = min(Tl[i][j - 1] if j > 0 and st[i][j - 1] == KNOWN else math.inf,
                 Tl[i][j + 1] if j < nx - 1 and st[i][j + 1] == KNOWN else math.inf)
        ty = min(Tl[i - 1][j] if i > 0 and st[i - 1][j] == KNOWN else math.inf,
                 Tl[i + 1][j] if i < ny - 1 and st[i + 1][j] == KNOWN else math.inf)
        t = _solve_local(tx, ty, dx, dy, 1.0 / vl[i][j])
        if t < Tl[i][j]:
            Tl[i][j] = t
            st[i][j] = TRIAL
            heapq.heappush(heap, (t, i, j))

    for i, j in src:
        for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if 0 <= a < ny and 0 <= b < nx:
                update(a, b)
    while heap:
        t, i, j = heapq.heappop(heap)
        if st[i][j] == KNOWN or t > Tl[i][j]:
            continue
        st[i][j] = KNOWN
        for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if 0 <= a < ny and 0 <= b < nx:
                update(a, b)
    return np.array(Tl)


def backtrack(T, x, y, start, stop_dist, step=None, max_steps=None):
    """Follow -grad T from `start` (physical coords) until within stop_dist of the source.

    Uses bilinear interpolation of a central-difference gradient and RK2 steps.
    """
    from scipy.interpolate import RegularGridInterpolator
    Tf = np.where(np.isfinite(T), T, np.nanmax(T[np.isfinite(T)]) * 2)
    gy, gx = np.gradient(Tf, y, x)
    ix = RegularGridInterpolator((y, x), gx, bounds_error=False, fill_value=None)
    iy = RegularGridInterpolator((y, x), gy, bounds_error=False, fill_value=None)
    h = step or 0.5 * min(x[1] - x[0], abs(y[1] - y[0]))

    def d(p):
        q = [[min(max(p[1], y[0]), y[-1]), min(max(p[0], x[0]), x[-1])]]
        g = np.array([ix(q)[0], iy(q)[0]])
        n = np.linalg.norm(g)
        return -g / n if n > 0 else g

    path = [np.array(start, float)]
    p = path[0]
    if max_steps is None:
        max_steps = int(20 * (x[-1] - x[0] + abs(y[-1] - y[0])) / h)
    for _ in range(max_steps):
        k1 = d(p)
        p = p + h * d(p + 0.5 * h * k1)
        path.append(p)
        if stop_dist(p):
            break
    return np.array(path)
