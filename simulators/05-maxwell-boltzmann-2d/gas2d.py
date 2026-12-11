"""Hard-disk gas in a 2D box: time-stepped elastic collisions with a cell list (Numba).

Shared by simulators S05 (Maxwell-Boltzmann) and S06 (two gases); each keeps a copy.
Reduced units: m = 1, k_B = 1, so in 2D  T = <v^2> / 2.
Optional partition wall at x = xw with an opening for y in [hole_lo, hole_hi].
"""
import numba as nb
import numpy as np


@nb.njit(cache=True)
def _step(pos, vel, r, W, H, dt, cell, ncx, ncy, head, nxt, xw, hole_lo, hole_hi, wall_closed):
    n = pos.shape[0]
    # 1) free flight + walls
    for i in range(n):
        x0 = pos[i, 0]
        pos[i, 0] += vel[i, 0] * dt
        pos[i, 1] += vel[i, 1] * dt
        if pos[i, 0] < r and vel[i, 0] < 0:
            vel[i, 0] = -vel[i, 0]; pos[i, 0] = 2 * r - pos[i, 0]
        elif pos[i, 0] > W - r and vel[i, 0] > 0:
            vel[i, 0] = -vel[i, 0]; pos[i, 0] = 2 * (W - r) - pos[i, 0]
        if pos[i, 1] < r and vel[i, 1] < 0:
            vel[i, 1] = -vel[i, 1]; pos[i, 1] = 2 * r - pos[i, 1]
        elif pos[i, 1] > H - r and vel[i, 1] > 0:
            vel[i, 1] = -vel[i, 1]; pos[i, 1] = 2 * (H - r) - pos[i, 1]
        if xw > 0:
            in_hole = (not wall_closed) and pos[i, 1] - r > hole_lo and pos[i, 1] + r < hole_hi
            if not in_hole:
                if x0 <= xw - r and pos[i, 0] > xw - r and vel[i, 0] > 0:
                    vel[i, 0] = -vel[i, 0]; pos[i, 0] = 2 * (xw - r) - pos[i, 0]
                elif x0 >= xw + r and pos[i, 0] < xw + r and vel[i, 0] < 0:
                    vel[i, 0] = -vel[i, 0]; pos[i, 0] = 2 * (xw + r) - pos[i, 0]
    # 2) cell list
    for c in range(ncx * ncy):
        head[c] = -1
    for i in range(n):
        cx = min(max(int(pos[i, 0] / cell), 0), ncx - 1)
        cy = min(max(int(pos[i, 1] / cell), 0), ncy - 1)
        c = cy * ncx + cx
        nxt[i] = head[c]; head[c] = i
    # 3) pair collisions (each pair once: own cell j>i, plus 4 of the 8 neighbour cells)
    d2min = (2 * r) * (2 * r)
    ncoll = 0
    for cy in range(ncy):
        for cx in range(ncx):
            i = head[cy * ncx + cx]
            while i != -1:
                for k in range(5):
                    if k == 0:
                        ox, oy = 0, 0
                    elif k == 1:
                        ox, oy = 1, 0
                    elif k == 2:
                        ox, oy = -1, 1
                    elif k == 3:
                        ox, oy = 0, 1
                    else:
                        ox, oy = 1, 1
                    qx, qy = cx + ox, cy + oy
                    if qx < 0 or qx >= ncx or qy >= ncy:
                        continue
                    j = head[qy * ncx + qx] if k > 0 else nxt[i]
                    while j != -1:
                        dx = pos[i, 0] - pos[j, 0]; dy = pos[i, 1] - pos[j, 1]
                        d2 = dx * dx + dy * dy
                        if d2 < d2min and d2 > 0:
                            dvx = vel[i, 0] - vel[j, 0]; dvy = vel[i, 1] - vel[j, 1]
                            dot = dvx * dx + dvy * dy
                            if dot < 0:            # approaching: elastic exchange along the normal
                                f = dot / d2
                                vel[i, 0] -= f * dx; vel[i, 1] -= f * dy
                                vel[j, 0] += f * dx; vel[j, 1] += f * dy
                                ncoll += 1
                        j = nxt[j]
                i = nxt[i]
    return ncoll


class Gas2D:
    def __init__(self, pos, vel, r, W=1.0, H=1.0, wall_x=0.0, hole=(0.0, 0.0)):
        self.pos = np.ascontiguousarray(pos, float); self.vel = np.ascontiguousarray(vel, float)
        self.r, self.W, self.H = r, W, H
        self.cell = max(2.0 * r, min(W, H) / 512)
        self.ncx, self.ncy = int(W / self.cell), int(H / self.cell)
        self.cell = max(W / self.ncx, H / self.ncy)
        self.head = np.empty(self.ncx * self.ncy, np.int64); self.nxt = np.empty(len(pos), np.int64)
        self.wall_x, self.hole, self.wall_closed = wall_x, hole, True
        self.collisions = 0

    def step(self, dt):
        self.collisions += _step(self.pos, self.vel, self.r, self.W, self.H, dt, self.cell, self.ncx, self.ncy,
                                 self.head, self.nxt, self.wall_x, self.hole[0], self.hole[1], self.wall_closed)

    def temperature(self, mask=None):
        v2 = np.sum(self.vel ** 2, axis=1)
        return 0.5 * (v2.mean() if mask is None else v2[mask].mean())

    def energy(self):
        return 0.5 * np.sum(self.vel ** 2)


def random_positions(n, r, x0, x1, y0, y1, rng, max_tries=200):
    """Non-overlapping random disk centres in a rectangle (simple rejection on a grid hash)."""
    pts = []
    cell = 2 * r
    grid = {}
    for _ in range(n):
        for _ in range(max_tries):
            p = (rng.uniform(x0 + r, x1 - r), rng.uniform(y0 + r, y1 - r))
            ci, cj = int(p[0] / cell), int(p[1] / cell)
            ok = True
            for a in range(ci - 1, ci + 2):
                for b in range(cj - 1, cj + 2):
                    for q in grid.get((a, b), ()):
                        if (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < 4 * r * r:
                            ok = False; break
            if ok:
                grid.setdefault((ci, cj), []).append(p); pts.append(p); break
        else:
            raise RuntimeError("could not place all particles; reduce N or radius")
    return np.array(pts)


def mb2d_pdf(v, T):
    """2D Maxwell-Boltzmann speed distribution (m = k_B = 1)."""
    return v / T * np.exp(-v ** 2 / (2 * T))


def mb2d_cdf(v, T):
    return 1 - np.exp(-v ** 2 / (2 * T))
