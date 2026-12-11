"""Brachistochrone as a shortest-path (graph) problem.

Independent implementation inspired by FerumLab's article
"Brachistochrone as a Graph Problem".

Nodes: a regular grid below the start point A (top-left corner).
Edges: from each node to all nodes within a neighbour radius R (|di|,|dj| <= R),
       keeping only primitive directions gcd(di,dj)=1 (longer collinear moves
       are compositions of shorter ones).
Weight: travel time of a particle that has fallen from rest at A,
        dt = ds / v(h_mid),  v = sqrt(2 g h) + eps        ("midpoint", as in the article)
     or the exact constant-acceleration segment time       ("exact").
The fastest route is found with Dijkstra's algorithm; the article's
label-correcting queue search gives the same labels (checked below).
"""
import argparse
import heapq
import json
import math
import os
from collections import deque

import numpy as np
from scipy.optimize import brentq

G = 9.81
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def cycloid(xb, yb):
    th = brentq(lambda t: (t - np.sin(t)) / (1 - np.cos(t)) - xb / (-yb), 1e-4, 2 * np.pi - 1e-6)
    R = -yb / (1 - np.cos(th))
    t = np.linspace(0, th, 600)
    return R * (t - np.sin(t)), -R * (1 - np.cos(t)), th * np.sqrt(R / G), R


def offsets(R):
    return [(di, dj) for di in range(-R, R + 1) for dj in range(-R, R + 1)
            if (di, dj) != (0, 0) and math.gcd(abs(di), abs(dj)) == 1]


class Grid:
    def __init__(self, width, depth, nx, ny):
        self.nx, self.ny = nx, ny
        self.dx, self.dy = width / (nx - 1), depth / (ny - 1)
        self.depth = depth

    def xy(self, i, j):          # i: row (downwards), j: column
        return j * self.dx, -i * self.dy

    def edge_time(self, i0, j0, i1, j1, mode, eps=1e-6):
        ds = math.hypot((j1 - j0) * self.dx, (i1 - i0) * self.dy)
        h0, h1 = i0 * self.dy, i1 * self.dy
        if mode == "midpoint":
            return ds / (math.sqrt(2 * G * 0.5 * (h0 + h1)) + eps)
        v0, v1 = math.sqrt(2 * G * h0), math.sqrt(2 * G * h1)
        return 2 * ds / (v0 + v1) if v0 + v1 > 0 else math.inf


def dijkstra(grid, R, mode):
    T = np.full((grid.ny, grid.nx), np.inf)
    P = -np.ones((grid.ny, grid.nx, 2), dtype=int)
    T[0, 0] = 0.0
    pq = [(0.0, 0, 0)]
    offs = offsets(R)
    done = np.zeros_like(T, dtype=bool)
    while pq:
        t, i, j = heapq.heappop(pq)
        if done[i, j]:
            continue
        done[i, j] = True
        for di, dj in offs:
            a, b = i + di, j + dj
            if 0 <= a < grid.ny and 0 <= b < grid.nx and not done[a, b]:
                nt = t + grid.edge_time(i, j, a, b, mode)
                if nt < T[a, b]:
                    T[a, b] = nt; P[a, b] = (i, j)
                    heapq.heappush(pq, (nt, a, b))
    return T, P


def label_correcting(grid, R, mode):
    """The article's BFS-style queue: re-queue a node whenever its label improves."""
    T = np.full((grid.ny, grid.nx), np.inf)
    T[0, 0] = 0.0
    q, inq = deque([(0, 0)]), np.zeros_like(T, dtype=bool)
    offs = offsets(R)
    while q:
        i, j = q.popleft(); inq[i, j] = False
        for di, dj in offs:
            a, b = i + di, j + dj
            if 0 <= a < grid.ny and 0 <= b < grid.nx:
                nt = T[i, j] + grid.edge_time(i, j, a, b, mode)
                if nt < T[a, b] - 1e-15:
                    T[a, b] = nt
                    if not inq[a, b]:
                        q.append((a, b)); inq[a, b] = True
    return T


def backtrack(P, i, j):
    path = [(i, j)]
    while (i, j) != (0, 0):
        i, j = P[i, j]
        path.append((i, j))
    return path[::-1]


def polyline_time(xs, ys):
    t, v0 = 0.0, 0.0
    for k in range(len(xs) - 1):
        L = math.hypot(xs[k + 1] - xs[k], ys[k + 1] - ys[k])
        v1 = math.sqrt(max(v0 ** 2 + 2 * G * (ys[k] - ys[k + 1]), 0.0))
        t += 2 * L / (v0 + v1)
        v0 = v1
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=50, help="grid: (3N+1) x (N+1) nodes")
    ap.add_argument("--radii", type=int, nargs="+", default=[1, 2, 3, 6])
    ap.add_argument("--xb", type=float, default=3.0)
    ap.add_argument("--yb", type=float, default=-1.0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cx, cy, Tc, Rc = cycloid(args.xb, args.yb)
    depth = 1.05 * 2 * Rc if cy.min() < args.yb else -args.yb
    # choose depth so that B lies exactly on a grid row
    ny = args.N + 1
    rows_B = round(-args.yb / depth * (ny - 1))
    depth = -args.yb * (ny - 1) / rows_B
    grid = Grid(args.xb, depth, 3 * args.N + 1, ny)
    iB, jB = rows_B, grid.nx - 1
    print(f"grid {grid.nx} x {grid.ny}, depth {depth:.3f}; B at node ({iB},{jB}); cycloid time {Tc:.5f} s")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
    res = {"T_cycloid": Tc, "grid": [grid.nx, grid.ny], "runs": []}
    for mode, ax in zip(["midpoint", "exact"], axes):
        ax.plot(cx, cy, "k-", lw=2.5, label=f"cycloid T={Tc:.4f}")
        for R in args.radii:
            T, P = dijkstra(grid, R, mode)
            path = backtrack(P, iB, jB)
            xs = np.array([grid.xy(i, j)[0] for i, j in path]); ys = np.array([grid.xy(i, j)[1] for i, j in path])
            Tphys = polyline_time(xs, ys)
            dev = np.abs(np.interp(cx, xs, ys) - cy).max()
            res["runs"].append(dict(mode=mode, R=R, T_graph=float(T[iB, jB]), T_path_exact=Tphys, max_dev=float(dev)))
            print(f"{mode:8s} R={R}: graph time {T[iB, jB]:.5f}, exact time of path {Tphys:.5f} "
                  f"(+{100 * (Tphys / Tc - 1):.2f}% vs cycloid), max |y-y_cyc| {dev:.3f}")
            ax.plot(xs, ys, label=f"R={R}: T={Tphys:.4f}")
        ax.set_title(f"edge weight: {mode}"); ax.set_aspect("equal"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "graph_brachistochrone.png"), dpi=120)
    # cross-check Dijkstra against the label-correcting search on a smaller grid
    small = Grid(args.xb, depth, 31, 11)
    Td, _ = dijkstra(small, 2, "midpoint"); Tl = label_correcting(small, 2, "midpoint")
    same = float(np.nanmax(np.abs(Td - Tl)))
    print(f"Dijkstra vs label-correcting max label difference: {same:.1e}")
    res["dijkstra_vs_label_correcting"] = same
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    ex = [r for r in res["runs"] if r["mode"] == "exact"]
    assert same < 1e-12
    assert ex[-1]["T_path_exact"] < ex[0]["T_path_exact"] and ex[-1]["max_dev"] < ex[0]["max_dev"]
    print("VERIFIED: larger neighbour radius -> path closer to cycloid; both search algorithms agree")


if __name__ == "__main__":
    main()
