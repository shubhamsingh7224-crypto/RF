"""Shortest path vs fastest path: descent times on three tracks.

Independent re-implementation inspired by FerumLab's article
"When the shortest path is not the fastest" (Matter.js demo).
Instead of a JavaScript rigid-body engine we integrate Newton's equations
of motion along each track in Python and compare with closed-form results.

Tracks between A=(0,0) and B=(XB,YB):
  1. straight line (shortest path)
  2. circular arc with vertical tangent at A (steep start)
  3. cycloid (the brachistochrone, fastest path)
"""
import argparse
import json
import os

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

G = 9.81
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def cycloid_params(xb, yb):
    """Return (R, theta_B) of the cycloid x=R(t-sin t), y=-R(1-cos t) through B."""
    ratio = xb / (-yb)
    th = brentq(lambda t: (t - np.sin(t)) / (1 - np.cos(t)) - ratio, 1e-4, 2 * np.pi - 1e-6)
    return -yb / (1 - np.cos(th)), th


def make_tracks(xb, yb):
    """Each track: r(u), r'(u), r''(u) for u in [0, 1]."""
    tracks = {}
    # 1. straight line
    tracks["straight line"] = (
        lambda u: np.array([xb * u, yb * u]),
        lambda u: np.array([xb, yb]),
        lambda u: np.array([0.0, 0.0]),
    )
    # 2. circle centred at (Rc, 0): vertical tangent at A
    Rc = (xb ** 2 + yb ** 2) / (2 * xb)
    phiB = np.arctan2(yb, xb - Rc)  # angle of B seen from centre (A is at angle pi)
    phiB = phiB if phiB < 0 else phiB - 2 * np.pi
    # parametrise angle phi(u) = pi + u*(phiB + 2pi - pi) going downward (decreasing y)
    span = (phiB + 2 * np.pi) - np.pi
    tracks["circular arc"] = (
        lambda u: np.array([Rc + Rc * np.cos(np.pi + span * u), Rc * np.sin(np.pi + span * u)]),
        lambda u: span * np.array([-Rc * np.sin(np.pi + span * u), Rc * np.cos(np.pi + span * u)]),
        lambda u: span ** 2 * np.array([-Rc * np.cos(np.pi + span * u), -Rc * np.sin(np.pi + span * u)]),
    )
    # 3. cycloid
    R, th = cycloid_params(xb, yb)
    tracks["cycloid"] = (
        lambda u: np.array([R * (th * u - np.sin(th * u)), -2 * R * np.sin(th * u / 2) ** 2]),
        lambda u: th * np.array([2 * R * np.sin(th * u / 2) ** 2, -R * np.sin(th * u)]),
        lambda u: th ** 2 * np.array([R * np.sin(th * u), -R * np.cos(th * u)]),
    )
    return tracks


def simulate(track, g_eff=G, t_max=20.0):
    """Integrate the constrained equation of motion along a parametrised track.

    Lagrangian L = 1/2 |r'(u)|^2 udot^2 - g y(u)  =>
    uddot = -(g y'(u) + (r'.r'') udot^2) / |r'|^2
    The particle starts at rest at u=0; a tiny initial offset avoids the
    0/0 at a vertical start tangent.
    """
    r, dr, ddr = track

    def rhs(t, z):
        u, ud = z
        d1, d2 = dr(u), ddr(u)
        return [ud, -(g_eff * d1[1] + d1 @ d2 * ud ** 2) / (d1 @ d1)]

    hit = lambda t, z: z[0] - 1.0
    hit.terminal, hit.direction = True, 1
    u0 = 1e-9
    sol = solve_ivp(rhs, [0, t_max], [u0, 0.0], events=hit, rtol=1e-11, atol=1e-13,
                    max_step=1e-3, dense_output=True)
    return sol.t_events[0][0], sol


def time_by_quadrature(track, n=200000):
    """T = int |r'(u)| du / sqrt(-2 g y(u)) with u = s^2 substitution to remove the singularity."""
    r, dr, _ = track
    s = (np.arange(n) + 0.5) / n  # midpoint rule in s, u = s^2, du = 2 s ds
    u = s ** 2
    pts = np.array([r(ui) for ui in u])
    der = np.array([dr(ui) for ui in u])
    speed = np.sqrt(-2 * G * pts[:, 1])
    return np.sum(np.linalg.norm(der, axis=1) / speed * 2 * s) / n


def polyline_time(xs, ys, g_eff=G):
    """Exact time on a piecewise-linear track: each segment is uniform acceleration."""
    t, v0 = 0.0, 0.0
    for i in range(len(xs) - 1):
        L = np.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i])
        v1 = np.sqrt(max(v0 ** 2 + 2 * g_eff * (ys[i] - ys[i + 1]), 0.0))
        if v0 + v1 == 0:
            return np.inf
        t += 2 * L / (v0 + v1)
        v0 = v1
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xb", type=float, default=3.0)
    ap.add_argument("--yb", type=float, default=-1.5)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tracks = make_tracks(args.xb, args.yb)
    R, th = cycloid_params(args.xb, args.yb)
    T_cyc_exact = th * np.sqrt(R / G)
    res = {"A": [0, 0], "B": [args.xb, args.yb], "tracks": {}}
    print(f"A=(0,0)  B=({args.xb},{args.yb})")
    print(f"{'track':16s} {'length':>8s} {'T_ode[s]':>10s} {'T_quad[s]':>10s} {'T_roll[s]':>10s}")
    sols = {}
    for name, tr in tracks.items():
        T_ode, sol = simulate(tr)
        T_quad = time_by_quadrature(tr)
        T_roll, _ = simulate(tr, g_eff=G * 5 / 7)  # solid sphere rolling without slip
        uu = np.linspace(0, 1, 2001)
        P = np.array([tr[0](u) for u in uu])
        length = np.sum(np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1])))
        sols[name] = (sol, P, T_ode)
        res["tracks"][name] = dict(length=length, T_ode=T_ode, T_quadrature=T_quad, T_rolling_sphere=T_roll)
        print(f"{name:16s} {length:8.4f} {T_ode:10.5f} {T_quad:10.5f} {T_roll:10.5f}")
    res["cycloid_exact_T"] = T_cyc_exact
    print(f"analytic cycloid time  theta_B*sqrt(R/g) = {T_cyc_exact:.5f} s")
    # straight line analytic
    L = np.hypot(args.xb, args.yb)
    res["straight_exact_T"] = np.sqrt(2 * L ** 2 / (G * -args.yb))
    print(f"analytic straight-line time = {res['straight_exact_T']:.5f} s")

    # Piecewise linear approximation of the cycloid (what a Matter.js track of segments is)
    seg = {}
    for n in [2, 4, 8, 16, 32, 64, 128]:
        u = np.linspace(0, 1, n + 1)
        P = np.array([tracks["cycloid"][0](ui) for ui in u])
        seg[n] = polyline_time(P[:, 0], P[:, 1])
    res["cycloid_polyline_T"] = seg
    print("cycloid as n straight segments:", {k: round(v, 5) for k, v in seg.items()})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, (sol, P, T) in sols.items():
        ax[0].plot(P[:, 0], P[:, 1], label=f"{name}: T={T:.3f}s")
        tt = np.linspace(0, T, 300)
        u = sol.sol(tt)[0]
        ax[1].plot(tt, [tracks[name][0](min(x, 1))[0] for x in u], label=name)
    ax[0].plot([0, args.xb], [0, args.yb], "ko")
    ax[0].set_aspect("equal"); ax[0].legend(); ax[0].set_title("Tracks A -> B")
    ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("x(t)"); ax[1].legend(); ax[1].set_title("Horizontal progress")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "tracks_and_times.png"), dpi=120)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    # verification
    assert abs(res["tracks"]["cycloid"]["T_ode"] - T_cyc_exact) < 1e-5
    assert abs(res["tracks"]["straight line"]["T_ode"] - res["straight_exact_T"]) < 1e-5
    assert res["tracks"]["cycloid"]["T_ode"] < res["tracks"]["circular arc"]["T_ode"] < res["tracks"]["straight line"]["T_ode"]
    print("VERIFIED: ODE times match analytic values; cycloid < arc < straight line")


if __name__ == "__main__":
    main()
