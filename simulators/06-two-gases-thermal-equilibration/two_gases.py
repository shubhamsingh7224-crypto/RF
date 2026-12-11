"""Two gases thermal equilibration simulator - offline counterpart of FerumLab's
"Two Gases Thermal Equilibration Simulator" (independent implementation).

A 2D box split by a wall at x = left_fraction. The left gas starts at T_L, the right
at T_R (Maxwell-Boltzmann velocities). After `open_after` frames an opening of
relative height `hole_fraction` appears in the middle of the wall; particles mix
and both halves relax to
    T_eq = (N_L T_L + N_R T_R) / (N_L + N_R)      (energy conservation, m = k_B = 1)
"""
import argparse
import json
import os
import time

import numpy as np
from scipy import stats

from gas2d import Gas2D, mb2d_cdf, mb2d_pdf, random_positions


def run(n=6000, r=0.002, left_fraction=0.5, hole_fraction=0.2, T_left=2.0, T_right=0.5, open_after=200,
        dt=5e-4, steps=12000, seed=0, record_every=50):
    rng = np.random.default_rng(seed)
    xw = left_fraction
    nL = int(round(n * left_fraction)); nR = n - nL
    gap = 1.5 * r
    pL = random_positions(nL, r, 0, xw - gap, 0, 1, rng)
    pR = random_positions(nR, r, xw + gap, 1, 0, 1, rng)
    # Maxwell-Boltzmann velocities: each component ~ N(0, T)
    vL = rng.normal(0, np.sqrt(T_left), (nL, 2)); vL -= vL.mean(0); vL *= np.sqrt(T_left / (0.5 * np.mean(np.sum(vL ** 2, 1))))
    vR = rng.normal(0, np.sqrt(T_right), (nR, 2)); vR -= vR.mean(0); vR *= np.sqrt(T_right / (0.5 * np.mean(np.sum(vR ** 2, 1))))
    hole = (0.5 - hole_fraction / 2, 0.5 + hole_fraction / 2)
    gas = Gas2D(np.vstack([pL, pR]), np.vstack([vL, vR]), r, wall_x=xw, hole=hole)
    T_eq = (nL * T_left + nR * T_right) / n
    E0 = gas.energy()
    hist = []
    t0 = time.time()
    for s in range(steps + 1):
        if s == open_after:
            gas.wall_closed = False
        if s % record_every == 0:
            left = gas.pos[:, 0] < xw
            hist.append(dict(step=s, T_left=gas.temperature(left), T_right=gas.temperature(~left),
                             N_left=int(left.sum())))
        if s < steps:
            gas.step(dt)
    return gas, dict(T_eq=T_eq, E0=E0, nL=nL, nR=nR, xw=xw, seconds=time.time() - t0), hist


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--radius", type=float, default=0.002)
    ap.add_argument("--left-fraction", type=float, default=0.5)
    ap.add_argument("--hole-fraction", type=float, default=0.2)
    ap.add_argument("--T-left", type=float, default=2.0)
    ap.add_argument("--T-right", type=float, default=0.5)
    ap.add_argument("--open-after", type=int, default=200)
    ap.add_argument("--dt", type=float, default=5e-4)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gas, info, hist = run(a.n, a.radius, a.left_fraction, a.hole_fraction, a.T_left, a.T_right, a.open_after,
                          a.dt, a.steps)
    left = gas.pos[:, 0] < info["xw"]
    TL, TR, Tall = gas.temperature(left), gas.temperature(~left), gas.temperature()
    drift = abs(gas.energy() - info["E0"]) / info["E0"]
    sp = np.linalg.norm(gas.vel, axis=1)
    ks = stats.kstest(sp, lambda v: mb2d_cdf(v, Tall))
    print(f"N={a.n} ({info['nL']} left at T={a.T_left}, {info['nR']} right at T={a.T_right}); "
          f"{a.steps} steps in {info['seconds']:.1f}s")
    print(f"predicted T_eq = {info['T_eq']:.4f}; final T_left = {TL:.4f}, T_right = {TR:.4f}, overall {Tall:.4f}")
    print(f"relative energy drift {drift:.1e}; KS distance of all speeds to MB(T_eq): {ks.statistic:.4f}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    st = [h["step"] * a.dt for h in hist]
    ax[0].plot(st, [h["T_left"] for h in hist], "r", label="left")
    ax[0].plot(st, [h["T_right"] for h in hist], "b", label="right")
    ax[0].axhline(info["T_eq"], color="gray", lw=2, label="T_eq")
    ax[0].axvline(a.open_after * a.dt, color="k", ls=":", label="wall opens")
    ax[0].set_xlabel("time"); ax[0].set_ylabel("temperature"); ax[0].legend()
    vv = np.linspace(0, sp.max(), 300)
    ax[1].hist(sp, bins=60, density=True, alpha=0.6, label="final speeds")
    ax[1].plot(vv, mb2d_pdf(vv, info["T_eq"]), "k", lw=2, label="2D MB at T_eq"); ax[1].legend()
    ax[2].scatter(gas.pos[:, 0], gas.pos[:, 1], s=1, c=sp, cmap="coolwarm")
    ax[2].plot([info["xw"]] * 2, [0, 0.5 - a.hole_fraction / 2], "k", lw=2)
    ax[2].plot([info["xw"]] * 2, [0.5 + a.hole_fraction / 2, 1], "k", lw=2); ax[2].set_aspect("equal")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "two_gases.png"), dpi=120)
    with open(os.path.join(a.out, "two_gases.json"), "w") as fh:
        json.dump(dict(params=vars(a), T_eq=info["T_eq"], T_left=TL, T_right=TR, energy_drift=drift,
                       ks=ks.statistic, history=hist), fh, indent=2)


if __name__ == "__main__":
    main()
