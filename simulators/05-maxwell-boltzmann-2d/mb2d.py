"""Maxwell-Boltzmann 2D gas simulator - offline counterpart of FerumLab's
"Maxwell-Boltzmann Gas 2D-Simulator" (independent implementation).

Hard disks in a unit box with elastic collisions. Starting from a non-equilibrium
velocity distribution (all speeds equal, or uniform random), the speed histogram
relaxes to the 2D Maxwell-Boltzmann law  f(v) = (v/T) exp(-v^2 / 2T),  T = <v^2>/2.
"""
import argparse
import json
import os
import time

import numpy as np
from scipy import stats

from gas2d import Gas2D, mb2d_cdf, mb2d_pdf, random_positions


def run(n=5000, r=0.002, dt=5e-4, steps=4000, mode="uniform", v0=1.0, seed=0, record_every=50):
    rng = np.random.default_rng(seed)
    pos = random_positions(n, r, 0, 1, 0, 1, rng)
    ang = rng.uniform(0, 2 * np.pi, n)
    speed = np.full(n, v0) if mode == "uniform" else rng.uniform(0, 2 * v0, n)
    vel = np.stack([speed * np.cos(ang), speed * np.sin(ang)], 1)
    vel -= vel.mean(0)                                  # zero total momentum
    gas = Gas2D(pos, vel, r)
    E0 = gas.energy()
    hist = []
    t0 = time.time()
    for s in range(steps + 1):
        if s % record_every == 0:
            sp = np.linalg.norm(gas.vel, axis=1)
            T = gas.temperature()
            hist.append(dict(step=s, T=T, ks=float(stats.kstest(sp, lambda v: mb2d_cdf(v, T)).statistic)))
        if s < steps:
            gas.step(dt)
    return gas, E0, hist, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--radius", type=float, default=0.002)
    ap.add_argument("--dt", type=float, default=5e-4)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--mode", choices=["uniform", "random"], default="uniform",
                    help="initial speeds: all equal to v0, or uniform in [0, 2 v0]")
    ap.add_argument("--v0", type=float, default=1.0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gas, E0, hist, secs = run(a.n, a.radius, a.dt, a.steps, a.mode, a.v0)
    sp = np.linalg.norm(gas.vel, axis=1); T = gas.temperature()
    ks = stats.kstest(sp, lambda v: mb2d_cdf(v, T))
    drift = abs(gas.energy() - E0) / E0
    print(f"N={a.n}, {a.steps} steps in {secs:.1f}s, {gas.collisions} collisions "
          f"({2 * gas.collisions / a.n:.1f} per particle)")
    print(f"T = <v^2>/2 = {T:.5f}; relative energy drift {drift:.1e}")
    print(f"KS test vs 2D Maxwell-Boltzmann: D = {ks.statistic:.4f}, p = {ks.pvalue:.3f} "
          f"(initial D = {hist[0]['ks']:.3f})")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].scatter(gas.pos[:, 0], gas.pos[:, 1], s=1, c=sp, cmap="coolwarm"); ax[0].set_aspect("equal")
    ax[0].set_title("particles (colour = speed)")
    vv = np.linspace(0, sp.max(), 300)
    ax[1].hist(sp, bins=60, density=True, alpha=0.6, label="simulation")
    ax[1].plot(vv, mb2d_pdf(vv, T), "k", lw=2, label=f"2D Maxwell-Boltzmann, T={T:.3f}")
    ax[1].set_xlabel("speed"); ax[1].legend(); ax[1].set_title("speed distribution")
    ax[2].plot([h["step"] for h in hist], [h["ks"] for h in hist]); ax[2].set_yscale("log")
    ax[2].set_xlabel("step"); ax[2].set_ylabel("KS distance to MB"); ax[2].set_title("relaxation")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "mb2d.png"), dpi=120)
    with open(os.path.join(a.out, "mb2d.json"), "w") as fh:
        json.dump(dict(params=vars(a), T=T, energy_drift=drift, ks_statistic=ks.statistic, ks_pvalue=ks.pvalue,
                       collisions=gas.collisions, seconds=secs, history=hist), fh, indent=2)


if __name__ == "__main__":
    main()
