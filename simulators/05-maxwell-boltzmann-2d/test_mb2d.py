"""Verification tests for the 2D hard-disk gas (python test_mb2d.py  or  pytest)."""
import numpy as np
from scipy import stats

from gas2d import Gas2D, mb2d_cdf, mb2d_pdf
from mb2d import run


def test_relaxes_to_maxwell_boltzmann_and_conserves_energy():
    gas, E0, hist, _ = run(n=3000, r=0.002, steps=3000)
    sp = np.linalg.norm(gas.vel, axis=1); T = gas.temperature()
    assert hist[0]["ks"] > 0.5                       # starts far from MB (all speeds equal)
    assert stats.kstest(sp, lambda v: mb2d_cdf(v, T)).statistic < 0.03
    assert abs(gas.energy() - E0) / E0 < 1e-12


def test_head_on_collision_swaps_velocities():
    pos = np.array([[0.5 - 0.0009, 0.5], [0.5 + 0.0009, 0.5]])
    vel = np.array([[1.0, 0.0], [-1.0, 0.0]])
    g = Gas2D(pos, vel, r=0.001)
    g.step(1e-6)
    assert np.allclose(g.vel, [[-1.0, 0.0], [1.0, 0.0]])


def test_wall_reflection():
    g = Gas2D(np.array([[0.0015, 0.5]]), np.array([[-1.0, 0.3]]), r=0.001)
    for _ in range(10):
        g.step(1e-4)
    assert g.vel[0, 0] > 0 and np.isclose(g.vel[0, 1], 0.3) and g.pos[0, 0] >= 0.001


def test_pdf_normalised():
    v = np.linspace(0, 20, 200001)
    assert abs(np.trapezoid(mb2d_pdf(v, 1.3), v) - 1) < 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"PASS {name}")
