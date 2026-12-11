"""Verification tests for wave1d.py (python test_wave1d.py  or  pytest)."""
import numpy as np

from wave1d import simulate


def standing_wave_error(n_el, steps):
    # u = sin(pi x) cos(pi c t), c2 = 4 -> c = 2, Dirichlet both ends
    x, t, U, V, E = simulate(c2=4.0, u0=lambda x: np.sin(np.pi * x), n_el=n_el, t_end=1.0, steps=steps)
    return np.abs(U[-1] - np.sin(np.pi * x) * np.cos(2 * np.pi * t[-1])).max(), E


def test_standing_wave_second_order():
    e1, _ = standing_wave_error(50, 100)
    e2, _ = standing_wave_error(100, 200)
    assert e1 < 1e-2 and np.log2(e1 / e2) > 1.8


def test_energy_conservation():
    _, E = standing_wave_error(50, 100)
    assert np.abs(E - E[0]).max() / E[0] < 1e-10


def test_free_end_reflection_and_energy():
    # Neumann (free) end: energy still conserved; pulse returns after one round trip 2L/c
    x, t, U, V, E = simulate(u0=lambda x: np.exp(-400 * (x - 0.5) ** 2), left=("neumann", 0.0),
                             right=("neumann", 0.0), n_el=400, t_end=2.0, steps=1600)
    assert np.abs(E - E[0]).max() / E[0] < 1e-10
    assert np.abs(U[-1] - U[0]).max() < 0.1          # periodic with period 2L/c = 2


def test_static_load():
    # f = 2, c2 = 1, u(0)=u(1)=0 starting from the static solution x(1-x) stays at rest
    x, t, U, V, E = simulate(f=lambda x: 2 + 0 * x, u0=lambda x: x * (1 - x), n_el=40, t_end=1.0, steps=50)
    assert np.abs(U[-1] - x * (1 - x)).max() < 1e-10


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"PASS {name}")
