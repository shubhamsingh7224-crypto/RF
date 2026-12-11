"""Verification tests for eikonal2d.py (python test_eikonal2d.py  or  pytest)."""
import numpy as np

from eikonal2d import solve


def test_constant_speed_distance_first_order():
    errs = []
    for n in [51, 101, 201]:
        x, y, X, Y, s, v, src, T = solve(1, 1, n, n, "-(x-0.5)**2-(y-0.5)**2+1e-12", "1")
        errs.append(np.abs(T - np.hypot(X - 0.5, Y - 0.5)).max())
    assert errs[2] < errs[1] < errs[0] and errs[2] < 0.01


def test_speed_scaling():
    x, y, X, Y, s, v, src, T = solve(1, 1, 101, 101, "-(x-0.5)**2-(y-0.5)**2+1e-12", "2.5")
    x, y, X, Y, s, v, src, T1 = solve(1, 1, 101, 101, "-(x-0.5)**2-(y-0.5)**2+1e-12", "1")
    assert np.allclose(T, T1 / 2.5)


def test_line_source_is_exact():
    # plane wave from the left edge: T = x / v exactly (first-order scheme is exact for planar fronts)
    x, y, X, Y, s, v, src, T = solve(2, 1, 81, 41, "-x", "0.5")
    assert np.abs(T - X / 0.5).max() < 1e-12


def test_detour_around_wall():
    # wall x in [0.48,0.52], y in [0,0.7]; source (0.2,0.5) -> target (0.8,0.5); shortest path passes the wall tip
    x, y, X, Y, s, v, src, T = solve(1, 1, 301, 301, "-(x-0.2)**2-(y-0.5)**2+1e-12", "1 - RECT(0.48,0,0.52,0.7)")
    tip = (np.hypot(0.28, 0.2) + 0.04 + np.hypot(0.28, 0.2))   # around both corners of the 0.04-thick wall
    Tt = T[np.argmin(abs(y - 0.5)), np.argmin(abs(x - 0.8))]
    assert abs(Tt - tip) / tip < 0.02, (Tt, tip)
    assert not np.isfinite(T[np.argmin(abs(y - 0.3)), np.argmin(abs(x - 0.5))])     # inside the wall


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"PASS {name}")
