"""Verification tests for two_gases.py (python test_two_gases.py  or  pytest)."""
import numpy as np

from two_gases import run


def test_closed_wall_keeps_gases_apart():
    gas, info, hist = run(n=2000, steps=3000, open_after=10 ** 9)
    assert all(h["N_left"] == info["nL"] for h in hist)
    assert abs(hist[-1]["T_left"] - 2.0) < 0.15 and abs(hist[-1]["T_right"] - 0.5) < 0.05


def test_equilibrates_to_weighted_mean_and_conserves_energy():
    gas, info, hist = run(n=3000, steps=60000, left_fraction=0.4, T_left=3.0, T_right=1.0, hole_fraction=0.3)
    left = gas.pos[:, 0] < info["xw"]
    T_eq = (1200 * 3.0 + 1800 * 1.0) / 3000
    assert abs(info["T_eq"] - T_eq) < 1e-12
    assert abs(gas.temperature(left) - T_eq) / T_eq < 0.05
    assert abs(gas.temperature(~left) - T_eq) / T_eq < 0.05
    assert abs(gas.energy() - info["E0"]) / info["E0"] < 1e-12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"PASS {name}")
