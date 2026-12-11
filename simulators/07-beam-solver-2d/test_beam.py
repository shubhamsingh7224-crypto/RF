"""Verification of beam.py against textbook formulas (python test_beam.py  or  pytest)."""
import numpy as np

from beam import Beam

EI_ = dict(E=1.0, I=1.0)


def solve(L, supports, loads, refine=10):
    return Beam(dict(L=L, supports=supports, loads=loads, **EI_), refine).solve()


def test_simply_supported_udl():
    L, q = 4.0, -3.0
    b = solve(L, [{"x": 0, "type": "pin"}, {"x": L, "type": "pin"}], [{"type": "dist_force", "a": 0, "b": L, "q": q}])
    assert np.isclose(b.deflection(np.array([L / 2]))[0], 5 * q * L ** 4 / 384)
    Q, M = b.internal(np.array([L / 2]))
    assert np.isclose(M[0], -q * L ** 2 / 8)               # q<0 (downward) -> sagging M = |q| L^2/8 > 0
    assert np.allclose([r["force"] for r in b.reactions], [-q * L / 2] * 2)


def test_cantilever_tip_force_and_moment():
    L, P, M0 = 2.0, -5.0, 3.0
    b = solve(L, [{"x": 0, "type": "fixed"}], [{"type": "force", "x": L, "F": P}])
    assert np.isclose(b.deflection(np.array([L]))[0], P * L ** 3 / 3)
    assert np.isclose(b.reactions[0]["force"], -P) and np.isclose(b.reactions[0]["moment"], -P * L)
    Q, M = b.internal(np.array([0.5]))
    assert np.isclose(M[0], P * (L - 0.5)) and np.isclose(Q[0], -P)
    b2 = solve(L, [{"x": 0, "type": "fixed"}], [{"type": "moment", "x": L, "M": M0}])
    assert np.isclose(b2.deflection(np.array([L]))[0], M0 * L ** 2 / 2)
    assert np.allclose(b2.internal(np.array([0.3, 1.7]))[1], M0)


def test_propped_cantilever_udl_reactions():
    L, q = 3.0, -2.0
    b = solve(L, [{"x": 0, "type": "fixed"}, {"x": L, "type": "pin"}], [{"type": "dist_force", "a": 0, "b": L, "q": q}])
    assert np.isclose(b.reactions[0]["force"], -5 * q * L / 8) and np.isclose(b.reactions[1]["force"], -3 * q * L / 8)
    assert np.isclose(b.reactions[0]["moment"], -q * L ** 2 / 8)   # wall moment (ccw) = |q|L^2/8 for q<0


def test_two_span_continuous_beam():
    l, q = 2.0, -1.0
    b = solve(2 * l, [{"x": 0, "type": "pin"}, {"x": l, "type": "pin"}, {"x": 2 * l, "type": "pin"}],
              [{"type": "dist_force", "a": 0, "b": 2 * l, "q": q}])
    R = [r["force"] for r in b.reactions]
    assert np.allclose(R, [-3 * q * l / 8, -10 * q * l / 8, -3 * q * l / 8])


def test_triangular_load_and_equilibrium():
    L = 5.0
    b = solve(L, [{"x": 0, "type": "pin"}, {"x": L, "type": "pin"}],
              [{"type": "dist_force", "a": 0, "b": L, "q": 0.0, "q_end": -6.0}])
    R = [r["force"] for r in b.reactions]
    assert np.allclose(R, [6 * L / 6, 6 * L / 3])              # W/3 and 2W/3 with W = 6L/2
    # moment from equilibrium equals EI v'' computed from FE curvature (check at an interior point)
    x = np.array([2.13]); h = 1e-3                             # interior point of an element
    v = b.deflection(np.array([x[0] - h, x[0], x[0] + h]))
    assert np.isclose((v[0] - 2 * v[1] + v[2]) / h ** 2, b.internal(x)[1][0], rtol=2e-3)


def test_distributed_moment_and_global_equilibrium():
    L = 4.0
    loads = [{"type": "dist_moment", "a": 1, "b": 3, "m": 2.0}, {"type": "force", "x": 3.5, "F": -1.0}]
    b = solve(L, [{"x": 0, "type": "pin"}, {"x": L, "type": "pin"}], loads)
    R = {r["x"]: r["force"] for r in b.reactions}
    # sum of forces and moments about x=0 (ccw positive): R_L*L - 1*3.5 + m*(b-a) = 0
    assert np.isclose(R[0] + R[L] - 1.0, 0)
    assert np.isclose(R[L] * L - 3.5 + 2.0 * 2.0, 0)
    Q, M = b.internal(np.array([L - 1e-9]))
    assert abs(M[0]) < 1e-8                                   # moment vanishes at the free pinned end


def test_mechanism_detected():
    try:
        solve(2.0, [{"x": 1, "type": "pin"}], [{"type": "force", "x": 2, "F": -1}])
    except ValueError:
        return
    raise AssertionError("single pin support should be rejected")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"PASS {name}")
