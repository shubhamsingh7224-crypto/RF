"""Verification tests for topopt2d.py (python test_topopt2d.py  or  pytest)."""
import numpy as np

from topopt2d import TopOpt, q4_stiffness


def test_element_stiffness_properties():
    K, _ = q4_stiffness(1.0, 0.5, 0.3)
    ev = np.linalg.eigvalsh(K)
    assert np.allclose(K, K.T) and np.sum(np.abs(ev) < 1e-12) == 3      # exactly 3 rigid-body modes
    assert np.all(ev > -1e-12)


def test_patch_uniform_tension():
    # block 2 x 1 pulled at the right edge; left edge roller in x, one node pinned in y
    t = TopOpt(2.0, 1.0, 8, 4, E=1.0, nu=0.3, volfrac=1.0)
    t.add_support("0,:,0"); t.add_support("0,0,1")
    ny = 4
    for iy in range(ny + 1):
        w = 0.5 if iy in (0, ny) else 1.0                # consistent nodal loads of a uniform traction
        t.add_force(f"-1,{iy},{w * 1.0 / ny},0")
    u = t.fe(np.ones(t.nx * t.ny))
    U = u.reshape(-1, 2)
    xs = np.tile(np.linspace(0, 2, 9), 5); ys = np.repeat(np.linspace(0, 1, 5), 9)
    assert np.allclose(U[:, 0], 1.0 * xs, atol=1e-9)                  # eps_x = sigma/E = 1
    assert np.allclose(U[:, 1], -0.3 * ys, atol=1e-9)                 # eps_y = -nu sigma / E


def test_sensitivity_finite_difference():
    t = TopOpt(1.0, 0.5, 12, 6, volfrac=0.5)
    t.add_support("0,:,2"); t.add_force("-1,3,0,-1")
    rng = np.random.default_rng(0)
    x = rng.uniform(0.3, 0.9, t.nx * t.ny)
    c, dc, _ = t.compliance_and_sens(x)
    for e in [0, 17, 40, 71]:
        h = 1e-6; xp = x.copy(); xp[e] += h; xm = x.copy(); xm[e] -= h
        fd = (t.compliance_and_sens(xp)[0] - t.compliance_and_sens(xm)[0]) / (2 * h)
        assert abs(fd - dc[e]) < 1e-6 * np.abs(dc).max()     # FD round-off ~ eps*c/h


def test_optimisation_mbb_and_pcg_agrees_with_direct():
    res = {}
    for solver in ["direct", "1e-8"]:
        t = TopOpt(3.0, 1.0, 60, 20, volfrac=0.5, rmin=1.5, tol=solver)
        t.add_support("0,:,0"); t.add_support("-1,0,1"); t.add_force("0,-1,0,-1")
        t.optimise(maxiter=80, verbose=False)
        res[solver] = t
    t = res["direct"]
    assert abs(t.xphys.mean() - 0.5) < 1e-3
    assert t.hist[-1]["c"] < 0.5 * t.hist[0]["c"]
    assert abs(res["1e-8"].hist[-1]["c"] - t.hist[-1]["c"]) / t.hist[-1]["c"] < 1e-3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"PASS {name}")
