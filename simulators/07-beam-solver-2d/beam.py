"""Euler-Bernoulli beam solver (FEM) - offline counterpart of FerumLab's
"Interactive 2D Beam Solver" (independent implementation).

Sign conventions: x along the beam from 0 to L; forces and deflection v positive UPWARD;
moments and rotations positive COUNTER-CLOCKWISE; internal bending moment M positive when
sagging (EI v'' = M); shear Q = dM/dx.

Model (JSON):
{
  "L": 4.0, "E": 210e9, "I": 8e-6,
  "supports": [{"x": 0, "type": "pin"}, {"x": 4, "type": "pin"}],         # pin | rotation | fixed
  "loads": [
    {"type": "force",  "x": 2.0, "F": -1000},                           # point force
    {"type": "dist_force", "a": 0, "b": 4, "q": -500, "q_end": -500},    # linearly varying q(a)->q_end(b)
    {"type": "moment", "x": 1.0, "M": 200},                              # point moment
    {"type": "dist_moment", "a": 1, "b": 3, "m": 50}                     # distributed moment per length
  ]
}
"""
import argparse
import json
import os

import numpy as np


def hermite(s, le):
    """Cubic Hermite shape functions N and dN/dx at local coordinate s in [0,1]."""
    N = np.array([1 - 3 * s ** 2 + 2 * s ** 3, le * (s - 2 * s ** 2 + s ** 3), 3 * s ** 2 - 2 * s ** 3,
                  le * (-s ** 2 + s ** 3)])
    dN = np.array([(-6 * s + 6 * s ** 2) / le, 1 - 4 * s + 3 * s ** 2, (6 * s - 6 * s ** 2) / le, -2 * s + 3 * s ** 2])
    return N, dN


def k_elem(EI, le):
    c = EI / le ** 3
    return c * np.array([[12, 6 * le, -12, 6 * le], [6 * le, 4 * le ** 2, -6 * le, 2 * le ** 2],
                         [-12, -6 * le, 12, -6 * le], [6 * le, 2 * le ** 2, -6 * le, 4 * le ** 2]])


def q_at(load, x):
    a, b = load["a"], load["b"]
    qa = load["q"]; qb = load.get("q_end", qa)
    return qa + (qb - qa) * (x - a) / (b - a)


class Beam:
    def __init__(self, model, refine=20):
        self.L, self.E, self.I = float(model["L"]), float(model["E"]), float(model["I"])
        self.EI = self.E * self.I
        self.supports, self.loads = model["supports"], model.get("loads", [])
        pts = {0.0, self.L}
        for s in self.supports:
            pts.add(float(s["x"]))
        for ld in self.loads:
            pts.update([float(ld[k]) for k in ("x", "a", "b") if k in ld])
        for p in pts:
            if not 0 <= p <= self.L:
                raise ValueError(f"position {p} outside the beam [0, {self.L}]")
        key = sorted(pts)
        nodes = []
        for p, q in zip(key[:-1], key[1:]):
            nodes.extend(np.linspace(p, q, refine + 1)[:-1])
        nodes.append(key[-1])
        self.x = np.array(nodes)

    def node(self, x):
        i = int(np.argmin(abs(self.x - x)))
        assert abs(self.x[i] - x) < 1e-9
        return i

    def solve(self):
        n = len(self.x); K = np.zeros((2 * n, 2 * n)); F = np.zeros(2 * n)
        gp, gw = np.polynomial.legendre.leggauss(4)
        for e in range(n - 1):
            x0, x1 = self.x[e], self.x[e + 1]; le = x1 - x0
            d = np.arange(2 * e, 2 * e + 4)
            K[np.ix_(d, d)] += k_elem(self.EI, le)
            xm = 0.5 * (x0 + x1)
            for ld in self.loads:
                if ld["type"] in ("dist_force", "dist_moment") and ld["a"] - 1e-12 <= xm <= ld["b"] + 1e-12:
                    for g, w in zip(gp, gw):
                        s = (g + 1) / 2; N, dN = hermite(s, le)
                        xx = x0 + s * le
                        if ld["type"] == "dist_force":
                            F[d] += w * le / 2 * q_at(ld, xx) * N
                        else:
                            F[d] += w * le / 2 * ld["m"] * dN          # virtual work of m on rotation v'
        for ld in self.loads:
            if ld["type"] == "force":
                F[2 * self.node(ld["x"])] += ld["F"]
            elif ld["type"] == "moment":
                F[2 * self.node(ld["x"]) + 1] += ld["M"]
        fixed = set()
        for s in self.supports:
            i = self.node(s["x"])
            if s["type"] in ("pin", "fixed"):
                fixed.add(2 * i)
            if s["type"] in ("rotation", "fixed"):
                fixed.add(2 * i + 1)
            if s["type"] not in ("pin", "rotation", "fixed"):
                raise ValueError(f"unknown support type {s['type']}")
        fixed = sorted(fixed); free = [i for i in range(2 * n) if i not in fixed]
        Kf = K[np.ix_(free, free)]
        if np.linalg.matrix_rank(Kf) < len(free):
            raise ValueError("supports do not prevent rigid-body motion (mechanism) - add or change supports")
        u = np.zeros(2 * n); u[free] = np.linalg.solve(Kf, F[free])
        R = K @ u - F
        self.u, self.K, self.F = u, K, F
        self.reactions = []
        for s in self.supports:
            i = self.node(s["x"])
            r = {"x": s["x"], "type": s["type"]}
            if 2 * i in fixed:
                r["force"] = float(R[2 * i])
            if 2 * i + 1 in fixed:
                r["moment"] = float(R[2 * i + 1])
            self.reactions.append(r)
        return self

    # ---------------- post-processing -------------------------------------------------------
    def deflection(self, xs):
        out = np.empty_like(xs, dtype=float)
        for k, x in enumerate(xs):
            e = min(max(np.searchsorted(self.x, x, side="right") - 1, 0), len(self.x) - 2)
            le = self.x[e + 1] - self.x[e]; N, _ = hermite((x - self.x[e]) / le, le)
            out[k] = N @ self.u[2 * e:2 * e + 4]
        return out

    def _point_actions(self):
        """All concentrated actions (applied + reactions): list of (x, Fy, Mccw)."""
        acts = [(ld["x"], ld["F"], 0.0) for ld in self.loads if ld["type"] == "force"]
        acts += [(ld["x"], 0.0, ld["M"]) for ld in self.loads if ld["type"] == "moment"]
        acts += [(r["x"], r.get("force", 0.0), r.get("moment", 0.0)) for r in self.reactions]
        return acts

    def internal(self, xs, side=-1e-12):
        """Shear Q(x) and moment M(x) from equilibrium of the left free body [0, x)."""
        Q = np.zeros_like(xs, dtype=float); M = np.zeros_like(xs, dtype=float)
        gp, gw = np.polynomial.legendre.leggauss(4)
        for k, x in enumerate(xs):
            xc = x + side
            for xa, Fy, Mc in self._point_actions():
                if xa <= xc:
                    Q[k] += Fy; M[k] += Fy * (x - xa) - Mc
            for ld in self.loads:
                if ld["type"] not in ("dist_force", "dist_moment") or ld["a"] >= xc:
                    continue
                a, b = ld["a"], min(ld["b"], x)
                ss = a + (gp + 1) / 2 * (b - a); ww = gw * (b - a) / 2
                if ld["type"] == "dist_force":
                    qq = q_at(ld, ss)
                    Q[k] += np.sum(ww * qq); M[k] += np.sum(ww * qq * (x - ss))
                else:
                    M[k] -= ld["m"] * (b - a)
        return Q, M

    def report(self, npts=801):
        xs = np.linspace(0, self.L, npts)
        Q, M = self.internal(xs)
        v = self.deflection(xs)
        return dict(x=xs.tolist(), v=v.tolist(), Q=Q.tolist(), M=M.tolist(), reactions=self.reactions,
                    max_abs_v=float(np.abs(v).max()), max_abs_M=float(np.abs(M).max()), max_abs_Q=float(np.abs(Q).max()))


PRESETS = {
    "simply_supported_udl": {"L": 4, "E": 210e9, "I": 8e-6, "supports": [{"x": 0, "type": "pin"}, {"x": 4, "type": "pin"}],
                             "loads": [{"type": "dist_force", "a": 0, "b": 4, "q": -1000}]},
    "cantilever_tip_load": {"L": 2, "E": 210e9, "I": 8e-6, "supports": [{"x": 0, "type": "fixed"}],
                            "loads": [{"type": "force", "x": 2, "F": -1000}]},
    "mixed": {"L": 6, "E": 70e9, "I": 2e-5, "supports": [{"x": 0, "type": "fixed"}, {"x": 4, "type": "pin"}],
              "loads": [{"type": "dist_force", "a": 0, "b": 4, "q": -2000, "q_end": -500},
                        {"type": "force", "x": 6, "F": -1500}, {"type": "moment", "x": 2, "M": 800},
                        {"type": "dist_moment", "a": 4, "b": 6, "m": 100}]},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="JSON model file (see docstring)")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="mixed")
    ap.add_argument("--refine", type=int, default=20, help="sub-elements between key points")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model = json.load(open(a.model)) if a.model else PRESETS[a.preset]
    beam = Beam(model, a.refine).solve()
    rep = beam.report()
    print("reactions:")
    for r in rep["reactions"]:
        print("  ", r)
    print(f"max |v| = {rep['max_abs_v']:.4e}, max |M| = {rep['max_abs_M']:.4e}, max |Q| = {rep['max_abs_Q']:.4e}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for axx, key, lab in zip(ax, ["Q", "M", "v"], ["shear force Q", "bending moment M", "deflection v"]):
        axx.plot(rep["x"], rep[key]); axx.axhline(0, color="k", lw=0.5); axx.set_ylabel(lab); axx.grid(True)
        axx.fill_between(rep["x"], rep[key], alpha=0.2)
    for s in model["supports"]:
        ax[2].plot(s["x"], 0, "k^", ms=10)
    ax[2].set_xlabel("x"); fig.suptitle(f"beam: {a.model or a.preset}")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "beam.png"), dpi=120)
    with open(os.path.join(a.out, "beam.json"), "w") as fh:
        json.dump(dict(model=model, results=rep), fh)
    print(f"saved beam.png / beam.json in {a.out}")


if __name__ == "__main__":
    main()
