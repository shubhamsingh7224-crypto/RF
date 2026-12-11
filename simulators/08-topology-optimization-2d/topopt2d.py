"""2D topology optimisation (SIMP + Optimality Criteria) - offline counterpart of FerumLab's
"Interactive 2D Topology Optimization Tool" (independent implementation).

Minimise compliance c = F^T u subject to K(x) u = F and mean(x) = volfrac, 0 <= x <= 1,
E(x) = Emin + x^p (E0 - Emin)   (SIMP),   density filter with radius rmin (in elements),
Optimality-Criteria update with bisection on the Lagrange multiplier.
Bilinear Q4 plane-stress elements on an nx x ny grid over a W x H domain.

Boundary conditions use node indices (ix in 0..nx, iy in 0..ny, iy = 0 at the bottom):
  --support "ix,iy,d"      d = 0 (x), 1 (y) or 2 (both)
  --force   "ix,iy,Fx,Fy"
Index syntax: exact (5), negative (-1 = last), ':' (all), 'a:b' (range, Python slice).
Presets: cantilever, mbb, bridge, michell, portal.
"""
import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla


def q4_stiffness(a, b, nu):
    """Element stiffness (E = 1, thickness 1) of an a x b rectangle, 2x2 Gauss.
    Local nodes: 0 (0,0), 1 (a,0), 2 (a,b), 3 (0,b); dofs [u0 v0 u1 v1 u2 v2 u3 v3]."""
    D = 1 / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    xi_n = np.array([-1, 1, 1, -1]); eta_n = np.array([-1, -1, 1, 1])
    K = np.zeros((8, 8))
    for xi in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
        for eta in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
            dx = xi_n * (1 + eta_n * eta) / 4 * 2 / a
            dy = eta_n * (1 + xi_n * xi) / 4 * 2 / b
            B = np.zeros((3, 8))
            B[0, 0::2] = dx; B[1, 1::2] = dy; B[2, 0::2] = dy; B[2, 1::2] = dx
            K += B.T @ D @ B * a * b / 4
    return K, D


def centre_B(a, b):
    xi_n = np.array([-1, 1, 1, -1]); eta_n = np.array([-1, -1, 1, 1])
    dx = xi_n / 4 * 2 / a; dy = eta_n / 4 * 2 / b
    B = np.zeros((3, 8)); B[0, 0::2] = dx; B[1, 1::2] = dy; B[2, 0::2] = dy; B[2, 1::2] = dx
    return B


def parse_index(tok, n):
    tok = tok.strip()
    if tok == ":":
        return np.arange(n + 1)
    if ":" in tok:
        a, b = tok.split(":")
        return np.arange(n + 1)[slice(int(a) if a else None, int(b) if b else None)]
    i = int(tok)
    return np.array([i if i >= 0 else n + 1 + i])


class TopOpt:
    def __init__(self, W, H, nx, ny, E=1.0, nu=0.3, volfrac=0.4, rmin=1.8, penal=3.0, tol="direct"):
        self.W, self.H, self.nx, self.ny = W, H, nx, ny
        self.a, self.b = W / nx, H / ny
        self.E0, self.Emin, self.nu, self.vf, self.rmin, self.p, self.tol = E, 1e-9 * E, nu, volfrac, rmin, penal, tol
        self.KE, self.D = q4_stiffness(self.a, self.b, nu)
        self.ndof = 2 * (nx + 1) * (ny + 1)
        ex, ey = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        n0 = (ey * (nx + 1) + ex).ravel()                    # bottom-left node of each element (ix-major order)
        nodes = np.stack([n0, n0 + 1, n0 + nx + 2, n0 + nx + 1], 1)
        self.edof = np.repeat(2 * nodes, 2, 1) + np.tile([0, 1], 4)
        self.iK = np.repeat(self.edof, 8, 1).ravel(); self.jK = np.tile(self.edof, 8).ravel()
        self.fixed = set(); self.F = np.zeros(self.ndof)
        # density filter (distance in element units)
        r = int(np.ceil(rmin)) - 1
        cx, cy = ex.ravel(), ey.ravel()
        rows, cols, vals = [], [], []
        for dxo in range(-r, r + 1):
            for dyo in range(-r, r + 1):
                w = rmin - np.hypot(dxo, dyo)
                if w <= 0:
                    continue
                nxp, nyp = cx + dxo, cy + dyo
                ok = (nxp >= 0) & (nxp < nx) & (nyp >= 0) & (nyp < ny)
                rows.append(np.flatnonzero(ok)); cols.append((nxp * ny + nyp)[ok]); vals.append(np.full(ok.sum(), w))
        # element index e = ex * ny + ey matches the meshgrid ravel order above
        self.Hf = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nx * ny,) * 2)
        self.Hs = np.asarray(self.Hf.sum(1)).ravel()

    def node_ids(self, ix_tok, iy_tok):
        ix = parse_index(ix_tok, self.nx); iy = parse_index(iy_tok, self.ny)
        I, J = np.meshgrid(ix, iy, indexing="ij")
        return (J * (self.nx + 1) + I).ravel()

    def add_support(self, spec):
        ix, iy, d = spec.split(",")
        for nid in self.node_ids(ix, iy):
            d = int(d)
            if d in (0, 2):
                self.fixed.add(2 * nid)
            if d in (1, 2):
                self.fixed.add(2 * nid + 1)

    def add_force(self, spec):
        ix, iy, fx, fy = spec.split(",")
        ids = self.node_ids(ix, iy)
        self.F[2 * ids] += float(fx); self.F[2 * ids + 1] += float(fy)

    def fe(self, xphys):
        sK = (self.KE.ravel()[None, :] * (self.Emin + xphys[:, None] ** self.p * (self.E0 - self.Emin))).ravel()
        K = sps.coo_matrix((sK, (self.iK, self.jK)), shape=(self.ndof,) * 2).tocsr()
        free = np.setdiff1d(np.arange(self.ndof), sorted(self.fixed))
        Kf = K[free][:, free]
        u = np.zeros(self.ndof)
        if self.tol == "direct":
            u[free] = spla.spsolve(Kf.tocsc(), self.F[free])
        else:
            Minv = sps.diags(1 / Kf.diagonal())
            x0 = self._u_prev[free] if getattr(self, "_u_prev", None) is not None else None
            u[free], info = spla.cg(Kf, self.F[free], x0=x0, rtol=float(self.tol), maxiter=20000, M=Minv)
        self._u_prev = u
        return u

    def compliance_and_sens(self, xphys):
        u = self.fe(xphys)
        ue = u[self.edof]
        ce = np.einsum("ij,jk,ik->i", ue, self.KE, ue)
        c = float(np.sum((self.Emin + xphys ** self.p * (self.E0 - self.Emin)) * ce))
        dc = -self.p * xphys ** (self.p - 1) * (self.E0 - self.Emin) * ce
        return c, dc, u

    def optimise(self, maxiter=200, tolx=0.01, verbose=True):
        if not self.fixed:
            raise ValueError("no supports given")
        x = np.full(self.nx * self.ny, self.vf)
        xphys = x.copy(); hist = []
        t0 = time.time()
        for it in range(maxiter):
            c, dc, u = self.compliance_and_sens(xphys)
            dv = np.ones_like(x)
            dc = self.Hf @ (dc / self.Hs); dv = self.Hf @ (dv / self.Hs)      # chain rule through density filter
            l1, l2, move = 0.0, 1e9, 0.2
            while (l2 - l1) / (l1 + l2) > 1e-3:
                lm = 0.5 * (l1 + l2)
                xn = np.clip(x * np.sqrt(np.maximum(-dc, 0) / dv / lm), np.maximum(0, x - move), np.minimum(1, x + move))
                xp = (self.Hf @ xn) / self.Hs
                if xp.mean() > self.vf:
                    l1 = lm
                else:
                    l2 = lm
            change = float(np.abs(xn - x).max())
            x, xphys = xn, xp
            hist.append(dict(it=it, c=c, vol=float(xphys.mean()), change=change))
            if verbose and (it % 10 == 0 or change < tolx):
                print(f"it {it:4d}  compliance {c:.5e}  volume {xphys.mean():.4f}  change {change:.4f}")
            if change < tolx:
                break
        self.x, self.xphys, self.hist, self.seconds = x, xphys, hist, time.time() - t0
        self.u = self.fe(xphys)
        return self

    def fields(self):
        ue = self.u[self.edof]
        B = centre_B(self.a, self.b)
        Ee = self.Emin + self.xphys ** self.p * (self.E0 - self.Emin)
        sig = (ue @ B.T @ self.D.T) * Ee[:, None]
        vm = np.sqrt(sig[:, 0] ** 2 - sig[:, 0] * sig[:, 1] + sig[:, 1] ** 2 + 3 * sig[:, 2] ** 2)
        shp = (self.nx, self.ny)
        U = self.u.reshape(-1, 2)
        return dict(density=self.xphys.reshape(shp), sxx=sig[:, 0].reshape(shp), syy=sig[:, 1].reshape(shp),
                    txy=sig[:, 2].reshape(shp), von_mises=vm.reshape(shp),
                    umag=np.hypot(U[:, 0], U[:, 1]).reshape(self.ny + 1, self.nx + 1))


PRESETS = {
    "cantilever": dict(W=2.0, H=1.0, nx=80, ny=40, supports=["0,:,2"], forces=["-1,20,0,-1"]),
    "mbb": dict(W=3.0, H=1.0, nx=90, ny=30, supports=["0,:,0", "-1,0,1"], forces=["0,-1,0,-1"]),
    "bridge": dict(W=3.0, H=1.0, nx=90, ny=30, supports=["0,0,2", "-1,0,2"], forces=["1:-1,0,0,-0.02"]),
    "michell": dict(W=2.0, H=1.2, nx=80, ny=48, supports=["0,20:29,2"], forces=["-1,24,0,-1"]),
    "portal": dict(W=2.0, H=1.0, nx=80, ny=40, supports=["0,0,2", "-1,0,2"], forces=["27,-1,0,-1", "53,-1,0,-1"]),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="mbb")
    ap.add_argument("--W", type=float); ap.add_argument("--H", type=float)
    ap.add_argument("--nx", type=int); ap.add_argument("--ny", type=int)
    ap.add_argument("--E", type=float, default=1.0); ap.add_argument("--nu", type=float, default=0.3)
    ap.add_argument("--volfrac", type=float, default=0.4); ap.add_argument("--rmin", type=float, default=1.8)
    ap.add_argument("--penal", type=float, default=3.0); ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--solver", default="direct", help="'direct' or a PCG tolerance such as 1e-6")
    ap.add_argument("--support", action="append", help="ix,iy,d (repeatable; replaces preset supports)")
    ap.add_argument("--force", action="append", help="ix,iy,Fx,Fy (repeatable; replaces preset forces)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    a = ap.parse_args()
    if not (0.1 <= a.volfrac <= 0.9 and 0.0 <= a.nu <= 0.4 and a.E > 0):
        raise SystemExit("volfrac must be in [0.1,0.9], nu in [0,0.4], E > 0")
    pre = PRESETS[a.preset]
    W, H, nx, ny = a.W or pre["W"], a.H or pre["H"], a.nx or pre["nx"], a.ny or pre["ny"]
    if nx * ny > 45000:
        raise SystemExit("grid limited to 45 000 elements (as in the original tool)")
    os.makedirs(a.out, exist_ok=True)
    t = TopOpt(W, H, nx, ny, a.E, a.nu, a.volfrac, a.rmin, a.penal, a.solver)
    for s in a.support or pre["supports"]:
        t.add_support(s)
    for f in a.force or pre["forces"]:
        t.add_force(f)
    t.optimise(a.maxiter)
    fl = t.fields()
    c0 = t.hist[0]["c"]; cf = t.hist[-1]["c"]
    print(f"{a.preset}: {len(t.hist)} iterations in {t.seconds:.1f}s; compliance {c0:.4e} -> {cf:.4e}; "
          f"volume {t.xphys.mean():.4f}; grey fraction {np.mean((t.xphys > 0.1) & (t.xphys < 0.9)):.3f}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    ext = [0, W, 0, H]
    ax[0, 0].imshow(1 - fl["density"].T, origin="lower", cmap="gray", extent=ext, vmin=0, vmax=1)
    ax[0, 0].set_title(f"density ({a.preset}, volfrac {a.volfrac})")
    im = ax[0, 1].imshow(np.where(fl["density"] > 0.5, fl["von_mises"], np.nan).T, origin="lower", cmap="jet", extent=ext)
    fig.colorbar(im, ax=ax[0, 1]); ax[0, 1].set_title("von Mises stress (solid elements)")
    im = ax[1, 0].imshow(fl["umag"], origin="lower", cmap="viridis", extent=ext); fig.colorbar(im, ax=ax[1, 0])
    ax[1, 0].set_title("|displacement|")
    ax[1, 1].semilogy([h["c"] for h in t.hist]); ax[1, 1].set_xlabel("iteration"); ax[1, 1].set_title("compliance")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"topopt_{a.preset}.png"), dpi=110)
    with open(os.path.join(a.out, f"topopt_{a.preset}.json"), "w") as fh:
        json.dump(dict(params=vars(a), W=W, H=H, nx=nx, ny=ny, history=t.hist,
                       density=fl["density"].tolist()), fh)


if __name__ == "__main__":
    main()
