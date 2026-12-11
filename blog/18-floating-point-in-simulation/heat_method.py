"""The Heat Method (Crane, Weischedel, Wardetzky 2013) with bilinear Q1 finite elements.

Shared by projects 17 and 18. Grid of (n x n) nodes on [0,L]^2; an element
mask marks inactive elements (walls/obstacles), which are skipped in assembly.
"""
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

# reference Q1 data on [-1,1]^2, nodes ordered (-1,-1),(1,-1),(1,1),(-1,1)
_G = np.array([-1, 1]) / np.sqrt(3)
_XI = np.array([-1, 1, 1, -1]); _ETA = np.array([-1, -1, 1, 1])


def _shape(xi, eta):
    N = (1 + _XI * xi) * (1 + _ETA * eta) / 4
    dxi = _XI * (1 + _ETA * eta) / 4
    deta = _ETA * (1 + _XI * xi) / 4
    return N, dxi, deta


def element_matrices(h):
    """Exact (2x2 Gauss) mass and stiffness of a square Q1 element of size h."""
    Me = np.zeros((4, 4)); Ke = np.zeros((4, 4))
    J = h / 2
    for xi in _G:
        for eta in _G:
            N, dxi, deta = _shape(xi, eta)
            B = np.vstack([dxi, deta]) / J
            Me += np.outer(N, N) * J * J
            Ke += B.T @ B * J * J
    return Me, Ke


class Q1Grid:
    def __init__(self, n, L=1.0, active=None):
        self.n, self.h = n, L / (n - 1)
        self.x = np.linspace(0, L, n)
        ne = n - 1
        self.active = np.ones((ne, ne), bool) if active is None else active
        I, J = np.meshgrid(np.arange(ne), np.arange(ne), indexing="ij")     # I: row (y), J: col (x)
        nid = lambda i, j: i * n + j
        conn = np.stack([nid(I, J), nid(I, J + 1), nid(I + 1, J + 1), nid(I + 1, J)], -1).reshape(-1, 4)
        self.conn = conn[self.active.ravel()]
        used = np.zeros(n * n, bool); used[self.conn.ravel()] = True
        self.used = used                       # nodes touching at least one active element
        Me, Ke = element_matrices(self.h)
        r = np.repeat(self.conn, 4, 1).ravel(); c = np.tile(self.conn, (1, 4)).ravel()
        k = len(self.conn)
        self.M = sps.coo_matrix((np.tile(Me.ravel(), k), (r, c)), shape=(n * n, n * n)).tocsr()
        self.K = sps.coo_matrix((np.tile(Ke.ravel(), k), (r, c)), shape=(n * n, n * n)).tocsr()

    def gradient_at_centres(self, u):
        """grad u at element centres (one Gauss point), shape (n_el, 2) as (d/dx, d/dy)."""
        _, dxi, deta = _shape(0.0, 0.0)
        ue = u[self.conn]
        return np.stack([ue @ dxi, ue @ deta], 1) / (self.h / 2)

    def divergence_rhs(self, X):
        """b_i = int X . grad N_i  (one-point rule, consistent with the centre gradient)."""
        _, dxi, deta = _shape(0.0, 0.0)
        J = self.h / 2
        contrib = (X[:, :1] * dxi[None, :] + X[:, 1:] * deta[None, :]) / J * (4 * J * J)
        b = np.zeros(self.n * self.n)
        np.add.at(b, self.conn, contrib)
        return b


def heat_method(grid, sources, m=1.0, dtype=np.float64, explicit_substeps=0, return_heat=False,
                mass="consistent", solver="direct", cg_rtol=1e-10):
    """Distance from `sources` (node indices). dt = m h^2.

    Step 1 (implicit Euler, one step):  (M + dt K) u = M u0,  u0 = 1 on sources
            or, if explicit_substeps > 0, that many forward-Euler steps with a lumped mass.
    Step 2: X = -grad u / |grad u|  per element
    Step 3: K phi = div X  with phi = 0 on the sources; phi <- |phi|
    """
    n2 = grid.n * grid.n
    keep = np.flatnonzero(grid.used)
    dt = m * grid.h ** 2
    u0 = np.zeros(n2, dtype=dtype); u0[sources] = 1
    M = grid.M[keep][:, keep].astype(dtype); K = grid.K[keep][:, keep].astype(dtype)
    if mass == "lumped":
        M = sps.diags(np.asarray(M.sum(1)).ravel()).tocsr()
    info = {}
    if explicit_substeps:
        ml = np.asarray(M.sum(1)).ravel()
        u = u0[keep].copy(); tau = dtype(dt / explicit_substeps)
        for _ in range(explicit_substeps):
            u = u - tau * (K @ u) / ml
    else:
        A = (M + dtype(dt) * K).tocsc()
        if solver == "cg":
            it = [0]
            u, _ = spla.cg(A.tocsr(), M @ u0[keep], rtol=cg_rtol, maxiter=100000,
                           callback=lambda _: it.__setitem__(0, it[0] + 1))
            info["cg_iterations"] = it[0]
        elif dtype == np.float64:
            u = spla.spsolve(A, M @ u0[keep])
        else:  # SuperLU supports float32 as well
            u = spla.splu(A).solve((M @ u0[keep]).astype(dtype))
    U = np.zeros(n2, dtype=dtype); U[keep] = u
    # normalise in the working precision: casting tiny gradients to float64 first would underflow
    g = grid.gradient_at_centres(U)
    nrm = np.sqrt(np.sum(g * g, axis=1))
    safe = np.where(nrm > 0, nrm, 1)
    X = (-g / safe[:, None]).astype(np.float64)
    X[nrm == 0] = 0.0                           # undefined direction where heat underflowed to 0
    b = grid.divergence_rhs(X)
    Kf = grid.K[keep][:, keep].tocsr()
    fixed = np.isin(keep, sources)
    free = ~fixed
    phi = np.zeros(len(keep))
    # K phi = -b ... sign: we want grad phi ~ X, i.e. minimise 1/2|grad phi - X|^2 -> K phi = b
    phi[free] = spla.spsolve(Kf[free][:, free].tocsc(), b[keep][free])
    Phi = np.full(n2, np.nan); Phi[keep] = np.abs(phi)
    out = dict(distance=Phi.reshape(grid.n, grid.n), zero_heat_nodes=int(np.sum(u == 0)),
               nonpositive_heat_nodes=int(np.sum(u <= 0)), min_heat=float(u.min()),
               min_heat_log10=float(np.log10(u.min())) if u.min() > 0 else None, undefined_elements=int(np.sum(nrm == 0)))
    out.update(info)
    if return_heat:
        out["heat"] = U.reshape(grid.n, grid.n)
    return out
