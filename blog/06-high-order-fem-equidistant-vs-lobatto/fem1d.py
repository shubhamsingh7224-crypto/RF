"""Minimal higher-order (p-version) 1D Lagrange finite elements for -u'' = f.

Shared by projects 05 and 06 (each keeps its own copy so it runs standalone).
"""
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla


def lagrange_basis(nodes, x):
    """Values L[j, q] and derivatives dL[j, q] of the Lagrange basis on `nodes` at points x.

    Uses the product formula for the derivative,
        l_j'(x) = sum_{k != j} 1/(x_j - x_k) prod_{m != j,k} (x - x_m)/(x_j - x_m),
    which stays exact when x coincides with a node.
    """
    n = len(nodes)
    x = np.atleast_1d(x)
    L = np.ones((n, len(x)))
    dL = np.zeros((n, len(x)))
    for j in range(n):
        for m in range(n):
            if m != j:
                L[j] *= (x - nodes[m]) / (nodes[j] - nodes[m])
        for k in range(n):
            if k == j:
                continue
            term = np.full(len(x), 1.0 / (nodes[j] - nodes[k]))
            for m in range(n):
                if m != j and m != k:
                    term *= (x - nodes[m]) / (nodes[j] - nodes[m])
            dL[j] += term
    return L, dL


def lgl_nodes(n):
    if n == 2:
        return np.array([-1.0, 1.0])
    c = np.zeros(n); c[-1] = 1.0
    inner = np.polynomial.legendre.Legendre(c).deriv().roots().real
    return np.concatenate([[-1.0], np.sort(inner), [1.0]])


def ref_nodes(p, kind="equidistant"):
    return np.linspace(-1, 1, p + 1) if kind == "equidistant" else lgl_nodes(p + 1)


def solve_poisson(f, n_el, p, kind="equidistant", n_gauss=None, a=0.0, b=1.0, return_system=False):
    """Solve -u''=f on [a,b], u(a)=u(b)=0, with n_el elements of degree p.

    Global DOFs are numbered left to right; element e owns DOFs e*p ... e*p+p.
    """
    xi = ref_nodes(p, kind)
    nq = n_gauss or 3 * (p + 1)
    gq, gw = np.polynomial.legendre.leggauss(nq)
    N, dN = lagrange_basis(xi, gq)
    xe = np.linspace(a, b, n_el + 1)
    ndof = n_el * p + 1
    rows, cols, vals = [], [], []
    F = np.zeros(ndof)
    for e in range(n_el):
        h = xe[e + 1] - xe[e]
        J = h / 2
        xq = xe[e] + (gq + 1) * J
        Ke = (dN / J) @ np.diag(gw * J) @ (dN / J).T
        Fe = N @ (gw * J * f(xq))
        dofs = e * p + np.arange(p + 1)
        rows.append(np.repeat(dofs, p + 1)); cols.append(np.tile(dofs, p + 1)); vals.append(Ke.ravel())
        F[dofs] += Fe
    K = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof))
    free = np.arange(1, ndof - 1)
    Kf = K[free][:, free].tocsc()
    u = np.zeros(ndof)
    u[free] = spla.spsolve(Kf, F[free])
    sol = dict(u=u, xe=xe, xi=xi, p=p, n_el=n_el)
    if return_system:
        sol.update(K=Kf, F=F[free])
    return sol


def evaluate(sol, x):
    """Interpolate the FE solution at physical points x."""
    xe, xi, p, u = sol["xe"], sol["xi"], sol["p"], sol["u"]
    e = np.clip(np.searchsorted(xe, x, side="right") - 1, 0, len(xe) - 2)
    out = np.empty_like(x)
    for k in np.unique(e):
        m = e == k
        s = 2 * (x[m] - xe[k]) / (xe[k + 1] - xe[k]) - 1
        N, _ = lagrange_basis(xi, s)
        out[m] = u[k * p + np.arange(p + 1)] @ N
    return out


def errors(sol, u_exact, du_exact, nq=20):
    """L2 and H1-seminorm errors by element-wise Gauss quadrature."""
    xe, xi, p, u = sol["xe"], sol["xi"], sol["p"], sol["u"]
    gq, gw = np.polynomial.legendre.leggauss(nq)
    N, dN = lagrange_basis(xi, gq)
    e2 = h2 = 0.0
    for k in range(len(xe) - 1):
        J = (xe[k + 1] - xe[k]) / 2
        xq = xe[k] + (gq + 1) * J
        ue = u[k * p + np.arange(p + 1)]
        e2 += np.sum(gw * J * (ue @ N - u_exact(xq)) ** 2)
        h2 += np.sum(gw * J * (ue @ dN / J - du_exact(xq)) ** 2)
    return np.sqrt(e2), np.sqrt(h2)
