"""Verification tests for poisson1d.py (run: python test_poisson1d.py  or  pytest)."""
import numpy as np

from poisson1d import exact_solution, parse_bc, parse_function, solve


def check(fs, L, left, right, n, where="nodes"):
    fe, f = parse_function(fs)
    lb, rb = parse_bc(left), parse_bc(right)
    x, u = solve(f, L, lb, rb, n)
    _, ue = exact_solution(fe, L, lb, rb)
    if where == "nodes":
        return np.abs(u - ue(x)).max()
    xm = 0.5 * (x[1:] + x[:-1])           # element midpoints: linear interpolation error O(h^2)
    return np.abs(0.5 * (u[1:] + u[:-1]) - ue(xm)).max()


def test_default_problem():
    assert check("sin(pi*x) + x^2", 1, "dirichlet:0", "dirichlet:0", 20) < 1e-4


def test_mixed_bc():
    assert check("sin(pi*x) + x^2", 2, "dirichlet:1", "neumann:-0.5", 40) < 1e-3


def test_neumann_left():
    assert check("exp(x)", 1, "neumann:2", "dirichlet:3", 40) < 1e-3


def test_linear_exact():
    # f = 0: u is linear and linear elements are exact
    assert check("0*x", 3, "dirichlet:2", "dirichlet:-1", 3) < 1e-12


def test_nodal_superconvergence():
    # in 1D, linear FEM is exact at the nodes (up to load-quadrature error)
    assert check("sin(pi*x) + x^2", 1, "dirichlet:0", "neumann:1", 10) < 1e-8


def test_convergence_order():
    e1 = check("sin(pi*x) + x^2", 1, "dirichlet:0", "neumann:1", 10, where="mid")
    e2 = check("sin(pi*x) + x^2", 1, "dirichlet:0", "neumann:1", 20, where="mid")
    rate = np.log2(e1 / e2)
    assert rate > 1.8, rate


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"PASS {name}")
