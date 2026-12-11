"""Verification tests for heat1d.py (python test_heat1d.py  or  pytest)."""
import numpy as np

from heat1d import simulate


def decay_error(steps, theta, n_el=100):
    # T0 = sin(pi x / L), Dirichlet 0: T = exp(-alpha pi^2 t / L^2) sin(pi x / L), alpha = k/(rho c)
    L, rho, c, k, t_end = 2.0, 2.0, 0.5, 0.3, 0.5
    x, t, S = simulate(L, rho, c, k, T0=lambda x: np.sin(np.pi * x / L), n_el=n_el, t_end=t_end, steps=steps,
                       theta=theta)
    ex = np.exp(-(k / (rho * c)) * np.pi ** 2 * t_end / L ** 2) * np.sin(np.pi * x / L)
    return np.abs(S[-1] - ex).max()


def test_crank_nicolson_second_order():
    e1, e2 = decay_error(10, 0.5, 400), decay_error(20, 0.5, 400)
    assert np.log2(e1 / e2) > 1.8


def test_backward_euler_first_order():
    e1, e2 = decay_error(20, 1.0, 400), decay_error(40, 1.0, 400)
    assert 0.8 < np.log2(e1 / e2) < 1.2


def test_steady_state_with_source():
    # long time with q = 2, T(0)=0, T(1)=0, k=1 -> T = x(1-x)
    x, t, S = simulate(q=lambda x: 2 + 0 * x, T0=lambda x: 0 * x, n_el=40, t_end=5.0, steps=200, theta=1.0)
    assert np.abs(S[-1] - x * (1 - x)).max() < 1e-8


def test_neumann_steady_flux():
    # T(0)=1, k T'(1) = -0.5 (heat leaving), no source -> T = 1 - 0.5 x / k
    k = 2.0
    x, t, S = simulate(k=k, T0=lambda x: 1 + 0 * x, left=("dirichlet", 1.0), right=("neumann", -0.5),
                       n_el=20, t_end=20.0, steps=400, theta=1.0)
    assert np.abs(S[-1] - (1 - 0.5 * x / k)).max() < 1e-6


def test_insulated_energy_conservation():
    # both ends insulated: total heat int rho c T dx is conserved
    x, t, S = simulate(T0=lambda x: np.exp(-50 * (x - 0.3) ** 2), left=("neumann", 0.0), right=("neumann", 0.0),
                       n_el=100, t_end=0.2, steps=100)
    E = [np.trapezoid(s, x) for s in S]
    assert abs(E[-1] - E[0]) < 1e-10


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"PASS {name}")
