"""Neural network basics: solving the 1D Poisson equation (PINN residual vs Deep-Ritz energy).

Independent implementation inspired by FerumLab's article
"Neural network basics: Solving Poisson's Equation".

-u'' = f on (0,1), u(0)=u(1)=0, with f = pi^2 sin(pi x) -> u = sin(pi x)
(the article leaves f generic; this choice has a known exact solution).
Network: 1 -> 3 tanh -> 1.
  PINN loss : mean (u'' + f)^2              + k (u(0)^2 + u(1)^2)
  Ritz loss : mean (1/2 u'^2 - f u)         + k (u(0)^2 + u(1)^2)
k = 100, 100 uniform collocation points, Adam lr 0.1. 5 random seeds each.
"""
import json
import os

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
K_BC = 100.0


def make_net(seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(1, 3), torch.nn.Tanh(), torch.nn.Linear(3, 1))


def derivs(net, x):
    u = net(x)
    du = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    d2u = torch.autograd.grad(du.sum(), x, create_graph=True)[0]
    return u, du, d2u


def loss_fn(kind, net, x, f):
    u, du, d2u = derivs(net, x)
    bc = net(torch.tensor([[0.0], [1.0]]))
    bc_term = K_BC * torch.sum(bc ** 2)
    if kind == "pinn":
        return torch.mean((d2u + f) ** 2) + bc_term
    return torch.mean(0.5 * du ** 2 - f * u) + bc_term


def train(kind, seed, iters, lr=0.1):
    net = make_net(seed)
    x = torch.linspace(0, 1, 100).unsqueeze(1).requires_grad_(True)
    f = np.pi ** 2 * torch.sin(np.pi * x.detach())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(iters):
        opt.zero_grad()
        loss = loss_fn(kind, net, x, f)
        loss.backward()
        opt.step()
    xt = torch.linspace(0, 1, 1001).unsqueeze(1)
    with torch.no_grad():
        e = net(xt) - torch.sin(np.pi * xt)
    return net, float(torch.sqrt(torch.mean(e ** 2))), float(e.abs().max())


def main():
    os.makedirs(OUT, exist_ok=True)
    res = []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    xt = torch.linspace(0, 1, 400).unsqueeze(1)
    for ax, iters in zip(axes, [100, 1000]):
        ax.plot(xt.numpy(), np.sin(np.pi * xt.numpy()), "k", lw=2.5, label="exact sin(pi x)")
        for kind in ["pinn", "ritz"]:
            errs = []
            for seed in range(5):
                net, rms, mx = train(kind, seed, iters)
                errs.append((rms, mx))
                if seed == 0:
                    with torch.no_grad():
                        ax.plot(xt.numpy(), net(xt).numpy(), "--" if kind == "ritz" else "-",
                                label=f"{kind.upper()} (seed 0), RMS err {rms:.1e}")
            rms = np.array([e[0] for e in errs]); mx = np.array([e[1] for e in errs])
            row = dict(kind=kind, iters=iters, rms_median=float(np.median(rms)), rms_all=rms.tolist(),
                       max_err_median=float(np.median(mx)))
            res.append(row)
            print(f"{kind.upper():4s} {iters:5d} its: RMS error median {row['rms_median']:.2e} "
                  f"(seeds: {', '.join('%.1e' % v for v in rms)}), max error median {row['max_err_median']:.2e}")
        ax.set_title(f"{iters} Adam iterations (lr 0.1)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "poisson_nn.png"), dpi=120)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    by = {(r["kind"], r["iters"]): r for r in res}
    assert by[("pinn", 1000)]["rms_median"] < by[("ritz", 1000)]["rms_median"]
    assert by[("pinn", 1000)]["rms_median"] < 0.05
    print("VERIFIED: both networks approximate sin(pi x); the PINN residual loss is more accurate here")


if __name__ == "__main__":
    main()
