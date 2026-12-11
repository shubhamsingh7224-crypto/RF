"""PINNs vs Deep Ritz for steady heat conduction through layered materials.

Independent implementation inspired by FerumLab's article
"PINNs vs. Deep Ritz: Heat Conduction Through Layered Materials".

-(k T')' = 0 on (0,1), T(0)=1, T(1)=0, piecewise-constant conductivity:
  two layers  : k = 1.0 on (0,0.5),  0.1 on (0.5,1)
  three layers: k = 1.0 on (0,0.3),  0.1 on (0.3,0.6), 1.0 on (0.6,1)
Exact solution: T is piecewise linear with constant flux q = 1 / sum(l_i / k_i).
Network: 1 -> 256 sigmoid -> 256 sigmoid -> 1, Adam lr 1e-3.
  PINN     : mean (k T'')^2 at 1000 points + 1000*BC^2 [+ 100 * sum (k_L T'(a-) - k_R T'(a+))^2]
  Deep Ritz: trapezoidal 1/2 int k T'^2 on the same points + 100*BC^2
"""
import argparse
import json
import os
import time

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
CASES = {
    "two layers": ([0.0, 0.5, 1.0], [1.0, 0.1]),
    "three layers": ([0.0, 0.3, 0.6, 1.0], [1.0, 0.1, 1.0]),
}


def exact(x, bounds, ks):
    q = 1.0 / sum((bounds[i + 1] - bounds[i]) / ks[i] for i in range(len(ks)))
    T = np.empty_like(x); Tl = 1.0
    for i, k in enumerate(ks):
        m = (x >= bounds[i]) & (x <= bounds[i + 1])
        T[m] = Tl - q * (x[m] - bounds[i]) / k
        Tl -= q * (bounds[i + 1] - bounds[i]) / k
    return T


def kfun(x, bounds, ks):
    k = torch.full_like(x, ks[-1])
    for i in range(len(ks) - 1, -1, -1):
        k = torch.where(x < bounds[i + 1], torch.full_like(x, ks[i]), k)
    return k


def net(seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(1, 256), torch.nn.Sigmoid(), torch.nn.Linear(256, 256),
                               torch.nn.Sigmoid(), torch.nn.Linear(256, 1))


def d1(model, x):
    T = model(x)
    return T, torch.autograd.grad(T.sum(), x, create_graph=True)[0]


def train(method, bounds, ks, epochs, seed=0):
    model = net(seed)
    x = torch.linspace(0, 1, 1000).unsqueeze(1).requires_grad_(True)
    k = kfun(x.detach(), bounds, ks)
    xb = torch.tensor([[0.0], [1.0]]); Tb = torch.tensor([[1.0], [0.0]])
    ifs = bounds[1:-1]
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(epochs):
        opt.zero_grad()
        bc = torch.sum((model(xb) - Tb) ** 2)
        if method.startswith("PINN"):
            T, dT = d1(model, x)
            d2T = torch.autograd.grad(dT.sum(), x, create_graph=True)[0]
            loss = torch.mean((k * d2T) ** 2) + 1000.0 * bc
            if method == "PINN + interface flux":
                for i, a in enumerate(ifs):
                    xa = torch.tensor([[a - 1e-6], [a + 1e-6]], requires_grad=True)
                    _, g = d1(model, xa)
                    loss = loss + 100.0 * (ks[i] * g[0, 0] - ks[i + 1] * g[1, 0]) ** 2
        else:  # Deep Ritz
            T, dT = d1(model, x)
            e = 0.5 * k * dT ** 2
            energy = torch.sum(0.5 * (e[1:] + e[:-1]) * (x[1:] - x[:-1]).detach())
            loss = energy + 100.0 * bc
        loss.backward()
        opt.step()
    xt = np.linspace(0, 1, 2001)
    with torch.no_grad():
        Tn = model(torch.tensor(xt).unsqueeze(1)).numpy().ravel()
    Te = exact(xt, bounds, ks)
    return xt, Tn, float(np.abs(Tn - Te).max()), float(np.sqrt(np.mean((Tn - Te) ** 2)))


def fem_reference(bounds, ks, n=101):
    """Linear FEM on 101 nodes (the article's reference); nodally exact here when interfaces are nodes."""
    import scipy.sparse as sps, scipy.sparse.linalg as spla
    x = np.linspace(0, 1, n); h = x[1] - x[0]
    xm = 0.5 * (x[1:] + x[:-1])
    kk = kfun(torch.tensor(xm), bounds, ks).numpy()
    main = np.zeros(n); main[:-1] += kk / h; main[1:] += kk / h
    A = sps.diags([main, -kk / h, -kk / h], [0, -1, 1]).tolil()
    b = np.zeros(n)
    for i, v in [(0, 1.0), (n - 1, 0.0)]:
        A[i, :] = 0; A[i, i] = 1; b[i] = v
    return x, spla.spsolve(A.tocsr(), b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10000)
    ap.add_argument("--cases", nargs="+", default=list(CASES), help='subset, e.g. "three layers"')
    ap.add_argument("--methods", nargs="+", default=["PINN (no interface term)", "PINN + interface flux", "Deep Ritz"])
    ap.add_argument("--tag", default="", help="suffix for output files of a partial run")
    args = ap.parse_args()
    partial = args.tag != ""
    os.makedirs(OUT, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cases = {c: CASES[c] for c in args.cases}
    fig, axes = plt.subplots(1, len(cases), figsize=(7 * len(cases), 4.8), squeeze=False)
    axes = axes[0]
    res = []
    for ax, (cname, (bounds, ks)) in zip(axes, cases.items()):
        xf, Tf = fem_reference(bounds, ks)
        fem_err = float(np.abs(Tf - exact(xf, bounds, ks)).max())
        print(f"[{cname}] FEM(101 nodes) max nodal error vs exact: {fem_err:.1e}; "
              f"exact interface temperatures: {[round(float(exact(np.array([a]), bounds, ks)[0]), 4) for a in bounds[1:-1]]}")
        xt = np.linspace(0, 1, 2001)
        ax.plot(xt, exact(xt, bounds, ks), "k", lw=3, label="exact (piecewise linear)")
        for method in args.methods:
            t0 = time.time()
            x, Tn, emax, erms = train(method, bounds, ks, args.epochs)
            res.append(dict(case=cname, method=method, max_err=emax, rms_err=erms, seconds=time.time() - t0))
            print(f"   {method:26s} max err {emax:.3f}  RMS err {erms:.3f}  ({time.time() - t0:.0f}s)")
            ax.plot(x, Tn, label=f"{method} (max err {emax:.2f})")
        for a in bounds[1:-1]:
            ax.axvline(a, color="gray", ls=":")
        ax.set_title(f"{cname}, k = {ks}, {args.epochs} epochs"); ax.legend(fontsize=8); ax.set_xlabel("x"); ax.set_ylabel("T")
        res.append(dict(case=cname, method="FEM 101 nodes", max_err=fem_err))
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"layered_heat{args.tag}.png"), dpi=120)
    with open(os.path.join(OUT, f"results{args.tag}.json"), "w") as f:
        json.dump(res, f, indent=2)
    if partial:
        return
    by = {(r["case"], r["method"]): r for r in res}
    for c in CASES:
        assert by[(c, "Deep Ritz")]["rms_err"] < by[(c, "PINN (no interface term)")]["rms_err"]
    print("VERIFIED: Deep Ritz tracks the layered solution better than the plain PINN")


if __name__ == "__main__":
    main()
