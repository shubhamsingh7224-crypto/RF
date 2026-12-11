"""Small neural networks, many traps: exploring the loss landscape.

Independent implementation inspired by FerumLab's article
"Small Neural Networks, Many Traps: Exploring the Loss Landscape".

Targets on 1000 points in [0,1]:
  single wave : y = 1.5 sin(3 pi x + 0.5)
  two waves   : y = 1.2 sin(3 pi x + 0.3) + 0.6 sin(11 pi x + 1.0)
Sine networks that contain the exact solution:
  1 hidden sine neuron  : a sin(w x + b) + c                          (4 parameters)
  2 hidden sine neurons : a1 sin(w1 x + b1) + a2 sin(w2 x + b2) + c   (7 parameters)
Trained with Adam (10 000 epochs) from random starts; we count how often
the global minimum is found and plot 2D slices of the loss landscape.
Then sigmoid networks are widened until MSE <= 2e-4.
"""
import argparse
import json
import os

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
X = torch.linspace(0, 1, 1000).unsqueeze(1)
TARGETS = {
    "single": (lambda x: 1.5 * torch.sin(3 * np.pi * x + 0.5), 1),
    "double": (lambda x: 1.2 * torch.sin(3 * np.pi * x + 0.3) + 0.6 * torch.sin(11 * np.pi * x + 1.0), 2),
}


class SineNet(torch.nn.Module):
    def __init__(self, width, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = torch.nn.Parameter((torch.rand(width, generator=g) * 2 - 1) * 40)   # frequencies in [-40, 40]
        self.b = torch.nn.Parameter((torch.rand(width, generator=g) * 2 - 1) * np.pi)
        self.a = torch.nn.Parameter(torch.rand(width, generator=g) * 2 - 1)
        self.c = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return torch.sin(x * self.w + self.b) @ self.a.unsqueeze(1) + self.c


def train(model, y, epochs, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad(); loss = torch.mean((model(X) - y) ** 2); loss.backward(); opt.step()
    with torch.no_grad():
        return float(torch.mean((model(X) - y) ** 2))


def sigmoid_net(width, seed, slope=30.0):
    """Sigmoid MLP whose hidden units start as transitions spread over [0,1].

    PyTorch's default init (weights ~ U(-1,1)) makes every sigmoid nearly linear on [0,1],
    which cannot represent the 11*pi oscillation within 10 000 epochs. Here weights are
    ~ U(-slope, slope) and each unit's centre c ~ U(0,1) (bias = -w c).
    """
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(1, width), torch.nn.Sigmoid(), torch.nn.Linear(width, 1))
    with torch.no_grad():
        w = (torch.rand(width, 1) * 2 - 1) * slope
        net[0].weight.copy_(w)
        net[0].bias.copy_(-w.squeeze(1) * torch.rand(width))
    return net


def landscape_single(y):
    """Loss over (frequency w, phase b) with amplitude and offset at their true values."""
    W = np.linspace(-40, 40, 401); B = np.linspace(-np.pi, np.pi, 181)
    x = X.numpy().ravel(); yy = y.numpy().ravel()
    L = np.array([[np.mean((1.5 * np.sin(w * x + b) - yy) ** 2) for w in W] for b in B])
    return W, B, L


def landscape_double(y):
    """Loss over the two frequencies with all other parameters at their true values."""
    W = np.linspace(0, 45, 226)
    x = X.numpy().ravel(); yy = y.numpy().ravel()
    s1 = 1.2 * np.sin(np.outer(W, x) + 0.3); s2 = 0.6 * np.sin(np.outer(W, x) + 1.0)
    L = np.array([[np.mean((s1[i] + s2[j] - yy) ** 2) for i in range(len(W))] for j in range(len(W))])
    return W, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=10000)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    res = {"sine": {}, "sigmoid": {}}
    for name, (fn, width) in TARGETS.items():
        y = fn(X)
        mses = [train(SineNet(width, s), y, args.epochs, 0.01) for s in range(args.seeds)]
        ok = sum(m < 1e-6 for m in mses)
        res["sine"][name] = dict(params=3 * width + 1, mses=mses, successes=ok, runs=args.seeds)
        print(f"sine net ({3 * width + 1} params), {name}: global minimum (MSE<1e-6) found in {ok}/{args.seeds} "
              f"random starts; MSEs: {', '.join('%.1e' % m for m in mses)}")
    for name, (fn, _), widths in [("single", TARGETS["single"], [1, 2, 3, 4, 5, 6]),
                                  ("double", TARGETS["double"], [8, 16, 20, 24, 28, 31, 40])]:
        y = fn(X); found = None; log = []
        for wd in widths:
            m = train(sigmoid_net(wd, 0), y, args.epochs, 0.01)
            log.append((wd, m))
            print(f"sigmoid net width {wd:3d} ({3 * wd + 1:3d} params), {name}: MSE {m:.2e}")
            if m <= 2e-4 and found is None:
                found = wd
                break
        res["sigmoid"][name] = dict(log=log, min_width=found)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    W, B, L = landscape_single(TARGETS["single"][0](X))
    cs = ax[0].contourf(W, B, np.log10(L + 1e-12), 40, cmap="viridis"); fig.colorbar(cs, ax=ax[0], label="log10 MSE")
    ax[0].plot([3 * np.pi], [0.5], "r*", ms=12); ax[0].set_xlabel("frequency w"); ax[0].set_ylabel("phase b")
    ax[0].set_title("single sine: loss slice (amplitude, offset fixed)")
    W2, L2 = landscape_double(TARGETS["double"][0](X))
    cs = ax[1].contourf(W2, W2, np.log10(L2 + 1e-12), 40, cmap="viridis"); fig.colorbar(cs, ax=ax[1], label="log10 MSE")
    ax[1].plot([3 * np.pi], [11 * np.pi], "r*", ms=12); ax[1].set_xlabel("w1"); ax[1].set_ylabel("w2")
    ax[1].set_title("two sines: loss slice over both frequencies")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "loss_landscape.png"), dpi=120)
    # count local minima along the frequency axis at the true phase (1D slice)
    row = L[np.argmin(np.abs(B - 0.5))]
    nmin = int(np.sum((row[1:-1] < row[:-2]) & (row[1:-1] < row[2:])))
    res["single_wave_local_minima_along_frequency"] = nmin
    print(f"local minima along the frequency axis (single wave, true phase): {nmin}")
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    assert nmin > 3
    assert res["sine"]["single"]["successes"] < args.seeds          # traps exist
    assert res["sigmoid"]["single"]["min_width"] is not None and res["sigmoid"]["double"]["min_width"] is not None
    print("VERIFIED: non-convex landscape with many local minima; random starts often get trapped")


if __name__ == "__main__":
    main()
