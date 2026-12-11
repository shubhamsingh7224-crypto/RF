"""Neural network basics: piecewise-constant approximation with steep sigmoids.

Independent implementation inspired by FerumLab's article
"Neural network basics: piecewise constant approximation".

Model (1 input, n = segments + 1 hidden units, 1 output):
    f(x) = sum_i w_i * sigmoid(k (x - c_i)),   k = 1000
First-layer weights fixed to 1 and biases fixed to -c_i (evenly spaced steps
in [0,1)); only the output weights w_i are trained (Adam, lr 0.01, 2000 epochs,
MSE on 100 evenly spaced points). Because the model is *linear* in w, the
global optimum is a linear least-squares problem - we use it to verify training.
"""
import json
import os

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


class StepNet(torch.nn.Module):
    def __init__(self, segments, k=1000.0, seed=0):
        super().__init__()
        n = segments + 1
        self.hidden = torch.nn.Linear(1, n)
        self.out = torch.nn.Linear(n, 1)
        with torch.no_grad():
            self.hidden.weight.fill_(1.0)
            self.hidden.bias.copy_(-torch.linspace(0, 1, n + 1)[:-1])   # step locations c_i in [0,1)
            rng = np.random.default_rng(seed)
            self.out.weight.copy_(torch.tensor(rng.uniform(-1, 1, (1, n))))
            self.out.bias.zero_()
        for p in [self.hidden.weight, self.hidden.bias, self.out.bias]:
            p.requires_grad_(False)
        self.k = k

    def features(self, x):
        return torch.sigmoid(self.k * self.hidden(x))

    def forward(self, x):
        return self.out(self.features(x))


def train(target, segments, epochs=2000, lr=0.01):
    x = torch.linspace(0, 1, 100).unsqueeze(1)
    y = target(x)
    net = StepNet(segments)
    opt = torch.optim.Adam([net.out.weight], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.mean((net(x) - y) ** 2)
        loss.backward()
        opt.step()
    with torch.no_grad():
        mse = float(torch.mean((net(x) - y) ** 2))
        Phi = net.features(x).numpy()
    w_ls, *_ = np.linalg.lstsq(Phi, y.numpy().ravel(), rcond=None)
    mse_ls = float(np.mean((Phi @ w_ls - y.numpy().ravel()) ** 2))
    return net, mse, mse_ls


def main():
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(0)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    examples = [("sin(pi x)", lambda x: torch.sin(np.pi * x), [5, 10]),
                ("sin(3 pi x)", lambda x: torch.sin(3 * np.pi * x), [10, 20])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    res = []
    xf = torch.linspace(0, 1, 2000).unsqueeze(1)
    for ax, (name, fn, segs) in zip(axes, examples):
        ax.plot(xf.numpy(), fn(xf).numpy(), "k", lw=2, label=name)
        for s in segs:
            net, mse, mse_ls = train(fn, s)
            res.append(dict(target=name, segments=s, mse_adam=mse, mse_least_squares=mse_ls))
            print(f"{name:12s} {s:3d} segments: MSE after Adam {mse:.3e}  (global least-squares optimum {mse_ls:.3e})")
            with torch.no_grad():
                ax.plot(xf.numpy(), net(xf).numpy(), label=f"{s} segments, MSE {mse:.1e}")
        ax.legend(); ax.set_title(name)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "piecewise_constant.png"), dpi=120)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    for name in {r["target"] for r in res}:
        rr = [r for r in res if r["target"] == name]
        assert rr[1]["mse_adam"] < rr[0]["mse_adam"]
    for r in res:
        assert r["mse_adam"] < 1.5 * r["mse_least_squares"] + 1e-6
    print("VERIFIED: more steps -> lower error; Adam reaches (near) the least-squares optimum")


if __name__ == "__main__":
    main()
