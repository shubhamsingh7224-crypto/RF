"""Neural network basics: piecewise-linear approximation with ReLU units.

Independent implementation inspired by FerumLab's article
"Neural network basics: piecewise linear approximation".

Model: f(x) = sum_i w_i ReLU(x - c_i) with fixed knots c_i evenly spaced in
[-0.5, 1.5) (first layer frozen), trainable output weights, zero output bias.
Data: 100 points on [0,1] with uniform noise in [-0.1, 0.1].
Training: MSE, Adam lr 0.1, 10 000 full-batch epochs (as in the article).
The model is linear in w, so least squares gives the global optimum for checking.
We also measure the error against the *clean* function to expose over-fitting.
"""
import json
import os

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


class ReluNet(torch.nn.Module):
    def __init__(self, segments, seed=0):
        super().__init__()
        n = segments
        self.hidden = torch.nn.Linear(1, n)
        self.out = torch.nn.Linear(n, 1)
        with torch.no_grad():
            self.hidden.weight.fill_(1.0)
            self.hidden.bias.copy_(-torch.linspace(-0.5, 1.5, n + 1)[:-1])
            self.out.weight.copy_(torch.tensor(np.random.default_rng(seed).uniform(-1, 1, (1, n))))
            self.out.bias.zero_()
        for p in [self.hidden.weight, self.hidden.bias, self.out.bias]:
            p.requires_grad_(False)

    def features(self, x):
        return torch.relu(self.hidden(x))

    def forward(self, x):
        return self.out(self.features(x))


def run(fn, segments, x, y, epochs, lr):
    net = ReluNet(segments)
    opt = torch.optim.Adam([net.out.weight], lr=lr)
    for _ in range(epochs):
        opt.zero_grad(); loss = torch.mean((net(x) - y) ** 2); loss.backward(); opt.step()
    xf = torch.linspace(0, 1, 2000).unsqueeze(1)
    with torch.no_grad():
        train_mse = float(torch.mean((net(x) - y) ** 2))
        clean_mse = float(torch.mean((net(xf) - fn(xf)) ** 2))
        Phi = net.features(x).numpy()
        Phif = net.features(xf).numpy()
    w, *_ = np.linalg.lstsq(Phi, y.numpy().ravel(), rcond=None)
    ls_mse = float(np.mean((Phi @ w - y.numpy().ravel()) ** 2))
    ls_clean = float(np.mean((Phif @ w - fn(xf).numpy().ravel()) ** 2))
    return net, train_mse, ls_mse, clean_mse, ls_clean


def main(epochs=10000, lr=0.1):
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(1)
    x = torch.linspace(0, 1, 100).unsqueeze(1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    examples = [("sin(pi x)", lambda t: torch.sin(np.pi * t), [10]),
                ("sin(4 pi x)", lambda t: torch.sin(4 * np.pi * t), [10, 20, 30, 200])]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    res = []
    for ax, (name, fn, segs) in zip(axes, examples):
        y = fn(x) + torch.tensor(rng.uniform(-0.1, 0.1, (100, 1)))
        xf = torch.linspace(0, 1, 2000).unsqueeze(1)
        ax.plot(x.numpy(), y.numpy(), ".", color="gray", label="noisy data")
        ax.plot(xf.numpy(), fn(xf).numpy(), "k", lw=2, label=name)
        for s in segs:
            net, tr, ls, cl, lsc = run(fn, s, x, y, epochs, lr)
            res.append(dict(target=name, segments=s, train_mse=tr, least_squares_mse=ls, mse_vs_clean_function=cl,
                            least_squares_mse_vs_clean=lsc))
            print(f"{name:12s} {s:3d} segments: Adam train MSE {tr:.3e}, vs clean {cl:.3e} | "
                  f"exact LS optimum: train {ls:.3e}, vs clean {lsc:.3e}")
            with torch.no_grad():
                ax.plot(xf.numpy(), net(xf).numpy(), label=f"{s} segments")
        ax.legend(fontsize=8); ax.set_title(name)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "piecewise_linear.png"), dpi=120)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    s4 = [r for r in res if r["target"] == "sin(4 pi x)"]
    assert s4[0]["mse_vs_clean_function"] > s4[2]["mse_vs_clean_function"]          # 10 underfits vs 30
    assert s4[3]["least_squares_mse"] < s4[2]["least_squares_mse"]                   # 200 fits the data better...
    assert s4[3]["least_squares_mse_vs_clean"] > s4[2]["least_squares_mse_vs_clean"]  # ...but generalises worse
    for r in res:
        assert r["train_mse"] >= r["least_squares_mse"] - 1e-12                       # LS is the global optimum
    print("VERIFIED: 10 segments underfit sin(4 pi x), 30 fit well, 200 (exact LS) overfit the noise")


if __name__ == "__main__":
    main()
