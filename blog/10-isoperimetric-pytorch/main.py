"""Isoperimetric problem solved with PyTorch autograd.

Independent implementation inspired by FerumLab's article
"Solving the Isoperimetric problem with PyTorch".

Maximise the area of a closed N-gon with fixed perimeter P0:
    loss = -A(x) + K/2 (P(x) - P0)^2      (quadratic penalty)
A = shoelace area, P = sum of edge lengths. Optimised with plain SGD.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * torch.sum(x * torch.roll(y, -1) - torch.roll(x, -1) * y)


def perimeter(p):
    return torch.sum(torch.linalg.norm(torch.roll(p, -1, dims=0) - p, dim=1))


def initial_shape(n=40):
    """A non-convex 'L'-like blob: radius modulated by low-order harmonics."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 1 + 0.35 * np.cos(2 * t) + 0.2 * np.sin(3 * t)
    return np.stack([1.6 * r * np.cos(t), r * np.sin(t)], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--K", type=float, default=10.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--iters", type=int, default=200000)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(0)
    p0 = initial_shape(args.n)
    pts = torch.tensor(p0, requires_grad=True)
    P0 = float(perimeter(pts).detach())
    A0 = float(area(pts).detach())
    opt = torch.optim.SGD([pts], lr=args.lr)
    hist = []
    t0 = time.time()
    for it in range(args.iters + 1):
        opt.zero_grad()
        A, P = area(pts), perimeter(pts)
        Ad, Pd = float(A.detach()), float(P.detach())
        loss = -A + 0.5 * args.K * (P - P0) ** 2
        loss.backward()
        opt.step()
        if it % 1000 == 0:
            hist.append((it, Ad, Pd))
        if it % 20000 == 0:
            print(f"iter {it:6d}  area {Ad:.6f}  perimeter {Pd:.6f}  loss {float(loss.detach()):.6f}")
    elapsed = time.time() - t0
    pf = pts.detach().numpy()
    Af, Pf = float(area(pts).detach()), float(perimeter(pts).detach())
    N = args.n
    A_circle = P0 ** 2 / (4 * math.pi)
    A_ngon_P0 = P0 ** 2 / (4 * N * math.tan(math.pi / N))     # regular N-gon, perimeter P0
    A_ngon_Pf = Pf ** 2 / (4 * N * math.tan(math.pi / N))     # regular N-gon, perimeter Pf
    # Predicted stationary point of the penalty: dA/dP = K (P - P0), with A = P^2/(4N tan(pi/N))
    c = 1 / (2 * N * math.tan(math.pi / N))
    P_pred = P0 / (1 - c / args.K)
    # regularity: spread of edge lengths and of vertex distances to centroid
    edges = np.linalg.norm(np.roll(pf, -1, 0) - pf, axis=1)
    rad = np.linalg.norm(pf - pf.mean(0), axis=1)
    res = dict(P0=P0, A0=A0, A_final=Af, P_final=Pf, A_circle_P0=A_circle, A_regular_ngon_P0=A_ngon_P0,
               A_regular_ngon_Pfinal=A_ngon_Pf, P_predicted_by_penalty=P_pred,
               edge_length_rel_spread=float(edges.std() / edges.mean()),
               radius_rel_spread=float(rad.std() / rad.mean()), seconds=elapsed, history=hist)
    print(f"\ninitial: A={A0:.5f}, P={P0:.5f}")
    print(f"final:   A={Af:.5f}, P={Pf:.5f}  (penalty theory predicts P={P_pred:.5f})")
    print(f"regular {N}-gon with the final perimeter: A={A_ngon_Pf:.5f}  -> ratio {Af / A_ngon_Pf:.6f}")
    print(f"circle with P0: A={A_circle:.5f}; regular {N}-gon with P0: A={A_ngon_P0:.5f}")
    print(f"edge-length spread {res['edge_length_rel_spread']:.2e}, radius spread {res['radius_rel_spread']:.2e}")
    print(f"{args.iters} SGD iterations in {elapsed:.1f} s")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    cl = lambda q: np.vstack([q, q[:1]])
    ax[0].plot(*cl(p0).T, "o-", ms=3, label=f"initial A={A0:.3f}")
    ax[0].plot(*cl(pf).T, "o-", ms=3, label=f"optimised A={Af:.3f}")
    th = np.linspace(0, 2 * np.pi, 300); r = Pf / (2 * math.pi); c0 = pf.mean(0)
    ax[0].plot(c0[0] + r * np.cos(th), c0[1] + r * np.sin(th), "k--", lw=1, label="circle, same perimeter")
    ax[0].set_aspect("equal"); ax[0].legend()
    h = np.array(hist)
    ax[1].plot(h[:, 0], h[:, 1], label="area"); ax[1].plot(h[:, 0], h[:, 2], label="perimeter")
    ax[1].set_xlabel("iteration"); ax[1].legend(); ax[1].grid(True)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "isoperimetric.png"), dpi=120)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    assert abs(Af / A_ngon_Pf - 1) < 1e-3 and abs(Pf / P_pred - 1) < 1e-3
    print("VERIFIED: optimum is the regular N-gon (≈ circle); perimeter drift matches penalty theory")


if __name__ == "__main__":
    main()
