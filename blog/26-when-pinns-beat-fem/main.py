"""When PINNs beat finite elements: the 10-D Poisson equation.

Independent implementation inspired by FerumLab's article "When PINNs Beat Finite Elements".

-Lap u = f on (0,1)^d, d = 10, u = 0 on the boundary,
f = d pi^2 prod sin(pi x_i)  ->  u = prod sin(pi x_i).

Part 1 (exact arithmetic, no approximation): memory of a Q1 FEM stiffness matrix
in CSR (8-byte values + 4-byte column indices) for n nodes per direction.
Part 2: a PINN (tanh MLP) trained with random interior/boundary mini-batches.
The article's network (3 x 1024, 2.11M parameters) is available with --width 1024;
the default (3 x 128) is what we trained and verified on a 2-core CPU.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
D = 10


def fem_memory(n, d=D, dirichlet=True, bytes_per_nnz=12):
    """Exact nnz of the Q1 stiffness matrix on a tensor grid with n nodes per direction.

    A Q1 basis function couples with every node in the surrounding 3^d block.
    Along one axis, an unknown at position i couples with neighbours i-1, i, i+1 that are unknowns too.
    nnz = (sum over unknown positions of #unknown neighbours)^d  (tensor-product structure).
    """
    m = n - 2 if dirichlet else n            # unknowns per direction
    if m <= 0:
        return 0, 0, 0.0
    per_axis = 3 * m - 2 if m > 1 else 1    # sum of neighbour counts: 2 + 3(m-2) + 2
    nnz = per_axis ** d
    dofs = m ** d
    return dofs, nnz, nnz * bytes_per_nnz + (dofs + 1) * 8


def human(b):
    for unit in ["B", "KB", "MB", "GB", "TB", "PB"]:
        if b < 1000:
            return f"{b:.3g} {unit}"
        b /= 1000
    return f"{b:.3g} EB"


class MLP(torch.nn.Module):
    """tanh MLP. With hard=True the output is multiplied by g(x) = prod 4 x_i (1 - x_i), which vanishes
    on every face, so the Dirichlet condition holds exactly and no boundary penalty is needed."""

    def __init__(self, width, depth=3, hard=False):
        super().__init__()
        self.hard = hard
        layers, w_in = [], D
        for _ in range(depth):
            layers += [torch.nn.Linear(w_in, width), torch.nn.Tanh()]; w_in = width
        layers.append(torch.nn.Linear(w_in, 1))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        out = self.net(x)
        if self.hard:
            out = out * torch.prod(4 * x * (1 - x), dim=1, keepdim=True)
        return out


def laplacian(model, x):
    x = x.requires_grad_(True)
    u = model(x)
    g = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    lap = 0.0
    for i in range(D):
        lap = lap + torch.autograd.grad(g[:, i].sum(), x, create_graph=True)[0][:, i]
    return u.squeeze(1), lap


def exact(x):
    return torch.prod(torch.sin(np.pi * x), dim=1)


def boundary_batch(n, gen):
    x = torch.rand(n, D, generator=gen, dtype=torch.float64)
    dim = torch.randint(0, D, (n,), generator=gen)
    x[torch.arange(n), dim] = torch.randint(0, 2, (n,), generator=gen).double()
    return x


def train_pinn(width, steps, batch, lam=10.0, seed=0, hard=False):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = MLP(width, hard=hard).double()
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(0.8 * steps)], gamma=0.01)  # -> 1e-5 fine-tune
    hist = []
    t0 = time.time()
    for s in range(steps):
        xi = torch.rand(batch, D, generator=gen, dtype=torch.float64)
        xb = boundary_batch(batch // 2, gen).double()
        u, lap = laplacian(model, xi)
        f = D * np.pi ** 2 * exact(xi)
        loss = torch.mean((lap + f) ** 2)
        if not hard:
            loss = loss + lam * torch.mean(model(xb) ** 2)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if s % max(1, steps // 20) == 0 or s == steps - 1:
            hist.append((s, float(loss.detach())))
            print(f"   step {s:6d} loss {float(loss.detach()):.3e}  ({time.time() - t0:.0f}s)")
    return model, nparams, hist, time.time() - t0


def evaluate(model, n=20000, seed=123):
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(n, D, generator=gen, dtype=torch.float64)
    with torch.no_grad():
        un, ue = model(x).squeeze(1), exact(x)
        rel_l2 = float(torch.linalg.norm(un - ue) / torch.linalg.norm(ue))
        xc = torch.full((1, D), 0.5, dtype=torch.float64)
        centre = float(model(xc))
        xb = boundary_batch(5000, gen).double()
        bmax = float(model(xb).abs().max())
    return rel_l2, centre, bmax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--bc", choices=["hard", "penalty"], default="hard",
                    help="hard: exact Dirichlet via output ansatz (default); penalty: article's boundary loss")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    print("Part 1: Q1 FEM stiffness matrix size in 10-D (CSR, float64 values + int32 indices)")
    mem = []
    for n, bc in [(3, True), (4, True), (5, True), (6, True), (10, True), (5, False)]:
        dofs, nnz, b = fem_memory(n, dirichlet=bc)
        mem.append(dict(nodes_per_dir=n, dirichlet=bc, unknowns=dofs, nnz=nnz, bytes=b))
        print(f"   n={n:2d} {'Dirichlet' if bc else 'Neumann  '}: unknowns {dofs:>14,d}  nnz {nnz:>20,d}  -> {human(b)}")
    print(f"   (the article's network: 3 x 1024 tanh = "
          f"{sum(p.numel() for p in MLP(1024).parameters()):,d} parameters = "
          f"{human(8 * sum(p.numel() for p in MLP(1024).parameters()))} in float64)")
    print(f"Part 2: PINN, width {args.width}, {args.steps} steps, batch {args.batch}, BC: {args.bc}")
    model, npar, hist, secs = train_pinn(args.width, args.steps, args.batch, hard=args.bc == "hard")
    rel, centre, bmax = evaluate(model)
    print(f"   parameters {npar:,d}; training {secs:.0f}s; relative L2 error on 20k random points {rel:.3f}; "
          f"u(centre) = {centre:.4f} (exact 1); max |u| on boundary samples {bmax:.3f}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    g = np.linspace(0, 1, 81)
    G1, G2 = np.meshgrid(g, g)
    for j, (a, b) in enumerate([(0, 1), (1, 2), (2, 3)]):
        x = torch.full((g.size ** 2, D), 0.5, dtype=torch.float64)
        x[:, a] = torch.tensor(G1.ravel()); x[:, b] = torch.tensor(G2.ravel())
        with torch.no_grad():
            un = model(x).numpy().reshape(G1.shape)
        ue = exact(x).numpy().reshape(G1.shape)
        for i, (fld, t) in enumerate([(un, "PINN"), (ue, "exact")]):
            cs = axes[i, j].contourf(G1, G2, fld, 20, cmap="viridis", vmin=0, vmax=1); fig.colorbar(cs, ax=axes[i, j])
            axes[i, j].set_title(f"{t}: slice x{a}-x{b} (others 0.5)"); axes[i, j].set_aspect("equal")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "pinn_10d_slices.png"), dpi=110)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(dict(fem_memory=mem, pinn=dict(width=args.width, bc=args.bc, params=npar, steps=args.steps, batch=args.batch,
                                                 seconds=secs, rel_l2=rel, centre_value=centre,
                                                 boundary_max=bmax, history=hist)), f, indent=2)
    by = {(m["nodes_per_dir"], m["dirichlet"]): m for m in mem}
    assert by[(5, True)]["unknowns"] == 59049 and abs(by[(5, True)]["bytes"] / 1e9 - 3.39) < 0.01
    assert abs(by[(6, True)]["bytes"] / 1e9 - 120) < 1 and abs(by[(10, True)]["bytes"] / 1e12 - 319) < 1
    assert abs(by[(5, False)]["bytes"] / 1e12 - 1.65) < 0.01
    if args.bc == "hard":
        assert rel < 0.1
    print(f"VERIFIED: FEM memory figures match the article exactly; PINN relative L2 error {rel:.3f}")


if __name__ == "__main__":
    main()
