# 09 · Solving the isoperimetric problem with PyTorch

**Source article:** [FerumLab, 23 Mar 2026](https://www.ferumlab.com/blog/isoperimetric-pytorch)
**Status:** ✅ Independent implementation, tested.

## Theory
Among all closed curves of a given perimeter, the circle encloses the largest area (Dido's problem). Among N-gons, the optimum is the **regular N-gon**, with `A = P²/(4N tan(π/N))`. The shape is an ordered set of N vertices:

* area by the shoelace formula, `A = ½ Σ (xᵢ yᵢ₊₁ − xᵢ₊₁ yᵢ)`
* perimeter `P = Σ ‖pᵢ₊₁ − pᵢ‖`

The constraint is enforced by a **quadratic penalty**, as in the article:

$$\mathcal L = -A + \tfrac K2 (P-P_0)^2 .$$

A finite K means the constraint is not met exactly. At the stationary point `dA/dP = K(P − P₀)`. For the regular N-gon, `dA/dP = P/(2N tan(π/N))`, so the predicted perimeter is `P* = P₀ / (1 − 1/(2N tan(π/N) K))`. The script checks this prediction.

## Code
* `area` and `perimeter` are written with `torch.roll`, so autograd provides ∂L/∂vertices.
* `initial_shape` is a non-convex 40-vertex blob.
* The optimiser is `torch.optim.SGD` with lr = 1e-3, K = 10 and 200 000 iterations, the article's settings.
* Validation compares the result with the regular 40-gon of the same final perimeter, compares the perimeter drift with penalty theory, and measures the spread of edge lengths and radii.

## Run
```bash
pip install torch numpy matplotlib
python main.py                       # ~40 s on 2 CPU cores
python main.py --K 1000 --lr 1e-5    # stiffer penalty (needs smaller step)
```

## Results (test run)
| quantity | value |
|---|---|
| initial area / perimeter | 5.38671 / 10.38922 |
| final area / perimeter | **8.85045** / 10.55689 |
| perimeter predicted by penalty theory | 10.55689 |
| regular 40-gon with the final perimeter | 8.85050 (ratio 0.999994) |
| circle with P₀ (upper bound) | 8.58926 |
| relative spread of vertex radii | 7.2e-4 |

The optimiser converges to the regular 40-gon, the discrete circle. The final area *exceeds* the circle bound for P₀ only because the penalty lets the perimeter grow by 1.6 %, and that growth agrees exactly with the predicted P*. Edge lengths equalise more slowly (3 % spread). Tangential vertex motion barely changes the area, so it is a very flat direction for SGD.
