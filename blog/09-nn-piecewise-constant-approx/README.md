# 09 · Neural network basics: piecewise-constant approximation

**Source article:** [FerumLab, 18 Mar 2026](https://www.ferumlab.com/blog/nn-piecewise-constant-approx)
**Status:** ✅ Independent implementation, tested.

## Idea
A one-hidden-layer network with a very steep sigmoid behaves like a sum of **step functions**:

$$f(x)=\sum_{i=1}^{n} w_i\,\sigma\big(k(x-c_i)\big),\qquad \sigma(z)=\frac1{1+e^{-z}},\ k=1000 .$$

The first layer is fixed (weights 1, biases −cᵢ with evenly spaced step positions cᵢ ∈ [0,1)), so each hidden neuron switches on at cᵢ. The trainable output weights set the jump heights. The result is a staircase, and more steps give finer resolution. This is the simplest constructive view of the universal approximation theorem.

Only the output weights are trained, so the model is **linear in its parameters**. The MSE loss is therefore convex, and its global optimum is a linear least-squares problem. The script uses this to check that Adam actually finds the best staircase.

## Code
* `StepNet` is a `torch.nn.Module` with frozen first-layer weights and biases and a frozen zero output bias. The output weights are initialised uniformly in [−1, 1], as in the article.
* `train` uses 100 evenly spaced points, MSE, `torch.optim.Adam` with lr = 0.01 and 2000 epochs. It then compares with `numpy.linalg.lstsq` on the hidden-feature matrix.

## Run
```bash
pip install torch numpy matplotlib
python main.py
```

## Results (test run)
| target | segments | MSE (Adam) | MSE (least-squares optimum) |
|---|---|---|---|
| sin(πx) | 5 | 1.10e-2 | 1.10e-2 |
| sin(πx) | 10 | **2.56e-3** | 2.56e-3 |
| sin(3πx) | 10 | 2.31e-2 | 2.31e-2 |
| sin(3πx) | 20 | **6.82e-3** | 6.82e-3 |

Doubling the number of steps cuts the error by 3–4×, as expected: the error of a staircase scales like h². Adam reaches the global least-squares optimum. Plots: `outputs/piecewise_constant.png`.
