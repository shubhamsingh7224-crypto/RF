# 20 · Neural network basics: piecewise-linear approximation

**Source article:** [FerumLab, 2 Sep 2026](https://www.ferumlab.com/blog/nn-piecewise-linear-approx)
**Status:** ✅ Independent implementation, tested.

## Idea
A ReLU network with one hidden layer is a **continuous piecewise-linear function**:

$$f(x)=\sum_i w_i\,\mathrm{ReLU}(x-c_i).$$

Each unit adds a kink, a change of slope `wᵢ`, at its knot cᵢ. With the first layer frozen (weights 1, knots evenly spaced in [−0.5, 1.5)), only the slopes are learned. That makes this linear spline regression on a fixed knot set, and the model is linear in w. As in project 09, exact least squares provides the global optimum for comparison.

## Code
* `ReluNet` freezes the hidden weights and biases and the output bias. The output weights are initialised uniformly in [−1, 1].
* Data: 100 points on [0,1] with uniform noise in [−0.1, 0.1]. Targets are sin(πx) and sin(4πx).
* Training uses the article's settings: MSE, Adam with lr = 0.1, 10 000 full-batch epochs.
* The script reports the training MSE and the MSE against the **clean** function, for both Adam and the exact least-squares solution.

## Run
```bash
pip install torch numpy matplotlib
python main.py      # ~12 s
```

## Results (test run)
| target | segments | Adam train MSE | Adam vs clean | LS train MSE | LS vs clean |
|---|---|---|---|---|---|
| sin(πx) | 10 | 3.24e-3 | 2.62e-4 | 3.24e-3 | 2.62e-4 |
| sin(4πx) | 10 | 8.96e-2 | 8.62e-2 | 8.96e-2 | 8.62e-2 |
| sin(4πx) | 20 | 6.37e-3 | 4.47e-3 | 4.40e-3 | 2.54e-3 |
| sin(4πx) | 30 | 3.00e-3 | **9.57e-4** | 2.78e-3 | 9.54e-4 |
| sin(4πx) | 200 | 2.26e-3 | 4.85e-4 | **1.2e-27** | **4.74e-3** |

* Ten segments **underfit** sin(4πx), because only 5 knots fall inside [0,1]. Thirty segments track it closely, matching the article's observations.
* **Overfitting**, which the article mentions qualitatively: with 200 segments the exact least-squares fit interpolates the noise (zero training error) and is 5× worse against the clean function than 30 segments.
* Interestingly, Adam with 200 segments does *not* overfit. Within 10 000 epochs it does not reach the interpolating solution, because the ReLU features are highly correlated and ill-conditioned. Early stopping acts as implicit regularisation. For 20 and 30 segments, Adam is also slightly short of the least-squares optimum.
