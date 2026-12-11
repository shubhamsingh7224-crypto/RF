# 25 · PINNs vs Deep Ritz: heat conduction through layered materials

**Source article:** [FerumLab, 1 Dec 2026](https://www.ferumlab.com/blog/neural-networks-heat-conduction-pinn-deep-ritz)
**Status:** ✅ Independent implementation, tested. This is a long run: about 25 minutes on 2 CPU cores, plus 4 minutes for the 20k-epoch extra.

## Problem
Steady conduction `−(k T′)′ = 0` on (0,1), with `T(0) = 1`, `T(1) = 0`, and perfect contact at the interfaces, so T and the flux kT′ are continuous.
* Two layers: k = 1.0 | 0.1, interface at 0.5.
* Three layers: k = 1.0 | 0.1 | 1.0, interfaces at 0.3 and 0.6.

**Exact solution.** The flux is constant, `q = 1/Σ(lᵢ/kᵢ)`, so T is piecewise linear with kinks at the interfaces. Interface temperatures: T(0.5) = 0.9091 (two layers), and T(0.3) = 0.9189, T(0.6) = 0.1081 (three layers). A 101-node linear FEM, the article's reference, reproduces this to 1e-14.

## Methods
Network: 1 → 256 sigmoid → 256 sigmoid → 1, Adam with lr = 1e-3, 1000 uniform points, following the article.
| method | loss |
|---|---|
| PINN | `mean (k T″)²` + 1000·BC² |
| PINN + interface flux | the above + 100·Σ(k_L T′(a−) − k_R T′(a+))², with slopes sampled at a ± 1e-6 |
| Deep Ritz | trapezoidal `½∫k T′² dx` + 100·BC² |

**Why the PINN struggles.** Inside each layer the strong form only says T″ = 0, and any straight line satisfies that. The information about the material jump lives *only* at the interfaces, where the smooth network cannot form a kink. The Ritz energy `½∫kT′²` weights each layer by its conductivity, so the jump enters the loss everywhere. That is the variational advantage for heterogeneous media.

## Run
```bash
pip install torch numpy scipy matplotlib
python main.py                                    # both cases, 3 methods, 10 000 epochs (~25 min)
python main.py --cases "three layers" --methods "Deep Ritz" --epochs 20000 --tag _three_layers_ritz_20k
```

## Results (test run): error against the exact solution
| case | method | epochs | max error | RMS error |
|---|---|---|---|---|
| two layers | PINN | 10 000 | 0.420 | 0.244 |
| two layers | PINN + interface | 10 000 | 0.361 | 0.182 |
| two layers | **Deep Ritz** | 10 000 | **0.089** | **0.043** |
| three layers | PINN | 10 000 | 0.291 | 0.150 |
| three layers | PINN + interface | 10 000 | 0.139 | 0.049 |
| three layers | Deep Ritz | 10 000 | 0.276 | 0.147 |
| three layers | **Deep Ritz** | **20 000** | **0.038** | **0.013** |

* The plain PINN converges to an almost **straight line** in both cases, as the article reports.
* For two layers, the interface penalty helps only a little, and Deep Ritz is clearly best. It rounds the kink but tracks the solution, again matching the article.
* For three layers, Deep Ritz is **still near a straight line after 10 000 epochs**, but with 20 000 epochs, the article's stated count for this case, it becomes the most accurate method by far. At 10 000 epochs the interface-penalised PINN is ahead.

Plots: `outputs/layered_heat.png` (10k epochs, all methods) and `outputs/layered_heat_three_layers_ritz_20k.png`.
