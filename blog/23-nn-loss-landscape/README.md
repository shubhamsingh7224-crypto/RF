# 23 · Small neural networks, many traps: exploring the loss landscape

**Source article:** [FerumLab, 2 Nov 2026](https://www.ferumlab.com/blog/nn-landscape)
**Status:** ✅ Independent implementation, tested.

## Idea
If the network architecture *contains* the exact target function, is training then easy? No. A network with sine activations, `a·sin(wx + b) + c`, can represent a sine wave exactly with only 4 parameters. Its loss is still **highly non-convex in the frequency w**: every wrong frequency that matches a few half-waves of the target gives a local minimum. Gradient methods started at random land in whichever valley is closest.

## Setup
| | target (1000 points on [0,1]) | sine network |
|---|---|---|
| single wave | `1.5 sin(3πx + 0.5)` | 1 hidden sine neuron, 4 parameters |
| two waves | `1.2 sin(3πx + 0.3) + 0.6 sin(11πx + 1.0)` | 2 hidden sine neurons, 7 parameters |

* Training: MSE, Adam with lr = 0.01, 10 000 epochs. Random starts with frequencies drawn from U(−40, 40). The article ran 4 starts; this runs **12 per model** to get a rough success rate.
* Loss-landscape **2D slices**, as in the article: (frequency, phase) for the single wave, and (w₁, w₂) for the two waves, with the remaining parameters at their true values.
* Sigmoid comparison: an MLP widened until MSE ≤ 2×10⁻⁴. Hidden units are initialised as transitions spread over [0,1]; see the note below.

## Run
```bash
pip install torch numpy matplotlib
python main.py              # ~2 min on 2 cores
python main.py --seeds 4    # article's number of starts
```

## Results (test run)
* **Sine network, single wave:** the global minimum was found in **4 of 12** starts. The other 8 stalled at MSE ≈ 1.0. The 1D frequency slice at the true phase has **12 local minima**.
* **Sine network, two waves:** the global minimum was found in **2 of 12** starts. The others stalled at MSE 0.17–0.82, typically with one frequency correct and the other wrong. The article found 1/4 and 0/4.
* **Sigmoid MLP:** the single wave needs 5 neurons (16 parameters, MSE 4.3e-5). The two waves need **28 neurons** (85 parameters, MSE 1.3e-4). The article reported 3 and 31 neurons. Width 4 happened to be *worse* than width 3, another trap.
* With PyTorch's default initialisation (weights in U(−1,1)), the sigmoid net could not reach 2e-4 on the two-wave target even at width 64. Every unit is then almost linear on [0,1]. Initialising steep transitions spread over the domain fixed this. Like the article's own caveat, this shows that the comparison depends on more than the activation function alone.

Plot: `outputs/loss_landscape.png` (the red star marks the global minimum).
