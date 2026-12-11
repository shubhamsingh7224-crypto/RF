# 07 · Brachistochrone as a graph problem

**Source article:** [FerumLab, 17 Feb 2026](https://www.ferumlab.com/blog/brachistochrone-graph)
**Status:** ✅ Independent implementation, tested.

## Idea
Discretise the region below A into a grid of nodes and connect each node to its neighbours. Each edge is weighted with the time a particle needs to traverse it, given that it has fallen from rest at A (`v = √(2gh)`). The fastest route from A to B is then a **shortest path** in this graph. Because speed depends only on depth, the edge weights are independent of the path history, so Dijkstra's algorithm is exact on the graph.

**Connectivity radius R.** With R = 1, only the 8 compass directions are available. A grid path can only move in multiples of 45°, so refining the grid **does not** make it converge to the cycloid. This is a classic metrication error. Allowing all primitive moves `(di,dj)` with `|di|,|dj| ≤ R` and `gcd(di,dj)=1` adds more directions, and the error shrinks.

## Code walkthrough
* `Grid.edge_time` gives two edge weights. `"midpoint"` is the article's choice: `ds / (√(2g h_mid) + ε)`. `"exact"` uses the constant-acceleration segment time `2ds/(v₀+v₁)`, which is the true travel time on that straight segment.
* `dijkstra` is a binary-heap Dijkstra that stores a predecessor array for `backtrack`.
* `label_correcting` is the article's BFS-style queue that re-queues improved nodes. The script checks that it gives identical labels.
* `polyline_time` re-evaluates the time of any returned path exactly, so the two weightings can be compared fairly.

## Run
```bash
pip install numpy scipy matplotlib
python main.py                      # N=50 -> 151 x 51 grid, R = 1,2,3,6
python main.py --N 100 --radii 1 6  # grid refinement
```

## Results (test run, A=(0,0), B=(3,−1), cycloid time 1.01831 s)
| weight | R | exact time of path | excess vs cycloid | max \|y − y_cyc\| |
|---|---|---|---|---|
| midpoint | 1 | 1.05153 | +3.26 % | 0.187 |
| midpoint | 6 | 1.02029 | +0.19 % | 0.056 |
| exact | 1 | 1.05153 | +3.26 % | 0.187 |
| exact | 2 | 1.02908 | +1.06 % | 0.086 |
| exact | 3 | 1.02220 | +0.38 % | 0.054 |
| exact | 6 | **1.01936** | **+0.10 %** | **0.026** |

* **Grid refinement at R = 1** (N = 50 → 100): the excess is +3.26 % → +3.23 %, so the path does not converge. This confirms the article's observation. At R = 6 the same refinement gives +0.07 % and a 0.013 deviation.
* The midpoint weights systematically **underestimate** the graph time near A (0.966 s against a true 1.020 s at R=6). The exact segment time removes this bias.
* Dijkstra and the label-correcting search agree exactly (difference 0.0).
