# 16 · Eikonal solver: C++ Fast Marching vs block Fast Iterative Method (CPU / CUDA)

**Source article:** [FerumLab, 12 Jul 2026](https://www.ferumlab.com/blog/eikonal-cpu-gpu-cuda)
**Status:** ⚠️ Partially tested.
* ✅ `eikonal.cpp`: C++ FMM and an OpenMP block-FIM, compiled, run and verified.
* ❌ `fim_block_cupy.py`: the CUDA kernel, launched through CuPy. It was written but **not executed**, because the test machine has no NVIDIA GPU. Treat it as untested reference code.

## Theory
The eikonal equation `|∇T| = 1/v` gives first-arrival times. Both solvers use the same first-order Godunov upwind update at a node, with `a` and `b` the smallest neighbour values in x and y:

```
t = a + h/v                       if t ≤ b      (one-sided)
t = ½(a + b + √(2h²/v² − (a−b)²))   otherwise     (two-sided)
```

* **Fast Marching (FMM)**, Sethian 1996. This is Dijkstra-like: nodes are accepted once, in increasing T, from a priority queue. The cost is O(N log N), and the algorithm is inherently serial.
* **Fast Iterative Method (FIM)**, Jeong & Whitaker 2008. All *active* nodes are relaxed in parallel until nothing changes. The block variant splits the grid into 8×8 tiles, runs a few local sweeps per active tile (in GPU shared memory), and activates neighbouring tiles when a tile changes. It does more total work than FMM but is massively parallel, which suits GPUs.

## Code
| file | content |
|---|---|
| `eikonal.cpp` | `Grid<R>` templated on float or double. `fmm()` uses `std::priority_queue` with lazy deletion. `fim_block()` uses OpenMP over active tiles, with 4 inner sweeps and per-tile flags. It iterates to the exact discrete fixed point (`eps = 0`). The test case has two point sources at v = 1, checked against the exact distance field. |
| `bench.py` | Compiles with `-O3 -march=native -fopenmp`, runs all combinations, and writes `outputs/results.json` and `outputs/timings.png`. |
| `fim_block_cupy.py` | **Untested** CUDA version of the block-FIM: a shared-memory tile with a halo and an activity-flag swap per launch. |

## Run
```bash
g++ -O3 -march=native -fopenmp -std=c++17 -o eikonal eikonal.cpp
./eikonal fmm float 4096          # method precision n [threads]
python bench.py                   # sizes 1024 … 5000
python bench.py --sizes 1024 10000  # needs ~1.6 GB RAM at 10000²
# GPU machine only (untested here):
pip install cupy-cuda12x && python fim_block_cupy.py 4096
```

## Results (test run: 2-core cloud CPU, no GPU)
| n² | FMM float (1 thread) | FMM double | block-FIM float (2 threads) | block-FIM double | mean error |
|---|---|---|---|---|---|
| 1024² | 0.13 s | 0.14 s | 0.21 s | 0.20 s | 1.01e-3 |
| 2048² | 0.61 s | 0.63 s | 1.06 s | 1.16 s | 5.73e-4 |
| 4096² | 2.95 s | 2.81 s | 5.94 s | 6.81 s | 3.21e-4 |
| 5000² | 4.84 s | 5.46 s | 11.9 s | 13.4 s | 2.72e-4 |

* **Correctness:** FMM and block-FIM give **identical** errors in double precision. Both converge at first order: the error halves when h halves. An earlier version that stopped FIM at a 1e-6 *relative* change was 10 % less accurate at 5000². The fix was to iterate to the exact fixed point.
* **Performance:** the FMM times are of the same order as the article's CPU numbers (1.9 s at 4096² and 2.9 s at 5000²) and vary by about 10 % between runs. On 2 CPU cores the block-FIM is **slower** than serial FMM. FIM does several times more node updates, and 2 threads cannot hide that. The article's 2–3× FIM advantage comes from thousands of GPU threads and was not reproduced here because no GPU is available. The article reports 0.66 s at 4096² on an RTX 4060 Laptop GPU.
