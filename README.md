# RF: reproductions of FerumLab's computational-science projects

This repository contains independent, tested Python and C++ re-implementations of **every project published on [FerumLab](https://www.ferumlab.com/)**: 26 blog articles on numerical methods and scientific machine learning, plus 8 online simulators. The site was surveyed on 11 Dec 2026.

Each project lives in its own folder. Every folder has a README explaining the science and the code, instructions for running and verifying it, the results of our test run, and an `outputs/` folder with plots and JSON.

> **Licensing and attribution.** FerumLab's pages carry "© 2026 FerumLab. All rights reserved." and publish no licence for their code. **No FerumLab source code was copied into this repository.** Every implementation here was written independently from the *publicly described* problem statements, equations and parameters, and each README links to the article it is based on. Where a detail was not stated, we made our own choice and say so in that README. All credit for the original ideas, write-ups and the online tools belongs to FerumLab. No licence has been added for the code in this repository; the owner can choose one.

## Quick start
```bash
git clone https://github.com/shubhamsingh7224-crypto/RF.git && cd RF
python -m pip install -r requirements.txt        # numpy scipy matplotlib sympy mpmath jax torch numba
python run_all.py                                # runs and verifies 32 projects (~8 min on 2 cores), writes TEST_REPORT.md
python run_all.py --all                          # + the two long neural-network trainings (25, 26)
cd blog/22-fem-gauss-points-vs-elements && python main.py   # or run any single project
```
Every `main.py` ends with assertions against analytic solutions or reference values and prints `VERIFIED`. Every simulator has a `test_*.py` suite (plain Python, also runnable with `pytest`).

## Project index: blog articles (in FerumLab's publication order)

Status: ✅ implemented and verified · ⚠️ partially tested (GPU parts could not run here)

| # | project | topic and methods | key verified result | status |
|---|---|---|---|---|
| 01 | [Shortest path vs fastest](blog/01-shortest-path-not-fastest) | brachistochrone tracks, constrained ODE (SciPy) | ODE descent time = analytic cycloid time to 1e-5 s; cycloid < arc < line | ✅ |
| 02 | [Symbolic stiffness matrix](blog/02-symbolic-stiffness-matrix-sympy) | bilinear rectangle, SymPy | closed form matches the article and Gauss quadrature (3.6e-15) | ✅ |
| 03 | [Brachistochrone with JAX](blog/03-brachistochrone-jax-gradient-descent) | discrete travel time, autodiff gradient descent | 20 % first-segment rule: true time within 0.1 % of the best polyline | ✅ |
| 04 | [Runge's phenomenon](blog/04-runge-phenomenon) | Lagrange interpolation, equidistant vs LGL nodes | 21 nodes: error 59.8 (equidistant) vs 0.017 (LGL) | ✅ |
| 05 | [Higher-order FEM (SciPy)](blog/05-higher-order-fem-poisson-scipy) | p-FEM for 1D Poisson, sparse assembly | optimal L² rates p+1 for p = 1…5 | ✅ |
| 06 | [Equidistant vs Lobatto nodes](blog/06-high-order-fem-equidistant-vs-lobatto) | conditioning and CG of one p = 20 element | κ = 8.8e9 vs 4.4e2; CG 72 vs 11 iterations | ✅ |
| 07 | [Brachistochrone as a graph](blog/07-brachistochrone-graph) | Dijkstra / label-correcting on a grid | R = 6 neighbourhood: +0.10 % vs cycloid (+0.07 % on a finer grid); R = 1 does not converge | ✅ |
| 08 | [Eikonal brachistochrone](blog/08-eikonal-brachistochrone) | Fast Marching, characteristic back-tracing | traced path time +0.14 % at 401² | ✅ |
| 09 | [NN piecewise-constant approximation](blog/09-nn-piecewise-constant-approx) | steep-sigmoid network (PyTorch) | Adam reaches the least-squares optimum | ✅ |
| 10 | [Isoperimetric problem](blog/10-isoperimetric-pytorch) | shoelace area, penalty, SGD (PyTorch) | regular 40-gon to 6e-6; perimeter drift = penalty theory | ✅ |
| 11 | [Gauss quadrature & brachistochrone](blog/11-gauss-quadrature-brachistochrone) | singular-element quadrature, L-BFGS (JAX) | more points in the first element → best polyline | ✅ |
| 12 | [Catenary with JAX](blog/12-catenary-jax) | energy minimisation, penalty vs augmented Lagrangian | exact-length chain matches cosh to 8e-4 (N = 50) | ✅ |
| 13 | [FEM made simple with NumPy](blog/13-fem-simple-numpy) | vectorised Q1 assembly, CG | O(h²) vs Fourier series; patch test exact | ✅ |
| 14 | [3D Poisson: NumPy vs JAX vs CUDA](blog/14-poisson3d-numpy-jax-cuda) | matrix-free CG on 5 backends | 4 CPU backends agree to 1e-13; JAX and Numba fastest on CPU | ⚠️ CuPy untested |
| 15 | [CG and floating-point precision](blog/15-cg-convergence-floating-point) | float32 / float64 / 80-digit mpmath CG | mpmath iterations = number of distinct eigenvalues (7, 8) | ✅ |
| 16 | [Eikonal: C++ CPU vs CUDA GPU](blog/16-eikonal-cpu-vs-gpu) | C++ FMM vs block-FIM (OpenMP) | FMM and FIM identical; FMM ≈ 2.9 s at 4096² | ⚠️ CUDA kernel untested |
| 17 | [The heat method (FEM)](blog/17-heat-method-fem) | geodesic distance via heat flow, Q1 FEM | mean error 0.0013 (free); routes correctly around a wall | ✅ |
| 18 | [Why floating-point precision matters](blog/18-floating-point-in-simulation) | underflow, Krylov support, positivity | 3 mechanisms isolated; `longdouble` fixes the 300² underflow | ✅ |
| 19 | [Curtain-rod supports (JAX)](blog/19-curtain-rod-supports-jax) | beam FEM, expected compliance, Newton | supports at 0.32, 1.39, 2.61, 3.68 m (article ≈ 0.30 / 1.40) | ✅ |
| 20 | [NN piecewise-linear approximation](blog/20-nn-piecewise-linear-approx) | fixed-knot ReLU network | under- and over-fitting demonstrated | ✅ |
| 21 | [NN: Poisson's equation](blog/21-nn-poisson-1d) | PINN vs Deep-Ritz loss | PINN RMS 7.5e-4 vs Ritz 5.7e-3 (median of 5 seeds) | ✅ |
| 22 | [Elements vs Gauss points](blog/22-fem-gauss-points-vs-elements) | variable-section bar FEM | **reproduces every published number** (0.0479671969 mm, …) | ✅ |
| 23 | [Loss-landscape traps](blog/23-nn-loss-landscape) | sine vs sigmoid networks, landscape slices | sine net finds the global minimum in 4/12 and 2/12 starts | ✅ |
| 24 | [Learning Gaussian quadrature](blog/24-learn-quadrature-rule) | trainable nodes and weights (JAX) | recovers Gauss–Legendre to 1e-13 (5 nodes) | ✅ |
| 25 | [PINN vs Deep Ritz, layered heat](blog/25-pinn-vs-deep-ritz-layered-heat) | interface problems, 2×256 MLP | Deep Ritz ≫ PINN at material interfaces | ✅ (long run) |
| 26 | [When PINNs beat FEM](blog/26-when-pinns-beat-fem) | 10-D Poisson PINN, FEM memory | FEM memory estimates reproduced exactly (3.39 GB … 319 TB) | ✅ (reduced width) |

## Project index: online simulators (offline command-line versions)

| # | simulator | method | verification | status |
|---|---|---|---|---|
| S01 | [Poisson 1D](simulators/01-poisson-1d-fem) | P1 FEM, Dirichlet/Neumann, expression input | SymPy exact solution; O(h²) | ✅ 6 tests |
| S02 | [Heat equation 1D](simulators/02-heat-equation-1d-fem) | FEM + θ-scheme | CN second order; BE first order; conservation | ✅ 5 tests |
| S03 | [Wave equation 1D](simulators/03-wave-equation-1d-fem) | FEM + Newmark | standing wave O(h²); energy drift 1e-15 | ✅ 4 tests |
| S04 | [Eikonal 2D](simulators/04-eikonal-2d-fmm) | Fast Marching, shapes, path tracing | distance, plane wave exact, wall detour | ✅ 4 tests |
| S05 | [Maxwell–Boltzmann 2D gas](simulators/05-maxwell-boltzmann-2d) | hard disks, cell list (Numba) | KS distance 0.006 to 2D MB; energy exact | ✅ 4 tests |
| S06 | [Two gases equilibration](simulators/06-two-gases-thermal-equilibration) | hard disks with a perforated wall | both halves reach T_eq within 0.05 % | ✅ 2 tests |
| S07 | [2D beam solver](simulators/07-beam-solver-2d) | Euler–Bernoulli FEM, Q/M/v, reactions | 7 textbook cases | ✅ 7 tests |
| S08 | [2D topology optimisation](simulators/08-topology-optimization-2d) | SIMP + OC + density filter, Q4 | patch test, FD sensitivities, PCG = direct | ✅ 4 tests |

## What could not be reproduced here (pending)
* **GPU code** (projects 14 and 16). The CuPy backend and the CUDA block-FIM kernel are included but were **not executed**, because the test machine has no NVIDIA GPU. They are marked untested in their READMEs. The CPU parts of both projects are fully tested.
* **Full-size 10-D PINN** (project 26). The article's 3 × 1024 network (2.11 M parameters) is available via `--width 1024`, but only the reduced 3 × 128 network was trained and verified on CPU.
* **Matter.js animation** (project 01). The browser physics demo was replaced by an ODE simulation of the same experiment. **Interactive browser UIs** (simulators) are replaced by command-line tools with plots and JSON export.

## Findings that go beyond the articles
Where our independent runs disagreed with, or added to, an article, the project README says so explicitly. For example:
* plain gradient descent had not converged in the catenary article's setting (12)
* plain Newton diverges from the article's start point in our curtain-rod model, so a safeguarded variant is used (19)
* the "zero heat" regions come from three distinct mechanisms, and only one of them is floating-point underflow (18)
* load-vector quadrature dominates the low-order errors in the Lobatto study (06)

## Repository layout
```
blog/NN-<slug>/        one folder per article: README.md, main.py (+ modules), outputs/
simulators/SNN-<slug>/ one folder per simulator: README.md, <tool>.py, test_<tool>.py, outputs/
run_all.py             runs everything, writes TEST_REPORT.md
requirements.txt       tested package versions
```
