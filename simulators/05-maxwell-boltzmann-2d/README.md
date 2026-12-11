# S05 · Maxwell–Boltzmann gas 2D simulator

**Original:** [FerumLab online simulator](https://www.ferumlab.com/calc/maxwell-boltzmann-2d-sim), 18 May 2026.
**Status:** ✅ Independent offline re-implementation, tested.

## Physics
Hard disks in a box collide elastically with each other and with the walls. Whatever the initial velocity distribution, collisions randomise velocity directions and redistribute energy. The speed distribution relaxes to the **2D Maxwell–Boltzmann** law (m = k_B = 1):

$$f(v)=\frac{v}{T}\,e^{-v^2/2T},\qquad T=\tfrac12\langle v^2\rangle .$$

It is linear in v near 0, unlike the 3D law, which is ∝ v².

## Method (`gas2d.py`, compiled with Numba)
* Fixed time step: free flight, then specular wall reflection.
* **Cell list** with cell size ≥ 2r, rebuilt every step. Each pair is checked once using a half-stencil of neighbour cells.
* Overlapping, approaching pairs exchange the normal component of their relative velocity, `vᵢ −= ((vᵢ−vⱼ)·d/|d|²) d`, which is the exact elastic rule for equal masses.
* Initial speeds are all v₀ (`--mode uniform`) or uniform in [0, 2v₀] (`--mode random`), with random directions and zero total momentum.

## Usage
```bash
pip install numpy scipy numba matplotlib
python mb2d.py                                   # 5000 particles, ~2 s
python mb2d.py --n 20000 --radius 0.001 --steps 2000
python test_mb2d.py
```
Outputs: `outputs/mb2d.png` (particles, histogram against theory, KS relaxation curve) and `outputs/mb2d.json`.

## Verification (test run)
* Default run: N = 5000, 4000 steps in 1.7 s, about 109 collisions per particle. The Kolmogorov–Smirnov distance to the 2D Maxwell–Boltzmann CDF fell from **0.614** (all speeds equal) to **0.0061** (p = 0.99).
* Total kinetic energy is conserved to round-off (relative drift < 1e-15).
* 20 000 particles × 2000 steps run in about 2 s, so tens of thousands of particles are practical, as in the original.
* Unit tests (4/4 pass): relaxation and energy, a head-on collision swaps velocities, wall reflection, and normalisation of the MB density.

Note: walls reverse momentum, so total momentum is *not* conserved. Only energy is.
