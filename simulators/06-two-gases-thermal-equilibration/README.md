# S06 · Two gases thermal equilibration simulator

**Original:** [FerumLab online simulator](https://www.ferumlab.com/calc/two-gases-thermal-equilibration), 30 May 2026.
**Status:** ✅ Independent offline re-implementation, tested.

## Physics
Two hard-disk gases at temperatures T_L and T_R are separated by a wall. After a set number of frames, an opening appears in the wall. Particles cross and collide, and energy conservation (m = k_B = 1, 2D) fixes the common final temperature:

$$T_{eq}=\frac{N_L T_L + N_R T_R}{N_L+N_R}.$$

Each half's temperature is computed from the particles currently in that half, as `½⟨v²⟩`.

## Method
The same Numba hard-disk engine as S05 (`gas2d.py`), plus a partition wall at `x = left_fraction`. The solid parts of the wall reflect particles specularly. The opening spans the middle `hole_fraction` of the height and is enabled after `open_after` frames. Initial velocities are Maxwell–Boltzmann at each side's temperature, rescaled to match it exactly.

The inputs mirror the original tool: number of particles, radius, left fraction, hole fraction, T_L, T_R, frames before opening, and Δt.

## Usage
```bash
pip install numpy scipy numba matplotlib
python two_gases.py                                    # 6000 particles, T_L=2, T_R=0.5, ~15 s
python two_gases.py --left-fraction 0.3 --T-left 5 --T-right 1 --hole-fraction 0.1
python test_two_gases.py
```
Outputs: `outputs/two_gases.png` (temperature histories with the T_eq line, speed histogram against MB(T_eq), particle snapshot) and `outputs/two_gases.json`.

## Verification (test run)
* Default: predicted T_eq = 1.2500. Final T_left = **1.2506** and T_right = **1.2495**. Energy drift 3.6e-16, and the KS distance of all speeds to MB(T_eq) is 0.0066.
* Tests (2/2 pass):
  * with the wall closed, particle counts and temperatures stay separate
  * with an asymmetric split (40/60, T = 3 / 1), both halves reach T_eq within 5 % and energy is conserved to 1e-12
