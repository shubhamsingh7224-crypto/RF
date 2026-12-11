# 08 · Eikonal solution to the brachistochrone problem

**Source article:** [FerumLab, 3 Mar 2026](https://www.ferumlab.com/blog/eikonal-brachistochrone)
**Status:** ✅ Independent implementation, tested. The article used FerumLab's online simulator and published no code. The Fast Marching solver here is written from scratch.

## Theory
Let `T(x,y)` be the minimum time to reach (x,y) from A. Travel time is `∫ ds / v`, where the speed `v = √(2g(y_A − y))` depends only on position. Minimising it is therefore a shortest-path problem in an isotropic medium with slowness `1/v`. The value function satisfies the **eikonal equation**

$$|\nabla T| = \frac{1}{v(x,y)},\qquad T(A)=0 .$$

Its characteristics are the optimal paths, so the brachistochrone from A to B is obtained by following `−∇T` back from B to A. Because v = 0 at A's height, a small offset of `+1e-3` regularises the slowness, as in the article.

## Code walkthrough
* `fmm.py`
  * `fast_marching` is a first-order Fast Marching Method. It uses a heap of *Trial* nodes ordered by T and the Godunov upwind update, solving `((T−Tx)/dx)² + ((T−Ty)/dy)² = 1/v²` with a one-sided fallback. Nodes with `v ≤ 0` act as walls.
  * `backtrack` uses a central-difference ∇T, bilinear interpolation (`RegularGridInterpolator`) and RK2 steps of half a cell along `−∇T/|∇T|`.
* `main.py`
  * `verify_constant_speed` checks the solver against the exact distance field. The error halves roughly with h, as a first-order scheme should.
  * Domain 5 × 2 with A = (0,0) at the top-left corner and B = (5,−1), solved with n × n nodes for n = 51…401.
  * Reports T(B) from the eikonal field and the *exact* physical time of the traced polyline, plus the max distance between the cycloid and the path.

## Run
```bash
pip install numpy scipy matplotlib
python main.py                    # n = 51, 101, 201, 401
python main.py --sizes 101 801    # finer (pure-Python FMM: ~5 s at 801²)
```

## Results (test run; analytic cycloid time 1.38766 s)
| n | T(B) from eikonal field | exact time of traced path | max dist. to cycloid |
|---|---|---|---|
| 51 | 1.35442 (−2.40 %) | 1.39904 (+0.82 %) | 0.194 |
| 101 | 1.36041 (−1.96 %) | 1.39409 (+0.46 %) | 0.141 |
| 201 | 1.36580 (−1.58 %) | 1.39140 (+0.27 %) | 0.094 |
| 401 | 1.37047 (−1.24 %) | **1.38964 (+0.14 %)** | **0.064** |

* The path converges to the cycloid as the grid is refined, as the article states. Its true travel time approaches the optimum from above, as it must for any feasible path.
* The field value T(B) converges **from below** and only at about O(h^0.3). First-order FMM loses accuracy near the point source, where the speed is singular (v→0). Higher-order or source-factored schemes would fix this.
* Constant-speed check, max |T − distance|: 0.022, 0.013 and 0.0077 for n = 51, 101 and 201.
