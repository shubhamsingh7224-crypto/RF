// Eikonal solver benchmark: Fast Marching (serial) vs block Fast Iterative Method (OpenMP).
//
// Independent implementation inspired by FerumLab's article
// "Eikonal Solver: C++ on CPU vs. CUDA on GPU".
// The block-FIM here runs on CPU threads; fim_block.cu contains the same
// algorithm as a CUDA kernel (provided for GPU machines, untested here).
//
// |grad T| = 1/v on an n x n grid, spacing h, first-order Godunov upwind update.
// Usage: ./eikonal <fmm|fim> <float|double> <n> [threads]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <queue>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

template <class R>
static inline R godunov(R a, R b, R h, R s) {
    // a, b: smallest neighbour in x and y; s: slowness
    const R INF = std::numeric_limits<R>::infinity();
    if (a > b) std::swap(a, b);
    if (a == INF) return INF;
    R t = a + h * s;
    if (t <= b) return t;
    R d = 2 * h * h * s * s - (a - b) * (a - b);
    return (d >= 0) ? R(0.5) * (a + b + std::sqrt(d)) : t;
}

template <class R>
struct Grid {
    int n; R h;
    std::vector<R> T, slow;
    Grid(int n_, R h_) : n(n_), h(h_), T((size_t)n_ * n_, std::numeric_limits<R>::infinity()), slow((size_t)n_ * n_, R(1)) {}
    inline size_t id(int i, int j) const { return (size_t)i * n + j; }
    inline R update(int i, int j) const {
        const R INF = std::numeric_limits<R>::infinity();
        R a = std::min(j > 0 ? T[id(i, j - 1)] : INF, j < n - 1 ? T[id(i, j + 1)] : INF);
        R b = std::min(i > 0 ? T[id(i - 1, j)] : INF, i < n - 1 ? T[id(i + 1, j)] : INF);
        return godunov(a, b, h, slow[id(i, j)]);
    }
};

// ---------------------------------------------------------------- Fast Marching
template <class R>
void fmm(Grid<R>& g, const std::vector<std::pair<int, int>>& src) {
    const int n = g.n;
    std::vector<unsigned char> known((size_t)n * n, 0);
    using Item = std::pair<R, size_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
    for (auto& s : src) { g.T[g.id(s.first, s.second)] = 0; heap.push({R(0), g.id(s.first, s.second)}); }
    const int di[4] = {-1, 1, 0, 0}, dj[4] = {0, 0, -1, 1};
    while (!heap.empty()) {
        auto [t, k] = heap.top(); heap.pop();
        if (known[k] || t > g.T[k]) continue;   // lazy deletion of outdated entries
        known[k] = 1;
        int i = (int)(k / n), j = (int)(k % n);
        for (int d = 0; d < 4; ++d) {
            int a = i + di[d], b = j + dj[d];
            if (a < 0 || a >= n || b < 0 || b >= n) continue;
            size_t kk = g.id(a, b);
            if (known[kk]) continue;
            R tn = g.update(a, b);
            if (tn < g.T[kk]) { g.T[kk] = tn; heap.push({tn, kk}); }
        }
    }
}

// ---------------------------------------------------------------- block Fast Iterative Method
// The grid is split into B x B blocks. Active blocks are relaxed with a few
// local Jacobi/Gauss-Seidel sweeps; a block whose values changed activates
// itself and its 4 neighbours for the next round. Converged when no block is active.
template <class R>
int fim_block(Grid<R>& g, const std::vector<std::pair<int, int>>& src, int B = 8, int inner = 4,
              R eps = R(0)) {  // eps = 0: iterate to the exact discrete fixed point
    const int n = g.n, nb = (n + B - 1) / B;
    std::vector<unsigned char> active((size_t)nb * nb, 0), next((size_t)nb * nb, 0), fixedsrc((size_t)n * n, 0);
    for (auto& s : src) {
        g.T[g.id(s.first, s.second)] = 0; fixedsrc[g.id(s.first, s.second)] = 1;
        active[(size_t)(s.first / B) * nb + s.second / B] = 1;
    }
    int rounds = 0;
    bool any = true;
    while (any) {
        ++rounds;
        std::fill(next.begin(), next.end(), 0);
        #pragma omp parallel for schedule(dynamic, 16)
        for (long bk = 0; bk < (long)nb * nb; ++bk) {
            if (!active[bk]) continue;
            int bi = (int)(bk / nb), bj = (int)(bk % nb);
            int i0 = bi * B, j0 = bj * B, i1 = std::min(n, i0 + B), j1 = std::min(n, j0 + B);
            bool changed = false;
            for (int it = 0; it < inner; ++it) {
                bool ch = false;
                for (int i = i0; i < i1; ++i)
                    for (int j = j0; j < j1; ++j) {
                        size_t k = g.id(i, j);
                        if (fixedsrc[k]) continue;
                        R tn = g.update(i, j);
                        if (tn < g.T[k] - eps * tn) { g.T[k] = tn; ch = true; }
                    }
                changed |= ch;
                if (!ch) break;
            }
            if (changed) {
                // benign races: flags are only ever set to 1
                next[bk] = 1;
                if (bi > 0) next[bk - nb] = 1;
                if (bi < nb - 1) next[bk + nb] = 1;
                if (bj > 0) next[bk - 1] = 1;
                if (bj < nb - 1) next[bk + 1] = 1;
            }
        }
        any = false;
        for (auto v : next) if (v) { any = true; break; }
        std::swap(active, next);
    }
    return rounds;
}

template <class R>
int run(const std::string& method, int n, double& secs, double& maxerr, double& l1err, int& rounds) {
    R h = R(1) / R(n - 1);
    Grid<R> g(n, h);
    std::vector<std::pair<int, int>> src = {{n / 4, n / 4}, {3 * n / 4, 2 * n / 3}};  // two point sources, v = 1
    auto t0 = std::chrono::high_resolution_clock::now();
    rounds = 0;
    if (method == "fmm") fmm(g, src); else rounds = fim_block(g, src);
    auto t1 = std::chrono::high_resolution_clock::now();
    secs = std::chrono::duration<double>(t1 - t0).count();
    maxerr = 0; l1err = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double ex = 1e300;
            for (auto& s : src) ex = std::min(ex, std::hypot((i - s.first) * (double)h, (j - s.second) * (double)h));
            double e = std::fabs((double)g.T[g.id(i, j)] - ex);
            maxerr = std::max(maxerr, e); l1err += e;
        }
    l1err /= (double)n * n;
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s <fmm|fim> <float|double> <n> [threads]\n", argv[0]); return 1; }
    std::string method = argv[1], prec = argv[2];
    int n = std::atoi(argv[3]);
#ifdef _OPENMP
    if (argc > 4) omp_set_num_threads(std::atoi(argv[4]));
    int nt = omp_get_max_threads();
#else
    int nt = 1;
#endif
    double secs, maxerr, l1; int rounds;
    if (prec == "float") run<float>(method, n, secs, maxerr, l1, rounds);
    else run<double>(method, n, secs, maxerr, l1, rounds);
    std::printf("{\"method\":\"%s\",\"precision\":\"%s\",\"n\":%d,\"threads\":%d,\"seconds\":%.6f,"
                "\"max_err\":%.6e,\"mean_err\":%.6e,\"fim_rounds\":%d}\n",
                method.c_str(), prec.c_str(), n, method == "fmm" ? 1 : nt, secs, maxerr, l1, rounds);
    return 0;
}
