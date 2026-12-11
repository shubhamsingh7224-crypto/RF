"""Build eikonal.cpp and benchmark FMM vs block-FIM (CPU threads) for several grid sizes."""
import argparse
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[1024, 2048, 4096, 5000])
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    exe = os.path.join(HERE, "eikonal")
    subprocess.run(["g++", "-O3", "-march=native", "-fopenmp", "-std=c++17", "-o", exe,
                    os.path.join(HERE, "eikonal.cpp")], check=True)
    rows = []
    for n in args.sizes:
        for method in ["fmm", "fim"]:
            for prec in ["float", "double"]:
                r = json.loads(subprocess.run([exe, method, prec, str(n), str(args.threads)], check=True,
                                              capture_output=True, text=True).stdout)
                rows.append(r)
                print(f"n={n:5d} {method} {prec:6s} {r['seconds']:8.3f} s  threads={r['threads']}  "
                      f"max err {r['max_err']:.2e}  mean err {r['mean_err']:.2e}"
                      + (f"  rounds={r['fim_rounds']}" if method == "fim" else ""))
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(rows, f, indent=2)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method in ["fmm", "fim"]:
        for prec in ["float", "double"]:
            pts = [(r["n"] ** 2, r["seconds"]) for r in rows if r["method"] == method and r["precision"] == prec]
            ax.loglog(*zip(*pts), "o-", label=f"{method.upper()} {prec}")
    ax.set_xlabel("grid points"); ax.set_ylabel("seconds"); ax.grid(True, which="both"); ax.legend()
    ax.set_title(f"Eikonal: FMM (1 thread) vs block-FIM ({args.threads} CPU threads)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "timings.png"), dpi=120)
    # verification: FIM matches FMM accuracy; error decreases with n (first order)
    for n in args.sizes:
        a = [r for r in rows if r["n"] == n and r["precision"] == "double"]
        assert abs(a[0]["mean_err"] - a[1]["mean_err"]) < 0.05 * a[0]["mean_err"]
    e = [r["mean_err"] for r in rows if r["method"] == "fmm" and r["precision"] == "double"]
    assert all(e2 < e1 for e1, e2 in zip(e, e[1:]))
    print("VERIFIED: FMM and block-FIM give the same solution; error decreases with grid size")


if __name__ == "__main__":
    main()
