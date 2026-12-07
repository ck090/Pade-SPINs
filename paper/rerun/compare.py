"""Compare re-run metrics with the paper's (the repo's models/*_error_metrics.json).

    python paper/rerun/compare.py --out runs/rerun

Prints, per PDE and method, the mean and worst-case relative MSE and relative L2 error over the held-out
parameters for the paper and the re-run, the training-loop times, and LaTeX rows for a results table with
the hard-constrained PINN column. Also writes <out>/summary.json.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
PDES = ["heat", "fokkerplanck", "schrodinger", "burgers", "allencahn",
        "heat2d", "poisson2d", "allencahn2d", "fokkerplanck2d"]


def load(path, idx):
    """Per-instance (Rel_MSE, Rel_RMSE) arrays; idx selects the entry of 2-element lists (0 = Padé/f0, 1 = network)."""
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    pick = lambda v: v[idx] if isinstance(v, list) else v
    return (np.array([pick(e["Rel_MSE"]) for e in d.values()]), np.array([pick(e["Rel_RMSE"]) for e in d.values()]))


def stats(x):
    return None if x is None else {"n": int(len(x[0])), "mse_mean": float(x[0].mean()), "mse_max": float(x[0].max()),
                                   "l2_mean": float(x[1].mean()), "l2_max": float(x[1].max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/rerun")
    a = ap.parse_args()
    out = os.path.abspath(os.path.join(REPO, a.out))
    summary = {}
    for pde in PDES:
        paper, rerun = os.path.join(REPO, "models"), os.path.join(out, "models")
        hc = os.path.join(out, "hc_pinn", "models")
        s = {"paper": {"pade": stats(load(f"{paper}/pade_pinn_{pde}_error_metrics.json", 0)),
                       "spin": stats(load(f"{paper}/pade_pinn_{pde}_error_metrics.json", 1)),
                       "pinn": stats(load(f"{paper}/pinn_{pde}_error_metrics.json", 0))},
             "rerun": {"pade": stats(load(f"{rerun}/pade_pinn_{pde}_error_metrics.json", 0)),
                       "spin": stats(load(f"{rerun}/pade_pinn_{pde}_error_metrics.json", 1)),
                       "pinn": stats(load(f"{rerun}/pinn_{pde}_error_metrics.json", 0)),
                       "f0": stats(load(f"{hc}/pade_pinn_{pde}_error_metrics.json", 0)),
                       "hc_pinn": stats(load(f"{hc}/pade_pinn_{pde}_error_metrics.json", 1))},
             "timing": {}}
        for m in ("pade_pinn", "pinn", "hc_pinn"):
            tp = os.path.join(out, "timing", f"{pde}_{m}.json")
            if os.path.exists(tp):
                s["timing"][m] = json.load(open(tp))
        summary[pde] = s

        print(f"\n=== {pde}")
        print(f"  {'':14s} {'n':>3s} {'MSE mean':>10s} {'MSE max':>10s} {'L2 mean':>10s} {'L2 max':>10s}")
        for src in ("paper", "rerun"):
            for k, v in s[src].items():
                if v:
                    print(f"  {src + ':' + k:14s} {v['n']:3d} {v['mse_mean']:10.3e} {v['mse_max']:10.3e} {v['l2_mean']:10.3e} {v['l2_max']:10.3e}")
        for m, t in s["timing"].items():
            print(f"  time {m:10s} train loop {t['train_loop_s'] / 60:7.1f} min   total {t['total_s'] / 60:7.1f} min")

    print("\n% LaTeX rows (re-run): PDE & Pade mean & max & Pade-SPIN mean & max & HC-PINN mean & max & PINN mean & max  [rel. MSE]")
    for pde in PDES:
        r = summary[pde]["rerun"]
        cells = []
        for k in ("pade", "spin", "hc_pinn", "pinn"):
            v = r[k]
            cells += [f"{v['mse_mean']:.3e}", f"{v['mse_max']:.3e}"] if v else ["--", "--"]
        print(f"{pde} & " + " & ".join(cells) + " \\\\")
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
