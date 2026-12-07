"""Run one training experiment, unmodified, into a separate output folder, and record its training time.

    python paper/rerun/run_experiment.py --pde heat --method pade_pinn --out runs/rerun
    python paper/rerun/run_experiment.py --pde heat --method hc_pinn   --out runs/rerun

Methods
  pade_pinn  Padé-SPIN:  u = P_[L,M](x, t; lambda) + t * NN(x, t, lambda)   (pdes/<pde>/train_pade_pinn.py)
  pinn       vanilla parametric PINN with an initial-condition loss          (pdes/<pde>/train_pinn.py)
  hc_pinn    hard-constrained PINN: u = f0(x) + t * NN(x, t, lambda), i.e. Padé-SPIN with the Padé term
             replaced by the initial condition. It runs train_pade_pinn.py with the Padé constructors
             patched to return the initial condition, so the architecture, gate, zero-initialized
             output layer, collocation budget, causal training, RAR, optimizer and evaluation are
             identical to Padé-SPIN. In its metrics JSON the first ("Padé") entry is the frozen initial
             condition f0 and the second entry is the hard-constrained PINN.

All outputs go to <out>/: models/<script-prefix>_<pde>*.{pkl,json} (hc_pinn runs land in
<out>/hc_pinn/models/), figs/, and timing/<pde>_<method>.json with the wall-clock time of the training loop
(first to last iteration, measured with device synchronization). Nothing in the repo's models/ or figs/ is
touched.

Shared-server safety: JAX does not preallocate GPU memory and is capped at
XLA_PYTHON_CLIENT_MEM_FRACTION (default 0.35), BLAS/OpenMP threads are capped at 4, and the run refuses to
start when less than PADE_SPIN_MIN_AVAILABLE_GB (default 32) GB of RAM is available. Run one experiment at
a time (paper/rerun/run_all.sh does this).
"""
import os

for _k, _v in {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.35",
               "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}.items():
    os.environ.setdefault(_k, _v)

import argparse
import dataclasses
import importlib
import json
import pickle
import runpy
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
PDES = ["heat", "fokkerplanck", "schrodinger", "burgers", "allencahn",
        "heat2d", "poisson2d", "allencahn2d", "fokkerplanck2d"]


def available_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        return None


def patch_ic_only():
    """Make every Padé constructor return the initial condition itself (hard-constrained PINN)."""
    import common.pade_time_approx as pta

    def single(u0_expr, x_sym, t_sym, pde_op, *args, **kwargs):
        return u0_expr, [u0_expr]

    def pair(u0_expr, v0_expr, *args, **kwargs):
        return u0_expr, v0_expr, [u0_expr], [v0_expr]

    for name in dir(pta):
        if name.startswith("compute_pade_time"):
            setattr(pta, name, pair if name.endswith("_pair") else single)


def patch_epochs(pde, epochs):
    """Smoke tests only: shorten the schedule (RAR moved to the midpoint)."""
    cfgmod = importlib.import_module(f"pdes.{pde}.config")
    for name, obj in list(vars(cfgmod).items()):
        if isinstance(obj, type) and dataclasses.is_dataclass(obj) and "epochs" in obj.__dataclass_fields__:
            setattr(cfgmod, name, lambda *a, _c=obj, **k: dataclasses.replace(_c(*a, **k), epochs=epochs,
                                                                              rar_every=max(1, epochs // 2)))
            return
    raise RuntimeError(f"no config dataclass for {pde}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pde", required=True, choices=PDES)
    ap.add_argument("--method", required=True, choices=["pade_pinn", "pinn", "hc_pinn"])
    ap.add_argument("--out", required=True, help="output folder (relative to the repo root or absolute)")
    ap.add_argument("--epochs", type=int, default=None, help="override the iteration count (smoke tests only)")
    a = ap.parse_args()

    min_gb = float(os.environ.get("PADE_SPIN_MIN_AVAILABLE_GB", "32"))
    avail = available_gb()
    if avail is not None and avail < min_gb:
        sys.exit(f"only {avail:.0f} GB RAM available (< {min_gb:.0f} GB); not starting {a.pde}/{a.method}")

    out = os.path.abspath(os.path.join(REPO, a.out))
    run_dir = os.path.join(out, "hc_pinn") if a.method == "hc_pinn" else out
    os.makedirs(os.path.join(run_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(out, "timing"), exist_ok=True)
    os.chdir(run_dir)  # the training scripts write models/... relative to the working directory
    sys.path.insert(0, REPO)

    import common.plotting as plotting
    import common.causal as causal
    plotting.BASE_DIR = run_dir  # figures go to <run_dir>/figs instead of the repo's figs/
    if a.method == "hc_pinn":
        patch_ic_only()
    if a.epochs:
        patch_epochs(a.pde, a.epochs)

    # Timing hooks: causal_eps_schedule is called once per iteration before the update; save_model()
    # (pickle.dump) is called right after the loop. Neither changes the run.
    stamps, count = {}, [0]
    orig_sched, orig_dump = causal.causal_eps_schedule, pickle.dump

    def sched(*args, **kwargs):
        count[0] += 1
        if count[0] == 1:
            stamps["loop_start"] = time.perf_counter()
        return orig_sched(*args, **kwargs)

    def dump(obj, f, *args, **kwargs):
        if "loop_end" not in stamps and count[0] > 0:
            import jax
            jax.block_until_ready(obj)
            stamps["loop_end"] = time.perf_counter()
        return orig_dump(obj, f, *args, **kwargs)

    causal.causal_eps_schedule, pickle.dump = sched, dump
    script = "train_pinn.py" if a.method == "pinn" else "train_pade_pinn.py"
    t0 = time.perf_counter()
    runpy.run_path(os.path.join(REPO, "pdes", a.pde, script), run_name="__main__")
    total = time.perf_counter() - t0

    import jax
    res = {"pde": a.pde, "method": a.method, "iterations": count[0],
           "train_loop_s": stamps["loop_end"] - stamps["loop_start"],
           "setup_s": stamps["loop_start"] - t0,  # includes symbolic Padé construction for pade_pinn
           "total_s": total, "devices": [str(d) for d in jax.devices()],
           "env": {k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION",
                                                   "OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES")}}
    with open(os.path.join(out, "timing", f"{a.pde}_{a.method}.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n[run_experiment] {a.pde}/{a.method}: training loop {res['train_loop_s']:.1f} s, total {total:.1f} s")


if __name__ == "__main__":
    main()
