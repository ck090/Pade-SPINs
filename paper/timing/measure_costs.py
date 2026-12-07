"""Computational-cost measurements for the Padé-SPIN paper (cost table).

Run on the same machine that trained the models (the GPU server), from the repo root, one copy at a
time, preferably with `nice -n 10`. The script caps JAX memory and BLAS threads and refuses to start a job
when less than 32 GB of RAM is available or the machine is busy (see the top of the file):

    python paper/timing/measure_costs.py                      # all nine PDEs
    python paper/timing/measure_costs.py --pdes heat burgers  # a subset
    python paper/timing/measure_costs.py --stage query        # only build/inference/MOL timings
    python paper/timing/measure_costs.py --full               # time complete training runs (slow)

Nothing in models/ is modified. For each PDE it measures:

  build   Time to construct the symbolic Padé approximation (SymPy Taylor coefficients + Padé
          coefficients + lambdify to JAX), i.e. a cold PadePINN.load_model() on the saved model.
  train   Training wall-clock of Padé-SPIN and of the PINN baseline. The unmodified training script
          is executed in a temporary directory for --iters iterations, with RAR moved to the halfway
          point. Per-iteration times before and after RAR, the JIT-compile overhead and the cost of one
          RAR refresh are measured and extrapolated to the paper's iteration count. --full instead runs
          the full schedule and reports the measured time.
  infer   Time to evaluate the trained Padé-SPIN (and PINN) on the full evaluation grid for one new
          parameter value, after compilation, averaged over --n-params held-out parameters.
  mol     Time of a method-of-lines solve for one parameter value: the reference solver used to
          produce the ground truth where one exists (heat, Allen-Cahn, Burgers, Schrödinger, 2D heat,
          2D Allen-Cahn), and an equivalent finite-difference + scipy solve_ivp(BDF) solver for the
          three PDEs whose ground truth is in closed form (1D/2D Fokker-Planck, 2D Poisson). For those
          three the relative MSE of the MOL solution against the exact solution is also reported.

Outputs paper/timing/output/<pde>.json, costs.json and costs_table.tex.
"""
import argparse
import dataclasses
import glob
import importlib
import json
import math
import os
import platform
import runpy
import shutil
import subprocess
import sys
import tempfile
import time

# Shared-server safety. Applied before JAX is imported, and inherited by every worker subprocess.
# By default JAX preallocates 75% of GPU memory, which on a unified-memory machine (e.g. GB10) is
# also system RAM. Never preallocate; cap JAX's share of memory, and cap BLAS/OpenMP threads.
# Override any of these by exporting the variable before running.
for _k, _v in {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.15",
               "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}.items():
    os.environ.setdefault(_k, _v)
MIN_AVAILABLE_GB = float(os.environ.get("PADE_SPIN_MIN_AVAILABLE_GB", "32"))

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.environ.get("PADE_SPIN_TIMING_DIR", os.path.join(HERE, "output"))
# Trained models to time (default: the repo's models/; e.g. runs/rerun/models for the re-run).
MODELS = os.path.abspath(os.path.join(REPO, os.environ.get("PADE_SPIN_MODELS_DIR", "models")))

PDES = ["heat", "fokkerplanck", "schrodinger", "burgers", "allencahn",
        "heat2d", "poisson2d", "allencahn2d", "fokkerplanck2d"]
LABELS = {"heat": "Heat", "fokkerplanck": "Fokker--Planck", "schrodinger": "Schr\\\"odinger",
          "burgers": "Burgers", "allencahn": "Allen--Cahn", "heat2d": "Heat 2D", "poisson2d": "Poisson 2D",
          "allencahn2d": "Allen--Cahn 2D", "fokkerplanck2d": "Fokker--Planck 2D"}
DIM2 = {"heat2d", "poisson2d", "allencahn2d", "fokkerplanck2d"}


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def _config(pde):
    """Return (module, class name, class) of the PDE's config dataclass and its test-parameter fn."""
    mod = importlib.import_module(f"pdes.{pde}.config")
    for name, obj in vars(mod).items():
        if isinstance(obj, type) and dataclasses.is_dataclass(obj) and "epochs" in obj.__dataclass_fields__:
            make_test = next(v for k, v in vars(mod).items() if k.startswith("make_test"))
            return mod, name, obj, make_test
    raise RuntimeError(f"no config dataclass in pdes.{pde}.config")


def _test_params(pde, cfg, make_test, n):
    """First n held-out parameters as a list of tuples (kappa,) or (theta, kappa)."""
    p = make_test(cfg)
    if isinstance(p, tuple):
        return [tuple(float(v) for v in vals) for vals in zip(*p)][:n]
    return [(float(v),) for v in p][:n]


def _available_gb():
    """MemAvailable from /proc/meminfo in GB (Linux), or None elsewhere."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        return None
    return None


def _preflight(label):
    """Refuse to start a job when the machine is short of memory or already busy."""
    avail = _available_gb()
    load1 = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0
    ncpu = os.cpu_count() or 1
    if avail is not None and avail < MIN_AVAILABLE_GB:
        sys.exit(f"[{label}] only {avail:.0f} GB RAM available (< {MIN_AVAILABLE_GB:.0f} GB); "
                 "not starting. Free memory (e.g. unload other GPU jobs) or set PADE_SPIN_MIN_AVAILABLE_GB.")
    if load1 > 0.5 * ncpu:
        sys.exit(f"[{label}] load average {load1:.1f} on {ncpu} cores; machine is busy, not starting.")


def _sync():
    import jax
    for a in jax.live_arrays():
        a.block_until_ready()


def _hardware():
    import jax
    info = {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
            "jax": jax.__version__, "devices": [str(d) for d in jax.devices()]}
    try:
        info["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                     capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        pass
    return info


# ----------------------------------------------------------------------------------------------
# training-time worker (runs the unmodified training script in a temporary directory)
# ----------------------------------------------------------------------------------------------
class _Stop(Exception):
    pass


def train_worker(pde, method, iters, warm, full, out_json):
    tmp = tempfile.mkdtemp(prefix=f"padespin_timing_{pde}_{method}_")
    os.makedirs(os.path.join(tmp, "models"))
    for f in glob.glob(os.path.join(REPO, "models", "*_error_metrics.json")):
        shutil.copy(f, os.path.join(tmp, "models"))  # PINN scripts read the Padé-SPIN metrics
    os.chdir(tmp)
    sys.path.insert(0, REPO)

    import pickle
    import common.causal as causal

    cfgmod, name, cls, _ = _config(pde)
    base = cls()
    epochs, rar_every = base.epochs, base.rar_every
    if not full:
        assert iters >= 4 * warm + 8, "--iters must be well above 4 x --warm"
        half = iters // 2
        setattr(cfgmod, name, lambda *a, **k: dataclasses.replace(cls(*a, **k), epochs=iters, rar_every=half))
        marks = {1: "start", warm + 1: "base_start", half - 1: "base_end", half + warm: "rar_start"}
        n_total = iters
    else:
        marks = {1: "start"}
        n_total = epochs

    stamps, count = {}, [0]
    orig_sched, orig_dump = causal.causal_eps_schedule, pickle.dump

    def sched(*a, **k):  # called exactly once per training iteration, before the update
        count[0] += 1
        if count[0] in marks:
            _sync()
            stamps[marks[count[0]]] = time.perf_counter()
        return orig_sched(*a, **k)

    def dump(obj, f, *a, **k):  # save_model() right after the training loop
        if count[0] >= n_total:
            import jax
            jax.block_until_ready(obj)
            stamps["end"] = time.perf_counter()
            raise _Stop
        return orig_dump(obj, f, *a, **k)

    causal.causal_eps_schedule, pickle.dump = sched, dump
    script = os.path.join(REPO, "pdes", pde, f"train_{method}.py")
    try:
        runpy.run_path(script, run_name="__main__")
        raise RuntimeError("training script finished without calling save_model")
    except _Stop:
        pass
    finally:
        causal.causal_eps_schedule, pickle.dump = orig_sched, orig_dump
        os.chdir(REPO)
        shutil.rmtree(tmp, ignore_errors=True)

    res = {"pde": pde, "method": method, "epochs": epochs, "rar_every": rar_every, "mode": "full" if full else "extrapolated"}
    if full:
        res["train_s"] = stamps["end"] - stamps["start"]
    else:
        half = iters // 2
        n_base = (half - 1) - (warm + 1)
        n_rar = iters - (half + warm) + 1
        t_base = (stamps["base_end"] - stamps["base_start"]) / n_base
        t_rar = (stamps["end"] - stamps["rar_start"]) / n_rar
        compile_s = max(0.0, (stamps["base_start"] - stamps["start"]) - warm * t_base)
        rar_event_s = max(0.0, (stamps["rar_start"] - stamps["base_end"]) - (warm + 1) * t_rar)
        n_rar_events = len([e for e in range(rar_every, epochs, rar_every)])  # RAR fires when epoch % R == 0 and epoch < epochs
        first_rar = min(rar_every, epochs)
        est = compile_s + t_base * (first_rar - 1) + t_rar * (epochs - first_rar + 1) + rar_event_s * n_rar_events
        res.update({"iters_timed": iters, "s_per_iter_before_rar": t_base, "s_per_iter_after_rar": t_rar,
                    "compile_s": compile_s, "rar_event_s": rar_event_s, "n_rar_events": n_rar_events,
                    "measured_short_run_s": stamps["end"] - stamps["start"], "train_s": est})
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)


# ----------------------------------------------------------------------------------------------
# method-of-lines solvers for the closed-form cases (same finite-difference + BDF scheme as the
# 2D heat reference in pdes/heat2d/physics.py)
# ----------------------------------------------------------------------------------------------
def _d1_d2(n, h):
    import numpy as np
    from scipy.sparse import diags
    off = np.ones(n - 1)
    D1 = diags([-off, off], [-1, 1]) / (2 * h)
    D2 = diags([off, -2.0 * np.ones(n), off], [-1, 0, 1]) / h ** 2
    return D1.tocsr(), D2.tocsr()


def mol_fokkerplanck_1d(x_int, t_eval, theta, kappa, p0):
    """p_t = theta*(p + x p_x) + kappa^2/2 p_xx, p = 0 at both ends; x_int are the interior nodes."""
    from scipy.sparse import diags, identity
    from scipy.integrate import solve_ivp
    n, h = len(x_int), x_int[1] - x_int[0]
    D1, D2 = _d1_d2(n, h)
    A = (theta * (identity(n) + diags(x_int) @ D1) + 0.5 * kappa ** 2 * D2).tocsr()
    sol = solve_ivp(lambda t, p: A @ p, (t_eval[0], t_eval[-1]), p0, t_eval=t_eval, method="BDF",
                    jac=lambda t, p: A, rtol=1e-6, atol=1e-9)
    return sol.y.T


def mol_fokkerplanck_2d(x_int, t_eval, theta, kappa, p0):
    """p_t = theta*(2p + x p_x + y p_y) + kappa^2/2 (p_xx + p_yy), p = 0 on the boundary."""
    from scipy.sparse import diags, identity, kron
    from scipy.integrate import solve_ivp
    n, h = len(x_int), x_int[1] - x_int[0]
    D1, D2 = _d1_d2(n, h)
    I, Xd = identity(n, format="csr"), diags(x_int)
    # row-major unknowns p[i_y, i_x]: x-derivatives act on the fast index
    A = (theta * (2 * kron(I, I) + kron(I, Xd @ D1) + kron(Xd @ D1, I))
         + 0.5 * kappa ** 2 * (kron(I, D2) + kron(D2, I))).tocsr()
    sol = solve_ivp(lambda t, p: A @ p, (t_eval[0], t_eval[-1]), p0.ravel(), t_eval=t_eval, method="BDF",
                    jac=lambda t, p: A, rtol=1e-6, atol=1e-9)
    return sol.y.T.reshape(len(t_eval), n, n)


def mol_poisson_2d(x_int, t_eval, kappa, f_src):
    """u_t = kappa (u_xx + u_yy) + f_src, u = 0 on the boundary, u(x, y, 0) = 0."""
    import numpy as np
    from scipy.sparse import identity, kron
    from scipy.integrate import solve_ivp
    n, h = len(x_int), x_int[1] - x_int[0]
    _, D2 = _d1_d2(n, h)
    I = identity(n, format="csr")
    A = (kappa * (kron(I, D2) + kron(D2, I))).tocsr()
    f = f_src.ravel()
    sol = solve_ivp(lambda t, u: A @ u + f, (t_eval[0], t_eval[-1]), np.zeros(n * n), t_eval=t_eval, method="BDF",
                    jac=lambda t, u: A, rtol=1e-6, atol=1e-9)
    return sol.y.T.reshape(len(t_eval), n, n)


def _mol_case(pde, cfg):
    """Return (solve(params) -> None, accuracy(params) -> rel MSE or None) for one PDE."""
    import numpy as np
    phys = importlib.import_module(f"pdes.{pde}.physics")
    lo, hi, T = cfg.min_x, cfg.max_x, cfg.duration
    nx = cfg.nx_eval
    nt = getattr(cfg, "nt_eval", nx)
    t1 = np.linspace(cfg.starting_point, T, nt)
    rel = lambda a, b: float(np.mean((a - b) ** 2) / max(np.mean(b ** 2), 1e-30))

    if pde == "heat":
        x = np.linspace(lo, hi, nx); u0 = phys.uv_initial_condition(x)
        return (lambda p: phys.solve_heat_ref(x, t1, p[0], u0)), None
    if pde == "allencahn":
        x = np.linspace(lo, hi, nx, endpoint=False); u0 = phys.uv_initial_condition(x)
        return (lambda p: phys.solve_ac_ref(x, t1, p[0], u0)), None
    if pde == "burgers":
        x = np.linspace(lo, hi, nx, endpoint=False); u0 = phys.uv_initial_condition(x)
        return (lambda p: phys.solve_burgers_ref(x, t1, p[0], u0)), None
    if pde == "schrodinger":
        x = np.linspace(lo, hi, nx, endpoint=False); u0, v0 = phys.uv_initial_condition_mode(x)
        return (lambda p: phys.solve_schrodinger_ref(x, t1, p[0], u0, v0)), None
    if pde == "heat2d":
        fd = np.linspace(lo, hi, cfg.n_fd + 2)[1:-1]; Xi, Yi = np.meshgrid(fd, fd)
        u0 = phys.uv_initial_condition(Xi, Yi); L = phys.build_laplacian_2d(cfg.n_fd, fd[1] - fd[0])
        return (lambda p: phys.solve_heat2d_reference(u0, p[0], L, t1)), None
    if pde == "allencahn2d":
        x = np.linspace(lo, hi, nx); X, Y = np.meshgrid(x, x); u0 = phys.uv_initial_condition(X, Y)
        return (lambda p: phys.solve_ac2d_ref(x, x, t1, p[0], u0)), None
    if pde == "fokkerplanck":
        xi = np.linspace(lo, hi, nx)[1:-1]; p0 = phys.initial_density(xi)
        Xg, Tg = np.meshgrid(xi, t1)
        solve = lambda p: mol_fokkerplanck_1d(xi, t1, phys.THETA, p[0], p0)
        return solve, (lambda p: rel(solve(p), phys.fokker_planck_exact(Xg, Tg, p[0])))
    n_fd = 129  # same interior resolution as the 2D heat reference
    xi = np.linspace(lo, hi, n_fd + 2)[1:-1]; Xi, Yi = np.meshgrid(xi, xi)
    if pde == "fokkerplanck2d":
        p0 = phys.initial_density_2d(Xi, Yi)
        solve = lambda p: mol_fokkerplanck_2d(xi, t1, p[0], p[1], p0)
        exact = lambda p: np.stack([phys.fokker_planck_exact_2d(Xi, Yi, t, p[0], p[1]) for t in t1])
        return solve, (lambda p: rel(solve(p), exact(p)))
    if pde == "poisson2d":
        f = phys.f_src_numeric(Xi, Yi)
        solve = lambda p: mol_poisson_2d(xi, t1, p[0], f)
        exact = lambda p: np.stack([phys.poisson2d_exact(Xi, Yi, t, p[0]) for t in t1])
        return solve, (lambda p: rel(solve(p)[1:], exact(p)[1:]))
    raise KeyError(pde)


# ----------------------------------------------------------------------------------------------
# build / inference / MOL worker
# ----------------------------------------------------------------------------------------------
def query_worker(pde, n_params, out_json):
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    import numpy as np
    spin_mod = importlib.import_module(f"pdes.{pde}.train_pade_pinn")  # runs configure_jax()
    pinn_mod = importlib.import_module(f"pdes.{pde}.train_pinn")
    import jax
    import jax.numpy as jnp

    _, _, cls, make_test = _config(pde)
    cfg = cls()
    params = _test_params(pde, cfg, make_test, n_params + 1)

    t0 = time.perf_counter()
    spin = spin_mod.PadePINN.load_model(os.path.join(MODELS, f"pade_pinn_{pde}.pkl"))
    build_s = time.perf_counter() - t0
    pinn = pinn_mod.PINN.load_model(os.path.join(MODELS, f"pinn_{pde}.pkl"))

    lo, hi, T, nx = cfg.min_x, cfg.max_x, cfg.duration, cfg.nx_eval
    if pde in DIM2:
        x = np.linspace(lo, hi, nx); X, Y = np.meshgrid(x, x, indexing="ij")
        slices = [jnp.array(np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, t)]))
                  for t in np.linspace(cfg.starting_point, T, cfg.nt_eval)]
    else:
        x = np.linspace(lo, hi, nx); t = np.linspace(cfg.starting_point, T, nx)
        Xg, Tg = np.meshgrid(x, t)
        slices = [jnp.array(np.column_stack([Xg.ravel(), Tg.ravel()]))]
    n_points = int(sum(s.shape[0] for s in slices))

    def run_spin(p):
        jax.block_until_ready([spin.predict(S, *p) for S in slices])

    def run_pinn(p):
        outs = []
        for S in slices:
            cols = [S] + [jnp.full((S.shape[0], 1), v) for v in p]
            outs.append(pinn.forward(pinn.params, jnp.concatenate(cols, axis=1)))
        jax.block_until_ready(outs)

    def timed(fn, ps):
        fn(ps[0])  # compile / warm-up
        ts = []
        for p in ps[1:]:
            t0 = time.perf_counter(); fn(p); ts.append(time.perf_counter() - t0)
        return float(np.mean(ts))

    infer_spin_s = timed(run_spin, params)
    infer_pinn_s = timed(run_pinn, params)

    solve, accuracy = _mol_case(pde, cfg)
    mol_s = timed(lambda p: solve(p), params)
    mol_rel_mse = float(np.mean([accuracy(p) for p in params[1:]])) if accuracy else None

    res = {"pde": pde, "n_params_timed": n_params, "eval_points": n_points, "build_s": build_s,
           "infer_spin_s": infer_spin_s, "infer_pinn_s": infer_pinn_s, "mol_s": mol_s,
           "mol_rel_mse_vs_exact": mol_rel_mse, "hardware": _hardware()}
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)


# ----------------------------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------------------------
def _fmt_time(s):
    if s is None:
        return "--"
    if s < 1:
        return f"{1e3 * s:.1f}\\,ms"
    if s < 120:
        return f"{s:.1f}\\,s"
    if s < 7200:
        return f"{s / 60:.1f}\\,min"
    return f"{s / 3600:.1f}\\,h"


def aggregate(pdes):
    rows, table = {}, []
    for pde in pdes:
        path = os.path.join(OUT, f"{pde}.json")
        if not os.path.exists(path):
            continue
        r = json.load(open(path))
        rows[pde] = r
        spin_tr = r.get("train", {}).get("pade_pinn", {}).get("train_s")
        pinn_tr = r.get("train", {}).get("pinn", {}).get("train_s")
        q = r.get("query", {})
        offline = (q.get("build_s") or 0.0) + (spin_tr or 0.0)
        gain = (q["mol_s"] - q["infer_spin_s"]) if q else None
        if q and spin_tr is not None:
            breakeven = str(math.ceil(offline / gain)) if gain and gain > 0 else "--"
        else:
            breakeven = "--"
        table.append(" & ".join([LABELS[pde], _fmt_time(q.get("build_s")), _fmt_time(spin_tr), _fmt_time(pinn_tr),
                                 _fmt_time(q.get("infer_spin_s")), _fmt_time(q.get("mol_s")), breakeven]) + " \\\\")
    with open(os.path.join(OUT, "costs.json"), "w") as f:
        json.dump(rows, f, indent=2)
    with open(os.path.join(OUT, "costs_table.tex"), "w") as f:
        f.write("% PDE & Pade build & train Pade-SPIN & train PINN & Pade-SPIN query & MOL query & break-even queries\n")
        f.write("\n".join(table) + "\n")
    print("\n".join(table))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdes", nargs="+", default=PDES, choices=PDES)
    ap.add_argument("--stage", choices=["all", "train", "query"], default="all")
    ap.add_argument("--iters", type=int, default=2000, help="timed training iterations per run (extrapolated mode)")
    ap.add_argument("--warm", type=int, default=150, help="iterations excluded as JIT warm-up in each segment")
    ap.add_argument("--n-params", type=int, default=5, help="held-out parameters to time inference and MOL on")
    ap.add_argument("--full", action="store_true", help="time complete training runs instead of extrapolating")
    ap.add_argument("--_worker", nargs="+", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a._worker:
        kind, pde, out = a._worker[0], a._worker[1], a._worker[-1]
        if kind == "train":
            train_worker(pde, a._worker[2], a.iters, a.warm, a.full, out)
        else:
            query_worker(pde, a.n_params, out)
        return

    os.makedirs(OUT, exist_ok=True)
    base = [sys.executable, os.path.abspath(__file__), "--iters", str(a.iters), "--warm", str(a.warm),
            "--n-params", str(a.n_params)] + (["--full"] if a.full else [])
    for pde in a.pdes:
        path = os.path.join(OUT, f"{pde}.json")
        res = json.load(open(path)) if os.path.exists(path) else {"pde": pde}
        tmp = os.path.join(OUT, f".{pde}.part.json")
        _preflight(pde)
        if a.stage in ("all", "query"):
            print(f"[{pde}] build / inference / MOL ...", flush=True)
            subprocess.run(base + ["--_worker", "query", pde, tmp], check=True)
            res["query"] = json.load(open(tmp))
        if a.stage in ("all", "train"):
            res.setdefault("train", {})
            for method in ("pade_pinn", "pinn"):
                _preflight(f"{pde}/{method}")
                print(f"[{pde}] training time: {method} ...", flush=True)
                subprocess.run(base + ["--_worker", "train", pde, method, tmp], check=True)
                res["train"][method] = json.load(open(tmp))
        if os.path.exists(tmp):
            os.remove(tmp)
        with open(path, "w") as f:
            json.dump(res, f, indent=2)
    aggregate(PDES)


if __name__ == "__main__":
    main()
