"""Regenerate the parameter-generalization and extrapolation figures for the Padé-SPIN paper.

Main text : 4 PDEs (1D Fokker-Planck, Schrodinger, 2D Poisson, 2D Allen-Cahn)
Appendix  : the remaining 5 PDEs (1D Heat, Burgers, 1D Allen-Cahn, 2D Heat, 2D Fokker-Planck)

Evaluation code mirrors notebooks/get_error_across_param.ipynb and notebooks/extrapolation_horizon.ipynb
(same models, same grids, same choice of plotted parameter):
  * generalization bottom row : held-out parameter with the largest PINN / Padé-SPIN Rel-MSE ratio, t in [0, T]
  * extrapolation             : held-out parameter where Padé-SPIN has its lowest Rel-MSE, t in [0, 2T]

Usage (from anywhere, in the jax env):
    python make_generalization_extrapolation_figs.py compute   # evaluates models, caches to cache/fig_data.pkl
    python make_generalization_extrapolation_figs.py plot      # draws the four PDFs from the cache

Figures are written to paper/figures/output/ (or to $PADE_SPIN_FIG_DIR if set).
"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))  # repository root (script lives in runs/rerun/paperfigs)
MODELS = os.path.join(REPO, "runs", "rerun", "models")  # RE-RUN models + metrics
OUT = HERE  # figures written next to this script (runs/rerun/paperfigs)
CACHE = os.path.join(HERE, 'cache', 'fig_data.pkl')                         # evaluation cache (git-ignored)
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.dirname(CACHE), exist_ok=True)

MAIN = ['fokkerplanck', 'schrodinger', 'poisson2d', 'allencahn2d']
APPX = ['heat', 'burgers', 'allencahn', 'heat2d', 'fokkerplanck2d']

TITLES = {
    'heat': r'1D Heat', 'heat2d': r'2D Heat', 'schrodinger': r'Schr\"odinger',
    'fokkerplanck': r'1D Fokker--Planck', 'fokkerplanck2d': r'2D Fokker--Planck',
    'burgers': r'Burgers', 'poisson2d': r'2D Poisson',
    'allencahn': r'1D Allen--Cahn', 'allencahn2d': r'2D Allen--Cahn',
}
# x-axis of the generalization scatter: the swept parameter and its training range
XLABEL = {
    'fokkerplanck': r'$\kappa \in [0.80,\, 1.05]$', 'schrodinger': r'$\kappa \in [0.10,\, 1.00]$',
    'poisson2d': r'$\kappa \in [0.01,\, 0.50]$', 'allencahn2d': r'$\kappa \in [0.01,\, 0.10]$',
    'heat': r'$\kappa \in [0.01,\, 0.09]$', 'burgers': r'$\nu \in [0.01/\pi,\, 0.1/\pi]$',
    'allencahn': r'$\kappa \in [0.01,\, 0.10]$', 'heat2d': r'$\kappa \in [0.01,\, 0.10]$',
    'fokkerplanck2d': r'$\kappa \in [0.80,\, 1.05]$',
}
PARAM_SYM = {'burgers': r'\nu'}
CFG_CLASS = {
    'schrodinger': 'SchrodingerConfig', 'heat': 'HeatConfig', 'heat2d': 'Heat2DConfig',
    'fokkerplanck': 'FokkerPlanckConfig', 'fokkerplanck2d': 'FokkerPlanck2DConfig',
    'poisson2d': 'Poisson2DConfig', 'burgers': 'BurgersConfig',
    'allencahn': 'AllenCahnConfig', 'allencahn2d': 'AllenCahn2DConfig',
}


# ───────────────────────────── metrics (cheap, from JSON) ─────────────────────────────
def load_metrics(type_):
    with open(f'{MODELS}/pade_pinn_{type_}_error_metrics.json') as f:
        pade = json.load(f)
    with open(f'{MODELS}/pinn_{type_}_error_metrics.json') as f:
        pinn = json.load(f)
    two_param = type_ == 'fokkerplanck2d'

    def kappa_of(key, entry):
        return entry['kappa'] if two_param else float(key)

    def param_of(key, entry):
        return (entry['theta'], entry['kappa']) if two_param else float(key)

    items = sorted(pade.items(), key=lambda kv: kappa_of(*kv))
    kappa = np.array([kappa_of(k, e) for k, e in items])
    params = [param_of(k, e) for k, e in items]
    y_spin = np.array([e['Rel_MSE'][1] for _, e in items])

    pinn_keys = list(pinn.keys())
    pinn_kappa = np.array([kappa_of(k, pinn[k]) for k in pinn_keys])
    y_pinn = []
    for k, e in items:
        if k in pinn:
            y_pinn.append(pinn[k]['Rel_MSE'])
        else:  # same convention as the notebook: nearest kappa
            y_pinn.append(pinn[pinn_keys[int(np.argmin(np.abs(pinn_kappa - kappa_of(k, e))))]]['Rel_MSE'])
    y_pinn = np.array(y_pinn)

    worst = int(np.argmax(y_pinn / y_spin))  # largest PINN-to-Padé-SPIN ratio
    best = int(np.argmin(y_spin))            # lowest Padé-SPIN error
    return dict(kappa=kappa, y_spin=y_spin, y_pinn=y_pinn,
                worst_param=params[worst], best_param=params[best])


# ───────────────────────────── model evaluation (expensive) ─────────────────────────────
def eval_series(type_, param, horizon_factor):
    """Relative L2 error over time of Padé-SPIN and PINN on t in [0, horizon_factor * T]."""
    import importlib
    import jax.numpy as jnp
    import sympy as sp

    pade_mod = importlib.import_module(f'pdes.{type_}.train_pade_pinn')
    pinn_mod = importlib.import_module(f'pdes.{type_}.train_pinn')
    cfg = getattr(importlib.import_module(f'pdes.{type_}.config'), CFG_CLASS[type_])()
    pade_model = pade_mod.PadePINN.load_model(f"{MODELS}/pade_pinn_{type_}.pkl")
    pinn_model = pinn_mod.PINN.load_model(f"{MODELS}/pinn_{type_}.pkl")

    duration = cfg.duration
    t_end = horizon_factor * duration

    if type_ == 'poisson2d':
        x_plot = np.linspace(cfg.min_x, cfg.max_x, cfg.nx_eval, endpoint=False)
        y_plot = np.linspace(cfg.min_x, cfg.max_x, cfg.nx_eval, endpoint=False)
        nt = cfg.nt_eval if horizon_factor == 1 else 2 * (cfg.nt_eval - 1) + 1
        t_plot = np.linspace(cfg.starting_point, t_end, nt)[1:]
        X_grid, Y_grid = np.meshgrid(x_plot, y_plot)
        x_sym, y_sym, t_sym, k_sym, u_init, f_src, op = pade_mod.symbolic_poisson2d()
        R_expr, _ = pade_mod.compute_pade_time_33(u_init, x_sym, t_sym, op, f_src=f_src)
        R = sp.lambdify((x_sym, y_sym, t_sym, k_sym), R_expr.evalf(), modules='jax', cse=True)
        res_pade = pade_mod.evaluate_kappa(pade_model, R, param, X_grid, Y_grid, t_plot)
        res_pinn = pinn_mod.evaluate_kappa(pinn_model, param, X_grid, Y_grid, t_plot)

    elif type_ in ('burgers', 'allencahn'):
        x_plot = np.linspace(cfg.min_x, cfg.max_x, cfg.nx_eval, endpoint=False)
        t_plot = np.linspace(cfg.starting_point, t_end, cfg.nx_eval)
        X_plot, T_plot = np.meshgrid(x_plot, t_plot)
        XT_np = np.column_stack([X_plot.ravel(), T_plot.ravel()])
        XT_j = jnp.array(XT_np)
        if type_ == 'burgers':
            x_sym, t_sym, p_sym, u_init, op = pade_mod.symbolic_burgers()
        else:
            x_sym, t_sym, p_sym, u_init, op = pade_mod.symbolic_allencahn()
        R_expr, _ = pade_mod.compute_pade_time_33(u_init, x_sym, t_sym, op)
        R = sp.lambdify((x_sym, t_sym, p_sym), R_expr.evalf(), modules='jax', cse=True)
        if type_ == 'burgers':
            res_pade = pade_mod.evaluate_nu(pade_model, R, param, x_plot, t_plot, XT_j)
            res_pinn = pinn_mod.evaluate_nu(pinn_model, param, x_plot, t_plot, XT_np)
        else:
            u0 = pade_mod.uv_initial_condition(x_plot)
            res_pade = pade_mod.evaluate_kappa(pade_model, R, param, x_plot, t_plot, XT_j, u0)
            res_pinn = pinn_mod.evaluate_kappa(pinn_model, param, x_plot, t_plot, XT_np, u0)

    elif type_ == 'heat2d':
        x_plot = np.linspace(cfg.min_x, cfg.max_x, cfg.nx_eval, endpoint=False)
        y_plot = np.linspace(cfg.min_x, cfg.max_x, cfg.nx_eval, endpoint=False)
        t_plot = np.linspace(cfg.starting_point, t_end, cfg.nt_eval)
        X_grid, Y_grid = np.meshgrid(x_plot, y_plot)
        fd_pts = np.linspace(cfg.min_x, cfg.max_x, cfg.n_fd + 2)[1:-1]
        Xi, Yi = np.meshgrid(fd_pts, fd_pts)
        u0_fd = pade_mod.uv_initial_condition(Xi, Yi)
        L_fd = pade_mod.build_laplacian_2d(cfg.n_fd, fd_pts[1] - fd_pts[0])
        x_sym, y_sym, t_sym, k_sym, u_init, op = pade_mod.symbolic_heat2d()
        R_expr, _ = pade_mod.compute_pade_time_32(u_init, x_sym, t_sym, op)
        R = sp.lambdify((x_sym, y_sym, t_sym, k_sym), R_expr.evalf(), modules='jax', cse=True)
        res_pade = pade_mod.evaluate_kappa(pade_model, R, param, X_grid, Y_grid, t_plot,
                                           cfg.min_x, cfg.max_x, cfg.starting_point, t_end,
                                           u0_fd, fd_pts, L_fd, cfg.n_mc)
        res_pinn = pinn_mod.evaluate_kappa(pinn_model, param, X_grid, Y_grid, t_plot, u0_fd, fd_pts, L_fd)

    elif type_ == 'allencahn2d':
        x_plot = np.linspace(cfg.min_x, cfg.max_x, cfg.nx_eval, endpoint=True)
        y_plot = np.linspace(cfg.min_x, cfg.max_x, cfg.nx_eval, endpoint=True)
        t_plot = np.linspace(cfg.starting_point, t_end, cfg.nt_eval)
        X_grid, Y_grid = np.meshgrid(x_plot, y_plot)
        u0 = pade_mod.uv_initial_condition(X_grid, Y_grid)
        x_sym, y_sym, t_sym, k_sym, u_init, op = pade_mod.symbolic_allencahn2d()
        R_expr, _ = pade_mod.compute_pade_time_33(u_init, x_sym, t_sym, op)
        R = sp.lambdify((x_sym, y_sym, t_sym, k_sym), R_expr.evalf(), modules='jax', cse=True)
        res_pade = pade_mod.evaluate_kappa(pade_model, R, param, X_grid, Y_grid, x_plot, y_plot, t_plot, u0)
        res_pinn = pinn_mod.evaluate_kappa(pinn_model, param, X_grid, Y_grid, x_plot, y_plot, t_plot, u0)

    elif type_ == 'fokkerplanck2d':
        x_plot = np.linspace(cfg.min_x, cfg.max_x, cfg.nx_eval)
        y_plot = np.linspace(cfg.min_x, cfg.max_x, cfg.nx_eval)
        t_plot = np.linspace(cfg.starting_point, t_end, cfg.nt_eval)
        X_grid, Y_grid = np.meshgrid(x_plot, y_plot, indexing='ij')
        beta, kappa = param
        R = pade_mod.build_R2d()
        res_pade = pade_mod.evaluate_theta_kappa(pade_model, R, beta, kappa, X_grid, Y_grid, t_plot)
        res_pinn = pinn_mod.evaluate_theta_kappa(pinn_model, beta, kappa, X_grid, Y_grid, t_plot)

    else:  # heat, fokkerplanck, schrodinger (1D)
        endpoint = type_ != 'schrodinger'
        x_plot = np.linspace(cfg.min_x, cfg.max_x, cfg.nx_eval, endpoint=endpoint)
        t_plot = np.linspace(cfg.starting_point, t_end, cfg.nx_eval)
        X_plot, T_plot = np.meshgrid(x_plot, t_plot)
        XT_np = np.column_stack([X_plot.ravel(), T_plot.ravel()])
        XT_j = jnp.array(XT_np)
        if type_ == 'heat':
            x_sym, t_sym, k_sym, u_init, op = pade_mod.symbolic_heat()
            R_expr, _ = pade_mod.compute_pade_time_33(u_init, x_sym, t_sym, op)
            R = sp.lambdify((x_sym, t_sym, k_sym), R_expr.evalf(), modules='jax', cse=True)
            u0 = pade_mod.uv_initial_condition(x_plot)
            res_pade = pade_mod.evaluate_kappa(pade_model, R, param, x_plot, t_plot, XT_j, u0)
            res_pinn = pinn_mod.evaluate_kappa(pinn_model, param, x_plot, t_plot, XT_np, u0)
        elif type_ == 'fokkerplanck':
            x_sym, t_sym, k_sym, p_init, op = pade_mod.symbolic_fokker_planck()
            R_expr, _ = pade_mod.compute_pade_time_32(p_init, x_sym, t_sym, op)
            R = sp.lambdify((x_sym, t_sym, k_sym), R_expr.evalf(), modules='jax', cse=True)
            res_pade = pade_mod.evaluate_kappa(pade_model, R, param, x_plot, t_plot, XT_j)
            res_pinn = pinn_mod.evaluate_kappa(pinn_model, param, x_plot, t_plot, XT_np)
        else:
            x_sym, t_sym, k_sym, u_i, v_i, op_u, op_v = pade_mod.symbolic_linearized_schrodinger()
            R_u, R_v, _, _ = pade_mod.compute_pade_time_22_pair(u_i, v_i, x_sym, t_sym, op_u, op_v)
            R_re = sp.lambdify((x_sym, t_sym, k_sym), R_u.evalf(), modules='jax')
            R_im = sp.lambdify((x_sym, t_sym, k_sym), R_v.evalf(), modules='jax')
            res_pade = pade_mod.evaluate_kappa(pade_model, R_re, R_im, param, x_plot, t_plot, XT_j)
            res_pinn = pinn_mod.evaluate_kappa(pinn_model, param, x_plot, t_plot, XT_np)

    return dict(param=param, duration=duration, t=np.asarray(t_plot),
                l2_spin=np.asarray(res_pade['errors_nn']), l2_pinn=np.asarray(res_pinn['errors']))


def compute(only=None):
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    os.chdir(REPO)
    sys.path.insert(0, REPO)
    import matplotlib
    matplotlib.use('Agg')  # some PDE modules import pyplot at import time
    data = {}
    if os.path.exists(CACHE):
        with open(CACHE, 'rb') as f:
            data = pickle.load(f)
    for type_ in MAIN + APPX:
        if only and type_ not in only:
            continue
        m = load_metrics(type_)
        print(f'[{type_}] generalization series at {m["worst_param"]}', flush=True)
        gen = eval_series(type_, m['worst_param'], 1)
        print(f'[{type_}] extrapolation series at {m["best_param"]}', flush=True)
        ext = eval_series(type_, m['best_param'], 2)
        data[type_] = dict(metrics=m, gen=gen, ext=ext)
        with open(CACHE, 'wb') as f:  # checkpoint after every PDE
            pickle.dump(data, f)
    print('cached to', CACHE)


# ───────────────────────────── plotting ─────────────────────────────
def setup_mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['text.usetex'] = True
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath, amssymb}'
    plt.rcParams['font.size'] = 9
    return plt


C_PINN, C_SPIN = 'blue', 'green'
L_PINN, L_SPIN = 'PINN', r"Pad\'e-SPIN (Ours)"


def param_title(type_, p):
    if type_ == 'fokkerplanck2d':
        return fr'$\beta={p[0]:.3f},\ \kappa={p[1]:.3f}$'
    sym = PARAM_SYM.get(type_, r'\kappa')
    return '$' + sym + f'={p:.3f}$'


def plot_generalization(data, pdes, path):
    plt = setup_mpl()
    n = len(pdes)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 6))
    for ax, type_ in zip(axes[0], pdes):
        m = data[type_]['metrics']
        k = m['kappa']
        ax.scatter(k, m['y_pinn'], color=C_PINN, alpha=0.6, marker='o', s=20)
        ax.scatter(k, m['y_spin'], color=C_SPIN, alpha=0.6, marker='s', s=20)
        # thin out crowded tick labels, as in the original notebook
        ticks, last, gap = [], -np.inf, (k[-1] - k[0]) / 20.0
        for kv in k:
            if kv - last >= gap:
                ticks.append(kv)
                last = kv
        ax.set_xticks(ticks)
        ax.set_xticklabels([f'{t:.3f}' for t in ticks], rotation=45, fontsize=6)
        ax.set_xlabel('Randomly sampled ' + XLABEL[type_])
        ax.set_title(TITLES[type_])
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0), useMathText=True)
        ax.grid(True, which='both', linestyle='--', alpha=0.7)
    axes[0, 0].set_ylabel(r'Rel. MSE ($\downarrow$ better)')
    for ax, type_ in zip(axes[1], pdes):
        g = data[type_]['gen']
        ax.semilogy(g['t'], g['l2_pinn'] ** 2, color=C_PINN, alpha=0.8, lw=1.5)
        ax.semilogy(g['t'], g['l2_spin'] ** 2, color=C_SPIN, alpha=0.8, lw=1.5)
        ax.set_xlabel(r'$t$')
        ax.set_title(f'{TITLES[type_]}  ({param_title(type_, g["param"])})')
        ax.grid(True, which='both', linestyle='--', alpha=0.7)
    axes[1, 0].set_ylabel(r'Rel. MSE ($\downarrow$ better)')
    handles = [plt.Line2D([0], [0], color=C_PINN, marker='o', lw=1.5),
               plt.Line2D([0], [0], color=C_SPIN, marker='s', lw=1.5)]
    fig.legend(handles, [L_PINN, L_SPIN], loc='lower center', ncol=2, fontsize=9,
               bbox_to_anchor=(0.5, -0.045), frameon=True)
    plt.tight_layout()
    plt.savefig(path, dpi=800, bbox_inches='tight')
    plt.close(fig)
    print('wrote', path)


def plot_extrapolation(data, pdes, path):
    plt = setup_mpl()
    n = len(pdes)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.3))
    for ax, type_ in zip(axes, pdes):
        e = data[type_]['ext']
        ax.axvspan(e['t'][0], e['duration'], color='gray', alpha=0.12, zorder=0)
        ax.semilogy(e['t'], e['l2_pinn'] ** 2, color=C_PINN, lw=1.5)
        ax.semilogy(e['t'], e['l2_spin'] ** 2, color=C_SPIN, lw=1.5)
        ax.axvline(e['duration'], color='gray', linestyle=':', lw=1)
        ax.set_title(f'{TITLES[type_]}  ({param_title(type_, e["param"])})')
        ax.set_xlabel(r'$t$')
        ax.grid(True, which='both', linestyle='--', alpha=0.5)
    axes[0].set_ylabel(r'Rel. MSE ($\downarrow$ better)')
    handles = [plt.Line2D([0], [0], color=C_PINN, lw=1.5), plt.Line2D([0], [0], color=C_SPIN, lw=1.5)]
    fig.legend(handles, [L_PINN, L_SPIN], loc='lower center', ncol=2, fontsize=9,
               bbox_to_anchor=(0.5, -0.09), frameon=True)
    plt.tight_layout()
    plt.savefig(path, dpi=800, bbox_inches='tight')
    plt.close(fig)
    print('wrote', path)


def plot():
    with open(CACHE, 'rb') as f:
        data = pickle.load(f)
    plot_generalization(data, MAIN, f'{OUT}/padepinn_vs_pinn_error_comparison.pdf')
    plot_generalization(data, APPX, f'{OUT}/padepinn_vs_pinn_error_comparison_appendix.pdf')
    plot_extrapolation(data, MAIN, f'{OUT}/extrapolation_horizon_comparison.pdf')
    plot_extrapolation(data, APPX, f'{OUT}/extrapolation_horizon_comparison_appendix.pdf')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'plot'
    if cmd == 'compute':
        compute(sys.argv[2:] or None)
    else:
        plot()
