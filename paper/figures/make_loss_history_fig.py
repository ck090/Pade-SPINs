"""Appendix figure: training-loss histories of Padé-SPIN vs. vanilla PINN (nine PDEs).

Parses the training logs in primary/Pade-PINNs/pdes/<pde>/logs/{pade_pinn,pinn}.out (read-only),
writes the parsed numbers to paper/figures/cache/loss_history_data.json and draws a 3x3 grid to
loss_history_comparison.{pdf,png} in paper/figures/output/ (or in $PADE_SPIN_FIG_DIR if set).

Log line format (printed every 500 iterations):
    Padé-SPIN :   2500/50000  [res, bc]      <param>=...  causal_eps=...  0.10s
    PINN      :   2500/50000  [res, bc, ic]  <param>=...  causal_eps=...  0.00s
Each logged value is the loss on the current mini-batch at the single parameter value sampled
for that iteration (not an average), so the curves are inherently noisy. The trailing wall time
is ignored (unreliable under JAX async dispatch).

Usage:
    python make_loss_history_fig.py          # parse logs + plot
    python make_loss_history_fig.py plot     # re-plot from the cached JSON only
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))                         # repository root
OUT_DIR = os.environ.get('PADE_SPIN_FIG_DIR', os.path.join(HERE, 'output'))     # figure output folder
DATA_JSON = os.path.join(HERE, 'cache', 'loss_history_data.json')               # parsed-log cache (git-ignored)
os.makedirs(OUT_DIR, exist_ok=True)

PDES = ['heat', 'fokkerplanck', 'schrodinger', 'burgers', 'allencahn',
        'heat2d', 'poisson2d', 'allencahn2d', 'fokkerplanck2d']
TITLES = {
    # LaTeX spellings: text is rendered with usetex, like the other result figures
    'heat': 'Heat (1D)', 'fokkerplanck': r'Fokker--Planck (1D)', 'schrodinger': r'Schr\"odinger (1D)',
    'burgers': 'Burgers (1D)', 'allencahn': r'Allen--Cahn (1D)', 'heat2d': 'Heat (2D)',
    'poisson2d': 'Poisson (2D)', 'allencahn2d': r'Allen--Cahn (2D)', 'fokkerplanck2d': r'Fokker--Planck (2D)',
}
# Paper main table: mean held-out Rel_MSE (Padé-SPIN, PINN)
PAPER = {
    'heat': (1.271e-05, 2.170e-03), 'fokkerplanck': (1.081e-06, 4.306e-05),
    'schrodinger': (1.001e-02, 1.944e-02), 'burgers': (3.605e-02, 7.729e-02),
    'allencahn': (1.469e-04, 9.480e-01), 'heat2d': (5.101e-05, 3.304e-04),
    'poisson2d': (8.422e-05, 5.618e-03), 'allencahn2d': (5.638e-03, 9.747e-01),
    'fokkerplanck2d': (8.738e-04, 9.066e-04),
}
METHODS = {'pade': 'pade_pinn.out', 'pinn': 'pinn.out'}
COMPONENTS = {'pade': ['res', 'bc'], 'pinn': ['res', 'bc', 'ic']}

LINE_RE = re.compile(r'^\s*(\d+)/(\d+)\s+\[([^\]]+)\](.*)$')
EPS_RE = re.compile(r'causal_eps=([-+0-9.eE]+)')
PARAM_RE = re.compile(r'(\w+)=([-+0-9.eE]+)')
FINAL_RE = re.compile(r'Final Average Error Metrics')
RELMSE_RE = re.compile(r'^\s*Rel_MSE\s+(.*)$')


# ───────────────────────────── parsing ─────────────────────────────
def parse_log(path, method):
    runs, cur, finals = [], None, []
    prev_it, await_final = None, False
    with open(path, encoding='utf-8') as f:
        for line in f:
            m = LINE_RE.match(line)
            if m:
                it, total = int(m.group(1)), int(m.group(2))
                vals = [float(v) for v in m.group(3).split(',')]
                tail = m.group(4)
                if cur is None or prev_it is None or it <= prev_it:  # counter reset -> new run
                    cur = dict(total=total, iters=[], losses=[], causal_eps=[], params={})
                    runs.append(cur)
                cur['iters'].append(it)
                cur['losses'].append(vals)
                eps = EPS_RE.search(tail)
                cur['causal_eps'].append(float(eps.group(1)) if eps else None)
                for k, v in PARAM_RE.findall(tail):
                    if k != 'causal_eps':
                        cur['params'].setdefault(k, []).append(float(v))
                prev_it = it
                continue
            if FINAL_RE.search(line):
                await_final = True
                continue
            if await_final:
                r = RELMSE_RE.match(line)
                if r:  # last column = Padé+PINN (Padé-SPIN) or PINN
                    finals.append(float(r.group(1).split()[-1]))
                    await_final = False
    if not runs:
        raise RuntimeError(f'no iteration lines in {path}')
    run = runs[-1]
    ncomp = {len(v) for v in run['losses']}
    if len(ncomp) != 1:
        raise RuntimeError(f'inconsistent number of loss entries in {path}: {ncomp}')
    ncomp = ncomp.pop()
    names = COMPONENTS[method]
    if ncomp != len(names):
        raise RuntimeError(f'{path}: expected {len(names)} loss entries, found {ncomp}')
    L = np.array(run['losses'])
    iters = np.array(run['iters'])
    comps = {n: L[:, j].tolist() for j, n in enumerate(names)}
    stats = {}
    for n in names:
        y = L[:, names.index(n)]
        i_min = int(np.argmin(y))
        tail = y[-max(1, len(y) // 10):]
        stats[n] = dict(first=float(y[0]), first_iter=int(iters[0]),
                        last=float(y[-1]), min=float(y[i_min]), min_iter=int(iters[i_min]),
                        max=float(y.max()),
                        at_2500=float(y[iters == 2500][0]) if (iters == 2500).any() else None,
                        geomean_last10pct=float(np.exp(np.mean(np.log(tail)))))
    return dict(file=path, n_runs=len(runs), run_used=len(runs), n_points=len(iters),
                n_points_per_run=[len(r['iters']) for r in runs],
                total_iters=run['total'], n_components=ncomp, components=names,
                iters=iters.tolist(), losses=comps, causal_eps=run['causal_eps'],
                sampled_params=run['params'], stats=stats,
                final_rel_mse_all_runs=finals,
                final_rel_mse=finals[-1] if finals else None)


def pinn_relmse_from_json(type_):
    """Fallback when the PINN log is missing: mean held-out Rel_MSE from the saved metrics JSON."""
    path = f'{REPO}/models/pinn_{type_}_error_metrics.json'
    if not os.path.exists(path):
        return None, None
    with open(path) as f:
        d = json.load(f)
    return float(np.mean([e['Rel_MSE'] for e in d.values()])), path


def parse_all():
    data = {}
    for k, type_ in enumerate(PDES):
        entry = dict(title=TITLES[type_], paper_rel_mse=dict(pade=PAPER[type_][0], pinn=PAPER[type_][1]))
        for j, (method, fname) in enumerate(METHODS.items()):
            path = f'{REPO}/pdes/{type_}/logs/{fname}'
            if not os.path.exists(path):
                rec = dict(file=path, available=False)
                val, src = pinn_relmse_from_json(type_) if method == 'pinn' else (None, None)
                rec['final_rel_mse'], rec['final_rel_mse_source'] = val, src
            else:
                rec = parse_log(path, method)
                rec['available'] = True
                rec['final_rel_mse_source'] = path
            ref = PAPER[type_][j]
            val = rec.get('final_rel_mse')
            # table values carry 4 significant digits
            rec['matches_paper'] = None if val is None else bool(f'{val:.3e}' == f'{ref:.3e}')
            entry[method] = rec
        data[type_] = entry
    os.makedirs(os.path.dirname(DATA_JSON), exist_ok=True)
    with open(DATA_JSON, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    print('wrote', DATA_JSON)
    return data


# ───────────────────────────── plotting ─────────────────────────────
C_PINN, C_SPIN = 'blue', 'green'          # same as make_generalization_extrapolation_figs.py
L_PINN, L_SPIN = 'PINN', r"Pad\'e-SPIN (Ours)"
LS = {'res': '-', 'bc': '--', 'ic': ':'}
LS_LABEL = {'res': 'Residual loss', 'bc': 'BC loss', 'ic': 'IC loss (PINN only)'}


def setup_mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Same text settings as the other result figures of the paper
    plt.rcParams['text.usetex'] = sys.platform in ('darwin', 'linux')
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.serif'] = ['Computer Modern']
    plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath, amssymb}'
    plt.rcParams.update({
        'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 8,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    })
    return plt


def smooth_window(n):
    """Odd window of about a tenth of the logged points (5 for 20k-iteration runs, 11 for 50k)."""
    w = max(5, n // 10)
    return w if w % 2 else w + 1


def smooth_log(y, w):
    """Centred moving average of log10(y) (a running geometric mean); the window shrinks at the ends."""
    ly = np.log10(np.asarray(y, dtype=float))
    h = w // 2
    return 10 ** np.array([ly[max(0, i - h):i + h + 1].mean() for i in range(len(ly))])


def total_loss(rec):
    """Sum of the logged loss terms: residual + BC (Padé-SPIN), residual + BC + IC (PINN)."""
    return np.sum([rec['losses'][c] for c in rec['components']], axis=0)


def kfmt(x, _pos=None):
    return '0' if x == 0 else f'{x / 1000:g}k'


def plot(data):
    plt = setup_mpl()
    from matplotlib.ticker import FuncFormatter, LogLocator, MultipleLocator, NullFormatter
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(3, 3, figsize=(7.0, 6.4))
    for ax, type_ in zip(axes.flat, PDES):
        d = data[type_]
        total = None
        for method, color in (('pinn', C_PINN), ('pade', C_SPIN)):
            rec = d[method]
            if not rec.get('available'):
                continue
            total = rec['total_iters']
            y = total_loss(rec)
            z = 3 if method == 'pade' else 2
            ax.plot(rec['iters'], y, color=color, lw=0.6, alpha=0.22, zorder=z)        # per-batch
            ax.plot(rec['iters'], smooth_log(y, smooth_window(len(y))), color=color, lw=1.4,
                    zorder=z + 2)                                                    # smoothed
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(0, total)
        ax.xaxis.set_major_locator(MultipleLocator(10000 if total > 20000 else 5000))
        ax.xaxis.set_major_formatter(FuncFormatter(kfmt))
        ax.set_title(TITLES[type_], pad=3)
        ax.grid(True, which='major', linestyle='--', lw=0.4, alpha=0.6)
        ax.tick_params(which='both', direction='out', pad=2)
    for ax in axes[-1]:
        ax.set_xlabel('Iteration', labelpad=1)
    for ax in axes[:, 0]:
        ax.set_ylabel('Training loss', labelpad=1)

    handles = [Line2D([0], [0], color=C_SPIN, lw=1.6), Line2D([0], [0], color=C_PINN, lw=1.6),
               Line2D([0], [0], color='0.15', lw=1.4), Line2D([0], [0], color='0.15', lw=0.6, alpha=0.35)]
    labels = [L_SPIN, L_PINN, 'Total loss, smoothed', 'Total loss, per batch']
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=True, fontsize=7.5,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=1.2, handletextpad=0.5,
               borderpad=0.4, edgecolor='0.7', fancybox=False)
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.8, w_pad=0.6)
    for ext in ('pdf', 'png'):
        path = os.path.join(OUT_DIR, f'loss_history_comparison.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.02)
        print('wrote', path)
    plt.close(fig)


def report(data):
    print('\nTable check (final held-out mean Rel_MSE vs paper):')
    for type_ in PDES:
        for method in ('pade', 'pinn'):
            r = data[type_][method]
            ref = data[type_]['paper_rel_mse'][method]
            src = 'log' if r.get('available') else 'json'
            print(f'  {type_:15s} {method:5s} {r["final_rel_mse"]:.3e} (paper {ref:.3e}) '
                  f'[{src}] {"OK" if r["matches_paper"] else "MISMATCH"}')
    print('\nPer-component stats (first@iter / at 2500 / min@iter / last / geomean last 10%):')
    for type_ in PDES:
        for method in ('pade', 'pinn'):
            r = data[type_][method]
            if not r.get('available'):
                continue
            for c, s in r['stats'].items():
                a = 'n/a' if s['at_2500'] is None else f'{s["at_2500"]:.3e}'
                print(f'  {type_:15s} {method:5s} {c:3s} {s["first"]:.3e}@{s["first_iter"]:<5d} {a}  '
                      f'{s["min"]:.3e}@{s["min_iter"]:<5d} {s["last"]:.3e}  {s["geomean_last10pct"]:.3e}')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'plot':
        with open(DATA_JSON, encoding='utf-8') as f:
            data = json.load(f)
    else:
        data = parse_all()
    report(data)
    plot(data)
