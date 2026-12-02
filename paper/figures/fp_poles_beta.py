"""Regenerates figs/poles/fokkerplanck_pade_poles.pdf and fokkerplanck_pade_pole_slice.pdf from the
poles notebook, unchanged except that the drift parameter is labelled beta instead of theta.
Output goes to paper/figures/figs_beta, next to this script; imports the experiment package read-only."""
import io, sys, contextlib
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repository root
OUT_BETA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figs_beta')
os.makedirs(OUT_BETA, exist_ok=True)
import numpy as np, sympy as sp, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from math import factorial
from matplotlib.patches import Rectangle
from matplotlib.colors import LogNorm
from pdes.fokkerplanck2d.physics import symbolic_fokker_planck_1d, fokker_planck_exact_1d
from pdes.fokkerplanck2d.config import FokkerPlanck2DConfig
from common.pade_time_approx import _taylor_time_coeffs
plt.rcParams['text.usetex'] = (sys.platform == "darwin")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.serif'] = ['Computer Modern']
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath, amssymb}'
plt.rcParams['font.size'] = 9
colors = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
ink, muted, light_gray = '#0b0b0b', '#52514e', '#d9d8d4'

cfg = FokkerPlanck2DConfig()
T = cfg.duration
X_MIN, X_MAX = cfg.min_x, cfg.max_x
BOX = dict(theta=(cfg.theta_lb, cfg.theta_ub), kappa=(cfg.kappa_lb, cfg.kappa_ub))
xi, t_sym, theta_sym, kappa_sym, p_initial, pde_op = symbolic_fokker_planck_1d()
with contextlib.redirect_stdout(io.StringIO()):
    f_sym = _taylor_time_coeffs(p_initial, t_sym, pde_op, order=5)
envelope = p_initial
poly_sym = [sp.expand(sp.simplify(fk / envelope)) for fk in f_sym]
_poly = sp.lambdify((xi, theta_sym, kappa_sym), poly_sym, modules='numpy')
_env = sp.lambdify(xi, envelope, modules='numpy')

def taylor_polys(x, theta, kappa):
    x = np.asarray(x, float)
    return [np.broadcast_to(np.asarray(v, float), np.broadcast(x, theta, kappa).shape) for v in _poly(x, theta, kappa)]

def pade32(x, theta, kappa):
    f0, f1, f2, f3, f4, f5 = taylor_polys(x, theta, kappa)
    d0 = 20 * (4 * f3**2 - 3 * f2 * f4)
    d1 = 4 * (3 * f2 * f5 - 5 * f3 * f4)
    d2 = 5 * f4**2 - 4 * f3 * f5
    n0 = f0 * d0
    n1 = f1 * d0 + f0 * d1
    n2 = (f2 / 2) * d0 + f1 * d1 + f0 * d2
    n3 = (f3 / 6) * d0 + (f2 / 2) * d1 + f1 * d2
    return (n0, n1, n2, n3), (d0, d1, d2)

def pade32_eval(x, t, theta, kappa):
    (n0, n1, n2, n3), (d0, d1, d2) = pade32(x, theta, kappa)
    return _env(x) * (n0 + n1 * t + n2 * t**2 + n3 * t**3) / (d0 + d1 * t + d2 * t**2)

NX = 3201
x_grid = np.linspace(X_MIN, X_MAX, NX)

def real_roots_in_horizon(x, theta, kappa, t_max=T):
    _, (d0, d1, d2) = pade32(x, theta, kappa)
    with np.errstate(divide='ignore', invalid='ignore'):
        disc = d1**2 - 4 * d0 * d2
        sq = np.sqrt(np.where(disc >= 0, disc, np.nan))
        q = -0.5 * (d1 + np.sign(d1) * sq)
        r1, r2 = q / d2, d0 / q
    roots = np.stack([r1, r2])
    roots = np.where((roots > 0) & (roots <= t_max), roots, np.nan)
    return np.sort(roots, axis=0)

P_MAX = fokker_planck_exact_1d(x_grid, 0.0, 0.5, 1.0).max()

def pole_residues(x, theta, kappa, t_max=T):
    (n0, n1, n2, n3), (d0, d1, d2) = pade32(x, theta, kappa)
    r = real_roots_in_horizon(x, theta, kappa, t_max)
    with np.errstate(divide='ignore', invalid='ignore'):
        res = np.abs(_env(x) * (n0 + n1 * r + n2 * r**2 + n3 * r**3) / (d1 + 2 * d2 * r)) / P_MAX
    return r, res

def pole_summary(theta, kappa, x=x_grid, t_max=T):
    r, res = pole_residues(x, theta, kappa, t_max)
    if not np.isfinite(r).any():
        return False, np.nan, np.nan
    return True, np.nanmin(r), np.nanmax(res)

thetas = np.linspace(0.2, 1.0, 161)
kappas = np.linspace(0.5, 1.5, 161)
x_scan = np.linspace(X_MIN, X_MAX, 1201)
summ = [[pole_summary(th, ka, x=x_scan) for th in thetas] for ka in kappas]
HIT = np.array([[s[0] for s in row] for row in summ])
RES = np.array([[s[2] for s in row] for row in summ])

slices = [(0.80, [0.60, 0.65, 0.70, 0.80, 0.90]), (1.05, [0.40, 0.45, 0.48, 0.50, 0.60])]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), constrained_layout=True)
ax = axes[0]
pc = ax.pcolormesh(thetas, kappas, np.ma.masked_invalid(np.where(HIT, np.maximum(RES, 1e-12), np.nan)),
                   cmap='Blues', norm=LogNorm(1e-8, 1e0), shading='auto', rasterized=True)
ax.contour(thetas, kappas, HIT.astype(float), levels=[0.5], colors=ink, linewidths=0.6)
ax.add_patch(Rectangle((BOX['theta'][0], BOX['kappa'][0]), np.diff(BOX['theta'])[0], np.diff(BOX['kappa'])[0],
                       fill=False, edgecolor=colors[1], linewidth=1.5, zorder=5))
for ka, _ in slices:
    ax.axhline(ka, color=muted, lw=0.6, ls=':')
ax.text(np.mean(BOX['theta']), np.mean(BOX['kappa']), r'$\Lambda_{\mathrm{train}}$', color=ink, fontsize=7, ha='center', va='center')
ax.text(0.97, 0.53, 'large residue', color='white', fontsize=7, ha='right')
ax.text(0.40, 1.08, 'small residue', color=ink, fontsize=7, rotation=33, ha='center', va='center')
ax.set_xlabel(r'$\beta$')
ax.set_ylabel(r'$\kappa$')
ax.set_title(r'poles in $(0,T]$', fontsize=9)
cb = fig.colorbar(pc, ax=ax, pad=0.02, fraction=0.05)
cb.set_label(r'$\max |\mathrm{Res}| / \max p_0$', fontsize=7)
cb.ax.tick_params(labelsize=6)
t_show = 2.0 * T
for ax, (ka, ths), tag in zip(axes[1:], slices, 'bc'):
    ax.axhspan(T, t_show, color=light_gray, alpha=0.5, lw=0)
    ax.axhline(T, color=muted, lw=0.8, ls='--')
    for c, th in zip(colors, ths):
        r = real_roots_in_horizon(x_grid, th, ka, t_max=t_show)
        if not np.isfinite(r).any():
            continue
        for k in range(2):
            ax.plot(x_grid, r[k], color=c, lw=1.5, label=rf'$\beta={th:.2f}$' if k == 0 else None)
    ax.set_ylim(0, t_show)
    ax.set_xlabel(r'$x$')
    if tag == 'b':
        ax.set_ylabel(r'$t^*(x;\beta)$')
    ax.set_title(rf'pole curves, $\kappa={ka}$', fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, loc='upper right', handlelength=1.6)
axes[1].set_xlim(-2.0, 1.0)
axes[2].set_xlim(-6.0, -2.0)
for ax in axes:
    ax.tick_params(labelsize=7)
for ax in axes[1:]:
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
plt.savefig(os.path.join(OUT_BETA, 'fokkerplanck_pade_poles.pdf'), dpi=800, bbox_inches='tight')
plt.savefig(os.path.join(OUT_BETA, 'fokkerplanck_pade_poles.png'), dpi=200, bbox_inches='tight')
plt.close()

BAD, GOOD = (0.80, 0.80), (0.60, 0.80)
r, res = pole_residues(x_grid, *BAD)
res = np.where((r > 0.5) & (r < T), res, np.nan)
k, ix = np.unravel_index(np.nanargmax(res), res.shape)
x_star, t_star = x_grid[ix], r[k, ix]
tt = np.linspace(0, T, 4001)
fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.3), constrained_layout=True, sharey=True)
for ax, (th, ka), tag, title in [(axes[0], BAD, 'a', 'non-admissible'), (axes[1], GOOD, 'b', 'admissible')]:
    P = pade32_eval(x_star, tt, th, ka)
    P = np.where(np.abs(np.diff(np.sign(P), prepend=np.sign(P[0]))) > 0, np.nan, P)
    ax.plot(tt, fokker_planck_exact_1d(x_star, tt, th, ka), color=ink, lw=1.2, ls='--', label='exact')
    ax.plot(tt, P, color=colors[0], lw=1.5, label=r'$P_{[3/2]}$')
    if tag == 'a':
        poles_here = real_roots_in_horizon(np.array([x_star]), th, ka)[:, 0]
        for k_p, tp in enumerate(poles_here[np.isfinite(poles_here)]):
            ax.axvline(tp, color=colors[1], lw=0.8, ls=':')
            ax.text(tp - 0.03, 0.95, rf'$t^*_{k_p + 1}$', color=ink, fontsize=7, ha='right', va='top', transform=ax.get_xaxis_transform())
    ax.set_yscale('symlog', linthresh=0.1)
    ax.set_ylim(-1e3, 1e3)
    ax.set_xlabel(r'$t$')
    ax.set_title(rf'{title}: $\beta={th}$, $\kappa={ka}$', fontsize=8)
    ax.tick_params(labelsize=7)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel(rf'$p(x={x_star:.2f},\,t)$')
axes[0].legend(fontsize=7, frameon=False, loc='lower left')
plt.savefig(os.path.join(OUT_BETA, 'fokkerplanck_pade_pole_slice.pdf'), dpi=800, bbox_inches='tight')
plt.savefig(os.path.join(OUT_BETA, 'fokkerplanck_pade_pole_slice.png'), dpi=200, bbox_inches='tight')
print('x* =', x_star, ' t* =', t_star)
