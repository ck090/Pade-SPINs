import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams['text.usetex'] = (sys.platform == "darwin")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.serif'] = ['Computer Modern']
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath, amssymb}'
plt.rcParams['font.size'] = 9

colors = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
ink, muted, light_gray = '#0b0b0b', '#52514e', '#d9d8d4'

# f(x; lam) = exp(lam x) is smooth for all x, but its [0,1] Pade approximant is 1 / (1 - lam x),
# with a spurious pole at x* = 1 / lam. For lam > 0, it is pole-free on the domain [-X, X] iff lam < 1 / X.
X = 1.5

fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.3), constrained_layout=True)

# (a) the approximant against f for lam = 1: pole at x* = 1
ax = axes[0]
lam = 1.0
x = np.linspace(-X, X, 4001)
P = 1.0 / (1.0 - lam * x)
P = np.where(np.abs(np.diff(np.sign(P), prepend=np.sign(P[0]))) > 0, np.nan, P)  # break the line across the pole
ax.plot(x, np.exp(lam * x), color=ink, lw=1.2, ls='--', label=r'$f(x) = \exp(x)$', zorder=3)
ax.plot(x, P, color=colors[0], lw=1.5, label=r'$P_{[0,1]}(x) = 1/(1-x)$')
ax.axvline(1.0 / lam, color=colors[1], lw=0.8, ls=':')
ax.text(1.0 / lam + 0.04, 0.95, r'$x^*$', color=ink, fontsize=7, ha='left', va='top', transform=ax.get_xaxis_transform())
ax.set_xlim(-X, X)
ax.set_ylim(-8, 8)
ax.set_xlabel(r'$x$')
ax.set_title(r'discontinuity from the approximant', fontsize=9)
ax.legend(fontsize=7, frameon=False, loc='lower left')

# (b) pole curve x*(lam) = 1 / lam and interval-certified pole-free boxes over [-X, X]
ax = axes[1]
lams = np.linspace(0.1, 1.3, 400)
ax.axhspan(X, 2.0, color=light_gray, alpha=0.5, lw=0)
ax.axhspan(-2.0, -X, color=light_gray, alpha=0.5, lw=0)
ax.axhline(X, color=muted, lw=0.8, ls='--')
ax.axhline(-X, color=muted, lw=0.8, ls='--')
ax.text(0.12, X + 0.04, r'$X$', color=ink, fontsize=7, ha='left', va='bottom')
ax.text(0.12, -X - 0.04, r'$-X$', color=ink, fontsize=7, ha='left', va='top')
# Natural interval extension of q(x; lam) = 1 - lam x over a box [lam_lo, lam_hi] x [-X, X]
# with lam_lo > 0 (exact here since q is bilinear): lower bound = 1 - lam_hi * X.
edges = np.round(np.arange(0.1, 1.31, 0.1), 10)
for lo, hi in zip(edges[:-1], edges[1:]):
    q_lower = 1.0 - hi * X
    certified = q_lower > 0
    ax.add_patch(Rectangle((lo, -X), hi - lo, 2 * X, facecolor=colors[2] if certified else 'none',
                           alpha=0.35 if certified else 1.0, edgecolor=colors[2] if certified else colors[1],
                           lw=0.6, zorder=1))
ax.plot(lams, 1.0 / lams, color=colors[0], lw=1.5, zorder=3)
ax.text(0.96, 1.18, r'$x^* = 1/\lambda$', color=colors[0], fontsize=7, ha='left', va='bottom',
        bbox=dict(facecolor='white', edgecolor='none', pad=0.8))
ax.plot([], [], color=colors[2], lw=4, alpha=0.5, label=r'certified $q > 0$')
ax.plot([], [], color=colors[1], lw=0.8, label=r'not certified')
ax.set_xlim(0.1, 1.3)
ax.set_ylim(-2.0, 2.0)
ax.set_xlabel(r'$\lambda$')
ax.set_ylabel(r'$x$')
ax.set_title(r'$q(x;\lambda) = 1 - \lambda x$ over $[-X, X]$', fontsize=9)
ax.legend(fontsize=6.5, frameon=True, facecolor='white', edgecolor='none', framealpha=1.0, loc='center right', handlelength=1.6)

for ax in axes:
    ax.tick_params(labelsize=7)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)

plt.savefig('./pade_pole_example.pdf', dpi=800, bbox_inches='tight')
plt.savefig('./pade_pole_example.png', dpi=300, bbox_inches='tight')
