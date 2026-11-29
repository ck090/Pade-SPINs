import sys
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams['text.usetex'] = (sys.platform == "darwin")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.serif'] = ['Computer Modern']
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath, amssymb}'
plt.rcParams['font.size'] = 9

colors = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
ink, muted, light_gray = '#0b0b0b', '#52514e', '#d9d8d4'

z = sp.symbols('z')
ORDER = 6  # both approximants match the Taylor coefficients of f through z^6


def taylor_and_pade(f, L, M):
    # Degree-ORDER Taylor polynomial and [L/M] Pade approximant of f(z) around z = 0 (b_0 = 1)
    c = [sp.series(f, z, 0, ORDER + 1).removeO().coeff(z, k) for k in range(ORDER + 1)]
    b = sp.symbols(f'b1:{M + 1}')
    bb = [1, *b]
    eqs = [sum(bb[j] * c[k - j] for j in range(M + 1) if k - j >= 0) for k in range(L + 1, L + M + 1)]
    sol = sp.solve(eqs, b, dict=True)[0]
    bb = [sp.sympify(v).subs(sol) for v in bb]
    a = [sum(bb[j] * c[k - j] for j in range(min(k, M) + 1)) for k in range(L + 1)]
    T = sum(c[k] * z**k for k in range(ORDER + 1))
    P = sum(a[k] * z**k for k in range(L + 1)) / sum(bb[k] * z**k for k in range(M + 1))
    return (sp.lambdify(z, e, 'numpy') for e in (f, T, P))


# (title, f(z), [L, M], expansion point x0, x-range, y-limits)
panels = [
    (r'$f(x) = \exp(-x)$', sp.exp(-z), (3, 3), 0.0, (0, 6), (-0.1, 1.1)),
    (r'$f(x) = 2\,\mathrm{sech}(x)$', 2 * sp.sech(z), (0, 6), 0.0, (-5, 5), (-0.5, 2.3)),
    (r'$f(x) = \exp\!\big(-(x-2)^2/4.5\big)$', sp.exp(-z**2 / sp.Rational(9, 2)), (0, 6), 2.0, (-4, 8), (-0.3, 1.15)),
]

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), constrained_layout=True)
for ax, (title, f, (L, M), x0, (lo, hi), ylim) in zip(axes, panels):
    fn, Tn, Pn = taylor_and_pade(f, L, M)
    x = np.linspace(lo, hi, 1001)
    zz = x - x0
    ax.plot(x, fn(zz), color=ink, lw=1.2, ls='--', zorder=3)
    ax.plot(x, Tn(zz), color=colors[1], lw=1.5)
    ax.plot(x, Pn(zz), color=colors[0], lw=1.5)
    print(f"{title}: [{L}/{M}]  max|f - T| = {np.max(np.abs(fn(zz) - Tn(zz))):.2e}   max|f - P| = {np.max(np.abs(fn(zz) - Pn(zz))):.2e}")
    ax.axvline(x0, color=muted, lw=0.6, ls=':')
    ax.set_xlim(lo, hi)
    ax.set_ylim(*ylim)
    ax.set_xlabel(r'$x$')
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel(r'$f(x)$')

handles = [Line2D([], [], color=ink, lw=1.2, ls='--'),
           Line2D([], [], color=colors[1], lw=1.5),
           Line2D([], [], color=colors[0], lw=1.5)]
labels = [r'$f(x)$', r'Taylor, degree 6', r'Pad\'e $P_{[L,M]}$']
fig.legend(handles, labels, loc='outside lower center', ncol=3, fontsize=7, frameon=False, handlelength=2.2)

plt.savefig('./taylor_vs_pade.pdf', dpi=800, bbox_inches='tight')
plt.savefig('./taylor_vs_pade.png', dpi=300, bbox_inches='tight')
