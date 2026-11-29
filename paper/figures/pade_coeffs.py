"""Taylor and Pade coefficients (order-6 matching) for the three panels of the
Taylor-vs-Pade figure, printed as pgfplots expressions."""
import sympy as sp
import numpy as np

z = sp.symbols('z')
N = 6  # match Taylor coefficients through z^6


def pade(f, L, M):
    c = [sp.series(f, z, 0, N + 1).removeO().coeff(z, k) for k in range(N + 1)]
    b = sp.symbols(f'b1:{M + 1}')
    bb = [1, *b]
    # p - f q = O(z^{L+M+1}): coefficients of z^{L+1..L+M} vanish
    eqs = [sum(bb[j] * c[k - j] for j in range(M + 1) if k - j >= 0) for k in range(L + 1, L + M + 1)]
    sol = sp.solve(eqs, b, dict=True)[0]
    bb = [sp.nsimplify(sp.sympify(x).subs(sol)) for x in bb]
    a = [sum(bb[j] * c[k - j] for j in range(min(k, M) + 1)) for k in range(L + 1)]
    p = sum(a[k] * z**k for k in range(L + 1))
    q = sum(bb[k] * z**k for k in range(M + 1))
    T = sum(c[k] * z**k for k in range(N + 1))
    return sp.simplify(p), sp.simplify(q), T


def pgf(expr, var):
    s = sp.sstr(sp.expand(expr)).replace('**', '^').replace('z', f'({var})')
    return s


panels = {
    # name: (f(z), L, M, shift x0, plot range in x)
    'exp': (sp.exp(-z), 3, 3, 0, (0, 6)),
    'sech': (2 * sp.sech(z), 2, 4, 0, (-5, 5)),
    'sech06': (2 * sp.sech(z), 0, 6, 0, (-5, 5)),
    'gauss': (sp.exp(-z**2 / sp.Rational(9, 2)), 2, 4, 2, (-4, 8)),
    'gauss06': (sp.exp(-z**2 / sp.Rational(9, 2)), 0, 6, 2, (-4, 8)),
}
for name, (f, L, M, x0, (lo, hi)) in panels.items():
    p, q, T = pade(f, L, M)
    var = 'x' if x0 == 0 else f'x-{x0}'
    print(f'--- {name}: [{L},{M}] around x0={x0}')
    print('  taylor :', pgf(T, var))
    print('  pade   :', f'({pgf(p, var)})/({pgf(q, var)})')
    xs = np.linspace(lo, hi, 2001) - x0
    fn, Tn, Pn = (sp.lambdify(z, e, 'numpy') for e in (f, T, p / q))
    qn = sp.lambdify(z, q, 'numpy')(xs)
    print(f'  min q on range: {np.min(qn):.3g}   max|f-T|={np.max(np.abs(fn(xs)-Tn(xs))):.3g}   max|f-P|={np.max(np.abs(fn(xs)-Pn(xs))):.3g}')
