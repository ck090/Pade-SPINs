# Full nonlinear Burgers Padé without the sympy bottleneck

* **Author:** ck090
* **Date:** 2026-12-07

## Overview

The Padé-SPIN ansatz for Burgers is `u = P[3/3](x, t; nu, IC params) + t * NN(x, t, p)`.
Today `P[3/3]` is built from the diffusion term `nu * u_xx` alone (`symbolic_burgers`), and the
network has to learn advection. The proposal is to build `P[3/3]` from the full operator
`-u * u_x + nu * u_xx`.

The first plan was to get the seven time-Taylor coefficients from the derivative-table method
in the note "Time Derivatives of PDE Solutions at t = 0 by Dynamic Programming". That method
fills a table of mixed derivatives row by row in `jax.numpy`, with no sympy. It would replace
`compute_pade_time_*` for all PDEs later; Burgers is the first test.

The new notebook reruns the three stress tests from `notebooks/burgers_experiments.ipynb`:

* (a) a wide `nu` range,
* (b) a parameterised IC, for example `-a sin(pi x)`,
* (c) a long horizon, `T = 4`.

It compares Padé-SPIN, PINN, HC-PINN and the untrained Padé. The paper must still state that
the Padé denominator has no poles on the training domain.

The review and three measurements taken during this session change the plan. The slow step is
not the one the table method speeds up. And the full-operator `P[3/3]` in its plain form has
denominator zeros inside the domain, so its pole-free certificate cannot be produced. Both
findings are in the Analysis section.

## Analysis

### Measured during the brainstorm (IC `-sin(pi x)`, CPU laptop)

These come from short scripts that call the existing `compute_pade_time_33` with
`pde_op = lambda u: -u*u.diff(x) + nu*u.diff(x, 2)`. The scripts were kept in the session
scratchpad only.

| Step | Time |
| --- | --- |
| Taylor recursion `f0..f6`, full operator, `nu` symbolic | 0.4 s (0.4 s with `a` symbolic too) |
| Padé coefficients with the default `coeff_normalize = sp.simplify` | 29.5 s |
| Padé coefficients with `coeff_normalize = sp.cancel` | 1.6 s |
| Padé coefficients with no normalisation | 0.8 s |
| `lambdify(..., cse=True)` | 0.2–0.3 s |

1. **The bottleneck is `sp.simplify` on the Padé coefficients, not the Taylor recursion.** For
   this IC each Taylor coefficient is a short trig polynomial: `f6` has about 170 operations.
   The 18×-per-order growth in the note was measured for a different right-hand side with
   `exp`, `sin` and a non-periodic IC, so it does not carry over here. Passing
   `coeff_normalize=sp.cancel` cuts the build from 30 s to under 2 s.
2. **`sp.cancel` also removes the 0/0 at the symmetry points.** Without normalisation, `R` is
   NaN at one point of the 256-point evaluation grid (x = 0, where every coefficient is exactly
   0). With `sp.cancel` there are no NaNs. A pointwise numeric table cannot cancel that shared
   `sin` factor. It would need an explicit guard, and a single `jnp.where` still lets NaN
   gradients through.
3. **The plain full-operator `P[3/3]` denominator is not positive.** Divide the denominator at
   each x by its value at t = 0, so it starts at 1, then scan an offset 400 × 801 grid over
   x ∈ [-1, 1] and t ∈ [0, 2]. The result:

   | `nu` | x values where it drops to ≤ 0 | earliest t | most negative value |
   | --- | --- | --- | --- |
   | 0.0032 | 180 of 400 | 0.022 | -4.1e3 |
   | 0.0318 | 148 of 400 | 0.015 | -6.7e3 |
   | 0.3183 | 124 of 400 | 0.020 | -1.0e4 |

   `max |R|` on the evaluation grid is still moderate: 1.0 at t = 0.1 and 21 at t = 0.6,
   while the true `|u|` stays at or below 1. This suggests many of these zeros nearly cancel
   against zeros of the numerator, which are known as spurious pole–zero pairs. An interval
   bound on the denominator cannot certify such a pair. So the current certificate ("D ≥ 1
   on the box") cannot be produced for the plain full-operator `P[3/3]`, whichever way the
   coefficients are computed.

4. **Untrained Padé accuracy, measured before building the notebook.** IC `-sin(pi x)`, a
   256 × 256 grid, t ∈ [0, 2], Rel-MSE against `solve_burgers_ref`:

   | `nu` | diffusion-only [3/3] (today) | option (a): heat denominator, full numerator | plain full [3/3] |
   | --- | --- | --- | --- |
   | 0.0032 | 0.72 (max \|R\| 1.0) | 2.4e3 (max \|R\| 113) | 5.0e3 (max \|R\| 3346) |
   | 0.0095 | 0.59 | 2.2e3 | 1.2e4 (max \|R\| 8261) |
   | 0.0318 | 0.31 | 2.1e3 | 1.6e4 (max \|R\| 8534) |
   | 0.3183 | 0.0063 | 9.7e3 | 1.8e3 |

   Option (a) is certified, and it builds in 0.2 s, but it is not usable. At small `nu` its
   denominator stays close to 1, so `R` is effectively the cubic Taylor polynomial of the full
   operator. That polynomial grows like `(pi t)^3` past the shock time 1/pi. The plain
   full-operator [3/3] is worse again. Both versions would hand the network a baseline of size
   10²–10³ to cancel, where the true solution has `|u| ≤ 1`. Adding advection to a [3/3] time
   Padé therefore makes the starting point worse on t ∈ [0, 2]. The diffusion-only Padé stays
   bounded because it is the Padé of `exp(-nu pi^2 t)`, which is bounded.

5. **Pre-check of options (b)–(d)** (`notebooks/burgers_full_pade_precheck.ipynb`, same setup).
   Rel-MSE over the whole window t ∈ [0, 2], then over the pre-shock window t ≤ 1/pi:

   | construction | t ∈ [0, 2], `nu` = 0.0032 → 0.32 | t ≤ 1/pi, `nu` = 0.0032 → 0.32 | poles on grid |
   | --- | --- | --- | --- |
   | diffusion-only (paper) | 0.72, 0.59, 0.31, 0.0063 | 0.077, 0.071, 0.055, 0.0053 | none |
   | (b) shared over x | 3.3, 1.6, 0.66, 0.098 | 0.0046, 0.0030, 0.0011, 0.0027 | none, all b ≥ 0 |
   | (c) `(1+beta t)^3` | 790, 145, 6.6, 0.059 | 0.0095, 0.0063, 0.0022, 0.0010 | none |
   | (d) ridge | 107, 29, 1.1, 379 | 0.0020, 0.0007, 0.0002, 0.025 | yes |

   Before the shock, every full-operator construction beats the diffusion-only Padé by
   10–100×. Over the whole of [0, 2], none of them does. Option (b) is the only one that
   stays bounded (max |R| ≤ 3.5) and has no poles. Its b-coefficients are ≥ 0 at every
   sampled (x, `nu`), so Q ≥ 1 for all t ≥ 0 at those samples.

### Findings from the review

**Why the denominator fails (all seven reviewers, consistent with measurement 3).**

* Near x = 0 the inviscid local solution is `u ≈ -pi x / (1 - a pi t)`. That is a real
  singularity at t = 1/(a pi), which lies between 0.21 and 0.64 for a in [0.5, 1.5].
* A [3/3] that matches the series well reproduces that pole. Viscosity turns it into a complex
  pair that moves toward the real t axis as `nu` gets smaller.
* Where the 3×3 coefficient matrix of the Padé is close to singular, the b-coefficients become
  very large, and the denominator crosses zero almost at once. This is the near-zero t found
  in the scan.
* Borel–Padé summation does not remove the shock singularity.

**The main trade-off.** Putting more physics into `R` makes its denominator harder to certify.
The way out is to change how the denominator is built. With `gate_m = 0`, Padé-SPIN only needs
`R(x, 0) = u0` and a bounded, smooth `R`. The higher Taylor orders shape `R` but nothing
requires them to be matched exactly. The reviewers proposed four ways to keep the certificate:

* **(a) Fixed heat denominator, full-operator numerator.** Use the diffusion-only denominator
  `Q_heat(t, nu)`, which is already certified (D ∈ [1, 1.356]). Choose the numerator so that
  `N / Q_heat` matches the full nonlinear series through t³. The certificate does not change.
  The cost is that the approximant matches fewer orders of the full series.
* **(b) One shared denominator across x.** Solve once per parameter value for the
  b-coefficients that best match all x in least squares (`compute_pade_time_21_pair` already
  shares `b1`). The numerator still matches through t³ at every x. There is no 0/0, and the
  certificate is a 2D check in (`nu`, `a`).
* **(c) A denominator positive by construction**, for example `(1 + beta t)^3` with
  `beta ≥ 0`, or the repo's existing `1 + (b1 t + b2 t²)²` form from
  `compute_pade_time_22_forced`. The certificate is then one sentence, but the matching order
  drops.
* **(d) Regularised local b-coefficients**, `(HᵀH + λI)⁻¹ Hᵀ r`. They never become singular,
  but λ is a new hyperparameter.

Each option changes what the untrained "Padé" column means, and the paper has to say so.

**Scope of "replace everything".** The repo has about 50 call sites in 15 files. Several
variants have no counterpart in the note's JAX code: coupled pairs (Schrödinger), second order
in time, 2D PDEs (the table becomes three-dimensional), forcing terms, x-dependent coefficients
(fokkerplanck), and x-truncation. For linear PDEs, sympy already gives closed-form denominators
with no x, and immrax certifies those exactly. Replacing them loses that and gains nothing.
`notebooks/heat_bounds.ipynb` finds denominators by parsing each `train_pade_pinn.py` for a
`compute_pade_time_*` call. Any replacement, or any new function that reuses that name prefix,
breaks it.

**Other risks.**

* **Overwriting runs.** `train()` saves to
  `models/burgers_experiments/{exp.name}_{kind}_{epochs}ep.pkl`, and that folder is untracked
  in git. Reusing the names `wide_nu`, `param_ic` and `long_T` overwrites the diffusion-only
  runs, for example the existing `wide_nu_Padé-SPIN_500ep.pkl`, with no way to recover them.
  The pickles also do not record which operator built `R`.
* **Attribution.** Without diffusion-only Padé-SPIN as a fifth column, a change in Rel-MSE
  cannot be credited to the operator change. `notebooks/plot_utils.py` `STYLE` has exactly four
  keys, so a fifth model name needs a new key.
* **Wasted compute.** PINN and HC-PINN do not use `R`. Retraining them is six of the nine runs.
  Load their existing pickles instead (same seed and config).
* **Out-of-date text.** The notebook says "advection is left to the network" and "amplitude
  enters linearly". Both become false. The markdown says 10k epochs; the code default is 500,
  and the paper used 20k.
* **Debugging NaNs.** A NaN from `R` looks the same as a NaN from the network. Log `min |Q|`
  and the count of non-finite `R` values at each log step.
* **Boxes never certified.** Experiment (a) (`nu` up to 1/pi) and experiment (c) (T = 4) were
  never certified, even for the diffusion-only Padé. The certificate box has to come from the
  same `Experiment` object that training uses.

### Ideal final result

* The full nonlinear operator enters `R` through its low-order time-Taylor coefficients.
* `R` and its x and t derivatives are finite everywhere.
* The denominator is pole-free either by construction or by a check over the stated
  (`nu`, `a`, T) box of each experiment. Boxes that fail are reported, not hidden.
* For Burgers this takes a one-argument change (`coeff_normalize=sp.cancel`), one denominator
  construction from options (a)–(d), and a fifth model column.
* The sympy path and `heat_bounds.ipynb` keep working for every other PDE.

## Goals vs. Non-Goals

* **In-Scope Goals:**
  1. **A new notebook** in `notebooks/` that builds the Burgers Padé from the full operator.
  2. **A pre-check with no training:** a pole map of the chosen denominator over (x, t, `nu`,
     `a`) for each experiment box, plus Rel-MSE of the untrained Padé (full operator vs
     diffusion-only) against `solve_burgers_ref`.
  3. **A defined denominator construction**, chosen from options (a)–(d), with a pole-free
     certificate over each experiment's box, or an explicit "not certified" result.
  4. **Validation gates:**
     - with advection off, the new `R` matches today's `compute_pade_time_33` `R` to about
       1e-12;
     - `R_x`, `R_xx` and `R_t` agree with finite differences;
     - `R` is finite on the evaluation grid and at the boundary points.
  5. **Model names that record the operator** (for example a `_full` suffix). Retrain only
     Padé-SPIN, and add diffusion-only Padé-SPIN as a fifth column.
  6. **A stated success claim.** For example: full-operator Padé-SPIN Rel-MSE is no worse than
     diffusion-only Padé-SPIN and HC-PINN on (a), (b) and (c), at the same epoch count.
* **Out-of-Scope Non-Goals:**
  * Replacing `compute_pade_time_*` for the other PDEs, or changing `heat_bounds.ipynb` for
    them, until one of them actually hits a sympy time limit.
  * A general table engine: the node-based Option B of the note, masked-Toeplitz convolutions,
    or nested `jet`.
  * Borel–Padé summation.
  * Systems, 2D PDEs, and second-order-in-time variants.
  * Retraining PINN and HC-PINN.

## Alternatives Weighed

* **Derivative-table method in `jax.numpy` (the original proposal).** Deferred by the
  measurements, not rejected. For Burgers [3/3] the Taylor recursion takes 0.4 s in sympy, so
  the table speeds up a step that is already fast. A pointwise table also cannot cancel the
  shared `sin` factor, so it brings back the NaN at x = 0. It stays a candidate for PDEs or
  orders where sympy's recursion does become slow. That is unmeasured for the other PDEs.
* **Fourier-mode recurrence.** Run the Burgers recurrence on `sin`/`cos` modes, where `u u_x`
  becomes a truncated spectral convolution. This needs no IC derivatives up to order 12, and
  gives `R`, `R_x` and `R_xx` as closed-form trig sums. It is held for later. It only works
  for periodic problems, and the sympy route is already fast enough for Burgers.
* **Cole–Hopf transform:** take the Padé of the heat-equation variable instead.
  - Rejected by the reviewers. At the smallest `nu` the transformed IC spans a factor of about
    e^75, which causes severe cancellation.
  - Cole–Hopf also makes the exact solution almost directly available, which weakens the Padé
    as a baseline.
* **Plain full-operator `P[3/3]` with an interval certificate.** Rejected by measurement 3:
  its denominator crosses zero inside the domain from t ≈ 0.02.
* **Nesting `jax.grad` 12 times for the IC derivatives.** Rejected by the reviewers: compile
  time explodes. Sympy or the closed form `f^(j) = -a pi^j sin(pi x + j pi / 2)` is cheaper.

## Key Decisions & Staging for Next Steps

**Decided:**

* Burgers first, with the full operator `-u u_x + nu u_xx` in the Padé.
* The pole-free certificate stays in the paper.
* The per-step training cost is accepted.
* Compare against PINN, HC-PINN and the untrained Padé.

**Open, and the author has to decide:**

1. **Is `coeff_normalize=sp.cancel` an acceptable fix for the build time?** It is about 1.6 s
   for the full operator. If so, the notebook does not need the table method.
2. **Which denominator construction to use**, from options (a)–(d). This decides whether the
   certificate is a one-line structural claim, a 2D interval check, or unchanged from today.
3. **Does the "replace everything" goal stay?** It should only stay with a measured slow case
   in another PDE.
4. **Whether to keep T = 4 (experiment (c)),** since no box with T = 4 has ever been
   certified.

**For `/egm-draft`:** the measurement table above, the four denominator options, and the
validation gates.
