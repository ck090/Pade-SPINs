"""Plot helpers for the notebooks, in the style of the paper figures (paper/figures/make_generalization_extrapolation_figs.py)."""
import sys
import matplotlib.pyplot as plt


def setup_style():
    plt.rcParams['text.usetex'] = sys.platform in ('darwin', 'linux')
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.serif'] = ['Computer Modern']
    plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath, amssymb}'
    plt.rcParams['font.size'] = 9


# PINN / Padé-SPIN colours, markers and labels as in the paper figures; Padé in coral as in common/plotting.py
STYLE = {
    "Padé-SPIN": dict(color="green", marker="s", label=r"Pad\'e-SPIN (Ours)"),
    "PINN": dict(color="blue", marker="o", label="PINN"),
    "HC-PINN": dict(color="purple", marker="^", label="HC-PINN"),
    "Padé": dict(color="coral", marker="D", label=r"Pad\'e"),
}


# Rel-MSE of each model at every held-out parameter, against parameter column `col` of P_test
def plot_errs(title, P_test, errs, col=0, xlabel=r"$\nu$", train_range=None):
    setup_style()   # common.plotting (imported by the training scripts) overwrites rcParams on import
    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    if train_range is not None:
        ax.axvspan(*train_range, color="gray", alpha=0.12, zorder=0, label="training range")
    for k, v in errs.items():
        s = STYLE[k]
        ax.scatter(P_test[:, col], v, color=s["color"], marker=s["marker"], alpha=0.6, s=20, label=s["label"])
    ax.set_yscale("log")
    ax.set_xlabel("Randomly sampled " + xlabel)
    ax.set_ylabel(r"Rel. MSE ($\downarrow$ better)")
    ax.set_title(title)
    ax.grid(True, which="both", linestyle="--", alpha=0.7)
    plt.tight_layout()
    # one row, hung below the figure so it never covers the x label
    fig.legend(loc="upper center", ncol=len(ax.get_legend_handles_labels()[0]), fontsize=8, bbox_to_anchor=(0.5, 0), frameon=True)
    plt.show()
