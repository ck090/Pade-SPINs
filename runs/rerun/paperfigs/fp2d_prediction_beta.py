"""Re-plots figs/padepinn/fokkerplanck2dPadePINN.pdf from the saved model, exactly as in
pdes/fokkerplanck2d/train_pade_pinn.py, but with the drift parameter labelled beta. Output goes to
paper/figures/figs/padepinn, next to this script (models and code are only read)."""
import os, sys, json
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))  # repository root (script in runs/rerun/paperfigs)
sys.path.insert(0, REPO)
import numpy as np
import jax.numpy as jnp
import common.plotting as plotting
from pdes.fokkerplanck2d.train_pade_pinn import PadePINN
from pdes.fokkerplanck2d.config import FokkerPlanck2DConfig
from pdes.fokkerplanck2d.physics import X0_INIT, fokker_planck_exact_2d
from common.sampling import sample_residual_and_bc_2d

plotting.BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # outputs land next to this script
cfg = FokkerPlanck2DConfig()
model = PadePINN.load_model(os.path.join(REPO, "runs/rerun/models/pade_pinn_fokkerplanck2d.pkl"))

# same rule as the training script: held-out pair with the lowest Pade+PINN Rel_MSE
with open(os.path.join(REPO, "runs/rerun/models/pade_pinn_fokkerplanck2d_error_metrics.json")) as f:
    metrics = json.load(f)
best = min(metrics.values(), key=lambda v: v['Rel_MSE'][1])
beta, kappa = best['theta'], best['kappa']
print(f'best held-out pair: beta={beta:.5f} kappa={kappa:.5f}  Rel_MSE={best["Rel_MSE"][1]:.3e}')

duration, min_x, max_x, start = cfg.duration, cfg.min_x, cfg.max_x, cfg.starting_point
x_slice = np.linspace(min_x, max_x, 512)
t_slice = np.linspace(start, duration, 512)
X_plot, T_plot = np.meshgrid(x_slice, t_slice)
Y_plot = np.full_like(X_plot, X0_INIT)
XYT = jnp.array(np.column_stack([X_plot.ravel(), Y_plot.ravel(), T_plot.ravel()]))
U_pred = np.array(model.predict(XYT, beta, kappa)).reshape(512, 512)
U_true = fokker_planck_exact_2d(X_plot, Y_plot, T_plot, beta, kappa)
print('rel. MSE on the plotted slice:', float(np.mean((U_pred - U_true) ** 2) / np.mean(U_true ** 2)))

_, X_bc = sample_residual_and_bc_2d(1, cfg.nbc_plot, duration, min_x, max_x, start)
X_bc = np.array(X_bc)
X_bc_left, X_bc_right = X_bc[:cfg.nbc_plot, [0, 2]], X_bc[cfg.nbc_plot:2 * cfg.nbc_plot, [0, 2]]
plotting.plot_prediction(T_plot, X_plot, U_pred, U_true, X_bc_left, X_bc_right, {'\\beta': beta, '\\kappa': kappa},
                         intervals=[0.1, duration / 2, duration - 0.05], name='fokkerplanck2dPadePINN', folder='padepinn')
print('saved')
