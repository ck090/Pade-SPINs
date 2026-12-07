#!/usr/bin/env bash
# Evaluation-only: regenerate the paper figures from the RE-RUN models (runs/rerun/models).
cd ~/Documents/Pade-SPINs/runs/rerun/paperfigs
PY=$HOME/miniconda3/envs/pinn-env/bin/python
CAP="env XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda nice -n 10"
echo "START $(date)"
$CAP $PY gen_extrap_figs.py compute || { echo COMPUTE_FAILED; exit 1; }
$CAP $PY gen_extrap_figs.py plot || { echo PLOT_FAILED; exit 1; }
$CAP $PY loss_history_fig.py || echo LOSS_FAILED
echo "PAPERFIGS_DONE $(date)"
