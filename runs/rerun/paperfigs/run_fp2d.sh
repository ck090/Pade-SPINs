#!/usr/bin/env bash
cd ~/Documents/Pade-SPINs/runs/rerun/paperfigs
env XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda nice -n 10 $HOME/miniconda3/envs/pinn-env/bin/python fp2d_prediction_beta.py
echo "FP2D_DONE rc=$?"
