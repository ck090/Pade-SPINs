#!/usr/bin/env bash
export PATH=$HOME/miniconda3/envs/pinn-env/bin:$PATH
export CUDA_VISIBLE_DEVICES=0
cd ~/Documents/Pade-SPINs
bash paper/rerun/run_all.sh runs/rerun
echo ALL_DONE
