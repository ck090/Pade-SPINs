export PATH=$HOME/miniconda3/envs/pinn-env/bin:$PATH CUDA_VISIBLE_DEVICES=0 PADE_SPIN_MODELS_DIR=runs/rerun/models PADE_SPIN_TIMING_DIR=$HOME/Documents/Pade-SPINs/runs/rerun/costs
cd $HOME/Documents/Pade-SPINs
nice -n 10 python paper/timing/measure_costs.py --stage query --n-params 5
echo "COSTS_DONE rc=$?"
