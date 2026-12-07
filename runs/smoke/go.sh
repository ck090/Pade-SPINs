#!/usr/bin/env bash
export PATH=$HOME/miniconda3/envs/pinn-env/bin:$PATH
export CUDA_VISIBLE_DEVICES=0
cd ~/Documents/Pade-SPINs
( while true; do echo "$(date +%T) $(cut -d" " -f1 /proc/loadavg) $(free -g | awk "/Mem:/ {print \"used=\"\$3\"G avail=\"\$7\"G\"}")"; sleep 5; done ) > runs/smoke/mem.log &
MON=$!
for m in pade_pinn pinn hc_pinn; do
  echo "$(date +%T) start $m"
  nice -n 10 python paper/rerun/run_experiment.py --pde heat --method $m --out runs/smoke --epochs 600 > runs/smoke/heat_$m.out 2>&1
  echo "$(date +%T) end $m rc=$?"
done
kill $MON
echo DONE
