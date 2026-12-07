#!/usr/bin/env bash
# Re-run every experiment ONE AT A TIME (Padé-SPIN, vanilla PINN, hard-constrained PINN for each PDE),
# writing everything to $OUT and never touching the repo's models/ or figs/. Then compare against the
# paper's metrics. Run from the repo root, detached, e.g.
#     nohup bash paper/rerun/run_all.sh runs/rerun > runs/rerun.log 2>&1 &
# Optional: PDES="heat burgers" METHODS="hc_pinn" bash paper/rerun/run_all.sh runs/rerun
set -u
OUT=${1:-runs/rerun}
PDES=${PDES:-"heat fokkerplanck schrodinger burgers allencahn heat2d poisson2d allencahn2d fokkerplanck2d"}
METHODS=${METHODS:-"pade_pinn pinn hc_pinn"}
NCPU=$(nproc)
mkdir -p "$OUT/logs"

wait_until_quiet() {  # don't start a run while the machine is busy or short of memory
  while true; do
    load=$(cut -d' ' -f1 /proc/loadavg)
    avail=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
    if awk -v l="$load" -v n="$NCPU" 'BEGIN{exit !(l < 0.5*n)}' && [ "$avail" -ge "${PADE_SPIN_MIN_AVAILABLE_GB:-32}" ]; then
      return
    fi
    echo "$(date '+%F %T') waiting: load=$load avail=${avail}GB"
    sleep 120
  done
}

for pde in $PDES; do
  for method in $METHODS; do
    log="$OUT/logs/${pde}_${method}.out"
    if [ -f "$OUT/timing/${pde}_${method}.json" ]; then
      echo "$(date '+%F %T') skip $pde/$method (already done)"; continue
    fi
    wait_until_quiet
    echo "$(date '+%F %T') start $pde/$method"
    nice -n 10 python paper/rerun/run_experiment.py --pde "$pde" --method "$method" --out "$OUT" > "$log" 2>&1
    rc=$?
    echo "$(date '+%F %T') end   $pde/$method  exit=$rc  $(free -g | awk '/Mem:/ {print "used="$3"G avail="$7"G"}')"
  done
done
python paper/rerun/compare.py --out "$OUT" | tee "$OUT/comparison.txt"
