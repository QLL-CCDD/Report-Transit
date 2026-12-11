#!/bin/bash
# Probe gray PE plastic bag-film presets with the v18 scripted expert (6 hard seeds, 2 workers).
set -u
cd /root/autodl-tmp/qll/uipc_drawstring
PY=/root/autodl-tmp/qll/uipc_drawstring/venv312/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
SEEDS=${SEEDS:-0,1,2,6,18,23}
for MAT in ${MATS:-plastic_b plastic_c plastic_a plastic_d}; do
  echo "=== [PROBE] material=$MAT seeds=$SEEDS ==="
  $PY bench_and_collect.py --outdir runs/plastic_probe/${TAG:-}$MAT --workers ${WORKERS:-2} --seeds $SEEDS --randomize \
      --save-traj-n 2 --bag-material $MAT --expert-cfg "${ECFG:-}" --overwrite 2>&1 | grep -E "^\[ep\]|\[retry\]|success_rate|aggregate_fps|mean_min_mouth|Error|error" 
  echo "=== [PROBE-DONE] material=$MAT ==="
done
