#!/bin/bash
# Sweep scripted-expert cinch geometry on a bag material. Lines of CFGS: TAG|MAT|ECFG_JSON
set -u
cd /root/autodl-tmp/qll/uipc_drawstring
PY=/root/autodl-tmp/qll/uipc_drawstring/venv312/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
SEEDS=${SEEDS:-0,1,2}
while IFS='|' read -r TAG MAT ECFG; do
  [ -z "$TAG" ] && continue
  echo "=== [PROBE] tag=$TAG material=$MAT ecfg=$ECFG seeds=$SEEDS ==="
  $PY bench_and_collect.py --outdir runs/plastic_probe/${TAG}_$MAT --workers ${WORKERS:-2} --seeds $SEEDS --randomize \
      --save-traj-n ${NTRAJ:-1} --bag-material $MAT --expert-cfg "$ECFG" --overwrite 2>&1 | grep -E "^\[ep\]|\[retry\]|success_rate|mean_min_mouth|Error|error"
  echo "=== [PROBE-DONE] tag=$TAG material=$MAT ==="
done < "$1"
