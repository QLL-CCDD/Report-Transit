#!/usr/bin/env bash
# v6: BC (dual-side routed ensemble) on the v19 gray PE plastic bag + 4 OOD zero-shot tests.
set -euo pipefail
export UIPC_BAG_MATERIAL=plastic_j45 UIPC_EXPERT=v19
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=/root/autodl-tmp/qll/uipc_drawstring/venv312/bin/python
ROOT=/root/autodl-tmp/qll/uipc_drawstring
OUT=$ROOT/runs/policy_v6_plastic

echo "=== [1/5] TRAINING & 48-EP UNSEEN IN-DIST EVAL (policy_v6_plastic) ==="
$PY -u $ROOT/train_uipc_policy.py \
  --datasets $ROOT/runs/collect240_v19/demos.npz \
  --outdir $OUT \
  --workers 3 --epochs 300 --dagger-rounds 0 --num-ensemble 4 --split-by-side --noise-std 0.0008 \
  --eval-eps 48 --eval-seed-offset 10000 --save-traj-n 10 \
  --hidden 768 --hist-len 8 --chunk-len 10 --temp-k 0.35 --temp-k-grip 0.90

CKPT=$OUT/best_policy.pt
for spec in "ood_heavy15 20000 0.85 1.5" "ood_light05 21000 0.85 0.5" "ood_large88 22000 0.88 1.0" "ood_small82 23000 0.82 1.0"; do
  set -- $spec
  echo "=== OOD: $1 (16 unseen seeds) ==="
  $PY -u $ROOT/train_uipc_policy.py --datasets UNUSED --outdir $OUT/$1 --eval-only-ckpt $CKPT \
    --workers 3 --eval-eps 16 --eval-seed-offset $2 --save-traj-n 3 --temp-k 0.35 --temp-k-grip 0.90 --scale $3 --cup-mass-mult $4
done
echo "=== ALL STAGES COMPLETE ==="
