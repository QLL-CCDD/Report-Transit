#!/usr/bin/env bash
set -euo pipefail
PY=/root/autodl-tmp/qll/uipc_drawstring/venv312/bin/python
ROOT=/root/autodl-tmp/qll/uipc_drawstring
OUT=$ROOT/runs/policy_v5_dualside

echo "=== [1/5] TRAINING & 48-EP UNSEEN IN-DIST EVAL (policy_v5_dualside) ==="
$PY -u $ROOT/train_uipc_policy.py \
  --datasets $ROOT/runs/collect120_v18/demos.npz,$ROOT/runs/collect60_v18b/demos.npz,$ROOT/runs/collect60_neg_v18/demos.npz \
  --outdir $OUT \
  --workers 3 --epochs 300 --dagger-rounds 0 --num-ensemble 4 --split-by-side --noise-std 0.0008 \
  --eval-eps 48 --eval-seed-offset 10000 --save-traj-n 10 \
  --hidden 768 --hist-len 8 --chunk-len 10 --temp-k 0.35 --temp-k-grip 0.90

CKPT=$OUT/best_policy.pt

echo "=== [2/5] OOD-1: 1.5x HEAVY CUPS (16 unseen seeds) ==="
$PY -u $ROOT/train_uipc_policy.py --datasets UNUSED --outdir $OUT/ood_heavy15 --eval-only-ckpt $CKPT \
  --workers 3 --eval-eps 16 --eval-seed-offset 20000 --save-traj-n 4 --temp-k 0.35 --temp-k-grip 0.90 --scale 0.85 --cup-mass-mult 1.5

echo "=== [3/5] OOD-2: 0.5x LIGHT CUPS (16 unseen seeds) ==="
$PY -u $ROOT/train_uipc_policy.py --datasets UNUSED --outdir $OUT/ood_light05 --eval-only-ckpt $CKPT \
  --workers 3 --eval-eps 16 --eval-seed-offset 21000 --save-traj-n 2 --temp-k 0.35 --temp-k-grip 0.90 --scale 0.85 --cup-mass-mult 0.5

echo "=== [4/5] OOD-3: UNSEEN LARGER BAG scale=0.88 (16 unseen seeds) ==="
$PY -u $ROOT/train_uipc_policy.py --datasets UNUSED --outdir $OUT/ood_large88 --eval-only-ckpt $CKPT \
  --workers 3 --eval-eps 16 --eval-seed-offset 22000 --save-traj-n 4 --temp-k 0.35 --temp-k-grip 0.90 --scale 0.88 --cup-mass-mult 1.0

echo "=== [5/5] OOD-4: UNSEEN SMALLER BAG scale=0.82 (16 unseen seeds) ==="
$PY -u $ROOT/train_uipc_policy.py --datasets UNUSED --outdir $OUT/ood_small82 --eval-only-ckpt $CKPT \
  --workers 3 --eval-eps 16 --eval-seed-offset 23000 --save-traj-n 2 --temp-k 0.35 --temp-k-grip 0.90 --scale 0.82 --cup-mass-mult 1.0

echo "=== ALL 5 STAGES COMPLETE ==="
