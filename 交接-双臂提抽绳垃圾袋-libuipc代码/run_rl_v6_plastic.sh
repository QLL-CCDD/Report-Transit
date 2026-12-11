#!/usr/bin/env bash
# Pure-sparse residual RL (ResAC v4) on top of frozen policy_v6_plastic, v19 gray PE bag.
set -euo pipefail
export UIPC_BAG_MATERIAL=plastic_j45 UIPC_EXPERT=v19
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
R=/root/autodl-tmp/qll/uipc_drawstring
$R/venv312/bin/python -u $R/train_uipc_rl_resac_v4.py --bc-ckpt $R/runs/policy_v6_plastic/best_policy.pt \
  --anchor-demos $R/runs/collect240_v19/demos.npz --outdir $R/runs/rl_resac_v6_plastic --baseline-sr 0.604166 \
  --workers 3 --iters 10 --seeds-per-iter 16 --group-size 4 --res-ensemble 3 --res-hidden 128 --macro-stride 36 \
  --noise-scale 1.0 --max-delta-arm 0.012 --max-delta-grip 0.005 --beta-grp 0.50 --beta-td 0.20 --td-horizon 15 \
  --max-awr-w 4.0 --lr 8e-4 --epochs 20 --anchor-coef 0.8 --anchor-rms-budget 0.00075 --max-rl-mix 0.55 --out-l2 0.05 \
  --eval-every 2 --eval-eps 48 --eval-seed-offset 10000 --temp-k 0.35 --temp-k-grip 0.90
