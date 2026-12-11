#!/usr/bin/env bash
cd /root/autodl-tmp/qll/issue645_garment_snap/cloth_v1
export CUDA_VISIBLE_DEVICES= DEV=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
nohup bash /root/autodl-tmp/qll/issue645_garment_snap/sim645.sh /root/autodl-tmp/qll/issue645_garment_snap/cloth_v1/scripts/s5_settle_dev.py /root/autodl-tmp/qll/issue645_garment_snap/cloth_v1/settle_cpu > settle_cpu.log 2>&1 &
