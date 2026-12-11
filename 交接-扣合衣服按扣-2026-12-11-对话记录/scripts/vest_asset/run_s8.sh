#!/usr/bin/env bash
export A2R_ROOT=/root/autodl-tmp/qll/issue645_garment_snap/a2r_8164b
export ISAACLAB_ROOT=/root/autodl-tmp/IsaacLab ISAACLAB_PATH=/root/autodl-tmp/IsaacLab CONTACT_RL_ROOT=/root/contact_rl ROBODOJO_ASSETS_ROOT=/root/contact_rl
export VK_ICD_FILENAMES=/root/autodl-tmp/qll_cut_pvc_pipe/cfg/nvidia-egl-icd-autodl-1.json OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1
export PATH=/root/autodl-tmp/qll/rice1024/bin:$PATH CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$A2R_ROOT:$ISAACLAB_ROOT/source/isaaclab:$ISAACLAB_ROOT/source/isaaclab_assets:$ISAACLAB_ROOT/source/isaaclab_tasks"
cd $A2R_ROOT
/root/miniconda3/envs/sim311/bin/python /root/autodl-tmp/qll/issue645_garment_snap/cloth_v1/scripts/s8_isaac_settle.py /root/autodl-tmp/qll/issue645_garment_snap/cloth_v1/specroot/configs/tasks/cloth/bimanual_vest_static.yaml /root/autodl-tmp/qll/issue645_garment_snap/cloth_v1/iso_settle1 64 > /root/autodl-tmp/qll/issue645_garment_snap/cloth_v1/iso_settle1.log 2>&1
