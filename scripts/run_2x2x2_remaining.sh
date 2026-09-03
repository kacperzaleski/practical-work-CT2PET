#!/usr/bin/env bash
# Sequentially train the remaining cells of the 2x2x2 (family x conditioning x space) ablation.
# RESUMABLE: each model that finishes exit=0 writes a sentinel in logs/2x2x2_state/; on relaunch
# completed models are skipped. So after a reboot/interruption just relaunch this script and it
# picks up where it left off. Sequential (not parallel): this is a 4-core CPU.
#
# Launch (blocks idle-suspend AND lid-close for the duration, then restores normal behavior):
#   setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --who=training \
#       --why="CT2PET 2x2x2 ablation" bash scripts/run_2x2x2_remaining.sh \
#       < /dev/null > logs/run_2x2x2_remaining.log 2>&1 &
set -u
cd /home/kacperzaleski/Projects/practical-work-CT2PET
PY=.venv/bin/python
DR=data/processed_fullbody
PM_LATENT="checkpoints/PMRF_stage1_latent/pm-epoch=05.ckpt"   # best-val latent Stage-1 PM
S=logs/2x2x2_state; mkdir -p "$S"

done_step () { [ -f "$S/$1.done" ]; }
mark_done () { touch "$S/$1.done"; }

# --- [1/4] concat-flow-latent ---
if done_step concat-flow-latent; then
  echo "[1/4] concat-flow-latent already done, skipping ($(date))"
else
  echo "==================== [1/4] concat-flow-latent START ($(date)) ===================="
  $PY training/train_flow.py --mode cond --space latent \
      --config config/PMRF-autoPET-latent.yaml --data-root $DR --no-wandb \
      > logs/flow_cond_latent.log 2>&1
  rc=$?; echo "[1/4] concat-flow-latent exit=$rc ($(date))"; [ $rc -eq 0 ] && mark_done concat-flow-latent
fi

# --- [2/4] PMRF-latent (needs the latent Stage-1 PM) ---
if done_step pmrf-latent; then
  echo "[2/4] PMRF-latent already done, skipping ($(date))"
else
  echo "==================== [2/4] PMRF-latent START ($(date)) ===================="
  $PY training/train_flow.py --mode pmrf --space latent \
      --config config/PMRF-autoPET-latent.yaml --data-root $DR \
      --wandb-name PMRF-latent \
      --pm-ckpt "$PM_LATENT" \
      > logs/flow_pmrf_latent.log 2>&1
  rc=$?; echo "[2/4] PMRF-latent exit=$rc ($(date))"; [ $rc -eq 0 ] && mark_done pmrf-latent
fi

# --- [3/4] ConcatDiff-pixel ---
if done_step concatdiff-pixel; then
  echo "[3/4] ConcatDiff-pixel already done, skipping ($(date))"
else
  echo "==================== [3/4] ConcatDiff-pixel START ($(date)) ===================="
  $PY training/train_concat_diffusion.py --config config/ConcatDiff-autoPET-fb64-pixel.yaml \
      --pixel --ckpt-dir checkpoints/ConcatDiff_pixel --data-root $DR --batch-size 8 \
      --wandb-name ConcatDiff-pixel \
      > logs/concatdiff_pixel.log 2>&1
  rc=$?; echo "[3/4] ConcatDiff-pixel exit=$rc ($(date))"; [ $rc -eq 0 ] && mark_done concatdiff-pixel
fi

# --- [4/4] CPDM-pixel (slowest) ---
if done_step cpdm-pixel; then
  echo "[4/4] CPDM-pixel already done, skipping ($(date))"
else
  echo "==================== [4/4] CPDM-pixel START ($(date)) ===================="
  $PY main.py -c config/CPDM-autoPET-fb64-focal-pixel.yaml \
      -t --gpu_ids -1 --save_top \
      > logs/cpdm_pixel_focal.log 2>&1
  rc=$?; echo "[4/4] CPDM-pixel exit=$rc ($(date))"; [ $rc -eq 0 ] && mark_done cpdm-pixel
fi

echo "==================== ALL DONE ($(date)) ===================="
