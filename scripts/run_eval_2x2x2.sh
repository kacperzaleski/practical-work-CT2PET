#!/usr/bin/env bash
# Sample all 8 models (+ 2 posterior-mean anchors) on the shared 12-patient test manifest and
# dump [0,1] pred/gt .npy under results/eval/<key>/{pred,gt}, the format compare_models.py reads.
# Uniform checkpoint policy: each model's `last` checkpoint (fair, no metric cherry-picking).
# The PMRF flows keep the FROZEN Stage-1 they were trained on (a component, not a model checkpoint).
# Sequential; cheap models first, CPDM-pixel (slowest) last. Skips a model whose output already
# looks complete, so a relaunch resumes.
#
# Launch (suspend/lid inhibited):
#   setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --who=eval \
#       --why="CT2PET 2x2x2 eval sampling" bash scripts/run_eval_2x2x2.sh \
#       < /dev/null > logs/run_eval_2x2x2.log 2>&1 &
set -u
cd /home/kacperzaleski/Projects/practical-work-CT2PET
PY=.venv/bin/python
MAN=config/test_manifest_fb64.txt
E=results/eval
NW=2
mkdir -p "$E"

have () { [ -e "$E/$1/pred" ] && [ "$(ls "$E/$1/pred" 2>/dev/null | wc -l)" -ge 250 ]; }

run_pmrf () {  # key, sample_pmrf.py args...
  local key="$1"; shift
  if have "$key"; then echo "[$key] already done, skip ($(date))"; return; fi
  echo "==================== $key START ($(date)) ===================="
  $PY sampling_eval/sample_pmrf.py "$@" --num-steps 200 --num-workers $NW \
      --names-file "$MAN" --save-npy "$E/$key" > "logs/eval_$key.log" 2>&1
  echo "[$key] exit=$? ($(date))"
}

run_cd () {  # key, config, ckpt
  local key="$1" cfg="$2" ckpt="$3"
  if have "$key"; then echo "[$key] already done, skip ($(date))"; return; fi
  echo "==================== $key START ($(date)) ===================="
  $PY sampling_eval/sample_concat_diffusion.py --config "$cfg" --ckpt "$ckpt" \
      --num-steps 200 --num-workers $NW --names-file "$MAN" --save-npy "$E/$key" \
      > "logs/eval_$key.log" 2>&1
  echo "[$key] exit=$? ($(date))"
}

run_cpdm () {  # key, base-config, model_name, resume_ckpt
  local key="$1" base="$2" mname="$3" ckpt="$4"
  if have "$key"; then echo "[$key] already done, skip ($(date))"; return; fi
  # focal-map gotcha: --sample_to_eval reads attention maps from attention_map_val_path with the
  # TEST slice names, so point that at test/AttentionMaps_focal for sampling (copy config, no mutate).
  local scfg="${base%.yaml}-SAMPLE.yaml"
  sed 's#val/AttentionMaps_focal#test/AttentionMaps_focal#' "$base" > "$scfg"
  echo "==================== $key START ($(date)) ===================="
  $PY main.py -c "$scfg" --sample_to_eval --gpu_ids -1 --resume_model "$ckpt" \
      > "logs/eval_$key.log" 2>&1
  echo "[$key] sample exit=$? ($(date))"
  local sdir="$(pwd)/results/CT2PET_autoPET_fullbody/$mname/sample_to_eval"
  mkdir -p "$E/$key"
  ln -sfn "$sdir/200" "$E/$key/pred"
  ln -sfn "$sdir/ground_truth" "$E/$key/gt"
}

# ---- anchors (posterior mean) ----
run_pmrf pm_pix  --model pm   --config config/PMRF-autoPET.yaml        --pm-ckpt checkpoints/PMRF_stage1/last.ckpt
run_pmrf pm_lat  --model pm   --config config/PMRF-autoPET-latent.yaml --pm-ckpt checkpoints/PMRF_stage1_latent/last.ckpt
# ---- flows ----
run_pmrf cflow_pix --model cond --config config/PMRF-autoPET.yaml        --flow-ckpt checkpoints/PMRF_cond/last.ckpt
run_pmrf cflow_lat --model cond --config config/PMRF-autoPET-latent.yaml --flow-ckpt checkpoints/PMRF_cond_latent/last.ckpt
run_pmrf pmrf_pix  --model pmrf --config config/PMRF-autoPET.yaml        --pm-ckpt checkpoints/PMRF_stage1/last.ckpt              --flow-ckpt checkpoints/PMRF_pmrf/last.ckpt
run_pmrf pmrf_lat  --model pmrf --config config/PMRF-autoPET-latent.yaml --pm-ckpt "checkpoints/PMRF_stage1_latent/pm-epoch=05.ckpt" --flow-ckpt checkpoints/PMRF_pmrf_latent/last.ckpt
# ---- concat diffusion ----
run_cd concatdiff_lat config/ConcatDiff-autoPET-fb64-ganvq.yaml checkpoints/ConcatDiff_ganvq/last.ckpt
run_cd concatdiff_pix config/ConcatDiff-autoPET-fb64-pixel.yaml checkpoints/ConcatDiff_pixel/last.ckpt
# ---- CPDM (bridge + focal attention) — slowest, last ----
run_cpdm cpdm_lat config/CPDM-autoPET-fb64-ganvq-focal.yaml       CPDM_ganvq_focal       results/CT2PET_autoPET_fullbody/CPDM_ganvq_focal/checkpoint/last_model.pth
run_cpdm cpdm_pix config/CPDM-autoPET-fb64-focal-pixel.yaml CPDM_pixel_focal results/CT2PET_autoPET_fullbody/CPDM_pixel_focal/checkpoint/last_model.pth

echo "==================== EVAL SAMPLING DONE ($(date)) ===================="
