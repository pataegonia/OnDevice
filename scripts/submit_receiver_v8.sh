#!/usr/bin/env bash
# 8-view receiver fine-tuning of C50k, its evaluation, and the untrained control (2026-12-17).
# Run on the login node from the repo root:  bash scripts/submit_receiver_v8.sh
#   ctrl  : release/C50k_lmbda<L> evaluated with NV context views, no training      1 GPU, now
#   train : the codec and the Gaussian head after it (to_gaussians, to_disparity) at NV views;
#           the sender (backbone, cost volume, refine U-Net) stays frozen. Flat lr LR after 50
#           warm-up steps, effective batch ~64, stopped by the TRAIN_HOURS time limit (its
#           step count at 8 views is not known in advance), a checkpoint every CKPT_EVERY steps
#                                                                                  TRAIN_GPUS GPUs, now
#   eval  : the newest checkpoint of train, NV context views                       1 GPU, after train
# Default: 1 + 3 GPUs now, then 1, so never more than 4 at once.
# The eval index (python scripts/make_eval_index_nctx.py 8) keeps each scene's 2 context frames
# and targets and adds 6 context frames in between that are not targets.
# Knobs: LMBDA (0.597), NV (8), TRAIN_GPUS (3), TRAIN_HOURS (7), LR (0.00002), CKPT_EVERY (25; ~300 MB each),
# BATCH_PER_GPU (1), TAG (run-name suffix for another attempt).
set -euo pipefail
LMBDA="${LMBDA:-0.597}"
NV="${NV:-8}"
TRAIN_GPUS="${TRAIN_GPUS:-3}"
TRAIN_HOURS="${TRAIN_HOURS:-7}"
LR="${LR:-0.00002}"
CKPT_EVERY="${CKPT_EVERY:-25}"
BATCH_PER_GPU="${BATCH_PER_GPU:-1}"
TAG="${TAG:-}"
CKPT="release/C50k_lmbda${LMBDA}_step50000.ckpt"
INDEX="assets/evaluation_index_re10k_nctx${NV}.json"
RUN="RXv${NV}_lmbda${LMBDA}${TAG}"

# Preflight: the server copy must hold the new code. An old sampler would quietly hand the
# model 2 views, and an old encoder would ignore codec_train_receiver.
[[ -f scripts/train_codec.slurm ]] || { echo "run from the repo root" >&2; exit 1; }
[[ -f "$CKPT" ]] || { echo "missing $CKPT" >&2; exit 1; }
[[ -f "$INDEX" ]] || { echo "missing $INDEX (upload it, or: python scripts/make_eval_index_nctx.py $NV)" >&2; exit 1; }
grep -q "n_context != 2" src/dataset/view_sampler/view_sampler_bounded.py \
  || { echo "upload the new src/dataset/view_sampler/view_sampler_bounded.py first" >&2; exit 1; }
for f in src/model/encoder/encoder_costvolume.py config/model/encoder/costvolume.yaml; do
  grep -q "codec_train_receiver" "$f" || { echo "upload the new $f first" >&2; exit 1; }
done
grep -q "self.num_context_views" src/model/encoder/encoder_costvolume.py \
  || { echo "upload the new src/model/encoder/encoder_costvolume.py first" >&2; exit 1; }
grep -q "newest checkpoint" scripts/eval_codec.slurm \
  || { echo "upload the new scripts/eval_codec.slurm first" >&2; exit 1; }
[[ -e "outputs/codec/${RUN}" ]] && { echo "outputs/codec/${RUN} exists; give TAG=..." >&2; exit 1; }
mkdir -p logs/slurm   # sbatch opens the -o file before the job script runs

VIEWS=("dataset.view_sampler.num_context_views=${NV}")
EVAL=(model.encoder.codec_igdn_max_gain=10.0 "dataset.view_sampler.index_path=${INDEX}" "${VIEWS[@]}"
      test.save_image=false)

ctrl=$(env CODEC_CUT=post_unet_skip CKPT="$CKPT" RUN_NAME="v${NV}_C50k_lmbda${LMBDA}_untrained${TAG}" \
       sbatch --parsable -J rx-ctrl scripts/eval_codec.slurm "${EVAL[@]}" | cut -d';' -f1)
echo "ctrl : job ${ctrl}, log logs/slurm/slurm-mvsplat-codec-eval-${ctrl}.out"

train=$(env LMBDA="$LMBDA" CODEC_CUT=post_unet_skip MAX_STEPS=1000000 WARM_UP=0 CKPT_EVERY="$CKPT_EVERY" \
        BATCH_PER_GPU="$BATCH_PER_GPU" RUN_NAME="$RUN" CKPT="$CKPT" \
        sbatch --parsable --gres="gpu:normal:${TRAIN_GPUS}" --ntasks-per-node="${TRAIN_GPUS}" \
        -t "$(printf '%02d:00:00' "$TRAIN_HOURS")" -J rx-train scripts/train_codec.slurm \
        model.encoder.codec_igdn_max_gain=10.0 optimizer.cosine_lr=false optimizer.warm_up_steps=50 \
        "optimizer.lr=${LR}" model.encoder.codec_train_receiver=true "${VIEWS[@]}" | cut -d';' -f1)
echo "train: job ${train}, log logs/slurm/slurm-mvsplat-codec-train-${train}.out"
echo "  check the log for 'codec_train_receiver: ... trainable' and 'context = [[...8 indices...]]'"
echo "  it ends at its ${TRAIN_HOURS} h limit (state TIMEOUT is expected); checkpoints: outputs/codec/${RUN}/checkpoints"

ev=$(env CODEC_CUT=post_unet_skip CKPT="outputs/codec/${RUN}/checkpoints" RUN_NAME="v${NV}_${RUN}" \
     sbatch --parsable --dependency="afterany:${train}" -J rx-eval scripts/eval_codec.slurm "${EVAL[@]}" \
     | cut -d';' -f1)
echo "eval : job ${ev} (after ${train}), log logs/slurm/slurm-mvsplat-codec-eval-${ev}.out"
echo "scores: outputs/test/v${NV}_C50k_lmbda${LMBDA}_untrained${TAG}/ and outputs/test/v${NV}_${RUN}/"
