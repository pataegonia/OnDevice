#!/usr/bin/env bash
# Prefix-aware end-to-end fine-tuning of a C50k model, with its control (2026-11-18).
# Run on the login node from the repo root:  bash scripts/submit_e2e_prefix.sh
#   E2Eprefix_lmbda<L> : model.encoder.codec_prefix_train=true (random PLONQ prefixes, 30% full)
#   E2Efull_lmbda<L>   : identical except full stream only, i.e. the same extra training
# Both load release/C50k_lmbda<L>_step50000.ckpt as weights (fresh Adam) and train every
# parameter (MVSplat + codec) for MAX_STEPS steps at effective batch 64 on GPUS GPUs each.
# Knobs: LMBDA (0.597), MAX_STEPS (10000), GPUS (2), LR (0.00002, OneCycle cosine), TAG (run-name
# suffix for another attempt). Every override is written out below, because the last C50k
# segment once ran without its lr flags (an empty shell variable) and nothing complained.
set -euo pipefail
LMBDA="${LMBDA:-0.597}"
MAX_STEPS="${MAX_STEPS:-10000}"
GPUS="${GPUS:-2}"
LR="${LR:-0.00002}"
TAG="${TAG:-}"
CKPT="release/C50k_lmbda${LMBDA}_step50000.ckpt"

# Preflight: the server copy must hold the new code, or the prefix run would silently be a
# second control (the flag leaves no trace in a checkpoint).
[[ -f scripts/train_codec.slurm ]] || { echo "run from the repo root" >&2; exit 1; }
[[ -f "$CKPT" ]] || { echo "missing $CKPT" >&2; exit 1; }
for f in src/model/encoder/compression/plonq.py src/model/encoder/compression/compressor.py \
         src/model/encoder/encoder_costvolume.py config/model/encoder/costvolume.yaml; do
  grep -q "prefix_train\|PREFIX_POINTS" "$f" 2>/dev/null || { echo "upload the new $f first" >&2; exit 1; }
done
mkdir -p logs/slurm   # sbatch opens the -o file before the job script runs

COMMON=(model.encoder.codec_igdn_max_gain=10.0 optimizer.cosine_lr=true "optimizer.lr=${LR}")
ENVS=(LMBDA="$LMBDA" CODEC_CUT=post_unet_skip MAX_STEPS="$MAX_STEPS" WARM_UP=0 CKPT_EVERY=2000)
SB=(--parsable --gres="gpu:normal:${GPUS}" --ntasks-per-node="${GPUS}")
for MODE in prefix full; do
  RUN="E2E${MODE}_lmbda${LMBDA}${TAG}"
  [[ -e "outputs/codec/${RUN}" ]] && { echo "outputs/codec/${RUN} exists; give TAG=..." >&2; exit 1; }
  FLAG="model.encoder.codec_prefix_train=$([[ $MODE == prefix ]] && echo true || echo false)"
  id=$(env "${ENVS[@]}" RUN_NAME="$RUN" CKPT="$CKPT" \
       sbatch "${SB[@]}" -J "e2e-${MODE}" scripts/train_codec.slurm "${COMMON[@]}" "$FLAG" | cut -d';' -f1)
  echo "${RUN}: job ${id}, log logs/slurm/slurm-mvsplat-codec-train-${id}.out"
  echo "  resume after the 6-day limit (new RUN_NAME, last checkpoint of this run):"
  echo "    env ${ENVS[*]} RESUME=true RUN_NAME=${RUN}_r2 CKPT=outputs/codec/${RUN}/checkpoints/<last>.ckpt" \
       "sbatch ${SB[*]:1} -J e2e-${MODE} scripts/train_codec.slurm ${COMMON[*]} ${FLAG}"
done
