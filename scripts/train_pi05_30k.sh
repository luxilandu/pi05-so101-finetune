#!/usr/bin/env bash
# Fine-tune pi0.5 on a LeRobot v3.0 SO-101 dataset on a single 24 GB GPU.
#
# Usage:
#   conda activate lerobot_pi05_v07
#   DATASET_ROOT=/path/to/put_tissue_into_bowl \
#   OUTPUT_DIR=/path/to/outputs/pi05_tissue \
#   STEPS=30000 BATCH_SIZE=4 \
#   bash scripts/train_pi05_30k.sh
#
# The output directory MUST NOT exist: LeRobot refuses to overwrite a fresh run
# unless --resume=true is used.
set -euo pipefail

: "${DATASET_ROOT:?set DATASET_ROOT to the dataset dir containing meta/, data/, videos/}"
: "${OUTPUT_DIR:?set OUTPUT_DIR to a non-existing output directory}"

STEPS="${STEPS:-30000}"
BATCH_SIZE="${BATCH_SIZE:-4}"
SAVE_FREQ="${SAVE_FREQ:-5000}"
JOB_NAME="${JOB_NAME:-pi05_tissue}"
TRACKIO_ENABLE="${TRACKIO_ENABLE:-false}"
TRACKIO_PROJECT="${TRACKIO_PROJECT:-pi05_tissue}"
TRACKIO_RUN_NAME="${TRACKIO_RUN_NAME:-pi05_tissue_run}"

if [ -e "$OUTPUT_DIR" ]; then
  echo "ERROR: OUTPUT_DIR already exists: $OUTPUT_DIR" >&2
  echo "Remove it or choose a different directory (a fresh run must not pre-create it)." >&2
  exit 1
fi

mkdir -p "$(dirname "$OUTPUT_DIR")"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

lerobot-train \
  --dataset.repo_id=local/put_tissue_into_bowl \
  --dataset.root="$DATASET_ROOT" \
  --dataset.video_backend=torchcodec \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --policy.empty_cameras=1 \
  --policy.train_expert_only=true \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir="$OUTPUT_DIR" \
  --job_name="$JOB_NAME" \
  --batch_size="$BATCH_SIZE" --num_workers=4 --steps="$STEPS" \
  --save_freq="$SAVE_FREQ" --log_freq=50 --seed=1000 \
  --trackio.enable="$TRACKIO_ENABLE" \
  --trackio.project="$TRACKIO_PROJECT" \
  --trackio.run_name="$TRACKIO_RUN_NAME" \
  2>&1 | tee -a "$(dirname "$OUTPUT_DIR")/train.log"
