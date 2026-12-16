#!/usr/bin/env bash
# One-Go Sequential Stage-Wise Training (Stages 0 -> 5) Optimized for NVIDIA RTX 5090 (32 GB GDDR7)
set -euo pipefail

DATA_DIR="${DATA_DIR:-/mnt/B01819AF18197596/ecm2027_sim_data/Roco_ChamberTask}"
STAGE_CACHE_DIR="${STAGE_CACHE_DIR:-/mnt/B01819AF18197596/classifier_complete_model_ecm/stage_latent_cache}"
SAVE_DIR="${SAVE_DIR:-./checkpoints}"

exec python train_stage.py \
  --stages 0,1,2,3,4,5 \
  --data-dir "${DATA_DIR}" \
  --stage-cache-dir "${STAGE_CACHE_DIR}" \
  --save-dir "${SAVE_DIR}" \
  --pool-grid 12 \
  --batch-size 64 \
  --val-batch-size 128 \
  --grad-accum 2 \
  --lr 3e-4 \
  --max-steps 25000 \
  --warmup-steps 1250 \
  --sample-stride 1 \
  --num-workers 8 \
  --save-every 500 \
  "$@"
