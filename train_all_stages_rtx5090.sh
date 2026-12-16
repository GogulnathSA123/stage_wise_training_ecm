#!/usr/bin/env bash
# Sequential Stage-Wise Training (Stages 0..5) Optimized for NVIDIA RTX 5090 (32 GB GDDR7)
set -euo pipefail

DATA_DIR="${DATA_DIR:-/mnt/B01819AF18197596/ecm2027_sim_data/Roco_ChamberTask}"
STAGE_CACHE_DIR="${STAGE_CACHE_DIR:-/mnt/B01819AF18197596/classifier_complete_model_ecm/stage_latent_cache}"
SAVE_DIR="${SAVE_DIR:-./checkpoints}"
INIT_CKPT="${INIT_CKPT:-}"

EXTRA_ARGS=()
if [[ -n "${INIT_CKPT}" ]]; then
  EXTRA_ARGS+=(--init-checkpoint "${INIT_CKPT}")
fi

for STAGE_ID in 0 1 2 3 4 5; do
  echo "=================================================================="
  echo "[RTX 5090] Starting Stage ${STAGE_ID} training (pool_grid=12, batch=64x2=128)"
  echo "=================================================================="
  python train_stage.py \
    --stage-id "${STAGE_ID}" \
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
    "${EXTRA_ARGS[@]}"
done
