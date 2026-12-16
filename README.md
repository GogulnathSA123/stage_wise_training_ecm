# Stage-Wise Training (`FusedStageRoboMambaACTPolicy`)

Self-contained training package for **ECM2027 ChamberServiceTask** stage-wise policy training (`Stage 0`–`Stage 5` individually or all stages combined), using:
- Frozen `dinov2_vitl14` (`pool_grid=8` or `12`)
- `StageFusionBridge` + 8-layer `RoboMambaSequenceEncoder` + 4-layer `ACTActionDecoder`
- EEF-weighted + sign-invariant quaternion L1 loss + CVAE KL
- Live image augmentations (`RandomResizedCrop` + `ColorJitter`) + `joint_pos` state noise
- Automatic `wandb` + CSV/JSONL logging, plateau early stopping, and `Ctrl+C` checkpoint saving

## 1. Setup on the Higher-GPU PC
```bash
pip install -r requirements.txt
wandb login
```

Copy your dataset (`Roco_ChamberTask/`) and precomputed `stage_latent_cache/` to the new PC. `dataset_hdf5.py` automatically remaps paths inside `manifest.json` using `--data-dir` and `--stage-cache-dir`.

## 2. Stage-Wise Training Commands

### Train a specific stage (e.g., Stage 1) on a 24GB–80GB GPU
```bash
python train_stage.py \
  --stage-id 1 \
  --data-dir /path/to/Roco_ChamberTask \
  --stage-cache-dir /path/to/stage_latent_cache \
  --pool-grid 12 \
  --batch-size 32 \
  --grad-accum 2 \
  --max-steps 20000 \
  --save-every 500
```

### Optional: Warm-start from an existing checkpoint
```bash
python train_stage.py \
  --stage-id 1 \
  --data-dir /path/to/Roco_ChamberTask \
  --stage-cache-dir /path/to/stage_latent_cache \
  --init-checkpoint /path/to/best_fused_policy.pt \
  --pool-grid 8 \
  --batch-size 32 \
  --grad-accum 2 \
  --max-steps 15000
```

### Train all stages (`--stage-id -1`)
```bash
python train_stage.py \
  --stage-id -1 \
  --data-dir /path/to/Roco_ChamberTask \
  --stage-cache-dir /path/to/stage_latent_cache \
  --pool-grid 12 \
  --batch-size 32 \
  --grad-accum 2 \
  --max-steps 100000
```
