# Stage-Wise Training (`FusedStageRoboMambaACTPolicy` — NVIDIA RTX 5090 Edition)

Self-contained training package for **ECM2027 ChamberServiceTask** stage-wise policy training (`Stage 0`–`Stage 5` individually or all stages combined), tuned specifically for the **NVIDIA GeForce RTX 5090 (32 GB GDDR7, Blackwell `sm_120`)**:

- **Dense Visual Token Grid (`pool_grid=12`)**: Frozen `dinov2_vitl14` pooled to `12×12` per camera (`3 × 144 = 432` spatial visual tokens + robot state + stage bridge = **434 tokens** into 8-layer `RoboMambaSequenceEncoder` + 4-layer `ACTActionDecoder`)
- **Blackwell RTX 5090 Hardware Acceleration**: Native `bfloat16` + `TF32` Tensor Cores, Flash/MemEfficient SDPA, `channels_last` vision patch extraction, single-kernel `fused=True` decoupled AdamW, and chunked parallel `SelectiveScanFn` with analytical reverse-time adjoint scan + Mamba layer checkpointing (cuts activation VRAM by >16× so `batch_size=64` fits in ~16–19 GB of 32 GB VRAM)
- **RTX 5090 Tuned Hyperparameters**: `batch_size=64`, `grad_accum_steps=2` (**effective batch = 128**), `val_batch_size=128`, `learning_rate=3.0e-4` ($\sqrt{2}$-scaled cosine schedule with `1250` warmup steps), `sample_stride=1` (full frame density), `num_workers=8`, `prefetch_factor=4`, 32 MB HDF5 chunk caching
- **Loss & Logging**: EEF-weighted + sign-invariant quaternion L1 loss + CVAE KL, single-pass `RandomResizedCrop` + `ColorJitter` + `joint_pos` noise, W&B + CSV/JSONL metrics, plateau early stopping (`patience=8`), and safe `Ctrl+C` checkpointing
- **100% Drop-In Inference Compatibility**: Includes `gripper` config metadata and exact `model_state_dict` keys expected by `infer_fused.py` and `isaac_sim_policy.py`

## 1. Setup on NVIDIA RTX 5090 (CUDA 12.8+ / Blackwell `sm_120`)
```bash
pip install --index-url https://download.pytorch.org/whl/cu128 "torch>=2.6.0" "torchvision>=0.21.0"
pip install -r requirements.txt
wandb login
```

Copy your dataset (`Roco_ChamberTask/`) and precomputed `stage_latent_cache/` to the RTX 5090 machine. `dataset_hdf5.py` automatically remaps paths inside `manifest.json` using `--data-dir` and `--stage-cache-dir`.

## 2. RTX 5090 Stage-Wise Training Commands

### Train a specific stage (e.g., Stage 1) — uses RTX 5090 defaults from `config.yaml`
```bash
python train_stage.py \
  --stage-id 1 \
  --data-dir /path/to/Roco_ChamberTask \
  --stage-cache-dir /path/to/stage_latent_cache \
  --pool-grid 12 \
  --batch-size 64 \
  --val-batch-size 128 \
  --grad-accum 2 \
  --lr 3e-4 \
  --max-steps 25000 \
  --warmup-steps 1250 \
  --sample-stride 1 \
  --num-workers 8 \
  --save-every 500
```

### Train all 6 stages sequentially (`Stage 0` -> `Stage 5`)
```bash
chmod +x train_all_stages_rtx5090.sh
DATA_DIR=/path/to/Roco_ChamberTask \
STAGE_CACHE_DIR=/path/to/stage_latent_cache \
./train_all_stages_rtx5090.sh
```

### Optional: Warm-start from an existing checkpoint (weight shapes are agnostic to `pool_grid`)
```bash
python train_stage.py \
  --stage-id 1 \
  --data-dir /path/to/Roco_ChamberTask \
  --stage-cache-dir /path/to/stage_latent_cache \
  --init-checkpoint /path/to/best_fused_policy.pt \
  --pool-grid 12 \
  --batch-size 64 \
  --grad-accum 2 \
  --lr 1.5e-4 \
  --max-steps 15000
```

### Train all stages combined (`--stage-id -1`)
```bash
python train_stage.py \
  --stage-id -1 \
  --data-dir /path/to/Roco_ChamberTask \
  --stage-cache-dir /path/to/stage_latent_cache \
  --pool-grid 12 \
  --batch-size 64 \
  --val-batch-size 128 \
  --grad-accum 2 \
  --lr 3e-4 \
  --max-steps 100000 \
  --warmup-steps 2500 \
  --sample-stride 1 \
  --num-workers 8
```
