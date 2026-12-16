# Stage-Wise Training (`FusedStageRoboMambaACTPolicy` — NVIDIA RTX 5090 Edition)

Self-contained **one-go sequential** training package for **ECM2027 ChamberServiceTask** (`Stage 0 → Stage 1 → Stage 2 → Stage 3 → Stage 4 → Stage 5`), tuned specifically for the **NVIDIA GeForce RTX 5090 (32 GB GDDR7, Blackwell `sm_120`)**:

- **Complete Sequential Training in One Go**: Running `python train_stage.py` automatically trains all 6 stages (`0 → 1 → 2 → 3 → 4 → 5`) sequentially in a single process — sharing the frozen `dinov2_vitl14` backbone, preloaded stage latents, and dataset normalization stats in memory across all stages, tearing down DataLoader workers cleanly between stages, and writing `checkpoints/sequential_training_summary.json`
- **Dense Visual Token Grid (`pool_grid=12`)**: Frozen `dinov2_vitl14` pooled to `12×12` per camera (`3 × 144 = 432` spatial visual tokens + robot state + stage bridge = **434 tokens** into 8-layer `RoboMambaSequenceEncoder` + 4-layer `ACTActionDecoder`)
- **Blackwell RTX 5090 Hardware Acceleration**: Native `bfloat16` + `TF32` Tensor Cores, Flash/MemEfficient SDPA, `channels_last` vision patch extraction, single-kernel `fused=True` decoupled AdamW, and chunked parallel `SelectiveScanFn` with analytical reverse-time adjoint scan + Mamba layer checkpointing (cuts activation VRAM by >16× so `batch_size=64` fits in ~16–19 GB of 32 GB VRAM)
- **RTX 5090 Tuned Hyperparameters**: `batch_size=64`, `grad_accum_steps=2` (**effective batch = 128**), `val_batch_size=128`, `learning_rate=3.0e-4` ($\sqrt{2}$-scaled cosine schedule with `1250` warmup steps per stage), `sample_stride=1` (full frame density), `num_workers=8`, `prefetch_factor=4`, 32 MB HDF5 chunk caching
- **100% Drop-In Inference Compatibility**: Includes `gripper` config metadata and exact `model_state_dict` keys expected by `infer_fused.py` and `isaac_sim_policy.py`

## 1. Setup on NVIDIA RTX 5090 (CUDA 12.8+ / Blackwell `sm_120`)
```bash
pip install --index-url https://download.pytorch.org/whl/cu128 "torch>=2.6.0" "torchvision>=0.21.0"
pip install -r requirements.txt
wandb login
```

Copy your dataset (`Roco_ChamberTask/`) and precomputed `stage_latent_cache/` to the RTX 5090 machine. `dataset_hdf5.py` automatically remaps paths inside `manifest.json` using `--data-dir` and `--stage-cache-dir`.

## 2. Run All 6 Stages Sequentially in One Go (`Stage 0` → `Stage 5`)

By default, `train_stage.py` runs `stages: [0, 1, 2, 3, 4, 5]` back-to-back in a single command and produces:
- `checkpoints/stage0/best_stage0_policy.pt` … `checkpoints/stage5/best_stage5_policy.pt`
- `checkpoints/sequential_training_summary.json`

```bash
python train_stage.py \
  --data-dir /path/to/Roco_ChamberTask \
  --stage-cache-dir /path/to/stage_latent_cache
```

Or via the launcher script:
```bash
DATA_DIR=/path/to/Roco_ChamberTask \
STAGE_CACHE_DIR=/path/to/stage_latent_cache \
./train_all_stages_rtx5090.sh
```

### Useful Sequential Options
- **Resume an interrupted sequential run** (skips stages that already saved `best_stageX_policy.pt`):
  ```bash
  python train_stage.py \
    --data-dir /path/to/Roco_ChamberTask \
    --stage-cache-dir /path/to/stage_latent_cache \
    --resume
  ```
- **Chained warm-start across stages** (initializes Stage `k` from `best_stage{k-1}_policy.pt`):
  ```bash
  python train_stage.py \
    --data-dir /path/to/Roco_ChamberTask \
    --stage-cache-dir /path/to/stage_latent_cache \
    --chain-warm-start
  ```
- **Custom stage subset** (e.g., Stages `2,3,4,5` in one go):
  ```bash
  python train_stage.py \
    --stages 2,3,4,5 \
    --data-dir /path/to/Roco_ChamberTask \
    --stage-cache-dir /path/to/stage_latent_cache
  ```
- **Single stage or all stages combined (`-1`)**:
  ```bash
  python train_stage.py --stage-id 1 --data-dir /path/to/Roco_ChamberTask --stage-cache-dir /path/to/stage_latent_cache
  python train_stage.py --stage-id -1 --max-steps 100000 --warmup-steps 2500 --data-dir /path/to/Roco_ChamberTask --stage-cache-dir /path/to/stage_latent_cache
  ```
