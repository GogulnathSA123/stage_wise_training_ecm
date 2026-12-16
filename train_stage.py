"""One-Go Sequential Stage-Wise Policy Training (Stage 0 -> Stage 5) Optimized for NVIDIA RTX 5090 (32 GB)."""

from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

try:
    import wandb  # type: ignore[import-not-found]
except ImportError:
    wandb = None

from dataset_hdf5 import (
    StageFilteredHDF5Dataset,
    compute_norm_stats,
    preload_episode_latents,
    remap_manifest_entries,
)
from fused_policy import FusedStageRoboMambaACTPolicy
from stage_classifier.label_stages import ECM2027_STAGE_NAMES


def _stage_label(stage_id: int) -> str:
    if 0 <= stage_id < len(ECM2027_STAGE_NAMES):
        return ECM2027_STAGE_NAMES[stage_id]
    if stage_id < 0:
        return "All Stages Combined"
    return f"Stage {stage_id}"


def _parse_stage_schedule(
    stage_id_arg: Optional[int],
    stages_arg: Optional[str],
    tcfg: Dict[str, Any],
    num_stages: int,
) -> List[int]:
    """Resolve sequential stage schedule. Defaults to [0, 1, 2, 3, 4, 5] in one go."""
    if stage_id_arg is not None:
        return [int(stage_id_arg)]
    if stages_arg is not None:
        parsed = [int(tok.strip()) for tok in stages_arg.split(",") if tok.strip() != ""]
        if not parsed:
            raise ValueError("--stages cannot be empty")
        return parsed
    cfg_stages = tcfg.get("stages")
    if isinstance(cfg_stages, list) and len(cfg_stages) > 0:
        return [int(s) for s in cfg_stages]
    return list(range(num_stages))


def _configure_rtx5090_backends(device: torch.device, tcfg: Dict[str, Any]) -> torch.dtype:
    """Configure Blackwell (sm_120) Tensor Cores: BF16, TF32 matmul/cuDNN, Flash SDPA, cuDNN benchmark."""
    if device.type != "cuda":
        return torch.float32

    use_tf32 = bool(tcfg.get("tf32", True))
    torch.backends.cuda.matmul.allow_tf32 = use_tf32
    torch.backends.cudnn.allow_tf32 = use_tf32
    if use_tf32:
        torch.set_float32_matmul_precision("high")

    torch.backends.cudnn.benchmark = bool(tcfg.get("cudnn_benchmark", True))

    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(True)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    req_prec = str(tcfg.get("precision", "bfloat16")).lower()
    if req_prec in ("bfloat16", "bf16") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if req_prec in ("float16", "fp16"):
        return torch.float16
    return torch.float32


def _safe_gpu_util(device: torch.device) -> float:
    if device.type != "cuda" or not hasattr(torch.cuda, "utilization"):
        return 0.0
    try:
        return float(torch.cuda.utilization(device))
    except Exception:
        return 0.0


def _build_adamw_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    betas: Tuple[float, float],
    use_fused: bool,
    device: torch.device,
) -> torch.optim.AdamW:
    """Build decoupled AdamW excluding 1D norms/biases and Mamba SSM state parameters (A_log, D) from decay."""
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim < 2
            or name.endswith(".bias")
            or name.endswith(".A_log")
            or name.endswith(".D")
            or "norm" in name.lower()
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    if use_fused and device.type == "cuda":
        try:
            return torch.optim.AdamW(param_groups, lr=lr, betas=betas, fused=True)
        except Exception:
            pass
    return torch.optim.AdamW(param_groups, lr=lr, betas=betas)


def _unwrap_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    raw_model = getattr(model, "_orig_mod", model)
    return raw_model.state_dict()


def compute_act_cvae_loss(
    pred_actions_norm: torch.Tensor,
    target_actions_norm: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    kl_weight: float = 10.0,
    action_mean: Optional[torch.Tensor] = None,
    action_std: Optional[torch.Tensor] = None,
    eef_weight: float = 2.5,
    grip_weight: float = 2.0,
    return_tensors: bool = False,
) -> tuple[torch.Tensor, Dict[str, Any]]:
    l1_xyz = 0.5 * (
        F.l1_loss(pred_actions_norm[..., 0:3], target_actions_norm[..., 0:3])
        + F.l1_loss(pred_actions_norm[..., 7:10], target_actions_norm[..., 7:10])
    )
    l1_grip = F.l1_loss(pred_actions_norm[..., 14:16], target_actions_norm[..., 14:16])
    l1_base = F.l1_loss(pred_actions_norm[..., 16:20], target_actions_norm[..., 16:20])

    if action_mean is not None and action_std is not None:
        std_c = torch.clamp(action_std, min=1e-5)
        pred_raw = pred_actions_norm * std_c + action_mean
        tgt_raw = target_actions_norm * std_c + action_mean
        ql = torch.minimum(
            (pred_raw[..., 3:7] - tgt_raw[..., 3:7]).abs().mean(dim=-1),
            (pred_raw[..., 3:7] + tgt_raw[..., 3:7]).abs().mean(dim=-1),
        ).mean()
        qr = torch.minimum(
            (pred_raw[..., 10:14] - tgt_raw[..., 10:14]).abs().mean(dim=-1),
            (pred_raw[..., 10:14] + tgt_raw[..., 10:14]).abs().mean(dim=-1),
        ).mean()
        l1_quat = 0.5 * (ql + qr)
    else:
        l1_quat = 0.5 * (
            F.l1_loss(pred_actions_norm[..., 3:7], target_actions_norm[..., 3:7])
            + F.l1_loss(pred_actions_norm[..., 10:14], target_actions_norm[..., 10:14])
        )

    l1_loss = (eef_weight * (l1_xyz + l1_quat) + grip_weight * l1_grip + l1_base) / (
        2.0 * eef_weight + grip_weight + 1.0
    )
    mu_f, lv_f = mu.float(), logvar.float()
    kl_loss = torch.clamp(-0.5 * torch.sum(1.0 + lv_f - mu_f.pow(2) - lv_f.exp(), dim=-1).mean(), min=0.0)
    total = l1_loss + kl_weight * kl_loss

    if return_tensors:
        packed = torch.stack(
            [
                total.detach(),
                l1_loss.detach(),
                kl_loss.detach(),
                l1_xyz.detach(),
                l1_quat.detach(),
                l1_grip.detach(),
                l1_base.detach(),
            ]
        ).float()
        return total, {"packed": packed}

    return total, {
        "total": float(total.item()),
        "l1": float(l1_loss.item()),
        "kl": float(kl_loss.item()),
        "l1_xyz": float(l1_xyz.item()),
        "l1_quat": float(l1_quat.item()),
        "l1_grip": float(l1_grip.item()),
        "l1_base": float(l1_base.item()),
    }


def make_lr_lambda(warmup_steps: int, total_steps: int, min_ratio: float = 1e-6 / 3e-4):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return lr_lambda


def _count_stage_frames(
    entries: List[Dict[str, Any]],
    latents: List[Dict[str, torch.Tensor]],
    sample_stride: int,
    stage_id: int,
) -> int:
    total = 0
    stride = max(1, sample_stride)
    for ep_idx, ep in enumerate(entries):
        t_len = int(ep["num_frames"])
        if stage_id < 0:
            total += len(range(0, t_len, stride))
        else:
            preds = latents[ep_idx]["stage_probs"][0:t_len:stride].argmax(dim=-1)
            total += int((preds == stage_id).sum().item())
    return total


def train_single_stage(
    *,
    stage_id: int,
    stage_idx: int,
    total_stages: int,
    cfg: Dict[str, Any],
    train_entries: List[Dict[str, Any]],
    val_entries: List[Dict[str, Any]],
    train_latents: List[Dict[str, torch.Tensor]],
    val_latents: List[Dict[str, torch.Tensor]],
    norm_stats: Dict[str, torch.Tensor],
    shared_dinov2: Optional[nn.Module],
    shared_dino_cpu_state: Optional[Dict[str, torch.Tensor]],
    base_save_dir: Path,
    init_checkpoint: Optional[str],
    device: torch.device,
    amp_dtype: torch.dtype,
    args: argparse.Namespace,
    session_group: str,
) -> Tuple[Dict[str, Any], bool]:
    """Train one stage completely and return (stage_summary_dict, was_interrupted)."""
    data_cfg = cfg["dataset"]
    mcfg = cfg["model"]
    tcfg = cfg["training"]

    pool_grid = int(mcfg["pool_grid"])
    batch_size = int(tcfg["batch_size"])
    val_batch_size = int(tcfg["val_batch_size"])
    grad_accum = int(tcfg["grad_accum_steps"])
    max_steps = int(tcfg["max_steps"])
    save_every_steps = int(tcfg["save_every_steps"])
    learning_rate = float(tcfg["learning_rate"])
    min_lr = float(tcfg.get("min_lr", 1.0e-6))
    weight_decay = float(tcfg["weight_decay"])
    betas_raw = tcfg.get("betas", [0.9, 0.95])
    betas = (float(betas_raw[0]), float(betas_raw[1]))
    warmup_steps = int(tcfg["warmup_steps"])
    sample_stride = int(tcfg["sample_stride"])
    state_noise_std = float(tcfg.get("state_noise_std", 0.02))
    eef_weight = float(tcfg.get("eef_weight", 2.5))
    grip_weight = float(tcfg.get("grip_weight", 2.0))
    kl_weight = float(mcfg.get("kl_weight", 10.0))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    early_stop_patience = int(tcfg.get("early_stop_patience", 8))
    early_stop_min_delta = float(tcfg.get("early_stop_min_delta", 1.0e-4))
    grad_ckpt = bool(mcfg.get("gradient_checkpointing", True))
    use_compile = bool(args.compile or tcfg.get("compile_model", False))
    num_workers = int(tcfg["num_workers"])
    prefetch_factor = int(tcfg.get("prefetch_factor", 4))

    stage_tag = f"stage{stage_id}" if stage_id >= 0 else "all_stages"
    stage_desc = _stage_label(stage_id)
    save_dir = base_save_dir / stage_tag
    save_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = save_dir / f"best_{stage_tag}_policy.pt"
    latest_ckpt_path = save_dir / f"latest_{stage_tag}_policy.pt"

    print(
        f"\n{'=' * 78}\n"
        f"[{stage_idx + 1}/{total_stages}] Starting {stage_tag} ({stage_desc})\n"
        f"{'=' * 78}",
        flush=True,
    )

    train_ds = StageFilteredHDF5Dataset(
        train_entries,
        cameras=list(data_cfg["cameras"]),
        target_stage=stage_id,
        chunk_size=int(mcfg["chunk_size"]),
        image_size=int(data_cfg["image_size"]),
        sample_stride=sample_stride,
        augment=(not args.no_augment),
        preloaded_latents=train_latents,
    )
    val_ds = StageFilteredHDF5Dataset(
        val_entries,
        cameras=list(data_cfg["cameras"]),
        target_stage=stage_id,
        chunk_size=int(mcfg["chunk_size"]),
        image_size=int(data_cfg["image_size"]),
        sample_stride=sample_stride,
        augment=False,
        preloaded_latents=val_latents,
    )

    if len(train_ds) == 0 or len(val_ds) == 0:
        train_ds.close()
        val_ds.close()
        msg = f"[{stage_tag}] Skipped (train_samples={len(train_ds)}, val_samples={len(val_ds)})"
        print(msg, flush=True)
        return (
            {
                "stage_id": stage_id,
                "stage_tag": stage_tag,
                "stage_name": stage_desc,
                "status": "skipped_empty",
                "train_samples": len(train_ds),
                "val_samples": len(val_ds),
            },
            False,
        )

    micro_batch = min(batch_size, len(train_ds))
    n_cams = len(data_cfg["cameras"])
    vis_seq_len = n_cams * (pool_grid ** 2)
    print(
        f"[{stage_tag}] train_samples={len(train_ds)}, val_samples={len(val_ds)}, stride={sample_stride}\n"
        f"[{stage_tag}] pool_grid={pool_grid} ({vis_seq_len} vis + 2 ctx = {vis_seq_len + 2} Mamba tokens), "
        f"batch={micro_batch}x{grad_accum}={micro_batch * grad_accum}, max_steps={max_steps}, lr={learning_rate:.2e}",
        flush=True,
    )

    loader_kwargs: Dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": bool(tcfg.get("pin_memory", True)) and (device.type == "cuda"),
        "persistent_workers": (num_workers > 0),
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor

    train_loader: Optional[DataLoader] = DataLoader(
        train_ds,
        batch_size=micro_batch,
        shuffle=True,
        drop_last=(len(train_ds) >= micro_batch),
        **loader_kwargs,
    )
    val_loader: Optional[DataLoader] = DataLoader(
        val_ds,
        batch_size=min(val_batch_size, len(val_ds)),
        shuffle=False,
        **loader_kwargs,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    stage_cfg = copy.deepcopy(cfg)
    stage_cfg["training"]["batch_size"] = micro_batch

    model = FusedStageRoboMambaACTPolicy(
        dino_model=mcfg["dino_backbone"],
        freeze_dino=bool(mcfg["freeze_dino"]),
        d_model=int(mcfg["d_model"]),
        n_mamba_layers=int(mcfg["n_mamba_layers"]),
        n_decoder_layers=int(mcfg.get("n_decoder_layers", 4)),
        state_dim=int(mcfg["state_dim"]),
        action_dim=int(mcfg["action_dim"]),
        chunk_size=int(mcfg["chunk_size"]),
        latent_dim=int(mcfg["latent_dim"]),
        pool_grid=pool_grid,
        num_stages=int(mcfg["num_stages"]),
        stage_hidden_dim=int(mcfg["stage_hidden_dim"]),
        freeze_stage_classifier=bool(mcfg.get("freeze_stage_classifier", True)),
        gradient_checkpointing=grad_ckpt,
        shared_dinov2=shared_dinov2,
    ).to(device)

    if init_checkpoint and Path(init_checkpoint).exists():
        init_ckpt = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(init_ckpt["model_state_dict"])
        print(f"[{stage_tag}] Warm-started from {init_checkpoint}", flush=True)
    else:
        model.state_mean.copy_(norm_stats["state_mean"].to(device))
        model.state_std.copy_(norm_stats["state_std"].to(device))
        model.action_mean.copy_(norm_stats["action_mean"].to(device))
        model.action_std.copy_(norm_stats["action_std"].to(device))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable_m = sum(p.numel() for p in trainable_params) / 1e6
    n_total_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{stage_tag}] Parameters: {n_trainable_m:.1f}M trainable / {n_total_m:.1f}M total", flush=True)

    trainable_param_names = {name for name, p in model.named_parameters() if p.requires_grad}
    buffer_names = {name for name, _ in model.named_buffers()}
    mutable_keys = trainable_param_names | buffer_names
    frozen_cpu_state: Dict[str, torch.Tensor] = {}
    if shared_dino_cpu_state is not None:
        frozen_cpu_state.update(shared_dino_cpu_state)
    for k, v in _unwrap_state_dict(model).items():
        if k not in mutable_keys and k not in frozen_cpu_state:
            frozen_cpu_state[k] = v.detach().cpu().clone()

    if use_compile and hasattr(torch, "compile"):
        try:
            model.cvae = torch.compile(model.cvae)  # type: ignore[assignment]
            model.decoder = torch.compile(model.decoder)  # type: ignore[assignment]
            print(f"[{stage_tag}] Enabled torch.compile on CVAE + ACT decoder", flush=True)
        except Exception as exc:
            print(f"[{stage_tag}] torch.compile skipped ({exc}); continuing in eager mode", flush=True)

    use_grad_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    optimizer = _build_adamw_optimizer(
        model=model,
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=betas,
        use_fused=bool(tcfg.get("fused_adamw", True)),
        device=device,
    )
    min_ratio = min(1.0, max(0.0, min_lr / max(learning_rate, 1e-12)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(warmup_steps, max_steps, min_ratio=min_ratio)
    )

    run_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    jsonl_log_path = save_dir / f"train_metrics_{run_ts}.jsonl"
    csv_log_path = save_dir / f"train_metrics_{run_ts}.csv"
    csv_fields = [
        "step",
        "epoch",
        "train_total_loss",
        "train_l1_loss",
        "train_l1_xyz",
        "train_l1_quat",
        "train_l1_grip",
        "train_l1_base",
        "train_kl_loss",
        "lr",
        "samples_per_sec",
        "val_raw_l1",
        "gpu_mem_alloc_mb",
        "gpu_mem_reserved_mb",
        "gpu_util_pct",
    ]
    with open(csv_log_path, "w", newline="") as cf:
        csv.DictWriter(cf, fieldnames=csv_fields).writeheader()

    wandb_run: Optional[Any] = None
    if args.wandb_mode != "disabled" and wandb is not None:
        run_name = (
            f"{args.wandb_run_name}_{stage_tag}"
            if (args.wandb_run_name and total_stages > 1)
            else (args.wandb_run_name or f"{stage_tag}_pg{pool_grid}_bs{micro_batch}x{grad_accum}_{run_ts}")
        )
        wandb_run = wandb.init(
            project=args.wandb_project,
            group=session_group,
            name=run_name,
            mode=args.wandb_mode,
            reinit=True,
            config={
                **stage_cfg,
                "stage_id": stage_id,
                "stage_name": stage_desc,
                "effective_batch_size": micro_batch * grad_accum,
            },
        )

    stage_t0 = time.time()
    best_val_l1 = float("inf")
    best_val_step = 0
    no_improve_evals = 0
    stop_early = False
    interrupted = False
    best_train_loss = float("inf")
    best_train_mutable_cpu: Optional[Dict[str, torch.Tensor]] = None
    best_train_meta: Dict[str, Any] = {}
    global_step = 0
    micro_step = 0
    epoch = 0
    step_window_t0 = time.perf_counter()
    step_window_samples = 0
    accum_stats = torch.zeros(7, device=device, dtype=torch.float32)

    pbar = tqdm(
        total=max_steps,
        desc=f"[{stage_idx + 1}/{total_stages}] {stage_tag} (pg={pool_grid})",
        dynamic_ncols=True,
    )
    optimizer.zero_grad(set_to_none=True)

    def _assemble_best_train_ckpt() -> Optional[Dict[str, Any]]:
        if best_train_mutable_cpu is None:
            return None
        full_sd = dict(frozen_cpu_state)
        full_sd.update(best_train_mutable_cpu)
        return {**best_train_meta, "model_state_dict": full_sd, "config": stage_cfg}

    try:
        while global_step < max_steps and not stop_early:
            epoch += 1
            ep_t0 = time.time()
            model.train()
            assert train_loader is not None
            for batch in train_loader:
                if global_step >= max_steps or stop_early:
                    break
                bsz_cur = int(batch["images"].shape[0])
                images = batch["images"].to(device, non_blocking=True)
                state = batch["state"].to(device, non_blocking=True)
                actions = batch["actions"].to(device, non_blocking=True)
                stage_h = batch["stage_h"].to(device, non_blocking=True)
                stage_probs = batch["stage_probs"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    vis_tokens, _, _ = model._extract_shared_dino(images)
                    state_norm = (state - model.state_mean) / torch.clamp(model.state_std, min=1e-5)
                    if state_noise_std > 0.0:
                        state_norm = state_norm + state_noise_std * torch.randn_like(state_norm)
                    seq_tokens = torch.cat(
                        [
                            vis_tokens,
                            model.state_encoder(state_norm).unsqueeze(1),
                            model.stage_bridge(stage_h, stage_probs),
                        ],
                        dim=1,
                    )
                    memory = model.mamba(seq_tokens)
                    actions_norm = (actions - model.action_mean) / torch.clamp(model.action_std, min=1e-5)
                    z, mu, logvar = model.cvae(actions_norm, state_norm)
                    pred_norm = model.decoder(memory, z, state_norm)
                    loss, lpack = compute_act_cvae_loss(
                        pred_norm,
                        actions_norm,
                        mu,
                        logvar,
                        kl_weight=kl_weight,
                        action_mean=model.action_mean,
                        action_std=model.action_std,
                        eef_weight=eef_weight,
                        grip_weight=grip_weight,
                        return_tensors=True,
                    )

                scaled_loss = loss / grad_accum
                if use_grad_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                accum_stats += lpack["packed"] / grad_accum
                step_window_samples += bsz_cur
                micro_step += 1
                if micro_step % grad_accum != 0:
                    continue

                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
                    optimizer.step()

                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                pbar.update(1)

                vals = accum_stats.cpu().tolist()
                accum_stats.zero_()
                lstats = {
                    "total": float(vals[0]),
                    "l1": float(vals[1]),
                    "kl": float(vals[2]),
                    "l1_xyz": float(vals[3]),
                    "l1_quat": float(vals[4]),
                    "l1_grip": float(vals[5]),
                    "l1_base": float(vals[6]),
                }

                cur_train_loss = lstats["total"]
                if 0.0 < cur_train_loss < best_train_loss:
                    best_train_loss = cur_train_loss
                    cur_sd = _unwrap_state_dict(model)
                    best_train_mutable_cpu = {
                        k: cur_sd[k].detach().cpu().clone() for k in mutable_keys if k in cur_sd
                    }
                    best_train_meta = {
                        "global_step": global_step,
                        "epoch": epoch,
                        "train_loss": best_train_loss,
                        "train_l1": lstats["l1"],
                    }

                if global_step % 10 == 0 or global_step == max_steps:
                    dt_win = max(1e-6, time.perf_counter() - step_window_t0)
                    samples_per_sec = step_window_samples / dt_win
                    step_window_t0 = time.perf_counter()
                    step_window_samples = 0

                    cur_lr = float(scheduler.get_last_lr()[0])
                    gpu_alloc_mb = (
                        float(torch.cuda.memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
                    )
                    gpu_res_mb = (
                        float(torch.cuda.memory_reserved(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
                    )
                    gpu_util = _safe_gpu_util(device)
                    pbar.set_postfix(
                        ep=epoch,
                        l1=f"{lstats['l1']:.4f}",
                        kl=f"{lstats['kl']:.3f}",
                        lr=f"{cur_lr:.2e}",
                        sps=f"{samples_per_sec:.0f}",
                    )
                    row = {
                        "step": global_step,
                        "epoch": epoch,
                        "train_total_loss": round(lstats["total"], 6),
                        "train_l1_loss": round(lstats["l1"], 6),
                        "train_l1_xyz": round(lstats["l1_xyz"], 6),
                        "train_l1_quat": round(lstats["l1_quat"], 6),
                        "train_l1_grip": round(lstats["l1_grip"], 6),
                        "train_l1_base": round(lstats["l1_base"], 6),
                        "train_kl_loss": round(lstats["kl"], 6),
                        "lr": cur_lr,
                        "samples_per_sec": round(samples_per_sec, 1),
                        "val_raw_l1": None,
                        "gpu_mem_alloc_mb": round(gpu_alloc_mb, 1),
                        "gpu_mem_reserved_mb": round(gpu_res_mb, 1),
                        "gpu_util_pct": round(gpu_util, 1),
                    }
                    with open(jsonl_log_path, "a") as jf:
                        jf.write(json.dumps(row) + "\n")
                    with open(csv_log_path, "a", newline="") as cf:
                        csv.DictWriter(cf, fieldnames=csv_fields).writerow(row)
                    if wandb_run is not None:
                        wandb_run.log(
                            {
                                "train/total_loss": row["train_total_loss"],
                                "train/l1_loss": row["train_l1_loss"],
                                "train/l1_xyz": row["train_l1_xyz"],
                                "train/l1_quat": row["train_l1_quat"],
                                "train/l1_grip": row["train_l1_grip"],
                                "train/l1_base": row["train_l1_base"],
                                "train/kl_loss": row["train_kl_loss"],
                                "train/lr": cur_lr,
                                "train/epoch": epoch,
                                "system/samples_per_sec": row["samples_per_sec"],
                                "system/gpu_mem_alloc_mb": row["gpu_mem_alloc_mb"],
                                "system/gpu_mem_reserved_mb": row["gpu_mem_reserved_mb"],
                                "system/gpu_util_pct": row["gpu_util_pct"],
                            },
                            step=global_step,
                        )

                if global_step % save_every_steps == 0 or global_step == max_steps:
                    model.eval()
                    val_l1_sum = 0.0
                    val_count = 0
                    assert val_loader is not None
                    with torch.no_grad():
                        for vbatch in val_loader:
                            v_bsz = int(vbatch["images"].shape[0])
                            v_img = vbatch["images"].to(device, non_blocking=True)
                            v_st = vbatch["state"].to(device, non_blocking=True)
                            v_act = vbatch["actions"].to(device, non_blocking=True)
                            v_sh = vbatch["stage_h"].to(device, non_blocking=True)
                            v_sp = vbatch["stage_probs"].to(device, non_blocking=True)
                            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                                vis_t, _, _ = model._extract_shared_dino(v_img)
                                st_n = (v_st - model.state_mean) / torch.clamp(model.state_std, min=1e-5)
                                mem = model.mamba(
                                    torch.cat(
                                        [vis_t, model.state_encoder(st_n).unsqueeze(1), model.stage_bridge(v_sh, v_sp)],
                                        dim=1,
                                    )
                                )
                                z0 = torch.zeros(v_st.shape[0], model.latent_dim, device=device, dtype=vis_t.dtype)
                                pred_act = model.decoder(mem, z0, st_n) * model.action_std + model.action_mean
                            val_l1_sum += float(F.l1_loss(pred_act.float(), v_act.float()).item()) * v_bsz
                            val_count += v_bsz
                    mean_val_l1 = val_l1_sum / max(1, val_count)
                    tqdm.write(
                        f"[{stage_tag}] Step {global_step:06d}/{max_steps} (ep {epoch}, {time.time()-ep_t0:.1f}s) | "
                        f"val_raw_l1={mean_val_l1:.4f} | best={min(best_val_l1, mean_val_l1):.4f}"
                    )
                    if wandb_run is not None:
                        wandb_run.log(
                            {"val/raw_l1": float(mean_val_l1), "val/best_raw_l1": min(best_val_l1, mean_val_l1)},
                            step=global_step,
                        )
                    ckpt = {
                        "global_step": global_step,
                        "epoch": epoch,
                        "stage_id": stage_id,
                        "model_state_dict": _unwrap_state_dict(model),
                        "config": stage_cfg,
                        "val_raw_l1": mean_val_l1,
                    }
                    torch.save(ckpt, save_dir / f"{stage_tag}_step_{global_step:06d}.pt")
                    torch.save(ckpt, latest_ckpt_path)
                    if 0.0 < mean_val_l1 < (best_val_l1 - early_stop_min_delta):
                        best_val_l1 = mean_val_l1
                        best_val_step = global_step
                        no_improve_evals = 0
                        torch.save(ckpt, best_ckpt_path)
                    else:
                        no_improve_evals += 1
                        if 0.0 < mean_val_l1 < best_val_l1:
                            best_val_l1 = mean_val_l1
                            best_val_step = global_step
                            torch.save(ckpt, best_ckpt_path)
                        if early_stop_patience > 0 and no_improve_evals >= early_stop_patience:
                            tqdm.write(
                                f"[{stage_tag}][early_stop] plateaued at step {global_step} "
                                f"(best={best_val_l1:.4f} @ step {best_val_step})."
                            )
                            stop_early = True
                    best_train_ckpt = _assemble_best_train_ckpt()
                    if best_train_ckpt is not None:
                        torch.save(best_train_ckpt, save_dir / f"best_train_{stage_tag}_policy.pt")
                    if stop_early:
                        break
                    model.train()
                    step_window_t0 = time.perf_counter()
                    step_window_samples = 0
    except KeyboardInterrupt:
        interrupted = True
        tqdm.write(f"\n[interrupt] Caught Ctrl+C during {stage_tag} at step {global_step}. Saving checkpoint...")
    finally:
        if global_step > 0:
            torch.save(
                {
                    "global_step": global_step,
                    "epoch": epoch,
                    "stage_id": stage_id,
                    "model_state_dict": _unwrap_state_dict(model),
                    "config": stage_cfg,
                },
                latest_ckpt_path,
            )
            if not best_ckpt_path.exists():
                torch.save(
                    {
                        "global_step": global_step,
                        "epoch": epoch,
                        "stage_id": stage_id,
                        "model_state_dict": _unwrap_state_dict(model),
                        "config": stage_cfg,
                        "val_raw_l1": best_val_l1 if math.isfinite(best_val_l1) else None,
                    },
                    best_ckpt_path,
                )
            best_train_ckpt = _assemble_best_train_ckpt()
            if best_train_ckpt is not None:
                torch.save(best_train_ckpt, save_dir / f"best_train_{stage_tag}_policy.pt")
            tqdm.write(f"[{stage_tag}][saved] latest checkpoint (step={global_step}) -> {latest_ckpt_path}")
        pbar.close()
        if wandb_run is not None:
            wandb_run.finish()

        # Tear down worker pools, file handles, and per-stage GPU allocations before next stage
        train_loader = None
        val_loader = None
        train_ds.close()
        val_ds.close()
        peak_vram_mb = (
            round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)), 1)
            if device.type == "cuda"
            else 0.0
        )
        del model, optimizer, scheduler, trainable_params, frozen_cpu_state, best_train_mutable_cpu
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    elapsed_sec = round(time.time() - stage_t0, 1)
    summary = {
        "stage_id": stage_id,
        "stage_tag": stage_tag,
        "stage_name": stage_desc,
        "status": "interrupted" if interrupted else ("early_stopped" if stop_early else "completed"),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "steps_trained": global_step,
        "epochs": epoch,
        "best_val_raw_l1": round(best_val_l1, 6) if math.isfinite(best_val_l1) else None,
        "best_val_step": best_val_step,
        "best_train_loss": round(best_train_loss, 6) if math.isfinite(best_train_loss) else None,
        "peak_gpu_mem_mb": peak_vram_mb,
        "elapsed_sec": elapsed_sec,
        "best_checkpoint": str(best_ckpt_path) if best_ckpt_path.exists() else None,
        "latest_checkpoint": str(latest_ckpt_path) if latest_ckpt_path.exists() else None,
    }
    return summary, interrupted


def main() -> None:
    default_cfg = str(Path(__file__).resolve().parent / "config.yaml")
    parser = argparse.ArgumentParser(
        description="One-Go Sequential Stage-Wise Training (Stages 0->5) for FusedStageRoboMambaACTPolicy (RTX 5090)"
    )
    parser.add_argument("--config", type=str, default=default_cfg)
    parser.add_argument(
        "--stages",
        type=str,
        default=None,
        help="Comma-separated sequential stages to train in one go (default from config: 0,1,2,3,4,5)",
    )
    parser.add_argument(
        "--stage-id",
        type=int,
        default=None,
        help="Optional single target stage (0..5, or -1 for all combined). Omit to run full 0..5 sequentially.",
    )
    parser.add_argument("--resume", action="store_true", help="Skip stages that already have best_stageX_policy.pt")
    parser.add_argument(
        "--chain-warm-start",
        action="store_true",
        help="Warm-start each stage k from Stage k-1's best checkpoint",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Override Roco_ChamberTask dataset path")
    parser.add_argument("--stage-cache-dir", type=str, default=None, help="Override stage_latent_cache dir")
    parser.add_argument("--save-dir", type=str, default=None, help="Override checkpoint/log output dir")
    parser.add_argument("--init-checkpoint", type=str, default=None, help="Optional warm-start .pt checkpoint")
    parser.add_argument("--pool-grid", type=int, default=None, help="Spatial pool grid per camera (default: 12)")
    parser.add_argument("--max-steps", type=int, default=None, help="Max optimizer steps per stage (default: 25000)")
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None, help="Micro-batch size (RTX 5090 default: 64)")
    parser.add_argument("--val-batch-size", type=int, default=None, help="Eval batch size (RTX 5090 default: 128)")
    parser.add_argument("--grad-accum", type=int, default=None, help="Grad accum steps (RTX 5090 default: 2)")
    parser.add_argument("--lr", type=float, default=None, help="Peak learning rate (RTX 5090 default: 3e-4)")
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (RTX 5090 default: 8)")
    parser.add_argument("--prefetch-factor", type=int, default=None, help="Batches prefetched per worker (default: 4)")
    parser.add_argument("--sample-stride", type=int, default=None, help="Temporal frame stride (RTX 5090 default: 1)")
    parser.add_argument("--state-noise-std", type=float, default=None)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--no-grad-checkpoint", action="store_true", help="Disable Mamba activation checkpointing")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CVAE + ACT decoder")
    parser.add_argument("--early-stop-patience", type=int, default=None)
    parser.add_argument("--early-stop-min-delta", type=float, default=None)
    parser.add_argument("--wandb-project", type=str, default="ecm2027-robomamba-stagewise")
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, default="online", choices=["online", "offline", "disabled"])
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    paths_cfg = cfg["paths"]
    mcfg = cfg["model"]
    tcfg = cfg["training"]

    num_stages = int(mcfg.get("num_stages", 6))
    stage_schedule = _parse_stage_schedule(args.stage_id, args.stages, tcfg, num_stages)
    skip_completed = bool(args.resume or tcfg.get("skip_completed_stages", False))
    chain_warm_start = bool(args.chain_warm_start or tcfg.get("chain_warm_start", False))

    data_dir = args.data_dir or paths_cfg["data_dir"]
    stage_cache_dir = args.stage_cache_dir or paths_cfg["stage_latent_cache_dir"]
    base_save_dir = Path(args.save_dir or paths_cfg["save_dir"])
    base_save_dir.mkdir(parents=True, exist_ok=True)

    pool_grid = int(args.pool_grid if args.pool_grid is not None else mcfg.get("pool_grid", 12))
    batch_size = int(args.batch_size if args.batch_size is not None else tcfg.get("batch_size", 64))
    val_batch_size = int(
        args.val_batch_size if args.val_batch_size is not None else tcfg.get("val_batch_size", max(batch_size, 128))
    )
    grad_accum = max(1, int(args.grad_accum if args.grad_accum is not None else tcfg.get("grad_accum_steps", 2)))
    max_steps = int(args.max_steps if args.max_steps is not None else tcfg.get("max_steps", 25000))
    save_every_steps = int(args.save_every if args.save_every is not None else tcfg.get("save_every_steps", 500))
    learning_rate = float(args.lr if args.lr is not None else tcfg.get("learning_rate", 3.0e-4))
    weight_decay = float(args.weight_decay if args.weight_decay is not None else tcfg.get("weight_decay", 1.0e-4))
    warmup_cfg = int(args.warmup_steps if args.warmup_steps is not None else tcfg.get("warmup_steps", 1250))
    warmup_steps = (
        min(warmup_cfg, max(1, max_steps // 5))
        if (args.max_steps is not None and args.warmup_steps is None)
        else warmup_cfg
    )
    sample_stride = max(1, int(args.sample_stride if args.sample_stride is not None else tcfg.get("sample_stride", 1)))
    state_noise_std = float(
        args.state_noise_std if args.state_noise_std is not None else tcfg.get("state_noise_std", 0.02)
    )
    early_stop_patience = int(
        args.early_stop_patience if args.early_stop_patience is not None else tcfg.get("early_stop_patience", 8)
    )
    early_stop_min_delta = float(
        args.early_stop_min_delta if args.early_stop_min_delta is not None else tcfg.get("early_stop_min_delta", 1.0e-4)
    )
    grad_ckpt = (not args.no_grad_checkpoint) and bool(mcfg.get("gradient_checkpointing", True))

    cpu_budget = os.cpu_count() or 8
    raw_workers = int(args.num_workers if args.num_workers is not None else tcfg.get("num_workers", 8))
    num_workers = max(0, min(raw_workers, cpu_budget))
    prefetch_factor = int(args.prefetch_factor if args.prefetch_factor is not None else tcfg.get("prefetch_factor", 4))

    cfg["model"]["pool_grid"] = pool_grid
    cfg["model"]["gradient_checkpointing"] = grad_ckpt
    cfg["training"]["stages"] = stage_schedule
    cfg["training"]["batch_size"] = batch_size
    cfg["training"]["val_batch_size"] = val_batch_size
    cfg["training"]["grad_accum_steps"] = grad_accum
    cfg["training"]["learning_rate"] = learning_rate
    cfg["training"]["weight_decay"] = weight_decay
    cfg["training"]["warmup_steps"] = warmup_steps
    cfg["training"]["max_steps"] = max_steps
    cfg["training"]["save_every_steps"] = save_every_steps
    cfg["training"]["sample_stride"] = sample_stride
    cfg["training"]["state_noise_std"] = state_noise_std
    cfg["training"]["early_stop_patience"] = early_stop_patience
    cfg["training"]["early_stop_min_delta"] = early_stop_min_delta
    cfg["training"]["num_workers"] = num_workers
    cfg["training"]["prefetch_factor"] = prefetch_factor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = _configure_rtx5090_backends(device, tcfg)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        vram_gb = props.total_memory / (1024 ** 3)
        gpu_banner = f"{props.name} ({vram_gb:.1f} GB VRAM, sm_{props.major}{props.minor}, dtype={amp_dtype})"
    else:
        gpu_banner = "CPU"

    manifest_path = Path(stage_cache_dir) / "manifest.json"
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    all_eps = remap_manifest_entries(manifest["episodes"], data_dir=data_dir, stage_cache_dir=stage_cache_dir)
    train_entries = [e for e in all_eps if e["split"] == "train"]
    val_entries = [e for e in all_eps if e["split"] == "val"]

    print(
        f"[Sequential Trainer] GPU: {gpu_banner}\n"
        f"[Sequential Trainer] Schedule: {stage_schedule} ({len(stage_schedule)} stage(s) in one go)\n"
        f"[Sequential Trainer] Preloading stage latents & global normalization stats across "
        f"{len(train_entries)} train / {len(val_entries)} val episodes...",
        flush=True,
    )
    train_latents = preload_episode_latents(train_entries)
    val_latents = preload_episode_latents(val_entries)
    norm_stats = compute_norm_stats(train_entries)

    print("[Sequential Trainer] Per-Stage Dataset Frame Counts:", flush=True)
    for sid in stage_schedule:
        tr_cnt = _count_stage_frames(train_entries, train_latents, sample_stride, sid)
        va_cnt = _count_stage_frames(val_entries, val_latents, sample_stride, sid)
        print(f"  - {_stage_label(sid):28s} | train={tr_cnt:6d} | val={va_cnt:5d}", flush=True)

    pending_stages = [
        sid
        for sid in stage_schedule
        if not (
            skip_completed
            and (
                base_save_dir
                / (f"stage{sid}" if sid >= 0 else "all_stages")
                / f"best_{f'stage{sid}' if sid >= 0 else 'all_stages'}_policy.pt"
            ).exists()
        )
    ]

    # Load frozen DINOv2 ViT-L/14 once and share across all sequential stages
    shared_dinov2: Optional[nn.Module] = None
    shared_dino_cpu_state: Optional[Dict[str, torch.Tensor]] = None
    if bool(mcfg.get("freeze_dino", True)) and len(pending_stages) > 1:
        dino_name = str(mcfg["dino_backbone"])
        print(
            f"[Sequential Trainer] Loading shared frozen '{dino_name}' once for {len(pending_stages)} stages...",
            flush=True,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module=".*dinov2.*")
            shared_dinov2 = torch.hub.load("facebookresearch/dinov2", dino_name)
        shared_dinov2.eval()
        for p in shared_dinov2.parameters():
            p.requires_grad_(False)
        shared_dinov2 = shared_dinov2.to(device)
        shared_dino_cpu_state = {
            f"vision.dinov2.{k}": v.detach().cpu().clone() for k, v in shared_dinov2.state_dict().items()
        }

    session_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    session_group = f"seq_pg{pool_grid}_bs{batch_size}x{grad_accum}_{session_ts}"
    summary_path = base_save_dir / "sequential_training_summary.json"
    all_summaries: List[Dict[str, Any]] = []
    prev_best_ckpt: Optional[str] = args.init_checkpoint
    overall_t0 = time.time()

    def _write_summary_file() -> None:
        payload = {
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "gpu": gpu_banner,
            "pool_grid": pool_grid,
            "effective_batch_size": batch_size * grad_accum,
            "stage_schedule": stage_schedule,
            "chain_warm_start": chain_warm_start,
            "total_elapsed_sec": round(time.time() - overall_t0, 1),
            "stages": all_summaries,
        }
        summary_path.write_text(json.dumps(payload, indent=2) + "\n")

    for idx, sid in enumerate(stage_schedule):
        stage_tag = f"stage{sid}" if sid >= 0 else "all_stages"
        existing_best = base_save_dir / stage_tag / f"best_{stage_tag}_policy.pt"
        if skip_completed and existing_best.exists():
            print(f"\n[{idx + 1}/{len(stage_schedule)}] Skipping {stage_tag} (already exists: {existing_best})", flush=True)
            all_summaries.append(
                {
                    "stage_id": sid,
                    "stage_tag": stage_tag,
                    "stage_name": _stage_label(sid),
                    "status": "skipped_existing",
                    "best_checkpoint": str(existing_best),
                }
            )
            if chain_warm_start:
                prev_best_ckpt = str(existing_best)
            _write_summary_file()
            continue

        stage_init_ckpt = prev_best_ckpt if chain_warm_start else args.init_checkpoint
        stage_summary, was_interrupted = train_single_stage(
            stage_id=sid,
            stage_idx=idx,
            total_stages=len(stage_schedule),
            cfg=cfg,
            train_entries=train_entries,
            val_entries=val_entries,
            train_latents=train_latents,
            val_latents=val_latents,
            norm_stats=norm_stats,
            shared_dinov2=shared_dinov2,
            shared_dino_cpu_state=shared_dino_cpu_state,
            base_save_dir=base_save_dir,
            init_checkpoint=stage_init_ckpt,
            device=device,
            amp_dtype=amp_dtype,
            args=args,
            session_group=session_group,
        )
        all_summaries.append(stage_summary)
        _write_summary_file()

        if chain_warm_start and stage_summary.get("best_checkpoint"):
            prev_best_ckpt = stage_summary["best_checkpoint"]

        if was_interrupted:
            print(f"\n[Sequential Trainer] Stopped at {stage_tag} due to Ctrl+C. Summary saved -> {summary_path}", flush=True)
            break

    trained_any = any(s.get("status") in ("completed", "early_stopped", "skipped_existing", "interrupted") for s in all_summaries)
    if not trained_any:
        raise RuntimeError(f"No valid frames found across requested stage schedule {stage_schedule}")

    total_min = (time.time() - overall_t0) / 60.0
    print(f"\n{'=' * 78}\n[Sequential Trainer] Finished in {total_min:.1f} min -> {summary_path}\n{'=' * 78}", flush=True)
    for s in all_summaries:
        bval = s.get("best_val_raw_l1")
        bval_str = f"{bval:.4f}" if isinstance(bval, float) else "N/A"
        print(
            f"  {s['stage_tag']:10s} ({s['stage_name']:26s}) | status={s['status']:16s} | "
            f"steps={str(s.get('steps_trained', '-')):6s} | best_val_l1={bval_str} | ckpt={s.get('best_checkpoint')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
