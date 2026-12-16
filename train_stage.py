"""Portable Stage-Wise Policy Training (Stages 0-5 or all stages) with W&B + Ctrl+C Save."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

try:
    import wandb  # type: ignore[import-not-found]
except ImportError:
    wandb = None

from dataset_hdf5 import StageFilteredHDF5Dataset, compute_norm_stats, remap_manifest_entries
from fused_policy import FusedStageRoboMambaACTPolicy


def _safe_gpu_util(device: torch.device) -> float:
    if device.type != "cuda" or not hasattr(torch.cuda, "utilization"):
        return 0.0
    try:
        return float(torch.cuda.utilization(device))
    except Exception:
        return 0.0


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
) -> tuple[torch.Tensor, Dict[str, float]]:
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
    return total, {
        "total": float(total.item()),
        "l1": float(l1_loss.item()),
        "kl": float(kl_loss.item()),
        "l1_xyz": float(l1_xyz.item()),
        "l1_quat": float(l1_quat.item()),
        "l1_grip": float(l1_grip.item()),
        "l1_base": float(l1_base.item()),
    }


def make_lr_lambda(warmup_steps: int, total_steps: int, min_ratio: float = 1e-6 / 2e-4):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine
    return lr_lambda


def main() -> None:
    default_cfg = str(Path(__file__).resolve().parent / "config.yaml")
    parser = argparse.ArgumentParser(description="Stage-wise training for FusedStageRoboMambaACTPolicy")
    parser.add_argument("--config", type=str, default=default_cfg)
    parser.add_argument("--stage-id", type=int, default=1, help="Target stage 0..5, or -1 for all stages")
    parser.add_argument("--data-dir", type=str, default=None, help="Override Roco_ChamberTask dataset path")
    parser.add_argument("--stage-cache-dir", type=str, default=None, help="Override stage_latent_cache dir")
    parser.add_argument("--save-dir", type=str, default=None, help="Override checkpoint/log output dir")
    parser.add_argument("--init-checkpoint", type=str, default=None, help="Optional warm-start .pt checkpoint")
    parser.add_argument("--pool-grid", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--sample-stride", type=int, default=3)
    parser.add_argument("--state-noise-std", type=float, default=0.02)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--early-stop-patience", type=int, default=4)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4)
    parser.add_argument("--wandb-project", type=str, default="ecm2027-robomamba-stagewise")
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, default="online", choices=["online", "offline", "disabled"])
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    paths_cfg = cfg["paths"]
    data_cfg = cfg["dataset"]
    mcfg = cfg["model"]
    tcfg = cfg["training"]

    data_dir = args.data_dir or paths_cfg["data_dir"]
    stage_cache_dir = args.stage_cache_dir or paths_cfg["stage_latent_cache_dir"]
    pool_grid = args.pool_grid or int(mcfg["pool_grid"])
    batch_size = args.batch_size or int(tcfg["batch_size"])
    grad_accum = max(1, args.grad_accum or int(tcfg.get("grad_accum_steps", 1)))
    max_steps = args.max_steps or int(tcfg["max_steps"])
    save_every_steps = args.save_every or int(tcfg.get("save_every_steps", 500))
    num_workers = args.num_workers if args.num_workers is not None else int(tcfg["num_workers"])
    warmup_steps = int(tcfg["warmup_steps"])

    cfg["model"]["pool_grid"] = pool_grid
    cfg["training"]["batch_size"] = batch_size
    cfg["training"]["grad_accum_steps"] = grad_accum

    manifest_path = Path(stage_cache_dir) / "manifest.json"
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    all_eps = remap_manifest_entries(manifest["episodes"], data_dir=data_dir, stage_cache_dir=stage_cache_dir)
    train_entries = [e for e in all_eps if e["split"] == "train"]
    val_entries = [e for e in all_eps if e["split"] == "val"]

    train_ds = StageFilteredHDF5Dataset(
        train_entries, cameras=list(data_cfg["cameras"]), target_stage=args.stage_id,
        chunk_size=int(mcfg["chunk_size"]), image_size=int(data_cfg["image_size"]),
        sample_stride=args.sample_stride, augment=(not args.no_augment),
    )
    val_ds = StageFilteredHDF5Dataset(
        val_entries, cameras=list(data_cfg["cameras"]), target_stage=args.stage_id,
        chunk_size=int(mcfg["chunk_size"]), image_size=int(data_cfg["image_size"]),
        sample_stride=args.sample_stride, augment=False,
    )
    stage_tag = f"stage{args.stage_id}" if args.stage_id >= 0 else "all_stages"
    print(
        f"[{stage_tag}] train_samples={len(train_ds)} ({len(train_entries)} eps), "
        f"val_samples={len(val_ds)} ({len(val_entries)} eps), pool_grid={pool_grid}, "
        f"batch={batch_size}x{grad_accum}={batch_size * grad_accum}",
        flush=True,
    )
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"No frames found for stage_id={args.stage_id}")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=bool(tcfg["pin_memory"]), persistent_workers=(num_workers > 0), drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=bool(tcfg["pin_memory"]), persistent_workers=(num_workers > 0),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    model = FusedStageRoboMambaACTPolicy(
        dino_model=mcfg["dino_backbone"], freeze_dino=bool(mcfg["freeze_dino"]),
        d_model=int(mcfg["d_model"]), n_mamba_layers=int(mcfg["n_mamba_layers"]),
        n_decoder_layers=int(mcfg.get("n_decoder_layers", 4)),
        state_dim=int(mcfg["state_dim"]), action_dim=int(mcfg["action_dim"]),
        chunk_size=int(mcfg["chunk_size"]), latent_dim=int(mcfg["latent_dim"]),
        pool_grid=pool_grid, num_stages=int(mcfg["num_stages"]),
        stage_hidden_dim=int(mcfg["stage_hidden_dim"]), freeze_stage_classifier=True,
    ).to(device)

    if args.init_checkpoint and Path(args.init_checkpoint).exists():
        init_ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(init_ckpt["model_state_dict"])
        print(f"[{stage_tag}] Warm-started from {args.init_checkpoint}", flush=True)
    else:
        stats = compute_norm_stats(train_entries)
        model.state_mean.copy_(stats["state_mean"].to(device))
        model.state_std.copy_(stats["state_std"].to(device))
        model.action_mean.copy_(stats["action_mean"].to(device))
        model.action_std.copy_(stats["action_std"].to(device))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=float(tcfg["learning_rate"]), weight_decay=float(tcfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, make_lr_lambda(warmup_steps, max_steps))

    save_dir = Path(args.save_dir or paths_cfg["save_dir"]) / stage_tag
    save_dir.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    jsonl_log_path = save_dir / f"train_metrics_{run_ts}.jsonl"
    csv_log_path = save_dir / f"train_metrics_{run_ts}.csv"
    csv_fields = [
        "step", "epoch", "train_total_loss", "train_l1_loss", "train_l1_xyz", "train_l1_quat",
        "train_l1_grip", "train_l1_base", "train_kl_loss", "lr", "val_raw_l1",
        "gpu_mem_alloc_mb", "gpu_mem_reserved_mb", "gpu_util_pct",
    ]
    with open(csv_log_path, "w", newline="") as cf:
        csv.DictWriter(cf, fieldnames=csv_fields).writeheader()

    wandb_run: Optional[Any] = None
    if args.wandb_mode != "disabled" and wandb is not None:
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or f"{stage_tag}_{run_ts}",
            mode=args.wandb_mode,
            config={**cfg, "stage_id": args.stage_id, "max_steps": max_steps},
        )

    best_val_l1 = float("inf")
    best_val_step = 0
    no_improve_evals = 0
    stop_early = False
    best_train_loss = float("inf")
    best_train_ckpt = None
    global_step = 0
    micro_step = 0
    epoch = 0
    pbar = tqdm(total=max_steps, desc=f"Training {stage_tag}", dynamic_ncols=True)
    optimizer.zero_grad(set_to_none=True)

    try:
        while global_step < max_steps and not stop_early:
            epoch += 1
            t0 = time.time()
            model.train()
            model.stage_clf.eval()
            for batch in train_loader:
                if global_step >= max_steps or stop_early:
                    break
                images = batch["images"].to(device, non_blocking=True)
                state = batch["state"].to(device, non_blocking=True)
                actions = batch["actions"].to(device, non_blocking=True)
                stage_h = batch["stage_h"].to(device, non_blocking=True)
                stage_probs = batch["stage_probs"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    vis_tokens, _, _ = model._extract_shared_dino(images)
                    state_norm = (state - model.state_mean) / torch.clamp(model.state_std, min=1e-5)
                    if args.state_noise_std > 0.0:
                        state_norm = state_norm + args.state_noise_std * torch.randn_like(state_norm)
                    memory = model.mamba(torch.cat([vis_tokens, model.state_encoder(state_norm).unsqueeze(1), model.stage_bridge(stage_h, stage_probs)], dim=1))
                    actions_norm = (actions - model.action_mean) / torch.clamp(model.action_std, min=1e-5)
                    z, mu, logvar = model.cvae(actions_norm, state_norm)
                    pred_norm = model.decoder(memory, z, state_norm)
                    loss, lstats = compute_act_cvae_loss(
                        pred_norm, actions_norm, mu, logvar, float(mcfg["kl_weight"]),
                        action_mean=model.action_mean, action_std=model.action_std,
                    )

                (loss / grad_accum).backward()
                micro_step += 1
                if micro_step % grad_accum != 0:
                    continue

                torch.nn.utils.clip_grad_norm_(trainable_params, float(tcfg["grad_clip"]))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                pbar.update(1)

                cur_train_loss = float(lstats["total"])
                if 0.0 < cur_train_loss < best_train_loss:
                    best_train_loss = cur_train_loss
                    best_train_ckpt = {
                        "global_step": global_step, "epoch": epoch,
                        "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "config": cfg, "train_loss": best_train_loss, "train_l1": float(lstats["l1"]),
                    }

                if global_step % 10 == 0 or global_step == max_steps:
                    cur_lr = float(scheduler.get_last_lr()[0])
                    gpu_alloc_mb = float(torch.cuda.memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
                    gpu_res_mb = float(torch.cuda.memory_reserved(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
                    gpu_util = _safe_gpu_util(device)
                    pbar.set_postfix(ep=epoch, l1=f"{lstats['l1']:.4f}", kl=f"{lstats['kl']:.3f}", lr=f"{cur_lr:.2e}")
                    row = {
                        "step": global_step, "epoch": epoch,
                        "train_total_loss": round(float(lstats["total"]), 6),
                        "train_l1_loss": round(float(lstats["l1"]), 6),
                        "train_l1_xyz": round(float(lstats["l1_xyz"]), 6),
                        "train_l1_quat": round(float(lstats["l1_quat"]), 6),
                        "train_l1_grip": round(float(lstats["l1_grip"]), 6),
                        "train_l1_base": round(float(lstats["l1_base"]), 6),
                        "train_kl_loss": round(float(lstats["kl"]), 6),
                        "lr": cur_lr, "val_raw_l1": None,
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
                                "train/total_loss": row["train_total_loss"], "train/l1_loss": row["train_l1_loss"],
                                "train/l1_xyz": row["train_l1_xyz"], "train/l1_quat": row["train_l1_quat"],
                                "train/l1_grip": row["train_l1_grip"], "train/l1_base": row["train_l1_base"],
                                "train/kl_loss": row["train_kl_loss"], "train/lr": cur_lr, "train/epoch": epoch,
                                "system/gpu_mem_alloc_mb": row["gpu_mem_alloc_mb"],
                                "system/gpu_mem_reserved_mb": row["gpu_mem_reserved_mb"],
                                "system/gpu_util_pct": row["gpu_util_pct"],
                            },
                            step=global_step,
                        )

                if global_step % save_every_steps == 0 or global_step == max_steps:
                    model.eval()
                    val_l1s = []
                    with torch.no_grad():
                        for vbatch in val_loader:
                            v_img = vbatch["images"].to(device, non_blocking=True)
                            v_st = vbatch["state"].to(device, non_blocking=True)
                            v_act = vbatch["actions"].to(device, non_blocking=True)
                            v_sh = vbatch["stage_h"].to(device, non_blocking=True)
                            v_sp = vbatch["stage_probs"].to(device, non_blocking=True)
                            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                                vis_t, _, _ = model._extract_shared_dino(v_img)
                                st_n = (v_st - model.state_mean) / torch.clamp(model.state_std, min=1e-5)
                                mem = model.mamba(torch.cat([vis_t, model.state_encoder(st_n).unsqueeze(1), model.stage_bridge(v_sh, v_sp)], dim=1))
                                z0 = torch.zeros(v_st.shape[0], model.latent_dim, device=device, dtype=vis_t.dtype)
                                pred_act = model.decoder(mem, z0, st_n) * model.action_std + model.action_mean
                            val_l1s.append(float(F.l1_loss(pred_act, v_act).item()))
                    mean_val_l1 = sum(val_l1s) / max(1, len(val_l1s))
                    tqdm.write(f"Step {global_step:06d}/{max_steps} (ep {epoch}, {time.time()-t0:.1f}s) | val_raw_l1={mean_val_l1:.4f}")
                    if wandb_run is not None:
                        wandb_run.log({"val/raw_l1": float(mean_val_l1), "val/best_raw_l1": min(best_val_l1, mean_val_l1)}, step=global_step)
                    ckpt = {"global_step": global_step, "epoch": epoch, "model_state_dict": model.state_dict(), "config": cfg, "val_raw_l1": mean_val_l1}
                    torch.save(ckpt, save_dir / f"{stage_tag}_step_{global_step:06d}.pt")
                    torch.save(ckpt, save_dir / f"latest_{stage_tag}_policy.pt")
                    if 0.0 < mean_val_l1 < (best_val_l1 - args.early_stop_min_delta):
                        best_val_l1 = mean_val_l1
                        best_val_step = global_step
                        no_improve_evals = 0
                        torch.save(ckpt, save_dir / f"best_{stage_tag}_policy.pt")
                    else:
                        no_improve_evals += 1
                        if 0.0 < mean_val_l1 < best_val_l1:
                            best_val_l1 = mean_val_l1
                            best_val_step = global_step
                            torch.save(ckpt, save_dir / f"best_{stage_tag}_policy.pt")
                        if args.early_stop_patience > 0 and no_improve_evals >= args.early_stop_patience:
                            tqdm.write(f"[early_stop] plateaued at step {global_step} (best={best_val_l1:.4f} @ step {best_val_step}).")
                            stop_early = True
                    if best_train_ckpt is not None:
                        torch.save(best_train_ckpt, save_dir / f"best_train_{stage_tag}_policy.pt")
                    if stop_early:
                        break
                    model.train()
                    model.stage_clf.eval()
    except KeyboardInterrupt:
        tqdm.write(f"\n[interrupt] Caught Ctrl+C at step {global_step}. Saving latest checkpoint...")
    finally:
        if global_step > 0:
            latest_path = save_dir / f"latest_{stage_tag}_policy.pt"
            torch.save({"global_step": global_step, "epoch": epoch, "model_state_dict": model.state_dict(), "config": cfg}, latest_path)
            if best_train_ckpt is not None:
                torch.save(best_train_ckpt, save_dir / f"best_train_{stage_tag}_policy.pt")
            tqdm.write(f"[saved] latest checkpoint (step={global_step}) -> {latest_path}")
        pbar.close()
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
