"""Portable HDF5 Dataset with Stage Filtering, Augmentations, and Cross-Machine Path Remapping."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchvision.transforms as T

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
H5_RDCC_NBYTES = 32 * 1024 * 1024  # 32 MB chunk cache per worker handle for high-throughput RTX 5090 I/O
H5_RDCC_NSLOTS = 10007


def remap_manifest_entries(
    entries: List[Dict[str, Any]],
    data_dir: Optional[str] = None,
    stage_cache_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Remap manifest h5_path and latent_file when running on another PC / cloud GPU."""
    remapped: List[Dict[str, Any]] = []
    data_root = Path(data_dir) if data_dir else None
    cache_root = Path(stage_cache_dir) if stage_cache_dir else None

    for ep in entries:
        item = dict(ep)
        h5_p = Path(item["h5_path"])
        if data_root is not None and not h5_p.exists():
            parts = h5_p.parts
            for depth in (3, 2, 1):
                if len(parts) >= depth:
                    candidate = data_root.joinpath(*parts[-depth:])
                    if candidate.exists():
                        item["h5_path"] = str(candidate)
                        break

        lat_p = Path(item["latent_file"])
        if cache_root is not None and not lat_p.exists():
            candidate = cache_root / lat_p.name
            if candidate.exists():
                item["latent_file"] = str(candidate)
        remapped.append(item)
    return remapped


def preload_episode_latents(entries: List[Dict[str, Any]]) -> List[Dict[str, torch.Tensor]]:
    """Preload stage_latent_cache .pt files once in memory for reuse across sequential stages 0..5."""
    return [torch.load(ep["latent_file"], map_location="cpu", weights_only=False) for ep in entries]


def compute_norm_stats(entries: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Compute state_mean/std (77-d) and action_mean/std (20-d) across HDF5 episodes."""
    states: List[np.ndarray] = []
    actions: List[np.ndarray] = []
    for ep in entries:
        with h5py.File(ep["h5_path"], "r") as f:
            demo = f["data/demo_0"] if "data" in f and "demo_0" in f["data"] else f
            states.append(np.asarray(demo["obs/joint_pos"], dtype=np.float32))
            actions.append(np.asarray(demo["actions"], dtype=np.float32))

    cat_s = np.concatenate(states, axis=0)
    cat_a = np.concatenate(actions, axis=0)
    return {
        "state_mean": torch.from_numpy(cat_s.mean(axis=0)),
        "state_std": torch.clamp(torch.from_numpy(cat_s.std(axis=0)), min=1e-4),
        "action_mean": torch.from_numpy(cat_a.mean(axis=0)),
        "action_std": torch.clamp(torch.from_numpy(cat_a.std(axis=0)), min=1e-4),
    }


class ECM2027FusedHDF5Dataset(Dataset):
    """Random-access HDF5 dataset returning (3-cam 224x224, state, action chunk, stage_h, stage_probs)."""

    def __init__(
        self,
        entries: List[Dict[str, Any]],
        cameras: List[str],
        chunk_size: int = 16,
        image_size: int = 224,
        sample_stride: int = 1,
        augment: bool = False,
        preloaded_latents: Optional[List[Dict[str, torch.Tensor]]] = None,
    ) -> None:
        self.entries = entries
        self.cameras = cameras
        self.chunk_size = chunk_size
        self.image_size = image_size
        self.augment = augment
        self.img_aug = (
            T.Compose(
                [
                    T.RandomResizedCrop(image_size, scale=(0.88, 1.0), ratio=(0.95, 1.05), antialias=True),
                    T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
                ]
            )
            if augment
            else None
        )

        self.latents: List[Dict[str, torch.Tensor]] = (
            preloaded_latents if preloaded_latents is not None else preload_episode_latents(entries)
        )
        self.samples: List[Tuple[int, int]] = []
        for ep_idx, ep in enumerate(entries):
            t_len = int(ep["num_frames"])
            for t in range(0, t_len, max(1, sample_stride)):
                self.samples.append((ep_idx, t))

        self._h5_handles: Dict[int, h5py.File] = {}

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state["_h5_handles"] = {}
        return state

    def close(self) -> None:
        for handle in self._h5_handles.values():
            try:
                handle.close()
            except Exception:
                pass
        self._h5_handles.clear()

    def _get_demo(self, ep_idx: int):
        if ep_idx not in self._h5_handles:
            self._h5_handles[ep_idx] = h5py.File(
                self.entries[ep_idx]["h5_path"],
                "r",
                rdcc_nbytes=H5_RDCC_NBYTES,
                rdcc_nslots=H5_RDCC_NSLOTS,
            )
        f = self._h5_handles[ep_idx]
        return f["data/demo_0"] if "data" in f and "demo_0" in f["data"] else f

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep_idx, t = self.samples[idx]
        demo = self._get_demo(ep_idx)
        obs = demo["obs"]
        t_len = int(self.entries[ep_idx]["num_frames"])

        cam_tensors: List[torch.Tensor] = []
        for cam in self.cameras:
            img_t = torch.from_numpy(np.asarray(obs[cam][t])).permute(2, 0, 1).float().div_(255.0)
            if self.img_aug is not None:
                img_t = self.img_aug(img_t).clamp_(0.0, 1.0)
            elif img_t.shape[-2:] != (self.image_size, self.image_size):
                img_t = F.interpolate(
                    img_t.unsqueeze(0),
                    size=(self.image_size, self.image_size),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                ).squeeze(0)
            cam_tensors.append(img_t)
        images = (torch.stack(cam_tensors, dim=0) - IMAGENET_MEAN) / IMAGENET_STD

        state = torch.from_numpy(np.asarray(obs["joint_pos"][t], dtype=np.float32))

        end_t = min(t_len, t + self.chunk_size)
        act_slice = np.asarray(demo["actions"][t:end_t], dtype=np.float32)
        if act_slice.shape[0] < self.chunk_size:
            pad = np.repeat(act_slice[-1:], self.chunk_size - act_slice.shape[0], axis=0)
            act_slice = np.concatenate([act_slice, pad], axis=0)
        actions = torch.from_numpy(act_slice)

        lat = self.latents[ep_idx]
        return {
            "images": images,
            "state": state,
            "actions": actions,
            "stage_h": lat["stage_h"][t].float(),
            "stage_probs": lat["stage_probs"][t].float(),
        }


class StageFilteredHDF5Dataset(ECM2027FusedHDF5Dataset):
    """Filters ECM2027FusedHDF5Dataset to frames predicted as target_stage (or all if None/-1)."""

    def __init__(
        self,
        entries: List[Dict[str, Any]],
        cameras: List[str],
        target_stage: Optional[int] = 1,
        chunk_size: int = 16,
        image_size: int = 224,
        sample_stride: int = 1,
        augment: bool = False,
        preloaded_latents: Optional[List[Dict[str, torch.Tensor]]] = None,
    ) -> None:
        super().__init__(
            entries=entries,
            cameras=cameras,
            chunk_size=chunk_size,
            image_size=image_size,
            sample_stride=sample_stride,
            augment=augment,
            preloaded_latents=preloaded_latents,
        )
        if target_stage is not None and target_stage >= 0:
            self.samples = [
                (ep_idx, t)
                for ep_idx, t in self.samples
                if int(self.latents[ep_idx]["stage_probs"][t].argmax().item()) == target_stage
            ]
