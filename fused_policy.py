"""Portable Fused RoboMamba_DINO_ACT_Policy + 3-Camera Causal Stage Classifier."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.act_decoder import ACTActionDecoder, CVAEEncoder
from models.dino_backbone import DINOv2VisionBackbone
from models.mamba_block import RoboMambaSequenceEncoder
from stage_classifier.model import MultiViewStageClassifier


class StageFusionBridge(nn.Module):
    """Projects stage_classifier (h_t, p_t) into a d_model token for RoboMamba."""

    def __init__(self, stage_hidden_dim: int = 384, num_stages: int = 6, d_model: int = 1024) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(stage_hidden_dim + num_stages, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.stage_embed = nn.Embedding(num_stages, d_model)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, stage_h: torch.Tensor, stage_probs: torch.Tensor) -> torch.Tensor:
        x = torch.cat([stage_h, stage_probs], dim=-1)
        feat = self.proj(x)
        soft_emb = stage_probs.to(dtype=self.stage_embed.weight.dtype) @ self.stage_embed.weight
        return self.out_norm(feat + soft_emb).unsqueeze(1)


class FusedStageRoboMambaACTPolicy(nn.Module):
    """Fused RoboMamba_DINO_ACT_Policy + MultiViewStageClassifier."""

    def __init__(
        self,
        dino_model: str = "dinov2_vitl14",
        freeze_dino: bool = True,
        d_model: int = 1024,
        n_mamba_layers: int = 8,
        n_decoder_layers: int = 4,
        state_dim: int = 77,
        action_dim: int = 20,
        chunk_size: int = 16,
        latent_dim: int = 32,
        pool_grid: int = 12,
        num_stages: int = 6,
        stage_hidden_dim: int = 384,
        stage_d_attn: int = 192,
        stage_n_mamba_layers: int = 4,
        stage_num_queries: int = 4,
        stage_top_m_patches: int = 32,
        freeze_stage_classifier: bool = True,
        gradient_checkpointing: bool = False,
        shared_dinov2: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.pool_grid = pool_grid
        self.d_model = d_model
        self.freeze_dino = freeze_dino
        self.freeze_stage_classifier = freeze_stage_classifier

        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))
        self.register_buffer("action_mean", torch.zeros(action_dim))
        self.register_buffer("action_std", torch.ones(action_dim))

        self.vision = DINOv2VisionBackbone(
            model_name=dino_model,
            d_model=d_model,
            freeze=freeze_dino,
            pool_spatial=True,
            pool_grid=pool_grid,
            shared_dinov2=shared_dinov2,
        )
        dino_dim = int(self.vision.raw_embed_dim)

        self.stage_clf = MultiViewStageClassifier(
            dino_dim=dino_dim,
            d_model=stage_hidden_dim,
            d_attn=stage_d_attn,
            n_mamba_layers=stage_n_mamba_layers,
            num_stages=num_stages,
            num_cameras=3,
            patches_per_cam=256,
            num_queries=stage_num_queries,
            top_m_patches=stage_top_m_patches,
        )
        if freeze_stage_classifier:
            self.stage_clf.eval()
            for p in self.stage_clf.parameters():
                p.requires_grad_(False)

        self.stage_bridge = StageFusionBridge(
            stage_hidden_dim=stage_hidden_dim,
            num_stages=num_stages,
            d_model=d_model,
        )
        self.state_encoder = nn.Linear(state_dim, d_model)
        self.mamba = RoboMambaSequenceEncoder(
            d_model=d_model,
            n_layers=n_mamba_layers,
            gradient_checkpointing=gradient_checkpointing,
        )
        self.cvae = CVAEEncoder(
            action_dim=action_dim, state_dim=state_dim, latent_dim=latent_dim, d_model=d_model, chunk_size=chunk_size
        )
        self.decoder = ACTActionDecoder(
            action_dim=action_dim, chunk_size=chunk_size, d_model=d_model, latent_dim=latent_dim,
            state_dim=state_dim, n_decoder_layers=n_decoder_layers,
        )

    def train(self, mode: bool = True) -> "FusedStageRoboMambaACTPolicy":
        super().train(mode)
        if self.freeze_dino:
            self.vision.dinov2.eval()
        if self.freeze_stage_classifier:
            self.stage_clf.eval()
        return self

    def _extract_shared_dino(self, images_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_frames, n_cams, c, h, w = images_flat.shape
        x_flat = images_flat.reshape(n_frames * n_cams, c, h, w)
        if x_flat.is_cuda:
            x_flat = x_flat.contiguous(memory_format=torch.channels_last)
        if self.freeze_dino or not any(p.requires_grad for p in self.vision.dinov2.parameters()):
            with torch.no_grad():
                feats = self.vision.dinov2.forward_features(x_flat)
        else:
            feats = self.vision.dinov2.forward_features(x_flat)

        patch_flat = feats["x_norm_patchtokens"]
        cls_flat = feats["x_norm_clstoken"]

        grid_size = int(round(patch_flat.shape[1] ** 0.5))
        if self.vision.pool_spatial and self.vision.pool_grid is not None and self.vision.pool_grid < grid_size:
            p2d = patch_flat.reshape(n_frames * n_cams, grid_size, grid_size, -1).permute(0, 3, 1, 2).contiguous()
            pooled = F.adaptive_avg_pool2d(p2d, (self.vision.pool_grid, self.vision.pool_grid))
            tokens = pooled.permute(0, 2, 3, 1).reshape(n_frames * n_cams, self.vision.pool_grid ** 2, -1)
        else:
            tokens = patch_flat

        vis_tokens = self.vision.projection(tokens).reshape(n_frames, n_cams * tokens.shape[1], -1)
        patch_3cam = patch_flat.reshape(n_frames, n_cams, patch_flat.shape[1], patch_flat.shape[2])
        cls_3cam = cls_flat.reshape(n_frames, n_cams, cls_flat.shape[1])
        return vis_tokens, patch_3cam, cls_3cam
