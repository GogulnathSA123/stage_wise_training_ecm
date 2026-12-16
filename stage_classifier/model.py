"""Real-time causal multi-view stage classifier with top-down sparse attention and Mamba SSM."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class CrossViewStageSparseAttention(nn.Module):
    """Top-down stage-conditioned sparse cross-attention over 3 camera views (768 patches)."""

    def __init__(
        self,
        dino_dim: int = 768,
        d_model: int = 384,
        d_attn: int = 192,
        num_stages: int = 6,
        num_cameras: int = 3,
        patches_per_cam: int = 256,
        num_queries: int = 4,
        top_m: int = 32,
        use_cls_context: bool = True,
    ) -> None:
        super().__init__()
        self.dino_dim = dino_dim
        self.d_model = d_model
        self.d_attn = d_attn
        self.num_stages = num_stages
        self.num_cameras = num_cameras
        self.patches_per_cam = patches_per_cam
        self.num_queries = num_queries
        self.top_m = top_m
        self.use_cls_context = use_cls_context

        self.cam_embed = nn.Parameter(torch.randn(1, num_cameras, 1, dino_dim) * 0.02)
        self.patch_norm = nn.LayerNorm(dino_dim)
        self.k_proj = nn.Linear(dino_dim, d_attn, bias=False)
        self.v_proj = nn.Linear(dino_dim, d_attn, bias=False)
        self.q_gen = nn.Sequential(
            nn.Linear(d_model + num_stages, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_queries * d_attn),
        )
        self.q_norm = nn.LayerNorm(d_attn)

        if use_cls_context:
            self.cls_proj = nn.Sequential(
                nn.LayerNorm(num_cameras * dino_dim),
                nn.Linear(num_cameras * dino_dim, d_model),
                nn.GELU(),
            )
            self.out_proj = nn.Linear(num_queries * d_attn + d_model, d_model)
        else:
            self.cls_proj = None
            self.out_proj = nn.Linear(num_queries * d_attn, d_model)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        patches: torch.Tensor,
        h_prev: torch.Tensor,
        p_prev: torch.Tensor,
        cls_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = patches.shape[0]
        if patches.dim() == 3:
            patches = patches.view(bsz, self.num_cameras, self.patches_per_cam, self.dino_dim)
        x = self.patch_norm((patches + self.cam_embed.to(dtype=patches.dtype)).reshape(bsz, self.num_cameras * self.patches_per_cam, self.dino_dim))
        keys = self.k_proj(x)
        values = self.v_proj(x)
        queries = self.q_norm(self.q_gen(torch.cat([h_prev, p_prev], dim=-1)).view(bsz, self.num_queries, self.d_attn))
        logits = torch.bmm(queries, keys.transpose(1, 2)) / math.sqrt(self.d_attn)
        n_total = logits.shape[-1]
        if self.top_m < n_total:
            topk_vals, topk_idx = torch.topk(logits, k=self.top_m, dim=-1)
            masked_logits = torch.full_like(logits, float("-inf"))
            masked_logits.scatter_(-1, topk_idx, topk_vals)
            attn_weights = F.softmax(masked_logits, dim=-1)
        else:
            attn_weights = F.softmax(logits, dim=-1)
        ctx = torch.bmm(attn_weights, values).reshape(bsz, self.num_queries * self.d_attn)
        if self.use_cls_context and self.cls_proj is not None:
            cls_flat = cls_tokens.reshape(bsz, self.num_cameras * self.dino_dim) if cls_tokens is not None else patches.mean(dim=2).reshape(bsz, self.num_cameras * self.dino_dim)
            ctx = torch.cat([ctx, self.cls_proj(cls_flat)], dim=-1)
        return self.out_norm(self.out_proj(ctx)), attn_weights


class CausalMambaLayer(nn.Module):
    """Single causal selective-SSM layer with exact step() and forward() equivalence."""

    def __init__(self, d_model: int = 384, d_state: int = 16, d_conv: int = 4, expand: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = d_model * expand
        self.dt_rank = max(1, math.ceil(d_model / 16))
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv, groups=self.d_inner, padding=0, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        a_init = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a_init))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros(batch_size, self.d_inner, self.d_conv - 1, device=device, dtype=dtype),
            torch.zeros(batch_size, self.d_inner, self.d_state, device=device, dtype=torch.float32),
        )

    def step(self, x_t: torch.Tensor, state: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        conv_state, ssm_state = state
        residual = x_t
        x_part, z_part = self.in_proj(self.norm(x_t)).chunk(2, dim=-1)
        conv_in = torch.cat([conv_state, x_part.unsqueeze(-1)], dim=-1)
        next_conv_state = conv_in[:, :, 1:].contiguous()
        x_act = F.silu((conv_in * self.conv1d.weight.squeeze(1).unsqueeze(0)).sum(dim=-1) + self.conv1d.bias)
        dt_raw, b_t, c_t = torch.split(self.x_proj(x_act), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt_raw)).float()
        a = -torch.exp(self.A_log.float())
        next_ssm_state = torch.exp(dt.unsqueeze(-1) * a.unsqueeze(0)) * ssm_state + (dt.unsqueeze(-1) * b_t.float().unsqueeze(1)) * x_act.float().unsqueeze(-1)
        y = (next_ssm_state * c_t.float().unsqueeze(1)).sum(dim=-1).to(dtype=x_act.dtype) + self.D.to(dtype=x_act.dtype) * x_act
        return residual + self.out_proj(y * F.silu(z_part)), (next_conv_state, next_ssm_state)

    def forward(self, x_seq: torch.Tensor, state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        bsz, seq_len, _ = x_seq.shape
        if state is None:
            state = self.init_state(bsz, x_seq.device, x_seq.dtype)
        outputs = []
        for t in range(seq_len):
            out_t, state = self.step(x_seq[:, t, :], state)
            outputs.append(out_t)
        return torch.stack(outputs, dim=1), state


class CausalMambaBackbone(nn.Module):
    """Stack of causal Mamba layers with O(1) streaming state."""

    def __init__(self, n_layers: int = 4, d_model: int = 384, d_state: int = 16, d_conv: int = 4, expand: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList([CausalMambaLayer(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype):
        return [layer.init_state(batch_size, device, dtype) for layer in self.layers]

    def step(self, x_t: torch.Tensor, states):
        new_states = []
        h = x_t
        for layer, st in zip(self.layers, states):
            h, next_st = layer.step(h, st)
            new_states.append(next_st)
        return self.final_norm(h), new_states


class MultiViewStageClassifier(nn.Module):
    """Full causal 6-stage classifier with top-down sparse attention and Mamba SSM."""

    def __init__(
        self,
        dino_dim: int = 768,
        d_model: int = 384,
        d_attn: int = 192,
        d_state: int = 16,
        d_conv: int = 4,
        n_mamba_layers: int = 4,
        num_stages: int = 6,
        num_cameras: int = 3,
        patches_per_cam: int = 256,
        num_queries: int = 4,
        top_m_patches: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_stages = num_stages
        self.num_cameras = num_cameras
        self.patches_per_cam = patches_per_cam
        self.attn = CrossViewStageSparseAttention(
            dino_dim=dino_dim, d_model=d_model, d_attn=d_attn, num_stages=num_stages,
            num_cameras=num_cameras, patches_per_cam=patches_per_cam, num_queries=num_queries, top_m=top_m_patches,
        )
        self.mamba = CausalMambaBackbone(n_layers=n_mamba_layers, d_model=d_model, d_state=d_state, d_conv=d_conv)
        self.stage_head = nn.Linear(d_model, num_stages)
        self.boundary_head = nn.Linear(d_model, 1)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32):
        h_prev = torch.zeros(batch_size, self.d_model, device=device, dtype=dtype)
        p_prev = torch.full((batch_size, self.num_stages), 1.0 / self.num_stages, device=device, dtype=dtype)
        return h_prev, p_prev, self.mamba.init_state(batch_size, device, dtype)

    def step(self, patches_t: torch.Tensor, state, cls_tokens_t: Optional[torch.Tensor] = None):
        h_prev, p_prev, mamba_states = state
        z_t, attn_weights = self.attn(patches_t, h_prev, p_prev, cls_tokens=cls_tokens_t)
        h_t, next_mamba_states = self.mamba.step(z_t, mamba_states)
        stage_logits = self.stage_head(h_t)
        boundary_logit = self.boundary_head(h_t).squeeze(-1)
        p_t = F.softmax(stage_logits.detach(), dim=-1)
        return stage_logits, boundary_logit, (h_t, p_t, next_mamba_states), attn_weights
