import warnings
import torch
import torch.nn as nn


class DINOv2VisionBackbone(nn.Module):
    """Pre-trained DINOv2 visual backbone for dense spatial patch representation."""

    def __init__(
        self,
        model_name="dinov2_vitl14",
        d_model=1024,
        freeze=True,
        pool_spatial=True,
        pool_grid=12,
        shared_dinov2=None,
    ):
        super().__init__()
        self.model_name = model_name
        self.pool_spatial = pool_spatial
        self.pool_grid = pool_grid

        if shared_dinov2 is not None:
            self.dinov2 = shared_dinov2
        else:
            print(f"Loading pre-trained DINOv2 backbone '{model_name}' with pool_grid={pool_grid}...")
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, module=".*dinov2.*")
                self.dinov2 = torch.hub.load("facebookresearch/dinov2", model_name)

        self.raw_embed_dim = self.dinov2.embed_dim

        if freeze:
            self.dinov2.eval()
            for param in self.dinov2.parameters():
                param.requires_grad = False

        self.projection = nn.Linear(self.raw_embed_dim, d_model)

    def forward(self, x):
        B, N_cams, C, H, W = x.shape
        x_flat = x.reshape(B * N_cams, C, H, W)
        if x_flat.is_cuda:
            x_flat = x_flat.contiguous(memory_format=torch.channels_last)
        if not any(p.requires_grad for p in self.dinov2.parameters()):
            with torch.no_grad():
                features = self.dinov2.forward_features(x_flat)
        else:
            features = self.dinov2.forward_features(x_flat)

        patch_tokens = features["x_norm_patchtokens"]
        grid_size = int(round(patch_tokens.shape[1] ** 0.5))
        if self.pool_spatial and self.pool_grid is not None and self.pool_grid < grid_size:
            B_N, _, E = patch_tokens.shape
            patches_2d = patch_tokens.reshape(B_N, grid_size, grid_size, E).permute(0, 3, 1, 2).contiguous()
            pooled_2d = nn.functional.adaptive_avg_pool2d(patches_2d, (self.pool_grid, self.pool_grid))
            tokens = pooled_2d.permute(0, 2, 3, 1).reshape(B_N, self.pool_grid * self.pool_grid, E)
        else:
            tokens = patch_tokens

        projected = self.projection(tokens)
        return projected.reshape(B, N_cams * projected.shape[1], -1)
