import math
import torch
import torch.nn as nn


class MambaEncoderLayer(nn.Module):
    """Mamba State Space Model (SSM) layer with Selective Scan mechanism."""

    def __init__(self, d_model=512, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
            bias=True,
        )
        self.act = nn.SiLU()
        self.x_proj = nn.Linear(self.d_inner, d_state + d_state + self.d_inner, bias=False)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)

        dt_init_std = self.d_inner ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def selective_scan(self, x, dt, B, C):
        batch, seq_len, d_inner = x.shape
        d_state = B.shape[-1]
        A = -torch.exp(self.A_log.float())
        h = torch.zeros(batch, d_inner, d_state, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(seq_len):
            x_t = x[:, t, :]
            dt_t = dt[:, t, :]
            B_t = B[:, t, :]
            C_t = C[:, t, :]
            dA = torch.exp(dt_t.unsqueeze(-1) * A.unsqueeze(0))
            dB = dt_t.unsqueeze(-1) * B_t.unsqueeze(1)
            h = dA * h + dB * x_t.unsqueeze(-1)
            y_t = (h * C_t.unsqueeze(1)).sum(dim=-1) + self.D * x_t
            outputs.append(y_t)
        return torch.stack(outputs, dim=1)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        L = x.shape[1]
        x_branch, z = self.in_proj(x).chunk(2, dim=-1)
        x_conv = self.act(self.conv1d(x_branch.transpose(1, 2))[:, :, :L].transpose(1, 2))
        B_proj, C_proj, dt_input = self.x_proj(x_conv).split([self.d_state, self.d_state, self.d_inner], dim=-1)
        dt = nn.functional.softplus(self.dt_proj(dt_input))
        y = self.selective_scan(x_conv, dt, B_proj, C_proj) * self.act(z)
        return self.out_proj(y) + residual


class RoboMambaSequenceEncoder(nn.Module):
    """Stack of Mamba SSM layers for spatiotemporal sequence encoding."""

    def __init__(self, d_model=512, d_state=16, n_layers=4):
        super().__init__()
        self.layers = nn.ModuleList([
            MambaEncoderLayer(d_model=d_model, d_state=d_state) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)
