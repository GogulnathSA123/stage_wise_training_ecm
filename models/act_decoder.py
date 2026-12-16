import math
import torch
import torch.nn as nn
import numpy as np


def get_sinusoid_encoding_table(n_position, d_hid):
    """Sinusoidal position encoding table (matching original ACT implementation)."""
    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])
    return torch.FloatTensor(sinusoid_table).unsqueeze(0)


class CVAEEncoder(nn.Module):
    """CVAE Encoder for ACT policy (training-only module)."""

    def __init__(self, action_dim=6, state_dim=6, latent_dim=32, d_model=512, chunk_size=16, n_heads=8, n_encoder_layers=4):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_model = d_model
        self.cls_embed = nn.Embedding(1, d_model)
        self.encoder_action_proj = nn.Linear(action_dim, d_model)
        self.encoder_joint_proj = nn.Linear(state_dim, d_model)
        self.register_buffer("pos_table", get_sinusoid_encoding_table(1 + 1 + chunk_size, d_model))
        self.latent_proj = nn.Linear(d_model, latent_dim * 2)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.1, activation="relu", batch_first=True, norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_encoder_layers)

    def forward(self, actions, state):
        B = actions.shape[0]
        action_embed = self.encoder_action_proj(actions)
        joint_embed = self.encoder_joint_proj(state).unsqueeze(1)
        cls_embed = self.cls_embed.weight.unsqueeze(0).repeat(B, 1, 1)
        encoder_input = torch.cat([cls_embed, joint_embed, action_embed], dim=1)
        pos_embed = self.pos_table.clone().detach()[:, :encoder_input.shape[1], :]
        encoder_output = self.encoder(encoder_input + pos_embed)
        latent_info = self.latent_proj(encoder_output[:, 0, :])
        mu = latent_info[:, :self.latent_dim]
        logvar = latent_info[:, self.latent_dim:]
        std = logvar.div(2).exp()
        z = mu + std * torch.randn_like(std)
        return z, mu, logvar


class ACTActionDecoder(nn.Module):
    """ACT Transformer Query Decoder for predicting action chunks."""

    def __init__(self, action_dim=6, chunk_size=16, d_model=512, latent_dim=32, state_dim=6,
                 n_heads=8, n_decoder_layers=1):
        super().__init__()
        self.chunk_size = chunk_size
        self.d_model = d_model
        self.latent_out_proj = nn.Linear(latent_dim, d_model)
        self.input_proj_robot_state = nn.Linear(state_dim, d_model)
        self.additional_pos_embed = nn.Embedding(2, d_model)
        self.query_embed = nn.Embedding(chunk_size, d_model)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.1, activation="relu", batch_first=True, norm_first=False,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_decoder_layers)
        self.action_head = nn.Linear(d_model, action_dim)

    def forward(self, memory, z, state):
        B = memory.shape[0]
        latent_input = self.latent_out_proj(z).unsqueeze(1)
        proprio_input = self.input_proj_robot_state(state).unsqueeze(1)
        additional_pos = self.additional_pos_embed.weight.unsqueeze(0).repeat(B, 1, 1)
        additional_tokens = torch.cat([latent_input, proprio_input], dim=1) + additional_pos
        memory_with_context = torch.cat([additional_tokens, memory], dim=1)
        queries = self.query_embed.weight.unsqueeze(0).repeat(B, 1, 1)
        out = self.decoder(tgt=queries, memory=memory_with_context)
        return self.action_head(out)
