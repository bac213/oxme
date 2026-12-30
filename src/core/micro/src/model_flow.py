"""Route 1: Conditional Optimal-Transport Flow-Matching Placer (`SubcircuitFlowPlacer`).

Equivariant-aware Edge-Biased GraphGPS velocity network v_theta(y_t, t | cond, adj),
100% ONNX opset 17 & PURE_RUST_SAFE_OPS compatible.

Supports batched `K` trajectories simultaneously (`mov_y_t: [B, N, 5]`) so Best-of-8
ODE integration runs in 12-16 ORT calls total (< 40 ms on CPU!).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .layout_tensors import FLOW_COND_DIM, NUM_RELATIONS_GEN
from .model_critic import CriticGPSBlock, ManualLayerNorm, compute_dynamic_pose_features, silu_basic

T_EMBED_DIM = 16
MU_OUTWARD = 0.22   # 2.2 mm outward along pin normal at t=0
MU_CS_INWARD = 0.80 # Initial pad orientation facing IC pin
MU_LAY = 0.80       # Strong same-side prior at t=0
SIGMA_XY = 0.16     # 1.6 mm std around pin-local anchor
SIGMA_CS = 0.35
SIGMA_LAY = 0.35


def make_flow_z0_mean_np(cond_feats: np.ndarray) -> np.ndarray:
    """Compute pin-local t=0 source mean [..., N, 5] in NumPy from cond_feats [..., N, 72]."""
    m_mask = cond_feats[..., 33:34]
    pnorm = cond_feats[..., 41:43]
    mu_xy = np.float32(MU_OUTWARD) * pnorm
    mu_cs = np.float32(-MU_CS_INWARD) * pnorm
    mu_lay = m_mask * np.float32(MU_LAY)
    return (np.concatenate([mu_xy, mu_cs, mu_lay], axis=-1) * m_mask).astype(np.float32)


def make_flow_z0_mean_torch(cond_feats: torch.Tensor) -> torch.Tensor:
    """Compute pin-local t=0 source mean [B, N, 5] in PyTorch from cond_feats [B, N, 72]."""
    m_mask = cond_feats[..., 33:34]
    pnorm = cond_feats[..., 41:43]
    mu_xy = MU_OUTWARD * pnorm
    mu_cs = (0.0 - MU_CS_INWARD) * pnorm
    mu_lay = m_mask * MU_LAY
    return torch.cat([mu_xy, mu_cs, mu_lay], dim=-1) * m_mask


def make_time_embedding_np(t_val: float, dim: int = T_EMBED_DIM) -> np.ndarray:
    """Compute sinusoidal time embedding [1, dim] for scalar t in [0, 1] outside ONNX."""
    half = dim // 2
    freqs = np.exp(-math.log(1000.0) * np.arange(half, dtype=np.float32) / max(1, half - 1))
    args = np.float32(t_val * 10.0) * freqs
    emb = np.concatenate([np.sin(args), np.cos(args)], axis=0)[None, :]
    return emb.astype(np.float32)


def make_time_embedding_torch(t: torch.Tensor, dim: int = T_EMBED_DIM) -> torch.Tensor:
    """Compute sinusoidal time embedding [B, dim] from tensor t [B, 1] during training."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(1000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(1, half - 1)
    )
    args = (t * 10.0) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class SubcircuitFlowPlacer(nn.Module):
    """Conditional OT-CFM Velocity Network predicting v = [v_dx, v_dy, v_cos, v_sin, v_layer]."""

    def __init__(
        self,
        cond_dim: int = FLOW_COND_DIM,
        dyn_node_dim: int = 17,
        edge_dyn_dim: int = 14,
        t_embed_dim: int = T_EMBED_DIM,
        hidden_dim: int = 128,
        num_layers: int = 7,
        num_heads: int = 4,
        num_relations: int = NUM_RELATIONS_GEN,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.t_embed_dim = t_embed_dim

        in_dim = cond_dim + dyn_node_dim + 5  # + raw y_t [dx, dy, cos, sin, lay]
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.input_norm = ManualLayerNorm(hidden_dim)

        self.t_fc1 = nn.Linear(t_embed_dim, hidden_dim)
        self.t_fc2 = nn.Linear(hidden_dim, hidden_dim)

        self.layers = nn.ModuleList(
            [
                CriticGPSBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    num_relations=num_relations,
                    edge_feat_dim=edge_dyn_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.layer_t_projs = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])

        # Velocity readout head
        self.vel_fc1 = nn.Linear(hidden_dim + dyn_node_dim + 5, hidden_dim)
        self.vel_norm = ManualLayerNorm(hidden_dim)
        self.vel_fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.vel_out = nn.Linear(hidden_dim // 2, 5)

    def forward_batch(
        self,
        cond_feats: torch.Tensor,
        fixed_pose: torch.Tensor,
        mov_y_t: torch.Tensor,
        t_embed: torch.Tensor,
        adj: torch.Tensor,
        node_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Batched forward for training:
        - cond_feats: [B, N, 72]
        - fixed_pose: [B, N, 5]
        - mov_y_t:    [B, N, 5] (pin-relative state on movable nodes, zeros on fixed)
        - t_embed:    [B, 16]
        - adj:        [B, 6, N, N]
        - node_mask:  optional [B, N] (1.0 valid, 0.0 pad)
        Returns v_pred [B, N, 5].
        """
        m_mask = cond_feats[..., 33:34]  # 1.0 on movable passives, 0.0 on fixed nodes
        pin_xy = cond_feats[..., 39:41]

        mov_world_xy = pin_xy + mov_y_t[..., 0:2]
        mov_world_pose = torch.cat([mov_world_xy, mov_y_t[..., 2:5]], dim=-1)
        pose_t = m_mask * mov_world_pose + (1.0 - m_mask) * fixed_pose

        node_dyn, edge_dyn = compute_dynamic_pose_features(cond_feats, pose_t)
        x_in = torch.cat([cond_feats, node_dyn, mov_y_t], dim=-1)
        h = silu_basic(self.input_norm(self.input_proj(x_in)))

        t_h = silu_basic(self.t_fc2(silu_basic(self.t_fc1(t_embed))))  # [B, H]
        attn_mask = (1.0 - node_mask) * (-1e4) if node_mask is not None else None

        for layer, t_proj in zip(self.layers, self.layer_t_projs):
            h = h + silu_basic(t_proj(t_h)).unsqueeze(1)
            h = layer(h, adj, edge_dyn, attn_mask=attn_mask)

        v_in = torch.cat([h, node_dyn, mov_y_t], dim=-1)
        v_h = silu_basic(self.vel_norm(self.vel_fc1(v_in)))
        v_h = silu_basic(self.vel_fc2(v_h))
        u_raw = self.vel_out(v_h)
        # Project pin-aligned local velocities (v_out, v_lat, v_c_out, v_c_lat, v_lay) to canonical axes
        pnorm = cond_feats[..., 41:43]
        nx = pnorm[..., 0:1]
        ny = pnorm[..., 1:2]
        vx = u_raw[..., 0:1] * nx - u_raw[..., 1:2] * ny
        vy = u_raw[..., 0:1] * ny + u_raw[..., 1:2] * nx
        vc = u_raw[..., 2:3] * nx - u_raw[..., 3:4] * ny
        vs = u_raw[..., 2:3] * ny + u_raw[..., 3:4] * nx
        vl = u_raw[..., 4:5]
        v_pred = torch.cat([vx, vy, vc, vs, vl], dim=-1) * m_mask
        return v_pred

    def forward(
        self,
        cond_feats: torch.Tensor,
        fixed_pose: torch.Tensor,
        mov_y_t: torch.Tensor,
        t_embed: torch.Tensor,
        adj: torch.Tensor,
    ) -> torch.Tensor:
        """ONNX opset 17 export forward supporting dynamic K candidates [B, N, 5] simultaneously!
        Inputs:
          - cond_feats: float32[N, 72]
          - fixed_pose: float32[N, 5]
          - mov_y_t:    float32[B, N, 5]
          - t_embed:    float32[1, 16]
          - adj:        float32[6, N, N]
        Output:
          - v_pred:     float32[B, N, 5]
        """
        # Pure-Rust safe broadcasting across B without Expand op:
        zero_bn1 = mov_y_t[..., :1] * 0.0
        cond_b = cond_feats.unsqueeze(0) + zero_bn1           # [B, N, 66]
        fixed_b = fixed_pose.unsqueeze(0) + zero_bn1          # [B, N, 5]

        # Broadcast adj [6, N, N] across B using zero tensor [B, 1, 1, 1]
        zero_b111 = zero_bn1[:, :1, :].unsqueeze(-1)          # [B, 1, 1, 1]
        adj_b = adj.unsqueeze(0) + zero_b111                  # [B, 6, N, N]

        # Broadcast t_embed [1, 16] across B
        zero_b1 = zero_bn1[:, 0, :]                           # [B, 1]
        t_b = t_embed + zero_b1                               # [B, 16]

        return self.forward_batch(cond_b, fixed_b, mov_y_t, t_b, adj_b, node_mask=None)
