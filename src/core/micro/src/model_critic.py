"""Route 2: Neural Layout Critic (`PCBLayoutCritic`) — Pure-Rust Opset-17 Compatible.

Architecture:
- Computes exact dynamic 2D physical geometry (world body AABB, target_pad & other_pad coords,
  overlap area, clearance deficit, pad-facing-IC alignment, self-GND blocking, tilt score)
  using strictly PURE_RUST_SAFE_OPS (Add, Sub, Mul, Div, Sqrt, Relu, Sigmoid, MatMul, Softmax).
- 4-Layer Edge-Biased GraphGPS (H=128, heads=4, R=6 relations + 14 dynamic geometric edge feats).
- Outputs:
  - `layout_score`: float32[1] (scalar preference score with attention-weighted defect pooling)
  - `node_defect_logits`: float32[N, 8] (per-component 8-class hardware defect detector)
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .layout_tensors import COND_DIM, NUM_RELATIONS_GEN


class ManualLayerNorm(nn.Module):
    """Explicit LayerNorm using ReduceMean/Sub/Mul/Add/Sqrt/Div (OPSET-17 pure-Rust safe)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        diff = x - mean
        var = (diff * diff).mean(dim=-1, keepdim=True)
        return (diff / torch.sqrt(var + self.eps)) * self.weight + self.bias


def silu_basic(x: torch.Tensor) -> torch.Tensor:
    """Explicit x * sigmoid(x) using only Mul + Sigmoid."""
    return x * torch.sigmoid(x)


def abs_relu(x: torch.Tensor) -> torch.Tensor:
    """Exact |x| using only Relu + Sub + Add (avoids Abs and Neg ops for minimal op whitelist)."""
    z = x * 0.0
    return torch.relu(x) + torch.relu(z - x)


def clamp01_safe(x: torch.Tensor) -> torch.Tensor:
    """Exact clamp(x, 0, 1) using only Relu + Sub (100% PURE_RUST_SAFE_OPS)."""
    return 1.0 - torch.relu(1.0 - torch.relu(x))


def compute_dynamic_pose_features(
    cond_feats: torch.Tensor,
    pose: torch.Tensor,
    is_axis: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute [B, N, 17] dynamic node geometry & [B, N, N, 14] pairwise geometry from pose [B, N, 5].

    `pose` is [x, y, cos_rot, sin_rot, layer] in canonical 10-mm units.
    When `is_axis` ([B, N, 1], 1.0 for m=2 quotient axis nodes where pose[..., 2:4] holds
    double-angle q=(cos 2t, sin 2t), 0.0 for directed m=1 nodes) is passed, avoids leaking
    double-angle vectors into 1x physical geometry (paper2_followup §1.4).
    Layer weights `same_anc` and `same_lay_ij` are strictly clamped to [0, 1].
    Uses exclusively PURE_RUST_SAFE_OPS.
    """
    lw = cond_feats[..., 36:38]          # [B, N, 2]
    pad_span = cond_feats[..., 38:39]    # [B, N, 1]
    pin_xy = cond_feats[..., 39:41]      # [B, N, 2]
    pin_norm = cond_feats[..., 41:43]    # [B, N, 2]
    anchor_hw = cond_feats[..., 48:50]   # [B, N, 2]

    xy = pose[..., 0:2]
    cs = pose[..., 2:4]
    lay = pose[..., 4:5]

    cs_norm = torch.sqrt((cs * cs).sum(dim=-1, keepdim=True) + 1e-8)
    u = cs / cs_norm                     # unit vector (1x for m=1; double-angle q for m=2 when is_axis=1)
    ux = u[..., 0:1]
    uy = u[..., 1:2]
    abs_ux_1x = abs_relu(ux)
    abs_uy_1x = abs_relu(uy)

    if is_axis is not None:
        ax = clamp01_safe(is_axis)       # [B, N, 1]
        not_ax = 1.0 - ax
        # Recover physical |u_x|, |u_y| from double-angle projection P = 0.5 * [[1+qx, qy], [qy, 1-qx]]
        abs_ux_2x = torch.sqrt(clamp01_safe(0.5 * (1.0 + ux)) + 1e-8)
        abs_uy_2x = torch.sqrt(clamp01_safe(0.5 * (1.0 - ux)) + 1e-8)
        abs_ux = not_ax * abs_ux_1x + ax * abs_ux_2x
        abs_uy = not_ax * abs_uy_1x + ax * abs_uy_2x
    else:
        abs_ux = abs_ux_1x
        abs_uy = abs_uy_1x

    # Effective axis-aligned world widths (in 10mm units)
    l_dim = lw[..., 0:1]
    w_dim = lw[..., 1:2]
    w_eff = abs_ux * l_dim + abs_uy * w_dim
    h_eff = abs_uy * l_dim + abs_ux * w_dim

    # Both pad centers (exact for m=1; for m=2 compute symmetric near/far via P=u u^T without sign leakage)
    hs = 0.5 * pad_span
    dxy_pin = xy - pin_xy
    dist_pin = torch.sqrt((dxy_pin * dxy_pin).sum(dim=-1, keepdim=True) + 1e-6)
    z_pin = dxy_pin * 0.0

    tpad_xy_1x = xy + hs * u
    opad_xy_1x = xy - hs * u
    d_tpad_pin_1x = torch.sqrt(((tpad_xy_1x - pin_xy) ** 2).sum(dim=-1, keepdim=True) + 1e-6)
    d_opad_pin_1x = torch.sqrt(((opad_xy_1x - pin_xy) ** 2).sum(dim=-1, keepdim=True) + 1e-6)
    pad_advantage_1x = d_opad_pin_1x - d_tpad_pin_1x
    vec_to_pin_dot_1x = ((u * (z_pin - dxy_pin)).sum(dim=-1, keepdim=True)) / (dist_pin + 1e-4)

    if is_axis is not None:
        # For m=2: squared projection of unit vector to pin onto axis u: v^T P v
        v_to_pin = (z_pin - dxy_pin) / (dist_pin + 1e-4)
        vx, vy = v_to_pin[..., 0:1], v_to_pin[..., 1:2]
        sq_proj = clamp01_safe(0.5 * (1.0 + ux) * vx * vx + uy * vx * vy + 0.5 * (1.0 - ux) * vy * vy)
        abs_proj = torch.sqrt(sq_proj + 1e-8)
        # Near and far endpoint distances along axis (invariant to theta <-> theta+pi!)
        d_near_sq = torch.relu(dist_pin * dist_pin + hs * hs - 2.0 * hs * dist_pin * abs_proj)
        d_far_sq = dist_pin * dist_pin + hs * hs + 2.0 * hs * dist_pin * abs_proj
        d_tpad_pin_2x = torch.sqrt(d_near_sq + 1e-6)
        d_opad_pin_2x = torch.sqrt(d_far_sq + 1e-6)
        d_tpad_pin = not_ax * d_tpad_pin_1x + ax * d_tpad_pin_2x
        d_opad_pin = not_ax * d_opad_pin_1x + ax * d_opad_pin_2x
        pad_advantage = not_ax * pad_advantage_1x + ax * (d_opad_pin_2x - d_tpad_pin_2x)
        vec_to_pin_dot = not_ax * vec_to_pin_dot_1x + ax * sq_proj
        # Use center for m=2 pad coords so signed endpoint never leaks into pairwise terms
        tpad_xy = not_ax * tpad_xy_1x + ax * xy
        opad_xy = not_ax * opad_xy_1x + ax * xy
    else:
        tpad_xy = tpad_xy_1x
        opad_xy = opad_xy_1x
        d_tpad_pin = d_tpad_pin_1x
        d_opad_pin = d_opad_pin_1x
        pad_advantage = pad_advantage_1x
        vec_to_pin_dot = vec_to_pin_dot_1x

    outward_proj = (dxy_pin * pin_norm).sum(dim=-1, keepdim=True)
    z_pn = pin_norm[..., 1:2] * 0.0
    lateral_proj = dxy_pin[..., 0:1] * (z_pn - pin_norm[..., 1:2]) + dxy_pin[..., 1:2] * pin_norm[..., 0:1]

    # Anchor IC keepout overlap (gap = 0.30 mm -> 0.03 in 10mm units); layer weight clamped non-negative [0, 1]
    ov_ax = torch.relu(0.5 * (anchor_hw[..., 0:1] + w_eff) + 0.03 - abs_relu(xy[..., 0:1]))
    ov_ay = torch.relu(0.5 * (anchor_hw[..., 1:2] + h_eff) + 0.03 - abs_relu(xy[..., 1:2]))
    same_anc = clamp01_safe(0.5 * (1.0 + lay))
    anchor_ov = ov_ax * ov_ay * same_anc * 100.0

    # Self-GND pad intrusion between target pin and target pad (directed m=1 only; 0 for m=2 quotient)
    mid_pin_tpad = 0.5 * (pin_xy + tpad_xy)
    d_opad_mid = torch.sqrt(((opad_xy - mid_pin_tpad) ** 2).sum(dim=-1, keepdim=True) + 1e-6)
    self_gnd_intrude = torch.relu(0.12 - d_opad_mid) * 10.0
    if is_axis is not None:
        self_gnd_intrude = self_gnd_intrude * not_ax

    # Non-cardinal tilt indicator (0 at 0/90/180/270 deg, 1 at 45 deg)
    tilt_score = 4.0 * abs_ux * abs_uy

    node_dyn = torch.cat(
        [
            dxy_pin,            # 2
            dist_pin,           # 1
            w_eff,              # 1
            h_eff,              # 1
            d_tpad_pin,         # 1
            d_opad_pin,         # 1
            pad_advantage,      # 1
            vec_to_pin_dot,     # 1
            outward_proj,       # 1
            lateral_proj,       # 1
            anchor_ov,          # 1
            self_gnd_intrude,   # 1
            tilt_score,         # 1
            u,                  # 2
            lay,                # 1 -> total 17
        ],
        dim=-1,
    )

    # Pairwise dynamic geometry [B, N, N, 14]
    xy_i = xy.unsqueeze(2)
    xy_j = xy.unsqueeze(1)
    dxy_ij = xy_i - xy_j
    abs_dx = abs_relu(dxy_ij[..., 0:1])
    abs_dy = abs_relu(dxy_ij[..., 1:2])
    dist_ij = torch.sqrt((dxy_ij * dxy_ij).sum(dim=-1, keepdim=True) + 1e-6)

    req_x = 0.5 * (w_eff.unsqueeze(2) + w_eff.unsqueeze(1)) + 0.03
    req_y = 0.5 * (h_eff.unsqueeze(2) + h_eff.unsqueeze(1)) + 0.03
    same_lay_ij = clamp01_safe(0.5 * (1.0 + lay.unsqueeze(2) * lay.unsqueeze(1)))
    ov_ij = torch.relu(req_x - abs_dx) * torch.relu(req_y - abs_dy) * same_lay_ij * 100.0

    # Signed clearance deficit on same layer (max(gap_x, gap_y) < 0.03)
    gap_x = abs_dx - 0.5 * (w_eff.unsqueeze(2) + w_eff.unsqueeze(1))
    gap_y = abs_dy - 0.5 * (h_eff.unsqueeze(2) + h_eff.unsqueeze(1))
    linf_gap = gap_x + torch.relu(gap_y - gap_x)
    clear_deficit = torch.relu(0.03 - linf_gap) * same_lay_ij * 10.0

    # Relative pin positions & radial ordering
    dpin_ij = pin_xy.unsqueeze(2) - pin_xy.unsqueeze(1)
    radial_diff = dist_pin.unsqueeze(2) - dist_pin.unsqueeze(1)  # + if i farther from its pin than j

    # Orientation alignment (never dot 1x with 2x: lift both to double-angle if either is m=2)
    rot_dot_1x = ux.unsqueeze(2) * ux.unsqueeze(1) + uy.unsqueeze(2) * uy.unsqueeze(1)
    rot_cross_1x = ux.unsqueeze(2) * uy.unsqueeze(1) - uy.unsqueeze(2) * ux.unsqueeze(1)
    if is_axis is not None:
        # Lift m=1 vector to double-angle; m=2 vector is already double-angle
        q2_x = not_ax * (ux * ux - uy * uy) + ax * ux
        q2_y = not_ax * (2.0 * ux * uy) + ax * uy
        rot_dot_2x = q2_x.unsqueeze(2) * q2_x.unsqueeze(1) + q2_y.unsqueeze(2) * q2_y.unsqueeze(1)
        rot_cross_2x = q2_x.unsqueeze(2) * q2_y.unsqueeze(1) - q2_y.unsqueeze(2) * q2_x.unsqueeze(1)
        either_ax = clamp01_safe(ax.unsqueeze(2) + ax.unsqueeze(1))
        rot_dot = (1.0 - either_ax) * rot_dot_1x + either_ax * rot_dot_2x
        rot_cross = (1.0 - either_ax) * rot_cross_1x + either_ax * rot_cross_2x
    else:
        rot_dot = rot_dot_1x
        rot_cross = rot_cross_1x

    # Pad-to-pad & GND-pad-in-chain blocking
    d_tpad_ij = torch.sqrt(((tpad_xy.unsqueeze(2) - tpad_xy.unsqueeze(1)) ** 2).sum(dim=-1, keepdim=True) + 1e-6)
    d_opad_i_tpad_j = torch.sqrt(((opad_xy.unsqueeze(2) - tpad_xy.unsqueeze(1)) ** 2).sum(dim=-1, keepdim=True) + 1e-6)
    mid_ij = 0.5 * (pin_xy.unsqueeze(2) + tpad_xy.unsqueeze(1))
    d_opad_mid_ij = torch.sqrt(((opad_xy.unsqueeze(2) - mid_ij) ** 2).sum(dim=-1, keepdim=True) + 1e-6)
    chain_gnd_block = torch.relu(0.14 - d_opad_mid_ij) * 10.0
    if is_axis is not None:
        chain_gnd_block = chain_gnd_block * (1.0 - ax.unsqueeze(2))

    abs_rad_diff = abs_relu(radial_diff)

    edge_dyn = torch.cat(
        [
            dxy_ij,             # 2
            dist_ij,            # 1
            ov_ij,              # 1
            clear_deficit,      # 1
            dpin_ij,            # 2
            radial_diff,        # 1
            rot_dot,            # 1
            rot_cross,          # 1
            d_tpad_ij,          # 1
            d_opad_i_tpad_j,    # 1
            chain_gnd_block,    # 1
            abs_rad_diff,       # 1 -> total 14
        ],
        dim=-1,
    )
    return node_dyn, edge_dyn


class CriticGPSBlock(nn.Module):
    """Edge-biased GraphGPS block operating on [B, N, H] (opset 17 pure-Rust safe)."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_relations: int = NUM_RELATIONS_GEN,
        edge_feat_dim: int = 14,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.num_relations = num_relations
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.msg_proj = nn.Linear(hidden_dim * (num_relations + 1), hidden_dim)
        self.gate_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm_local = ManualLayerNorm(hidden_dim)

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.edge_mlp1 = nn.Linear(num_relations + edge_feat_dim, 16)
        self.edge_mlp2 = nn.Linear(16, num_heads)
        self.attn_out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm_attn = ManualLayerNorm(hidden_dim)

        self.ffn1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.ffn2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm_ffn = ManualLayerNorm(hidden_dim)

        self.drop = nn.Dropout(dropout)
        self.attn_drop = nn.Dropout(dropout * 0.5)

    def forward(
        self,
        h: torch.Tensor,
        adj: torch.Tensor,
        edge_dyn: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # 1. Local 6-relation gated MPNN
        parts = [h]
        for r in range(self.num_relations):
            parts.append(torch.matmul(adj[:, r], h))
        msg = silu_basic(self.msg_proj(torch.cat(parts, dim=-1)))
        gate = torch.sigmoid(self.gate_proj(torch.cat([h, msg], dim=-1)))
        h_loc = self.norm_local(h + self.drop(gate * msg))

        # 2. Global Edge-Biased MHSA
        b, n, _ = h.shape
        q = self.q_proj(h).reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Edge features: [B, N, N, R + 14]
        adj_t = adj.permute(0, 2, 3, 1)
        e_in = torch.cat([adj_t, edge_dyn], dim=-1)
        e_bias = self.edge_mlp2(silu_basic(self.edge_mlp1(e_in))).permute(0, 3, 1, 2)
        attn_scores = attn_scores + e_bias
        if attn_mask is not None:
            attn_scores = attn_scores + attn_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, N]

        attn_probs = self.attn_drop(torch.softmax(attn_scores, dim=-1))
        ctx = torch.matmul(attn_probs, v).transpose(1, 2).reshape(b, n, self.hidden_dim)
        h_glob = self.norm_attn(h + self.drop(self.attn_out_proj(ctx)))

        # 3. Balanced GraphGPS fusion + FFN
        h_mid = 0.5 * (h_loc + h_glob)
        ffn_out = self.ffn2(self.drop(silu_basic(self.ffn1(h_mid))))
        return self.norm_ffn(h_mid + self.drop(ffn_out))


class PCBLayoutCritic(nn.Module):
    """Route 2 Neural Layout Critic: scalar preference score + per-node 8-class defect detector."""

    def __init__(
        self,
        cond_dim: int = COND_DIM,
        dyn_node_dim: int = 17,
        edge_dyn_dim: int = 14,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        num_relations: int = NUM_RELATIONS_GEN,
        num_defects: int = 8,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        in_dim = cond_dim + dyn_node_dim

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.input_norm = ManualLayerNorm(hidden_dim)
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

        # Per-node 8-class defect head
        self.defect_fc1 = nn.Linear(hidden_dim + dyn_node_dim, hidden_dim)
        self.defect_norm = ManualLayerNorm(hidden_dim)
        self.defect_drop = nn.Dropout(dropout)
        self.defect_fc2 = nn.Linear(hidden_dim, num_defects)

        # Attention-weighted defect pooling + anchor + mean pooling -> scalar layout_score
        self.pool_attn_fc = nn.Linear(hidden_dim + num_defects + dyn_node_dim, 1)
        self.score_fc1 = nn.Linear(hidden_dim * 3 + num_defects, hidden_dim)
        self.score_norm = ManualLayerNorm(hidden_dim)
        self.score_fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.score_fc3 = nn.Linear(hidden_dim // 2, 1)

    def forward_batch(
        self,
        cond_feats: torch.Tensor,
        pose: torch.Tensor,
        adj: torch.Tensor,
        node_mask: Optional[torch.Tensor] = None,
        mov_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Batched forward:
        - cond_feats: [B, N, 66]
        - pose: [B, N, 5]
        - adj: [B, 6, N, N]
        - node_mask: optional float [B, N] (1.0 valid, 0.0 pad)
        - mov_mask: optional float [B, N] (1.0 movable passive, 0.0 fixed/pad)
        Returns (layout_score [B, 1], node_defect_logits [B, N, 8]).
        """
        node_dyn, edge_dyn = compute_dynamic_pose_features(cond_feats, pose)
        x_in = torch.cat([cond_feats, node_dyn], dim=-1)
        h = silu_basic(self.input_norm(self.input_proj(x_in)))

        attn_mask = None
        if node_mask is not None:
            attn_mask = (1.0 - node_mask) * (-1e4)

        for layer in self.layers:
            h = layer(h, adj, edge_dyn, attn_mask=attn_mask)

        # Node defect logits [B, N, 8]
        d_in = torch.cat([h, node_dyn], dim=-1)
        d_h = self.defect_drop(silu_basic(self.defect_norm(self.defect_fc1(d_in))))
        node_defect_logits = self.defect_fc2(d_h)

        # Movable-node mask (from cond_feats[:, :, 33] = is_movable if mov_mask is None!)
        if mov_mask is None:
            m_mask = cond_feats[..., 33]  # [B, N], exact 1.0 on movable passives!
        else:
            m_mask = mov_mask

        if node_mask is not None:
            m_mask = m_mask * node_mask

        # Attention pooling weighted over movable passives (spots single-part subtle defects!)
        attn_logits = self.pool_attn_fc(torch.cat([h, torch.sigmoid(node_defect_logits), node_dyn], dim=-1)).squeeze(-1)
        attn_logits = attn_logits + (1.0 - m_mask) * (-1e4)
        w_attn = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)  # [B, N, 1]

        h_attn = (h * w_attn).sum(dim=1)
        defect_attn = (torch.sigmoid(node_defect_logits) * w_attn).sum(dim=1)
        m_denom = m_mask.sum(dim=1, keepdim=True) + 1e-6
        h_mean = (h * m_mask.unsqueeze(-1)).sum(dim=1) / m_denom
        h_anchor = h[:, 0, :]

        s_in = torch.cat([h_anchor, h_mean, h_attn, defect_attn], dim=-1)
        s_h = silu_basic(self.score_norm(self.score_fc1(s_in)))
        s_h = silu_basic(self.score_fc2(s_h))
        layout_score = self.score_fc3(s_h)  # [B, 1]
        return layout_score, node_defect_logits

    def forward(
        self,
        cond_feats: torch.Tensor,
        pose: torch.Tensor,
        adj: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-subgraph forward for ONNX opset 17 export:
        Inputs:
          - cond_feats: float32[N, 66]
          - pose:       float32[N, 5]
          - adj:        float32[6, N, N]
        Outputs:
          - layout_score:       float32[1]
          - node_defect_logits: float32[N, 8]
        """
        score, logits = self.forward_batch(
            cond_feats.unsqueeze(0),
            pose.unsqueeze(0),
            adj.unsqueeze(0),
            node_mask=None,
            mov_mask=None,
        )
        return score.squeeze(0), logits.squeeze(0)
