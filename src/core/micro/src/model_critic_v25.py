"""Phase 3 Route 2: `PCBLayoutCriticV25` (DAgger Round 2 Physics-Aware Multi-Head Critic).

Upgrades over `PCBLayoutCriticV2` (100% ONNX Opset-17 & PURE_RUST_SAFE_OPS, < 5.0 MB):
  1. Adds exact differentiable Jordan-curve **same-layer flyline crossing** indicator
     `cross_ij` between `(pin_i -> tpad_i)` and `(pin_j -> tpad_j)` into `edge_dyn` (strictly
     using `Sub, Mul, Add, Relu` — zero unsafe ops!).
  2. Adds **line-of-sight body corridor blocking** `corridor_block_ij` checking whether
     component `j` (or anchor/obstacle) blocks the straight routing corridor `(pin_i -> tpad_i)`
     at 1/3, 1/2, 2/3 sample points on the same layer.
  3. Expands global physical routing summary `phys_summary` from 12 -> 18 explicit routing
     predictors (`sum_flyline_cross`, `sum_corridor_block`, `sum_opp_layer`, `sum_dist_tpad`,
     `max_clear_def_proxy`, `sum_pair_ov`) directly targeting real `ROUTE3D` copper & via counts!
  4. Retains drop-in ONNX inputs `["cond_feats", "pose", "adj"]` and outputs
     `["layout_score", "node_defect_logits", "phys_aux", "pref_score"]` with baked-in
     temperature calibration (`score_inv_temp`) and detached-gradient same-L2 preference head.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .layout_tensors import COND_DIM, NUM_RELATIONS_GEN
from .model_critic import (
    CriticGPSBlock,
    ManualLayerNorm,
    abs_relu,
    clamp01_safe,
    compute_dynamic_pose_features,
    silu_basic,
)

EDGE_DYN_V25_DIM = 16     # 14 base + flyline_cross_ij + corridor_block_ij
PHYS_SUMMARY_V25_DIM = 18  # 12 base + 6 explicit routing/via congestion totals


def compute_routing_physics_edge_extras(
    cond_feats: torch.Tensor,
    pose: torch.Tensor,
    adj: torch.Tensor,
    node_dyn: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute [B, N, N, 2] routing-physics pairwise features strictly using PURE_RUST_SAFE_OPS:
      - col 0: `flyline_cross_ij` (same-layer proper crossing of `(pin_i -> tpad_i)` vs `(pin_j -> tpad_j)`)
      - col 1: `corridor_block_ij` (same-layer body of `j` intruding into `(pin_i -> tpad_i)` escape corridor)
    """
    pin_xy = cond_feats[..., 39:41]     # [B, N, 2]
    pad_span = cond_feats[..., 38:39]   # [B, N, 1]
    m_mask = cond_feats[..., 33]        # [B, N] (1 on movable passives)

    xy = pose[..., 0:2]                 # [B, N, 2]
    lay = pose[..., 4]                  # [B, N]
    w_eff = node_dyn[..., 3:4]          # [B, N, 1]
    h_eff = node_dyn[..., 4:5]          # [B, N, 1]
    u = node_dyn[..., 14:16]            # [B, N, 2] unit vector
    tpad_xy = xy + (0.5 * pad_span) * u  # [B, N, 2]

    # Non-negative same-layer factor (through-hole lay_j == 0 receives weight 1.0)
    is_all_lay_j = clamp01_safe(1.0 - abs_relu(lay.unsqueeze(1)))
    same_lay_ij = clamp01_safe(0.5 * (1.0 + lay.unsqueeze(2) * lay.unsqueeze(1)) + 0.5 * is_all_lay_j)

    # 1. Jordan-curve proper segment crossing: seg_i = (A -> B), seg_j = (C -> D)
    ax = pin_xy[..., 0].unsqueeze(2)
    ay = pin_xy[..., 1].unsqueeze(2)
    bx = tpad_xy[..., 0].unsqueeze(2)
    by = tpad_xy[..., 1].unsqueeze(2)

    cx = pin_xy[..., 0].unsqueeze(1)
    cy = pin_xy[..., 1].unsqueeze(1)
    dx = tpad_xy[..., 0].unsqueeze(1)
    dy = tpad_xy[..., 1].unsqueeze(1)

    abx = bx - ax
    aby = by - ay
    cdx = dx - cx
    cdy = dy - cy

    o1 = abx * (cy - ay) - aby * (cx - ax)
    o2 = abx * (dy - ay) - aby * (dx - ax)
    o3 = cdx * (ay - cy) - cdy * (ax - cx)
    o4 = cdx * (by - cy) - cdy * (bx - cx)

    z0 = o1 * 0.0
    neg_12 = torch.relu(z0 - o1 * o2)
    neg_34 = torch.relu(z0 - o3 * o4)
    # Sharp smooth indicator in [0, 1]: 1 when properly crossing, 0 otherwise
    cross_geom = clamp01_safe(neg_12 * 4000.0) * clamp01_safe(neg_34 * 4000.0)

    # Exclude same-chain / same-(pin, target_net) pairs (adj[:, 5] > 0) and non-movables
    not_same_grp = clamp01_safe(1.0 - adj[:, 5] * 100.0)
    mov_pair = m_mask.unsqueeze(2) * m_mask.unsqueeze(1)
    # Exclude self via pin/tpad distance > 0 (o1*o2 == 0 on self anyway!)
    flyline_cross_ij = cross_geom * same_lay_ij * not_same_grp * mov_pair  # [B, N, N]

    # 2. Line-of-sight body corridor blocking: does node j's world box sit along (pin_i -> tpad_i)?
    # Check 3 sample points along segment i: 1/3, 1/2, 2/3
    xj = xy[..., 0].unsqueeze(1)
    yj = xy[..., 1].unsqueeze(1)
    hw_j = 0.5 * w_eff[..., 0].unsqueeze(1) + 0.025  # +0.25mm trace+clearance half-corridor
    hh_j = 0.5 * h_eff[..., 0].unsqueeze(1) + 0.025

    block_acc = z0
    for alpha in (0.3333, 0.50, 0.6667):
        px = ax + alpha * abx
        py = ay + alpha * aby
        ox = torch.relu(hw_j - abs_relu(px - xj))
        oy = torch.relu(hh_j - abs_relu(py - yj))
        block_acc = block_acc + (ox * oy) * 100.0

    # Zero self-blocking using dist_ij > 0.002 proxy
    dxy_ij = xy.unsqueeze(2) - xy.unsqueeze(1)
    dist_ij = torch.sqrt((dxy_ij * dxy_ij).sum(dim=-1) + 1e-6)
    non_self = clamp01_safe(torch.relu(dist_ij - 0.002) * 1000.0)
    # Only movable i's flyline can be blocked; anchor (idx 0) should not count as blocking its own pin's immediate exit unless deep inside
    corridor_block_ij = (block_acc * 0.3333) * same_lay_ij * non_self * m_mask.unsqueeze(2)

    return flyline_cross_ij, corridor_block_ij


class PCBLayoutCriticV25(nn.Module):
    """DAgger Round 2 Physics-Aware Neural Layout Critic (100% Opset-17 PURE_RUST_SAFE_OPS)."""

    def __init__(
        self,
        cond_dim: int = COND_DIM,
        dyn_node_dim: int = 17,
        edge_dyn_dim: int = EDGE_DYN_V25_DIM,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        num_relations: int = NUM_RELATIONS_GEN,
        num_defects: int = 8,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.cond_dim = cond_dim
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

        # Per-node 8-class hardware defect detector
        self.defect_fc1 = nn.Linear(hidden_dim + dyn_node_dim, hidden_dim)
        self.defect_norm = ManualLayerNorm(hidden_dim)
        self.defect_drop = nn.Dropout(dropout)
        self.defect_fc2 = nn.Linear(hidden_dim, num_defects)

        # Attention pooling + anchor + mean + 18-dim routing-physics summary
        self.pool_attn_fc = nn.Linear(hidden_dim + num_defects + dyn_node_dim, 1)
        pooled_dim = hidden_dim * 3 + num_defects + PHYS_SUMMARY_V25_DIM

        # Head 1: Physical ranking head (temperature calibrated via score_inv_temp)
        self.score_fc1 = nn.Linear(pooled_dim, hidden_dim)
        self.score_norm = ManualLayerNorm(hidden_dim)
        self.score_fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.score_fc3 = nn.Linear(hidden_dim // 2, 1)
        self.register_buffer("score_inv_temp", torch.tensor([1.0], dtype=torch.float32))

        # Head 2: Physical outcome auxiliary regression [resolved_ratio, log1p(num_vias)]
        self.phys_aux_fc1 = nn.Linear(pooled_dim, hidden_dim // 2)
        self.phys_aux_fc2 = nn.Linear(hidden_dim // 2, 2)

        # Head 3: Detached-gradient same-L2 preference head
        self.pref_fc1 = nn.Linear(pooled_dim, hidden_dim // 2)
        self.pref_norm = ManualLayerNorm(hidden_dim // 2)
        self.pref_fc2 = nn.Linear(hidden_dim // 2, 1)

    def _pool_phys_summary_v25(
        self,
        node_dyn: torch.Tensor,
        edge_dyn_base: torch.Tensor,
        flyline_cross_ij: torch.Tensor,
        corridor_block_ij: torch.Tensor,
        m_mask: torch.Tensor,
        node_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Compute [B, 18] explicit routing-physics & via-pressure summary using PURE_RUST_SAFE_OPS."""
        m3 = m_mask.unsqueeze(-1)
        m_denom = m_mask.sum(dim=1, keepdim=True) + 1e-6

        mean_dist_pin = (node_dyn[..., 2:3] * m3).sum(dim=1) / m_denom
        sum_dist_tpad = (node_dyn[..., 5:6] * m3).sum(dim=1) * 0.25  # scaled total star wirelength
        mean_d_tpad = (node_dyn[..., 5:6] * m3).sum(dim=1) / m_denom
        mean_pad_adv = (node_dyn[..., 7:8] * m3).sum(dim=1) / m_denom
        mean_pol_dot = (node_dyn[..., 8:9] * m3).sum(dim=1) / m_denom
        mean_anc_ov = (node_dyn[..., 11:12] * m3).sum(dim=1) / m_denom
        mean_self_gnd = (node_dyn[..., 12:13] * m3).sum(dim=1) / m_denom
        mean_tilt = (node_dyn[..., 13:14] * m3).sum(dim=1) / m_denom

        same_anc = clamp01_safe(0.5 * (1.0 + node_dyn[..., 16:17]))
        opp_lay_node = (1.0 - same_anc) * m3
        opp_lay_ratio = opp_lay_node.sum(dim=1) / m_denom
        sum_opp_layer = opp_lay_node.sum(dim=1) * 0.25  # direct lower bound on layer-change vias!

        valid_j = node_mask.unsqueeze(1) if node_mask is not None else (m_mask * 0.0 + 1.0).unsqueeze(1)
        pair_w = m_mask.unsqueeze(2) * valid_j
        non_self = clamp01_safe(torch.relu(edge_dyn_base[..., 2] - 0.002) * 1000.0)
        pw = pair_w * non_self

        ov_pw = edge_dyn_base[..., 3] * pw
        cd_pw = edge_dyn_base[..., 4] * pw
        sum_pair_ov = ov_pw.sum(dim=(1, 2)).unsqueeze(-1) * 0.25
        mean_pair_ov = ov_pw.sum(dim=(1, 2)).unsqueeze(-1) / m_denom
        mean_clear_def = cd_pw.sum(dim=(1, 2)).unsqueeze(-1) / m_denom
        # Power-mean worst-case clearance bottleneck proxy (strictly PURE_RUST_SAFE_OPS, no ReduceMax!)
        max_clear_def_proxy = (cd_pw * cd_pw).sum(dim=(1, 2)).unsqueeze(-1) / (cd_pw.sum(dim=(1, 2)).unsqueeze(-1) + 1e-4)

        mean_chain_blk = (edge_dyn_base[..., 12] * pw).sum(dim=(1, 2)).unsqueeze(-1) / m_denom
        close_crowd = torch.relu(0.35 - edge_dyn_base[..., 2]) * pw
        mean_crowd = close_crowd.sum(dim=(1, 2)).unsqueeze(-1) / m_denom

        # New routing-physics totals (direct predictors of ROUTE3D vias & failures!)
        # Divide flyline_cross sum by 2 since (i, j) and (j, i) are symmetric
        sum_flyline_cross = (flyline_cross_ij * pw).sum(dim=(1, 2)).unsqueeze(-1) * 0.5 * 0.25
        sum_corridor_block = (corridor_block_ij * pw).sum(dim=(1, 2)).unsqueeze(-1) * 0.25

        return torch.cat(
            [
                mean_dist_pin,
                mean_d_tpad,
                mean_pad_adv,
                mean_pol_dot,
                mean_anc_ov,
                mean_self_gnd,
                mean_tilt,
                opp_lay_ratio,
                mean_pair_ov,
                mean_clear_def,
                mean_chain_blk,
                mean_crowd,
                sum_flyline_cross,
                sum_corridor_block,
                sum_opp_layer,
                sum_dist_tpad,
                max_clear_def_proxy,
                sum_pair_ov,
            ],
            dim=-1,
        )

    def forward_batch(
        self,
        cond_feats: torch.Tensor,
        pose: torch.Tensor,
        adj: torch.Tensor,
        node_mask: Optional[torch.Tensor] = None,
        mov_mask: Optional[torch.Tensor] = None,
        detach_pref: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        node_dyn, edge_dyn_base = compute_dynamic_pose_features(cond_feats, pose)
        cross_ij, block_ij = compute_routing_physics_edge_extras(cond_feats, pose, adj, node_dyn)
        edge_dyn = torch.cat([edge_dyn_base, cross_ij.unsqueeze(-1), block_ij.unsqueeze(-1)], dim=-1)  # [B, N, N, 16]

        x_in = torch.cat([cond_feats, node_dyn], dim=-1)
        h = silu_basic(self.input_norm(self.input_proj(x_in)))

        attn_mask = (1.0 - node_mask) * (-1e4) if node_mask is not None else None
        for layer in self.layers:
            h = layer(h, adj, edge_dyn, attn_mask=attn_mask)

        d_in = torch.cat([h, node_dyn], dim=-1)
        d_h = self.defect_drop(silu_basic(self.defect_norm(self.defect_fc1(d_in))))
        node_defect_logits = self.defect_fc2(d_h)

        m_mask = cond_feats[..., 33] if mov_mask is None else mov_mask
        if node_mask is not None:
            m_mask = m_mask * node_mask

        attn_logits = self.pool_attn_fc(torch.cat([h, torch.sigmoid(node_defect_logits), node_dyn], dim=-1)).squeeze(-1)
        attn_logits = attn_logits + (1.0 - m_mask) * (-1e4)
        w_attn = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)

        h_attn = (h * w_attn).sum(dim=1)
        defect_attn = (torch.sigmoid(node_defect_logits) * w_attn).sum(dim=1)
        m_denom = m_mask.sum(dim=1, keepdim=True) + 1e-6
        h_mean = (h * m_mask.unsqueeze(-1)).sum(dim=1) / m_denom
        h_anchor = h[:, 0, :]
        phys_sum = self._pool_phys_summary_v25(node_dyn, edge_dyn_base, cross_ij, block_ij, m_mask, node_mask)

        s_in = torch.cat([h_anchor, h_mean, h_attn, defect_attn, phys_sum], dim=-1)

        s_h = silu_basic(self.score_norm(self.score_fc1(s_in)))
        s_h = silu_basic(self.score_fc2(s_h))
        layout_score = self.score_fc3(s_h) * self.score_inv_temp

        p_aux = self.phys_aux_fc2(silu_basic(self.phys_aux_fc1(s_in)))

        pref_in = s_in.detach() if (detach_pref and self.training) else s_in
        pr_h = silu_basic(self.pref_norm(self.pref_fc1(pref_in)))
        pref_score = self.pref_fc2(pr_h)

        return layout_score, node_defect_logits, p_aux, pref_score

    def forward(
        self,
        cond_feats: torch.Tensor,
        pose: torch.Tensor,
        adj: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        score, logits, phys_aux, pref_score = self.forward_batch(
            cond_feats.unsqueeze(0),
            pose.unsqueeze(0),
            adj.unsqueeze(0),
            node_mask=None,
            mov_mask=None,
            detach_pref=False,
        )
        return score.squeeze(0), logits.squeeze(0), phys_aux.squeeze(0), pref_score.squeeze(0)
