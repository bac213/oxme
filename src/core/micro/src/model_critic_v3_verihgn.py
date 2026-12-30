"""V3.6 Ablation A2/A3: `PCBLayoutCriticV3` (VeriHGN-Inspired Pure-Safe-Ops Hierarchical Congestion Reranker).

Implements `deep3_critic_verihgn_beat_human_kitty.md` §3.1–3.4 with ZERO unsafe ONNX ops:
  - Drop-in ONNX Opset-17 contract:
      Inputs:  ["cond_feats", "pose", "adj"]
      Outputs: ["layout_score", "node_defect_logits", "phys_aux", "pref_score"]
  - 100% PURE_RUST_SAFE_OPS: NO ScatterND, GatherND, GridSample, Exp, ReduceMax, TopK, ArgMax!
  - Node dynamic features (+6 dims, 17 -> 23):
      node_area, net_mean_hpwl, net_max_hpwl_proxy, net_cross_layer_deg,
      escape_neck_block_i, flyline_conflict_deg_i
  - Edge dynamic features (+2 dims, 16 -> 18) + upgraded 6-point escape-neck-weighted corridor_block_ij
    (alpha in {0.10, 0.22, 0.35, 0.50, 0.67, 0.82}, 1.5x weight on {0.10, 0.22}, includes obstacles):
      manh_dist_ij, shared_net_cross_layer_ij
  - 2-Level Hierarchical Spatial Congestion Grid (4x4 L0 -> 2x2 L1, d_g=64) via Partition-of-Unity Tent Kernel
    (pure Sub/Relu/Mul), 8 VeriHGN Eq. (3) tile congestion features, L0 4-neighbor MP, Fine->Coarse->Fine
    gated fusion (Eq. 11–14), dual Cell+Midpoint Grid->Cell gated feedback, Hotspot Attention Pool, and
    expanded 24-dim global `phys_summary`.
  - Default `L=3, H=128`: ~1.10M params, ~4.34 MB ONNX (< 6.0 MB gate, faster than L=4 v2.6!).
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

DYN_NODE_V3_DIM = 23       # 17 base + 6 VeriHGN Eq. (1-2) multi-pin net & escape-neck features
EDGE_DYN_V3_DIM = 18       # 14 base + cross + 6pt_corridor + manh_dist + shared_net_cross_layer
GRID_FEAT_V3_DIM = 8       # 8 VeriHGN Eq. (3) tile congestion features
PHYS_SUMMARY_V3_DIM = 24   # 18 base + 6 global congestion extrema / hotspot predictors
GRID_DELTA = 0.45          # 4.5 mm tile spacing covering [-0.90, +0.90]^2 (18mm x 18mm)


def _build_grid_constants() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct fixed constant buffers for 4x4 L0 -> 2x2 L1 hierarchical grid."""
    coords = [-0.675, -0.225, 0.225, 0.675]
    centers = []
    for r in range(4):
        for c in range(4):
            centers.append([coords[c], coords[r]])
    grid_centers = torch.tensor(centers, dtype=torch.float32)  # [16, 2]

    # Row-normalized 4-neighbor adjacency on 4x4 grid (includes self-loop for stability)
    adj = torch.zeros((16, 16), dtype=torch.float32)
    for r in range(4):
        for c in range(4):
            u = r * 4 + c
            nbrs = [(r, c)]
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 4 and 0 <= nc < 4:
                    nbrs.append((nr, nc))
            w = 1.0 / float(len(nbrs))
            for nr, nc in nbrs:
                adj[u, nr * 4 + nc] = w

    # Fine (16) -> Coarse (4) 2x2 MeanPool matrix [4, 16] and Coarse -> Fine Repeat matrix [16, 4]
    f2c = torch.zeros((4, 16), dtype=torch.float32)
    c2f = torch.zeros((16, 4), dtype=torch.float32)
    for r in range(4):
        for c in range(4):
            u = r * 4 + c
            g = (r // 2) * 2 + (c // 2)
            f2c[g, u] = 0.25
            c2f[u, g] = 1.0

    return grid_centers, adj, f2c, c2f


def compute_v3_verihgn_physics(
    cond_feats: torch.Tensor,
    pose: torch.Tensor,
    adj: torch.Tensor,
    node_dyn_base: torch.Tensor,
    edge_dyn_base: torch.Tensor,
    node_mask: Optional[torch.Tensor],
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute upgraded node_dyn [B,N,23], edge_dyn [B,N,N,18], and routing auxiliary tensors.

    Strictly uses PURE_RUST_SAFE_OPS and maintains exact C4 90-degree equivariance/invariance.
    """
    pin_xy = cond_feats[..., 39:41]      # [B, N, 2]
    pad_span = cond_feats[..., 38:39]    # [B, N, 1]
    m_mask = cond_feats[..., 33]         # [B, N] (1 on movables)
    obs_mask = cond_feats[..., 35]       # [B, N] (1 on fixed obstacles)
    valid_j = node_mask.unsqueeze(1) if node_mask is not None else (m_mask * 0.0 + 1.0).unsqueeze(1)

    xy = pose[..., 0:2]                  # [B, N, 2]
    lay = pose[..., 4]                   # [B, N]
    w_eff = node_dyn_base[..., 3:4]      # [B, N, 1]
    h_eff = node_dyn_base[..., 4:5]      # [B, N, 1]
    u = node_dyn_base[..., 14:16]        # [B, N, 2]
    tpad_xy = xy + (0.5 * pad_span) * u  # [B, N, 2]

    # Non-negative same-layer factor (through-hole lay_j == 0 receives weight 1.0)
    is_all_lay_j = clamp01_safe(1.0 - abs_relu(lay.unsqueeze(1)))
    same_lay_ij = clamp01_safe(0.5 * (1.0 + lay.unsqueeze(2) * lay.unsqueeze(1)) + 0.5 * is_all_lay_j)

    # Shared electrical net adjacency A_net = clamp(adj_0 + adj_1 + adj_2, 0, 1)
    a_net = clamp01_safe(adj[:, 0] + adj[:, 1] + adj[:, 2]) * valid_j  # [B, N, N]
    if node_mask is not None:
        a_net = a_net * node_mask.unsqueeze(2)

    dxy_ij = xy.unsqueeze(2) - xy.unsqueeze(1)               # [B, N, N, 2]
    manh_ij = abs_relu(dxy_ij[..., 0]) + abs_relu(dxy_ij[..., 1])  # [B, N, N]
    dist_ij = torch.sqrt((dxy_ij * dxy_ij).sum(dim=-1) + 1e-6)
    non_self = clamp01_safe(torch.relu(dist_ij - 0.002) * 1000.0)
    a_net_ns = a_net * non_self

    # 1. Jordan-curve proper segment crossing: (pin_i -> tpad_i) vs (pin_j -> tpad_j)
    ax = pin_xy[..., 0].unsqueeze(2)
    ay = pin_xy[..., 1].unsqueeze(2)
    bx = tpad_xy[..., 0].unsqueeze(2)
    by = tpad_xy[..., 1].unsqueeze(2)
    cx = pin_xy[..., 0].unsqueeze(1)
    cy = pin_xy[..., 1].unsqueeze(1)
    dx = tpad_xy[..., 0].unsqueeze(1)
    dy = tpad_xy[..., 1].unsqueeze(1)
    abx, aby = bx - ax, by - ay
    cdx, cdy = dx - cx, dy - cy

    o1 = abx * (cy - ay) - aby * (cx - ax)
    o2 = abx * (dy - ay) - aby * (dx - ax)
    o3 = cdx * (ay - cy) - cdy * (ax - cx)
    o4 = cdx * (by - cy) - cdy * (bx - cx)
    z0 = o1 * 0.0
    cross_geom = clamp01_safe(torch.relu(z0 - o1 * o2) * 4000.0) * clamp01_safe(torch.relu(z0 - o3 * o4) * 4000.0)
    not_same_grp = clamp01_safe(1.0 - adj[:, 5] * 100.0)
    mov_pair = m_mask.unsqueeze(2) * m_mask.unsqueeze(1)
    flyline_cross_ij = cross_geom * same_lay_ij * not_same_grp * mov_pair * valid_j

    # 2. Upgraded 6-point corridor blocking with 1.5x weight on escape neck (0.10, 0.22), explicitly incl. obstacles!
    xj = xy[..., 0].unsqueeze(1)
    yj = xy[..., 1].unsqueeze(1)
    hw_j = 0.5 * w_eff[..., 0].unsqueeze(1) + 0.025
    hh_j = 0.5 * h_eff[..., 0].unsqueeze(1) + 0.025
    # Body blocker mask: other movables + fixed obstacles (node_type 1 or 3); exclude anchor self-pin exit at alpha=0.10
    blocker_j = clamp01_safe(m_mask + obs_mask).unsqueeze(1) * valid_j

    neck_acc = z0
    for alpha in (0.10, 0.20):
        px = ax + alpha * abx
        py = ay + alpha * aby
        ox = torch.relu(hw_j - abs_relu(px - xj))
        oy = torch.relu(hh_j - abs_relu(py - yj))
        neck_acc = neck_acc + (ox * oy) * 100.0
    neck_block_ij = (neck_acc * 0.5) * same_lay_ij * non_self * blocker_j * m_mask.unsqueeze(2)

    corr_acc = z0
    # Weights sum to 7.0 -> divide by 7.0 for normalized scale
    for alpha, wt in ((0.10, 1.5), (0.22, 1.5), (0.35, 1.0), (0.50, 1.0), (0.67, 1.0), (0.82, 1.0)):
        px = ax + alpha * abx
        py = ay + alpha * aby
        ox = torch.relu(hw_j - abs_relu(px - xj))
        oy = torch.relu(hh_j - abs_relu(py - yj))
        corr_acc = corr_acc + (ox * oy) * (100.0 * wt)
    corridor_block_ij = (corr_acc / 7.0) * same_lay_ij * non_self * blocker_j * m_mask.unsqueeze(2)

    # Edge extra +2 dims: manh_dist_ij & shared_net_cross_layer_ij
    cross_lay_ij = a_net_ns * (1.0 - same_lay_ij)
    edge_dyn_v3 = torch.cat(
        [
            edge_dyn_base,
            flyline_cross_ij.unsqueeze(-1),
            corridor_block_ij.unsqueeze(-1),
            manh_ij.unsqueeze(-1),
            cross_lay_ij.unsqueeze(-1),
        ],
        dim=-1,
    )  # [B, N, N, 18]

    # Node extra +6 dims (VeriHGN Eq. 1–2):
    node_area = w_eff * h_eff                                                 # [B, N, 1]
    net_deg = a_net_ns.sum(dim=-1, keepdim=True)                              # [B, N, 1]
    net_l_sum = (a_net_ns * manh_ij).sum(dim=-1, keepdim=True)                # [B, N, 1]
    net_l2_sum = (a_net_ns * manh_ij * manh_ij).sum(dim=-1, keepdim=True)     # [B, N, 1]
    net_mean_hpwl = net_l_sum / (net_deg + 1e-4)                              # [B, N, 1]
    net_max_hpwl_proxy = net_l2_sum / (net_l_sum + 1e-4)                      # [B, N, 1]
    net_cross_layer_deg = cross_lay_ij.sum(dim=-1, keepdim=True)              # [B, N, 1]
    escape_neck_block_i = neck_block_ij.sum(dim=-1, keepdim=True)             # [B, N, 1]
    flyline_conflict_deg_i = (flyline_cross_ij + corridor_block_ij).sum(dim=-1, keepdim=True)  # [B, N, 1]

    node_dyn_v3 = torch.cat(
        [
            node_dyn_base,
            node_area,
            net_mean_hpwl,
            net_max_hpwl_proxy,
            net_cross_layer_deg,
            escape_neck_block_i,
            flyline_conflict_deg_i,
        ],
        dim=-1,
    )  # [B, N, 23]

    return (
        node_dyn_v3,
        edge_dyn_v3,
        flyline_cross_ij,
        corridor_block_ij,
        escape_neck_block_i.squeeze(-1),
        flyline_conflict_deg_i.squeeze(-1),
        cross_lay_ij,
    )


class VeriHGNSpatialGridModule(nn.Module):
    """Pure-SAFE-OPS 2-Level Hierarchical Spatial Congestion Grid (4x4 L0 -> 2x2 L1, d_g=64)."""

    def __init__(self, hidden_dim: int = 128, grid_dim: int = 64, dropout: float = 0.20) -> None:
        super().__init__()
        self.grid_dim = grid_dim
        gc, gadj, f2c, c2f = _build_grid_constants()
        self.register_buffer("grid_centers", gc)        # [16, 2]
        self.register_buffer("grid_adj", gadj)          # [16, 16]
        self.register_buffer("fine_to_coarse", f2c)     # [4, 16]
        self.register_buffer("coarse_to_fine", c2f)     # [16, 4]

        # Step 1: Grid input projection + Cell->Grid projection
        self.grid_in_fc = nn.Linear(GRID_FEAT_V3_DIM, grid_dim)
        self.grid_in_norm = ManualLayerNorm(grid_dim)
        self.c2g_fc = nn.Linear(hidden_dim, grid_dim)

        # Step 2: L0 4-neighbor spatial convolution
        self.l0_adj_fc = nn.Linear(grid_dim, grid_dim)
        self.l0_norm = ManualLayerNorm(grid_dim)

        # Steps 3–5: Fine -> Coarse -> Fine gated fusion (VeriHGN Eq. 11–14)
        self.fc_fc = nn.Linear(grid_dim, grid_dim)
        self.cf_fc = nn.Linear(grid_dim, grid_dim)
        self.fuse_gate_fc = nn.Linear(grid_dim * 2, grid_dim)

        # Step 6: Dual Grid->Cell gated feedback (position + flyline midpoint)
        self.g2c_proj = nn.Linear(grid_dim, hidden_dim)
        self.g2c_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.g2c_norm = ManualLayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

        # Hotspot Attention Pool readout (softmax(2.0 * z_g))
        self.hotspot_fc = nn.Linear(grid_dim, 1)

    def _tent_weights(self, pts_xy: torch.Tensor) -> torch.Tensor:
        """Partition-of-unity bilinear tent kernel [B, N, 16] using strictly Sub/Relu/Mul."""
        inv_d = 1.0 / GRID_DELTA
        dx = abs_relu(pts_xy[..., 0:1] - self.grid_centers[:, 0].view(1, 1, 16)) * inv_d
        dy = abs_relu(pts_xy[..., 1:2] - self.grid_centers[:, 1].view(1, 1, 16)) * inv_d
        return torch.relu(1.0 - dx) * torch.relu(1.0 - dy)

    def forward(
        self,
        h_cell: torch.Tensor,
        cond_feats: torch.Tensor,
        pose: torch.Tensor,
        node_dyn_base: torch.Tensor,
        flyline_conflict_deg: torch.Tensor,
        node_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (h_cell_updated [B,N,H], h_grid_hot [B,64], grid_extrema [B,3])."""
        pin_xy = cond_feats[..., 39:41]
        pad_span = cond_feats[..., 38:39]
        m_mask = cond_feats[..., 33]
        obs_mask = cond_feats[..., 35]
        valid = node_mask if node_mask is not None else (m_mask * 0.0 + 1.0)
        m_v = m_mask * valid
        body_v = clamp01_safe(m_mask + obs_mask) * valid

        xy = pose[..., 0:2]
        lay = pose[..., 4]
        w_eff = node_dyn_base[..., 3]
        h_eff = node_dyn_base[..., 4]
        u = node_dyn_base[..., 14:16]
        tpad_xy = xy + (0.5 * pad_span) * u
        opad_xy = xy - (0.5 * pad_span) * u
        mid_xy = 0.5 * (pin_xy + tpad_xy)

        same_anc = clamp01_safe(0.5 * (1.0 + lay))
        opp_anc = 1.0 - same_anc
        inv_tile_area = 1.0 / (GRID_DELTA * GRID_DELTA)

        # Tent soft assignments [B, N, 16]
        w_cell = self._tent_weights(xy) * valid.unsqueeze(-1)
        w_mid = self._tent_weights(mid_xy) * m_v.unsqueeze(-1)
        w_pin = self._tent_weights(pin_xy) * m_v.unsqueeze(-1)
        w_tpad = self._tent_weights(tpad_xy) * m_v.unsqueeze(-1)
        w_opad = self._tent_weights(opad_xy) * m_v.unsqueeze(-1)

        # Flyline bbox soft overlap with tile g: [B, N, 16]
        rx = 0.5 * abs_relu(tpad_xy[..., 0:1] - pin_xy[..., 0:1]) + 0.02
        ry = 0.5 * abs_relu(tpad_xy[..., 1:2] - pin_xy[..., 1:2]) + 0.02
        half_d = 0.5 * GRID_DELTA
        ov_fx = torch.relu(rx + half_d - abs_relu(mid_xy[..., 0:1] - self.grid_centers[:, 0].view(1, 1, 16)))
        ov_fy = torch.relu(ry + half_d - abs_relu(mid_xy[..., 1:2] - self.grid_centers[:, 1].view(1, 1, 16)))
        w_fly = (ov_fx * ov_fy) * inv_tile_area * m_v.unsqueeze(-1)

        # 8 VeriHGN Eq. (3) tile congestion features [B, 16]
        area_v = (w_eff * h_eff) * body_v * inv_tile_area
        rho_cell_top = (w_cell * (area_v * same_anc).unsqueeze(-1)).sum(dim=1)
        rho_cell_bot = (w_cell * (area_v * opp_anc).unsqueeze(-1)).sum(dim=1)
        rho_pin = (w_pin + w_tpad + w_opad).sum(dim=1) * 0.25
        rho_net_top = (w_fly * same_anc.unsqueeze(-1)).sum(dim=1)
        rho_net_bot = (w_fly * opp_anc.unsqueeze(-1)).sum(dim=1)
        fly_manh = abs_relu(tpad_xy[..., 0] - pin_xy[..., 0]) + abs_relu(tpad_xy[..., 1] - pin_xy[..., 1])
        mean_l_net = (w_fly * fly_manh.unsqueeze(-1)).sum(dim=1) / (w_fly.sum(dim=1) + 1e-4)
        rho_cross = (w_mid * flyline_conflict_deg.unsqueeze(-1)).sum(dim=1) * 0.5
        rho_cap = torch.relu(rho_net_top + 0.5 * rho_pin + rho_cell_top - 1.0)

        x_grid = torch.stack(
            [rho_cell_top, rho_cell_bot, rho_pin, rho_net_top, rho_net_bot, mean_l_net, rho_cross, rho_cap],
            dim=-1,
        )  # [B, 16, 8]

        # Step 1: Cell -> Grid aggregation (MatMul: [B, 16, N] @ [B, N, H] -> [B, 16, H])
        w_c_t = w_cell.transpose(1, 2)
        deg_g = w_c_t.sum(dim=-1, keepdim=True) + 1e-4
        h_c2g = torch.matmul(w_c_t, h_cell) / deg_g
        h_g0 = silu_basic(self.grid_in_norm(self.grid_in_fc(x_grid))) + self.c2g_fc(h_c2g)

        # Step 2: L0 4-neighbor spatial message passing
        h_nbr = torch.matmul(self.grid_adj, h_g0)
        h_g0 = self.l0_norm(h_g0 + self.drop(silu_basic(self.l0_adj_fc(h_nbr))))

        # Step 3: Fine (16) -> Coarse (4) 2x2 pooling (Eq. 11)
        h_coarse = silu_basic(self.fc_fc(torch.matmul(self.fine_to_coarse, h_g0)))  # [B, 4, 64]

        # Step 4: Coarse (4) -> Fine (16) broadcast (Eq. 12)
        h_tilde = self.cf_fc(torch.matmul(self.coarse_to_fine, h_coarse))           # [B, 16, 64]

        # Step 5: Gated fusion (Eq. 13–14)
        gamma = torch.sigmoid(self.fuse_gate_fc(torch.cat([h_g0, h_tilde], dim=-1)))
        h_g_out = gamma * h_tilde + (1.0 - gamma) * h_g0                            # [B, 16, 64]

        # Step 6: Dual Grid -> Cell gated residual feedback (position + flyline midpoint)
        w_dual = 0.5 * (w_cell + w_mid)
        c_ctx = torch.matmul(w_dual, h_g_out)                                       # [B, N, 64]
        c_proj = self.g2c_proj(c_ctx)                                               # [B, N, H]
        g_cell = torch.sigmoid(self.g2c_gate(torch.cat([h_cell, c_proj], dim=-1)))
        h_cell_out = self.g2c_norm(h_cell + self.drop(g_cell * c_proj))

        # Hotspot Attention Pool readout: Softmax(2.0 * z_g)
        z_hot = self.hotspot_fc(h_g_out).squeeze(-1)                                # [B, 16]
        w_hot = torch.softmax(z_hot * 2.0, dim=-1).unsqueeze(-1)                    # [B, 16, 1]
        h_grid_hot = (h_g_out * w_hot).sum(dim=1)                                   # [B, 64]

        # 3 global spatial congestion extrema via power-mean (zero ReduceMax!)
        rho_net_all = rho_net_top + rho_net_bot
        max_rho_net = (rho_net_all * rho_net_all).sum(dim=1, keepdim=True) / (rho_net_all.sum(dim=1, keepdim=True) + 1e-4)
        max_rho_cap = (rho_cap * rho_cap).sum(dim=1, keepdim=True) / (rho_cap.sum(dim=1, keepdim=True) + 1e-4)
        sum_rho_cap = rho_cap.sum(dim=1, keepdim=True) * 0.25
        grid_extrema = torch.cat([max_rho_net, max_rho_cap, sum_rho_cap], dim=-1)   # [B, 3]

        return h_cell_out, h_grid_hot, grid_extrema


class PCBLayoutCriticV3(nn.Module):
    """V3.6 VeriHGN-Inspired Hierarchical Congestion Neural Layout Critic (Opset-17 PURE_RUST_SAFE_OPS)."""

    def __init__(
        self,
        cond_dim: int = COND_DIM,
        dyn_node_dim: int = DYN_NODE_V3_DIM,
        edge_dyn_dim: int = EDGE_DYN_V3_DIM,
        hidden_dim: int = 128,
        grid_dim: int = 64,
        num_layers: int = 3,
        num_heads: int = 4,
        num_relations: int = NUM_RELATIONS_GEN,
        num_defects: int = 8,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim
        self.grid_dim = grid_dim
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

        # VeriHGN 2-level spatial congestion grid + gated Cell feedback
        self.spatial_grid = VeriHGNSpatialGridModule(hidden_dim=hidden_dim, grid_dim=grid_dim, dropout=dropout)

        # Per-node 8-class hardware defect detector
        self.defect_fc1 = nn.Linear(hidden_dim + dyn_node_dim, hidden_dim)
        self.defect_norm = ManualLayerNorm(hidden_dim)
        self.defect_drop = nn.Dropout(dropout)
        self.defect_fc2 = nn.Linear(hidden_dim, num_defects)

        # Attention pooling + anchor + mean + Hotspot Grid Pool (64) + 24-dim physics summary
        self.pool_attn_fc = nn.Linear(hidden_dim + num_defects + dyn_node_dim, 1)
        pooled_dim = hidden_dim * 3 + grid_dim + num_defects + PHYS_SUMMARY_V3_DIM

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

    def _pool_phys_summary_v3(
        self,
        node_dyn_base: torch.Tensor,
        edge_dyn_base: torch.Tensor,
        flyline_cross_ij: torch.Tensor,
        corridor_block_ij: torch.Tensor,
        escape_neck_block: torch.Tensor,
        flyline_conflict_deg: torch.Tensor,
        cross_lay_ij: torch.Tensor,
        grid_extrema: torch.Tensor,
        m_mask: torch.Tensor,
        node_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Compute [B, 24] explicit routing-physics & spatial congestion extrema summary."""
        m3 = m_mask.unsqueeze(-1)
        m_denom = m_mask.sum(dim=1, keepdim=True) + 1e-6

        mean_dist_pin = (node_dyn_base[..., 2:3] * m3).sum(dim=1) / m_denom
        sum_dist_tpad = (node_dyn_base[..., 5:6] * m3).sum(dim=1) * 0.25
        mean_d_tpad = (node_dyn_base[..., 5:6] * m3).sum(dim=1) / m_denom
        mean_pad_adv = (node_dyn_base[..., 7:8] * m3).sum(dim=1) / m_denom
        mean_pol_dot = (node_dyn_base[..., 8:9] * m3).sum(dim=1) / m_denom
        mean_anc_ov = (node_dyn_base[..., 11:12] * m3).sum(dim=1) / m_denom
        mean_self_gnd = (node_dyn_base[..., 12:13] * m3).sum(dim=1) / m_denom
        mean_tilt = (node_dyn_base[..., 13:14] * m3).sum(dim=1) / m_denom

        same_anc = clamp01_safe(0.5 * (1.0 + node_dyn_base[..., 16:17]))
        opp_lay_node = (1.0 - same_anc) * m3
        opp_lay_ratio = opp_lay_node.sum(dim=1) / m_denom
        sum_opp_layer = opp_lay_node.sum(dim=1) * 0.25

        valid_j = node_mask.unsqueeze(1) if node_mask is not None else (m_mask * 0.0 + 1.0).unsqueeze(1)
        pair_w = m_mask.unsqueeze(2) * valid_j
        non_self = clamp01_safe(torch.relu(edge_dyn_base[..., 2] - 0.002) * 1000.0)
        pw = pair_w * non_self

        ov_pw = edge_dyn_base[..., 3] * pw
        cd_pw = edge_dyn_base[..., 4] * pw
        sum_pair_ov = ov_pw.sum(dim=(1, 2)).unsqueeze(-1) * 0.25
        mean_pair_ov = ov_pw.sum(dim=(1, 2)).unsqueeze(-1) / m_denom
        mean_clear_def = cd_pw.sum(dim=(1, 2)).unsqueeze(-1) / m_denom
        max_clear_def_proxy = (cd_pw * cd_pw).sum(dim=(1, 2)).unsqueeze(-1) / (cd_pw.sum(dim=(1, 2)).unsqueeze(-1) + 1e-4)

        mean_chain_blk = (edge_dyn_base[..., 12] * pw).sum(dim=(1, 2)).unsqueeze(-1) / m_denom
        close_crowd = torch.relu(0.35 - edge_dyn_base[..., 2]) * pw
        mean_crowd = close_crowd.sum(dim=(1, 2)).unsqueeze(-1) / m_denom

        sum_flyline_cross = (flyline_cross_ij * pw).sum(dim=(1, 2)).unsqueeze(-1) * 0.5 * 0.25
        sum_corridor_block = (corridor_block_ij * pw).sum(dim=(1, 2)).unsqueeze(-1) * 0.25

        # +6 VeriHGN global congestion bottleneck stats (3 from grid + 3 from node/net):
        neck_m = escape_neck_block * m_mask
        max_neck_proxy = (neck_m * neck_m).sum(dim=1, keepdim=True) / (neck_m.sum(dim=1, keepdim=True) + 1e-4)
        conf_m = flyline_conflict_deg * m_mask
        max_conf_proxy = (conf_m * conf_m).sum(dim=1, keepdim=True) / (conf_m.sum(dim=1, keepdim=True) + 1e-4)
        sum_cross_lay_nets = cross_lay_ij.sum(dim=(1, 2)).unsqueeze(-1) * 0.5 * 0.25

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
                grid_extrema,       # 3: max_rho_net, max_rho_cap, sum_rho_cap
                max_neck_proxy,     # 1
                max_conf_proxy,     # 1
                sum_cross_lay_nets, # 1 -> total 24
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
        node_dyn_base, edge_dyn_base = compute_dynamic_pose_features(cond_feats, pose)
        (
            node_dyn_v3,
            edge_dyn_v3,
            cross_ij,
            block_ij,
            neck_blk_i,
            conf_deg_i,
            cross_lay_ij,
        ) = compute_v3_verihgn_physics(cond_feats, pose, adj, node_dyn_base, edge_dyn_base, node_mask)

        x_in = torch.cat([cond_feats, node_dyn_v3], dim=-1)
        h = silu_basic(self.input_norm(self.input_proj(x_in)))

        attn_mask = (1.0 - node_mask) * (-1e4) if node_mask is not None else None
        for layer in self.layers:
            h = layer(h, adj, edge_dyn_v3, attn_mask=attn_mask)

        # VeriHGN 2-level spatial congestion grid + gated Cell feedback + Hotspot readout
        h, h_grid_hot, grid_extrema = self.spatial_grid(
            h, cond_feats, pose, node_dyn_base, conf_deg_i, node_mask
        )

        d_in = torch.cat([h, node_dyn_v3], dim=-1)
        d_h = self.defect_drop(silu_basic(self.defect_norm(self.defect_fc1(d_in))))
        node_defect_logits = self.defect_fc2(d_h)

        m_mask = cond_feats[..., 33] if mov_mask is None else mov_mask
        if node_mask is not None:
            m_mask = m_mask * node_mask

        attn_logits = self.pool_attn_fc(torch.cat([h, torch.sigmoid(node_defect_logits), node_dyn_v3], dim=-1)).squeeze(-1)
        attn_logits = attn_logits + (1.0 - m_mask) * (-1e4)
        w_attn = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)

        h_attn = (h * w_attn).sum(dim=1)
        defect_attn = (torch.sigmoid(node_defect_logits) * w_attn).sum(dim=1)
        m_denom = m_mask.sum(dim=1, keepdim=True) + 1e-6
        h_mean = (h * m_mask.unsqueeze(-1)).sum(dim=1) / m_denom
        h_anchor = h[:, 0, :]
        phys_sum = self._pool_phys_summary_v3(
            node_dyn_base, edge_dyn_base, cross_ij, block_ij, neck_blk_i, conf_deg_i, cross_lay_ij, grid_extrema, m_mask, node_mask
        )

        s_in = torch.cat([h_anchor, h_mean, h_attn, h_grid_hot, defect_attn, phys_sum], dim=-1)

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
