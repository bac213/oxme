"""GraphGPS ONNX-Opset-17 Compatible Models: SchLayoutGPS & SchCriticGNN.

Strict operator compliance (100% pure-Rust / TS ORT safe standard ops):
- ManualLayerNorm (ReduceMean / Sub / Mul / Add / Sqrt / Div)
- silu_basic: x * torch.sigmoid(x)
- Explicit MatMul / Reshape / Transpose / Softmax attention (NO FlashAttention / Einsum)
- Block-diagonal attn_mask during batched training; attn_mask=None in single-sheet ONNX export.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .sch_schema import (
    CRITIC_HIDDEN_DIM,
    CRITIC_NODE_FEAT_DIM,
    CRITIC_NUM_RELATIONS,
    NUM_CRITIC_DEFECTS,
    NUM_NET_POLICIES,
    SCH_BLOCK_EMB_DIM,
    SCH_HIDDEN_DIM,
    SCH_NODE_FEAT_DIM,
    SCH_NUM_RELATIONS,
    SCH_PIN_AXIS_OUT_DIM,
    SCH_PIN_SIDE_DIM,
    SCH_SLOT_PRIOR_DIM,
)


class ManualLayerNorm(nn.Module):
    """Explicit LayerNorm using ReduceMean/Sub/Mul/Add/Sqrt/Div for ONNX safety."""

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
    """Explicit x * sigmoid(x) without fused SiLU op."""
    return x * torch.sigmoid(x)


class SchGraphGPSLayer(nn.Module):
    """Edge-Biased Graph Transformer + Local Multi-Relational Gated MPNN."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        num_relations: int = 6,
        ffn_dim: int = 192,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must divide num_heads={num_heads}")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.num_relations = num_relations
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        # Local Multi-Rel Gated MPNN
        self.msg_proj = nn.Linear(hidden_dim * (num_relations + 1), hidden_dim)
        self.gate_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm_local = ManualLayerNorm(hidden_dim)

        # Global Edge-Biased MHSA
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.edge_bias = nn.Parameter(torch.zeros(num_heads, num_relations))
        self.attn_out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm_attn = ManualLayerNorm(hidden_dim)

        # Post-fusion FFN
        self.ffn1 = nn.Linear(hidden_dim, ffn_dim)
        self.ffn2 = nn.Linear(ffn_dim, hidden_dim)
        self.norm_ffn = ManualLayerNorm(hidden_dim)

        self.drop = nn.Dropout(dropout)
        self.attn_drop = nn.Dropout(dropout * 0.5)

    def forward(
        self,
        h: torch.Tensor,
        adj: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # 1. Local Multi-Rel MPNN
        parts = [h]
        for r in range(self.num_relations):
            parts.append(torch.matmul(adj[r], h))
        msg = silu_basic(self.msg_proj(torch.cat(parts, dim=-1)))
        gate = torch.sigmoid(self.gate_proj(torch.cat([h, msg], dim=-1)))
        h_loc = self.norm_local(h + self.drop(gate * msg))

        # 2. Global Edge-Biased MHSA
        n = h.shape[0]
        q = self.q_proj(h).reshape(n, self.num_heads, self.head_dim).transpose(0, 1)
        k = self.k_proj(h).reshape(n, self.num_heads, self.head_dim).transpose(0, 1)
        v = self.v_proj(h).reshape(n, self.num_heads, self.head_dim).transpose(0, 1)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        edge_b = torch.matmul(
            self.edge_bias, adj.reshape(self.num_relations, -1)
        ).reshape(self.num_heads, n, n)
        attn_scores = attn_scores + edge_b
        if attn_mask is not None:
            attn_scores = attn_scores + attn_mask.unsqueeze(0)

        attn_probs = self.attn_drop(torch.softmax(attn_scores, dim=-1))
        ctx = torch.matmul(attn_probs, v).transpose(0, 1).reshape(n, self.hidden_dim)
        h_glob = self.norm_attn(h + self.drop(self.attn_out_proj(ctx)))

        # 3. Balanced parameter-free fusion + FFN
        h_mid = 0.5 * (h_loc + h_glob)
        ffn_out = self.ffn2(self.drop(silu_basic(self.ffn1(h_mid))))
        return self.norm_ffn(h_mid + self.drop(ffn_out))


class SchLayoutGPS(nn.Module):
    """6-Layer 4-Head GraphGPS over bipartite Component-Net graph (< 8 MB ONNX).

    Outputs 5 coupled heads:
      1. block_pair_logits : [N, N] pairwise same-functional-block logits
      2. flow_coords       : [N, 2] [flow_rank_x in (0,1), rail_level_y in (-1,+1)]
      3. pin_axis_logits   : [N, 8] 5 axis_intent + 2 polarity_flip + 1 suggest_mirror_x
      4. net_policy_logits : [N, 3] (direct_wire, net_label, local_power_flag) coupled to block affinity
      5. slot_prior        : [N, 8] [attach_side(4), dist_grid_x, dist_grid_y, spacing_x, spacing_y]
    """

    def __init__(
        self,
        node_feat_dim: int = SCH_NODE_FEAT_DIM,
        pin_side_dim: int = SCH_PIN_SIDE_DIM,
        hidden_dim: int = SCH_HIDDEN_DIM,
        num_layers: int = 6,
        num_heads: int = 4,
        num_relations: int = SCH_NUM_RELATIONS,
        block_emb_dim: int = SCH_BLOCK_EMB_DIM,
        ffn_dim: int = 128,
        dropout: float = 0.22,
    ) -> None:
        super().__init__()
        in_dim = node_feat_dim + pin_side_dim
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.block_emb_dim = block_emb_dim
        self.block_scale = 1.0 / math.sqrt(float(block_emb_dim))

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.input_norm = ManualLayerNorm(hidden_dim)
        self.layers = nn.ModuleList(
            [
                SchGraphGPSLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    num_relations=num_relations,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        # Head 1: Functional Block Affinity (learned embedding + multi-hop signal structure)
        self.block_fc1 = nn.Linear(hidden_dim + in_dim, hidden_dim)
        self.block_norm = ManualLayerNorm(hidden_dim)
        self.block_drop = nn.Dropout(dropout)
        self.block_q_proj = nn.Linear(hidden_dim, block_emb_dim)
        self.block_k_proj = nn.Linear(hidden_dim, block_emb_dim)
        self.block_hop_w = nn.Parameter(torch.tensor([2.5, 2.0, 1.0, 0.5], dtype=torch.float32))
        self.block_bias = nn.Parameter(torch.zeros(1))

        # Head 2: Flow Coords [flow_rank_x, rail_level_y]
        self.flow_fc1 = nn.Linear(hidden_dim + in_dim, hidden_dim)
        self.flow_norm = ManualLayerNorm(hidden_dim)
        self.flow_drop = nn.Dropout(dropout)
        self.flow_fc2 = nn.Linear(hidden_dim, 2)

        # Head 3: Pin-Axis Intent (5) + Polarity Flip (2) + Mirror X (1) coupled to Pin0/Pin1 net flow & context
        self.pin_net_proj = nn.Linear(hidden_dim + in_dim, 32)
        self.pin_fc1 = nn.Linear(hidden_dim + in_dim + 10 + 64, hidden_dim)
        self.pin_norm = ManualLayerNorm(hidden_dim)
        self.pin_drop = nn.Dropout(dropout)
        self.pin_fc2 = nn.Linear(hidden_dim, SCH_PIN_AXIS_OUT_DIM)

        # Head 4: Block-Coupled Net Connection Policy (3)
        net_in_dim = hidden_dim + in_dim + block_emb_dim + 1 + 4  # h + x_in + var_blk + blk_spread + flow(2) + var_flow(2)
        self.net_fc1 = nn.Linear(net_in_dim, hidden_dim)
        self.net_norm = ManualLayerNorm(hidden_dim)
        self.net_drop = nn.Dropout(dropout)
        self.net_fc2 = nn.Linear(hidden_dim, NUM_NET_POLICIES)

        # Head 5: Slot Prior & Text/Whitespace Clearance (8)
        self.slot_fc1 = nn.Linear(hidden_dim + in_dim, hidden_dim)
        self.slot_norm = ManualLayerNorm(hidden_dim)
        self.slot_drop = nn.Dropout(dropout)
        self.slot_fc2 = nn.Linear(hidden_dim, SCH_SLOT_PRIOR_DIM)

    def forward(
        self,
        node_feats: torch.Tensor,
        adj: torch.Tensor,
        pin_side_feats: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_in = torch.cat([node_feats, pin_side_feats], dim=-1)
        h = self.input_norm(silu_basic(self.input_proj(x_in)))
        for layer in self.layers:
            h = layer(h, adj, attn_mask=attn_mask)

        hx = torch.cat([h, x_in], dim=-1)

        # Head 1: Pairwise functional block affinity + multi-hop signal adjacency bias
        bh = self.block_drop(silu_basic(self.block_norm(self.block_fc1(hx))))
        bq = self.block_q_proj(bh)
        bk = self.block_k_proj(bh)
        raw_pair = torch.matmul(bq, bk.transpose(0, 1)) * self.block_scale + self.block_bias
        a_sig = torch.clamp(adj[0] + adj[3] + 0.25 * adj[1], 0.0, 1.0)
        a_sig2 = torch.matmul(a_sig, a_sig)
        a_sig3 = torch.matmul(a_sig2, a_sig)
        a_sig4 = torch.matmul(a_sig2, a_sig2)
        hop_bias = (
            self.block_hop_w[0] * a_sig
            + self.block_hop_w[1] * a_sig2
            + self.block_hop_w[2] * a_sig3
            + self.block_hop_w[3] * a_sig4
        )
        block_pair_raw = 0.5 * (raw_pair + raw_pair.transpose(0, 1)) + hop_bias
        block_pair_logits = 0.5 * (block_pair_raw + block_pair_raw.transpose(0, 1))
        z_blk = 0.5 * (bq + bk)

        # Head 2: Flow coordinates
        fh = self.flow_drop(silu_basic(self.flow_norm(self.flow_fc1(hx))))
        flow_raw = self.flow_fc2(fh)
        flow_x = torch.sigmoid(flow_raw[:, 0:1])
        rail_y = torch.tanh(flow_raw[:, 1:2])
        flow_coords = torch.cat([flow_x, rail_y], dim=-1)

        # Head 3: Symbol-agnostic pin-axis intent + polarity + mirror coupled with Pin0/Pin1 flow delta & net context
        a6_deg = torch.clamp(adj[6].sum(dim=-1, keepdim=True), min=1e-8)
        a7_deg = torch.clamp(adj[7].sum(dim=-1, keepdim=True), min=1e-8)
        a6_norm = adj[6] / a6_deg
        a7_norm = adj[7] / a7_deg
        f_p0 = torch.matmul(a6_norm, flow_coords)
        f_p1 = torch.matmul(a7_norm, flow_coords)
        df_pin = f_p1 - f_p0
        df_abs = torch.sqrt(df_pin * df_pin + 1e-6)
        pn = silu_basic(self.pin_net_proj(hx))
        pn0 = torch.matmul(a6_norm, pn)
        pn1 = torch.matmul(a7_norm, pn)
        pn_sum = pn0 + pn1
        pn_diff = torch.sqrt((pn1 - pn0) * (pn1 - pn0) + 1e-6)
        pin_in = torch.cat([hx, flow_coords, f_p0, f_p1, df_pin, df_abs, pn_sum, pn_diff], dim=-1)
        ph = self.pin_drop(silu_basic(self.pin_norm(self.pin_fc1(pin_in))))
        pin_axis_logits = self.pin_fc2(ph)

        # Head 4: Block-coupled net connection policy
        # Aggregate incident component block & flow statistics onto each net node via adj[0..2]
        # V3 P0 fix: clamp_min(1e-8) prevents single-neighbor variance distortion (0.1875 -> 0.0)
        a_cn = adj[0] + adj[1] + adj[2]
        deg = torch.clamp(a_cn.sum(dim=-1, keepdim=True), min=1e-8)
        a_norm = a_cn / deg
        mu_blk = torch.matmul(a_norm, z_blk)
        var_blk = torch.clamp(torch.matmul(a_norm, z_blk * z_blk) - mu_blk * mu_blk, min=0.0)
        blk_spread = var_blk.sum(dim=-1, keepdim=True)

        mu_flow = torch.matmul(a_norm, flow_coords)
        var_flow = torch.clamp(torch.matmul(a_norm, flow_coords * flow_coords) - mu_flow * mu_flow, min=0.0)

        net_in = torch.cat([hx, var_blk, blk_spread, flow_coords, var_flow], dim=-1)
        nh = self.net_drop(silu_basic(self.net_norm(self.net_fc1(net_in))))
        net_policy_logits = self.net_fc2(nh)

        # Head 5: Peripheral attach slot & whitespace prior
        sh = self.slot_drop(silu_basic(self.slot_norm(self.slot_fc1(hx))))
        slot_prior = self.slot_fc2(sh)

        return block_pair_logits, flow_coords, pin_axis_logits, net_policy_logits, slot_prior


class SchCriticGNN(nn.Module):
    """4-Layer 4-Head Edge-Biased GraphGPS Critic over placed schematic geometry (< 5 MB ONNX).

    Outputs 2 heads:
      1. readability_score  : [1] global aesthetic readability score (or [B, 1] in batched training)
      2. node_defect_logits : [N, 6] per-component defect localization across 6 schematic failure modes
    """

    def __init__(
        self,
        in_dim: int = CRITIC_NODE_FEAT_DIM,
        hidden_dim: int = CRITIC_HIDDEN_DIM,
        num_layers: int = 4,
        num_heads: int = 4,
        num_relations: int = CRITIC_NUM_RELATIONS,
        num_defects: int = NUM_CRITIC_DEFECTS,
        ffn_dim: int = 192,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.input_norm = ManualLayerNorm(hidden_dim)
        self.layers = nn.ModuleList(
            [
                SchGraphGPSLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    num_relations=num_relations,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        # Node defect head (6-mode multi-label logits)
        self.def_fc1 = nn.Linear(hidden_dim + in_dim, hidden_dim)
        self.def_norm = ManualLayerNorm(hidden_dim)
        self.def_drop = nn.Dropout(dropout)
        self.def_fc2 = nn.Linear(hidden_dim, num_defects)

        # Global readability pooling & scoring head (attention pool + mean pool -> pure safe ops)
        self.pool_gate = nn.Linear(hidden_dim + in_dim, 1)
        self.score_fc1 = nn.Linear(hidden_dim * 2 + in_dim * 2, hidden_dim)
        self.score_norm = ManualLayerNorm(hidden_dim)
        self.score_fc2 = nn.Linear(hidden_dim, 1)

    def encode(
        self,
        geom_node_feats: torch.Tensor,
        geom_adj: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.input_norm(silu_basic(self.input_proj(geom_node_feats)))
        for layer in self.layers:
            h = layer(h, geom_adj, attn_mask=attn_mask)
        hx = torch.cat([h, geom_node_feats], dim=-1)
        dh = self.def_drop(silu_basic(self.def_norm(self.def_fc1(hx))))
        node_defect_logits = self.def_fc2(dh)
        return hx, node_defect_logits

    def forward_batch_graphs(
        self,
        geom_node_feats: torch.Tensor,
        geom_adj: torch.Tensor,
        attn_mask: torch.Tensor,
        graph_slices: List[Tuple[int, int]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Batched training forward returning per-graph [B] readability_scores and [N_tot, 6] defects."""
        hx, node_defect_logits = self.encode(geom_node_feats, geom_adj, attn_mask=attn_mask)
        gate_logits = self.pool_gate(hx)  # [N_tot, 1]
        scores: List[torch.Tensor] = []
        for s, e in graph_slices:
            hx_g = hx[s:e]
            mean_g = hx_g.mean(dim=0)
            w_g = torch.softmax(gate_logits[s:e], dim=0)
            attn_g = (w_g * hx_g).sum(dim=0)
            comb = torch.cat([mean_g, attn_g], dim=-1)
            sh = silu_basic(self.score_norm(self.score_fc1(comb)))
            scores.append(self.score_fc2(sh).squeeze(-1))
        return torch.stack(scores, dim=0), node_defect_logits

    def forward(
        self,
        geom_node_feats: torch.Tensor,
        geom_adj: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-sheet ONNX forward (exact pure-standard ops)."""
        hx, node_defect_logits = self.encode(geom_node_feats, geom_adj, attn_mask=None)
        mean_g = hx.mean(dim=0)
        w_g = torch.softmax(self.pool_gate(hx), dim=0)
        attn_g = (w_g * hx).sum(dim=0)
        comb = torch.cat([mean_g, attn_g], dim=-1)
        sh = silu_basic(self.score_norm(self.score_fc1(comb)))
        readability_score = self.score_fc2(sh)  # shape [1]
        return readability_score, node_defect_logits
