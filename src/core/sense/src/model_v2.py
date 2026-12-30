"""v2 SubcircuitGPSv2 & Baseline Models (ONNX opset 17 & pure-Rust gnn.rs compatible).

Strict operator compliance:
- NO LayerNormalization op -> ManualLayerNorm (ReduceMean/Sub/Mul/Add/Sqrt/Div)
- NO fused SiLU op -> x * torch.sigmoid(x)
- NO ScaledDotProductAttention / FlashAttention / Einsum -> explicit MatMul, Reshape, Transpose, Add, Mul, Softmax
- Exact module attribute names for zero-dependency pure-Rust protobuf weight loader
- Block-diagonal batch training uses attn_mask [N_tot, N_tot] (0.0 within graph, -1e4 across graphs);
  single-graph ONNX export uses attn_mask=None with <1e-6 numerical equivalence.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from .model import ManualLayerNorm, silu_basic
from .schema import GRAPH_EMB_DIM, NODE_FEAT_DIM, NUM_RELATIONS, NUM_ROLES
from .schema_v2 import PAIR_FEAT_DIM_V2, PLACEMENT_PRIOR_DIM


class SubcircuitGPSLayer(nn.Module):
    """Single GraphGPS block: Local 4-Rel Gated MPNN + Global Edge-Biased MHSA + FFN."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        num_relations: int = NUM_RELATIONS,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.num_relations = num_relations
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        # Local 4-relation gated MPNN branch (exact attribute names per V2_SPEC.md)
        self.msg_proj = nn.Linear(hidden_dim * (num_relations + 1), hidden_dim)
        self.gate_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm_local = ManualLayerNorm(hidden_dim)

        # Global edge-biased Multi-Head Self-Attention branch
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.edge_bias = nn.Parameter(torch.zeros(num_heads, num_relations))
        self.attn_out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm_attn = ManualLayerNorm(hidden_dim)

        # Post-fusion FFN
        self.ffn1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.ffn2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm_ffn = ManualLayerNorm(hidden_dim)

        self.drop = nn.Dropout(dropout)
        self.attn_drop = nn.Dropout(dropout * 0.5)

    def forward(
        self,
        h: torch.Tensor,
        adj: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # 1. Local 4-Rel MPNN branch (adj is block-diagonal in batched mode -> zero cross-graph leak)
        parts = [h]
        for r in range(self.num_relations):
            parts.append(torch.matmul(adj[r], h))
        msg = silu_basic(self.msg_proj(torch.cat(parts, dim=-1)))
        gate = torch.sigmoid(self.gate_proj(torch.cat([h, msg], dim=-1)))
        h_loc = self.norm_local(h + self.drop(gate * msg))

        # 2. Global Edge-Biased MHSA branch
        n = h.shape[0]
        q = self.q_proj(h).reshape(n, self.num_heads, self.head_dim).transpose(0, 1)
        k = self.k_proj(h).reshape(n, self.num_heads, self.head_dim).transpose(0, 1)
        v = self.v_proj(h).reshape(n, self.num_heads, self.head_dim).transpose(0, 1)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        # Structural edge bias B[h, i, j] = sum_r edge_bias[h, r] * adj[r, i, j]
        edge_b = torch.matmul(self.edge_bias, adj.reshape(self.num_relations, -1)).reshape(
            self.num_heads, n, n
        )
        attn_scores = attn_scores + edge_b
        if attn_mask is not None:
            attn_scores = attn_scores + attn_mask.unsqueeze(0)

        attn_probs = self.attn_drop(torch.softmax(attn_scores, dim=-1))
        ctx = torch.matmul(attn_probs, v).transpose(0, 1).reshape(n, self.hidden_dim)
        h_glob = self.norm_attn(h + self.drop(self.attn_out_proj(ctx)))

        # 3. Balanced parameter-free GraphGPS fusion + FFN
        h_mid = 0.5 * (h_loc + h_glob)
        ffn_out = self.ffn2(self.drop(silu_basic(self.ffn1(h_mid))))
        return self.norm_ffn(h_mid + self.drop(ffn_out))


class SubcircuitGPSv2(nn.Module):
    """4-Head GraphGPS v2 model for role, ownership, embedding, and placement prior."""

    def __init__(
        self,
        in_dim: int = NODE_FEAT_DIM,
        hidden_dim: int = 128,
        num_layers: int = 6,
        num_heads: int = 4,
        num_relations: int = NUM_RELATIONS,
        pair_feat_dim: int = PAIR_FEAT_DIM_V2,
        num_roles: int = NUM_ROLES,
        graph_emb_dim: int = GRAPH_EMB_DIM,
        prior_dim: int = PLACEMENT_PRIOR_DIM,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.input_norm = ManualLayerNorm(hidden_dim)
        self.layers = nn.ModuleList(
            [
                SubcircuitGPSLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    num_relations=num_relations,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        # Head 1: 10-class role logits
        self.role_fc1 = nn.Linear(hidden_dim + in_dim, hidden_dim)
        self.role_norm = ManualLayerNorm(hidden_dim)
        self.role_drop = nn.Dropout(dropout)
        self.role_fc2 = nn.Linear(hidden_dim, num_roles)

        # Head 2: (passive, ic, pin) ownership logits
        own_in_dim = hidden_dim * 5 + pair_feat_dim
        self.own_fc1 = nn.Linear(own_in_dim, hidden_dim)
        self.own_norm = ManualLayerNorm(hidden_dim)
        self.own_drop = nn.Dropout(dropout)
        self.own_fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.own_fc3 = nn.Linear(hidden_dim // 2, 1)

        # Head 3: L2-normalized 64-dim subgraph embedding
        self.graph_fc1 = nn.Linear(hidden_dim * 2, graph_emb_dim)

        # Head 4: 6-dim physical placement prior [log_dist, orient_0..2, chain_rank_logit, same_layer_logit]
        self.prior_fc1 = nn.Linear(hidden_dim + in_dim, hidden_dim)
        self.prior_norm = ManualLayerNorm(hidden_dim)
        self.prior_drop = nn.Dropout(dropout)
        self.prior_fc2 = nn.Linear(hidden_dim, prior_dim)

    def encode(
        self,
        node_feats: torch.Tensor,
        adj: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = silu_basic(self.input_norm(self.input_proj(node_feats)))
        for layer in self.layers:
            h = layer(h, adj, attn_mask=attn_mask)
        return h

    def forward_heads_no_emb(
        self,
        h: torch.Tensor,
        node_feats: torch.Tensor,
        pair_indices: torch.Tensor,
        pair_feats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Head 1: role_logits [N, 10]
        r_in = torch.cat([h, node_feats], dim=-1)
        r_h = self.role_drop(silu_basic(self.role_norm(self.role_fc1(r_in))))
        role_logits = self.role_fc2(r_h)

        # Head 2: ownership_logits [M]
        h_p = torch.index_select(h, 0, pair_indices[:, 0])
        h_ic = torch.index_select(h, 0, pair_indices[:, 1])
        h_net = torch.index_select(h, 0, pair_indices[:, 2])
        own_in = torch.cat([h_p, h_ic, h_net, h_p * h_ic, h_p * h_net, pair_feats], dim=-1)
        o_h = self.own_drop(silu_basic(self.own_norm(self.own_fc1(own_in))))
        o_h = silu_basic(self.own_fc2(o_h))
        ownership_logits = self.own_fc3(o_h).squeeze(-1)

        # Head 4: placement_prior [N, 6]
        p_h = self.prior_drop(silu_basic(self.prior_norm(self.prior_fc1(r_in))))
        placement_prior = self.prior_fc2(p_h)

        return role_logits, ownership_logits, placement_prior

    def forward_graph_embeddings(
        self,
        h: torch.Tensor,
        graph_slices: List[Tuple[int, int]],
    ) -> torch.Tensor:
        embs = []
        for s_idx, e_idx in graph_slices:
            anchor_h = h[s_idx]
            mean_h = h[s_idx:e_idx].mean(dim=0)
            g_raw = self.graph_fc1(torch.cat([anchor_h, mean_h], dim=-1).unsqueeze(0)).squeeze(0)
            g_norm = torch.sqrt((g_raw * g_raw).sum(dim=-1, keepdim=True) + 1e-8)
            embs.append(g_raw / g_norm)
        return torch.stack(embs, dim=0)

    def forward_batch(
        self,
        node_feats: torch.Tensor,
        adj: torch.Tensor,
        pair_indices: torch.Tensor,
        pair_feats: torch.Tensor,
        attn_mask: torch.Tensor,
        graph_slices: List[Tuple[int, int]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encode(node_feats, adj, attn_mask=attn_mask)
        role_logits, ownership_logits, placement_prior = self.forward_heads_no_emb(
            h, node_feats, pair_indices, pair_feats
        )
        graph_embeddings = self.forward_graph_embeddings(h, graph_slices)
        return role_logits, ownership_logits, graph_embeddings, placement_prior

    def forward(
        self,
        node_feats: torch.Tensor,
        adj: torch.Tensor,
        pair_indices: torch.Tensor,
        pair_feats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-subgraph forward used for ONNX opset 17 export (attn_mask=None)."""
        h = self.encode(node_feats, adj, attn_mask=None)
        role_logits, ownership_logits, placement_prior = self.forward_heads_no_emb(
            h, node_feats, pair_indices, pair_feats
        )

        anchor_h = h[0]
        mean_h = h.mean(dim=0)
        g_raw = self.graph_fc1(torch.cat([anchor_h, mean_h], dim=-1).unsqueeze(0)).squeeze(0)
        g_norm = torch.sqrt((g_raw * g_raw).sum(dim=-1, keepdim=True) + 1e-8)
        graph_embedding = g_raw / g_norm

        return role_logits, ownership_logits, graph_embedding, placement_prior


class SubcircuitMPNNv2Base(nn.Module):
    """Exp A baseline: v1 DenseRelMPNN (H=112, L=4) extended to pair_feats=20 + Head 4."""

    def __init__(
        self,
        in_dim: int = NODE_FEAT_DIM,
        hidden_dim: int = 112,
        num_layers: int = 4,
        num_relations: int = NUM_RELATIONS,
        pair_feat_dim: int = PAIR_FEAT_DIM_V2,
        num_roles: int = NUM_ROLES,
        graph_emb_dim: int = GRAPH_EMB_DIM,
        prior_dim: int = PLACEMENT_PRIOR_DIM,
        dropout: float = 0.14,
    ) -> None:
        super().__init__()
        from .model import DenseRelMPNNLayer

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.input_norm = ManualLayerNorm(hidden_dim)
        self.layers = nn.ModuleList(
            [
                DenseRelMPNNLayer(hidden_dim, num_relations=num_relations, dropout=dropout)
                for _ in range(num_layers)
            ]
        )

        self.role_fc1 = nn.Linear(hidden_dim + in_dim, hidden_dim)
        self.role_norm = ManualLayerNorm(hidden_dim)
        self.role_drop = nn.Dropout(dropout)
        self.role_fc2 = nn.Linear(hidden_dim, num_roles)

        own_in_dim = hidden_dim * 5 + pair_feat_dim
        self.own_fc1 = nn.Linear(own_in_dim, hidden_dim)
        self.own_norm = ManualLayerNorm(hidden_dim)
        self.own_drop = nn.Dropout(dropout)
        self.own_fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.own_fc3 = nn.Linear(hidden_dim // 2, 1)

        self.graph_fc1 = nn.Linear(hidden_dim * 2, graph_emb_dim)

        self.prior_fc1 = nn.Linear(hidden_dim + in_dim, hidden_dim)
        self.prior_norm = ManualLayerNorm(hidden_dim)
        self.prior_drop = nn.Dropout(dropout)
        self.prior_fc2 = nn.Linear(hidden_dim, prior_dim)

    def encode(
        self,
        node_feats: torch.Tensor,
        adj: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = silu_basic(self.input_norm(self.input_proj(node_feats)))
        for layer in self.layers:
            h = layer(h, adj)
        return h

    def forward_batch(
        self,
        node_feats: torch.Tensor,
        adj: torch.Tensor,
        pair_indices: torch.Tensor,
        pair_feats: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        graph_slices: List[Tuple[int, int]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encode(node_feats, adj)
        r_in = torch.cat([h, node_feats], dim=-1)
        role_logits = self.role_fc2(self.role_drop(silu_basic(self.role_norm(self.role_fc1(r_in)))))

        h_p = torch.index_select(h, 0, pair_indices[:, 0])
        h_ic = torch.index_select(h, 0, pair_indices[:, 1])
        h_net = torch.index_select(h, 0, pair_indices[:, 2])
        own_in = torch.cat([h_p, h_ic, h_net, h_p * h_ic, h_p * h_net, pair_feats], dim=-1)
        o_h = self.own_drop(silu_basic(self.own_norm(self.own_fc1(own_in))))
        ownership_logits = self.own_fc3(silu_basic(self.own_fc2(o_h))).squeeze(-1)

        placement_prior = self.prior_fc2(
            self.prior_drop(silu_basic(self.prior_norm(self.prior_fc1(r_in))))
        )

        embs = []
        for s_idx, e_idx in graph_slices:
            g_raw = self.graph_fc1(torch.cat([h[s_idx], h[s_idx:e_idx].mean(dim=0)], dim=-1).unsqueeze(0)).squeeze(0)
            g_norm = torch.sqrt((g_raw * g_raw).sum(dim=-1, keepdim=True) + 1e-8)
            embs.append(g_raw / g_norm)
        graph_embeddings = torch.stack(embs, dim=0)
        return role_logits, ownership_logits, graph_embeddings, placement_prior

    def forward(
        self,
        node_feats: torch.Tensor,
        adj: torch.Tensor,
        pair_indices: torch.Tensor,
        pair_feats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encode(node_feats, adj)
        r_in = torch.cat([h, node_feats], dim=-1)
        role_logits = self.role_fc2(self.role_drop(silu_basic(self.role_norm(self.role_fc1(r_in)))))

        h_p = torch.index_select(h, 0, pair_indices[:, 0])
        h_ic = torch.index_select(h, 0, pair_indices[:, 1])
        h_net = torch.index_select(h, 0, pair_indices[:, 2])
        own_in = torch.cat([h_p, h_ic, h_net, h_p * h_ic, h_p * h_net, pair_feats], dim=-1)
        o_h = self.own_drop(silu_basic(self.own_norm(self.own_fc1(own_in))))
        ownership_logits = self.own_fc3(silu_basic(self.own_fc2(o_h))).squeeze(-1)

        placement_prior = self.prior_fc2(
            self.prior_drop(silu_basic(self.prior_norm(self.prior_fc1(r_in))))
        )

        g_raw = self.graph_fc1(torch.cat([h[0], h.mean(dim=0)], dim=-1).unsqueeze(0)).squeeze(0)
        g_norm = torch.sqrt((g_raw * g_raw).sum(dim=-1, keepdim=True) + 1e-8)
        graph_embedding = g_raw / g_norm
        return role_logits, ownership_logits, graph_embedding, placement_prior


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
