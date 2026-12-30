"""V3 Route 1: Hybrid 2D Continuous Flow + C_4 x Z_2 Joint Pose Dual-Clock Mask CTMC (`SubcircuitFlowPlacerV3`).

Implements paper7 §4.1–4.2:
- Continuous 2D velocity `v_xy` [B, N, 2] in canonical axes (rotated from pin-normal aligned output)
- Discrete 8-state relative joint pose token `z_rel = k + 4 * b_rel` in {0..7}:
    * k in {0:(1,0), 1:(0,1), 2:(-1,0), 3:(0,-1)} (CCW 90-deg cardinal orientation)
    * b_rel in {0: same layer as anchor, 1: opposite layer from anchor}
    * token 8 = mask token (⊥) during dual-clock Mask CTMC trajectory
- Zero half-layers, zero 45-degree ghost boxes; masked ⊥ uses conservative isotropic envelope
  and zero pad offset rather than fake average pads.
- 100% ONNX Opset-17 & PURE_RUST_SAFE_OPS compatible.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .layout_tensors import FLOW_COND_DIM, NUM_RELATIONS_GEN, build_flow_cond_and_adj
from .model_critic import CriticGPSBlock, ManualLayerNorm, clamp01_safe, compute_dynamic_pose_features, silu_basic
from .model_flow import MU_OUTWARD, SIGMA_XY, T_EMBED_DIM, make_time_embedding_np, make_time_embedding_torch

NUM_POSE_TOKENS = 8
MASK_POSE_TOKEN = 8
TS_EMBED_DIM = T_EMBED_DIM * 2  # 32 = concat(t_embed[16], s_embed[16])


def y5_to_xy_and_zrel_np(y_gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert canonical y_gt [N_p, 5] -> (xy [N_p, 2], z_rel [N_p] in 0..7)."""
    xy = y_gt[:, 0:2].astype(np.float32)
    c = y_gt[:, 2]
    s = y_gt[:, 3]
    lay = y_gt[:, 4]
    k = np.where(
        np.abs(c) >= np.abs(s),
        np.where(c >= 0.0, 0, 2),
        np.where(s >= 0.0, 1, 3),
    ).astype(np.int64)
    b_rel = np.where(lay >= 0.0, 0, 1).astype(np.int64)
    z_rel = k + 4 * b_rel
    return xy, z_rel


def zrel_to_cs_lay_np(z_rel: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode z_rel [...] in 0..7 -> (cos, sin, same_layer_sign)."""
    k = z_rel & 3
    b_rel = (z_rel >> 2) & 1
    cos_lut = np.array([1.0, 0.0, -1.0, 0.0], dtype=np.float32)
    sin_lut = np.array([0.0, 1.0, 0.0, -1.0], dtype=np.float32)
    lay_lut = np.array([1.0, -1.0], dtype=np.float32)
    return cos_lut[k], sin_lut[k], lay_lut[b_rel]


def make_ts_embedding_np(t_val: float, s_val: float, dim_each: int = T_EMBED_DIM) -> np.ndarray:
    """Concatenated dual-clock sinusoidal embedding [1, 2*dim_each] for (t, s)."""
    et = make_time_embedding_np(t_val, dim_each)
    es = make_time_embedding_np(s_val, dim_each)
    return np.concatenate([et, es], axis=-1).astype(np.float32)


def make_ts_embedding_torch(t: torch.Tensor, s: torch.Tensor, dim_each: int = T_EMBED_DIM) -> torch.Tensor:
    """Concatenated dual-clock sinusoidal embedding [B, 2*dim_each] from t [B,1], s [B,1]."""
    et = make_time_embedding_torch(t, dim_each)
    es = make_time_embedding_torch(s, dim_each)
    return torch.cat([et, es], dim=-1)


def make_flow_v3_x0_mean_np(cond_feats: np.ndarray) -> np.ndarray:
    """Pin-local 2D source mean [..., N, 2] along outward pin normal."""
    m_mask = cond_feats[..., 33:34]
    pnorm = cond_feats[..., 41:43]
    return (np.float32(MU_OUTWARD) * pnorm * m_mask).astype(np.float32)


def make_flow_v3_x0_mean_torch(cond_feats: torch.Tensor) -> torch.Tensor:
    m_mask = cond_feats[..., 33:34]
    pnorm = cond_feats[..., 41:43]
    return (MU_OUTWARD * pnorm) * m_mask


class SubcircuitFlowPlacerV3(nn.Module):
    """Hybrid 2D OT-CFM Velocity + 8-State C_4 x Z_2 Joint Pose Mask-CTMC Network."""

    def __init__(
        self,
        cond_dim: int = FLOW_COND_DIM,
        dyn_node_dim: int = 17,
        edge_dyn_dim: int = 14,
        ts_embed_dim: int = TS_EMBED_DIM,
        hidden_dim: int = 128,
        num_layers: int = 7,
        num_heads: int = 4,
        num_relations: int = NUM_RELATIONS_GEN,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.ts_embed_dim = ts_embed_dim

        # Fixed lookup table mapping z_oh [9] -> [cos, sin, same_layer_sign] (row 8 = mask ⊥ -> conservative)
        z_table = torch.tensor(
            [
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
                [-1.0, 0.0, 1.0],
                [0.0, -1.0, 1.0],
                [1.0, 0.0, -1.0],
                [0.0, 1.0, -1.0],
                [-1.0, 0.0, -1.0],
                [0.0, -1.0, -1.0],
                [0.70710678, 0.70710678, 0.0],  # ⊥: conservative symmetric envelope, neutral layer
            ],
            dtype=torch.float32,
        )
        self.register_buffer("z_pose_lut", z_table)

        in_dim = cond_dim + dyn_node_dim + 2 + 9  # cond(72) + dyn(17) + xy(2) + z_oh(9) = 100
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.input_norm = ManualLayerNorm(hidden_dim)

        self.ts_fc1 = nn.Linear(ts_embed_dim, hidden_dim)
        self.ts_fc2 = nn.Linear(hidden_dim, hidden_dim)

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
        self.layer_ts_projs = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])

        # Continuous 2D velocity head (pin-aligned -> canonical rotation)
        read_dim = hidden_dim + dyn_node_dim + 2 + 9
        self.vel_fc1 = nn.Linear(read_dim, hidden_dim)
        self.vel_norm = ManualLayerNorm(hidden_dim)
        self.vel_fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.vel_out = nn.Linear(hidden_dim // 2, 2)

        # Discrete 8-state C_4 x Z_2 joint pose posterior logits head
        self.pose_fc1 = nn.Linear(read_dim, hidden_dim)
        self.pose_norm = ManualLayerNorm(hidden_dim)
        self.pose_fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.pose_out = nn.Linear(hidden_dim // 2, NUM_POSE_TOKENS)

    def forward_batch(
        self,
        cond_feats: torch.Tensor,
        fixed_pose: torch.Tensor,
        mov_xy_t: torch.Tensor,
        mov_z_oh: torch.Tensor,
        ts_embed: torch.Tensor,
        adj: torch.Tensor,
        node_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Batched forward:
        - cond_feats: [B, N, 72]
        - fixed_pose: [B, N, 5]
        - mov_xy_t:   [B, N, 2]
        - mov_z_oh:   [B, N, 9] (one-hot 0..8 on movable nodes, zeros on fixed)
        - ts_embed:   [B, 32]
        - adj:        [B, 6, N, N]
        Returns: (v_xy [B, N, 2], z_logits [B, N, 8]).
        """
        m_mask = cond_feats[..., 33:34]
        pin_xy = cond_feats[..., 39:41]

        # Reconstruct physical 5D pose view from (mov_xy_t, mov_z_oh) strictly via MatMul
        z_cs_lay = torch.matmul(mov_z_oh, self.z_pose_lut)  # [B, N, 3]
        is_masked = mov_z_oh[..., 8:9] * m_mask             # [B, N, 1]

        mov_world_xy = pin_xy + mov_xy_t
        mov_world_pose = torch.cat([mov_world_xy, z_cs_lay], dim=-1)
        pose_t = m_mask * mov_world_pose + (1.0 - m_mask) * fixed_pose

        # Zero pad_span for masked ⊥ nodes so dynamic geometry uses center (no phantom average pad!)
        pad_span_eff = cond_feats[..., 38:39] * (1.0 - is_masked)
        cond_for_dyn = torch.cat(
            [cond_feats[..., :38], pad_span_eff, cond_feats[..., 39:]],
            dim=-1,
        )
        node_dyn, edge_dyn = compute_dynamic_pose_features(cond_for_dyn, pose_t)

        x_in = torch.cat([cond_feats, node_dyn, mov_xy_t, mov_z_oh], dim=-1)
        h = silu_basic(self.input_norm(self.input_proj(x_in)))

        ts_h = silu_basic(self.ts_fc2(silu_basic(self.ts_fc1(ts_embed))))  # [B, H]
        attn_mask = (1.0 - node_mask) * (-1e4) if node_mask is not None else None

        for layer, ts_proj in zip(self.layers, self.layer_ts_projs):
            h = h + silu_basic(ts_proj(ts_h)).unsqueeze(1)
            h = layer(h, adj, edge_dyn, attn_mask=attn_mask)

        r_in = torch.cat([h, node_dyn, mov_xy_t, mov_z_oh], dim=-1)

        # 2D velocity readout rotated from pin-aligned local basis to canonical XY
        v_h = silu_basic(self.vel_norm(self.vel_fc1(r_in)))
        v_h = silu_basic(self.vel_fc2(v_h))
        u_xy = self.vel_out(v_h)
        pnorm = cond_feats[..., 41:43]
        nx = pnorm[..., 0:1]
        ny = pnorm[..., 1:2]
        vx = u_xy[..., 0:1] * nx - u_xy[..., 1:2] * ny
        vy = u_xy[..., 0:1] * ny + u_xy[..., 1:2] * nx
        v_xy = torch.cat([vx, vy], dim=-1) * m_mask

        # 8-state C_4 x Z_2 joint pose logits readout
        p_h = silu_basic(self.pose_norm(self.pose_fc1(r_in)))
        p_h = silu_basic(self.pose_fc2(p_h))
        z_logits = self.pose_out(p_h) * m_mask
        return v_xy, z_logits

    def forward(
        self,
        cond_feats: torch.Tensor,
        fixed_pose: torch.Tensor,
        mov_xy_t: torch.Tensor,
        mov_z_oh: torch.Tensor,
        ts_embed: torch.Tensor,
        adj: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """ONNX opset-17 export forward supporting dynamic K trajectories [B, N, ...] simultaneously!"""
        zero_bn1 = mov_xy_t[..., :1] * 0.0
        cond_b = cond_feats.unsqueeze(0) + zero_bn1
        fixed_b = fixed_pose.unsqueeze(0) + zero_bn1
        zero_b111 = zero_bn1[:, :1, :].unsqueeze(-1)
        adj_b = adj.unsqueeze(0) + zero_b111
        zero_b1 = zero_bn1[:, 0, :]
        ts_b = ts_embed + zero_b1
        return self.forward_batch(cond_b, fixed_b, mov_xy_t, mov_z_oh, ts_b, adj_b, node_mask=None)


def _softmax_np(
    logits: np.ndarray,
    temp: float = 1.0,
    legal_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Numerically exact masked softmax (S5 §2.7 fix: illegal classes get strictly 0.0 mass)."""
    scaled = logits.astype(np.float64) / max(1e-4, float(temp))
    if legal_mask is not None:
        if not np.all(np.any(legal_mask, axis=-1)):
            raise ValueError("Empty legal_mask row in _softmax_np")
        masked = np.where(legal_mask, scaled, -np.inf)
        m = np.max(masked, axis=-1, keepdims=True)
        e = np.where(legal_mask, np.exp(np.clip(masked - m, -60.0, 0.0)), 0.0)
    else:
        m = np.max(scaled, axis=-1, keepdims=True)
        e = np.exp(np.clip(scaled - m, -60.0, 0.0))
    denom = np.sum(e, axis=-1, keepdims=True)
    return (e / np.maximum(denom, 1e-30)).astype(np.float64)


def sample_flow_v3_ctmc_onnx(
    flow_sess: Any,
    sample: Dict[str, Any],
    k: int = 8,
    steps: int = 16,
    unmask_steps: int = 12,
    seed: int = 42,
    same_layer_quota: int = 6,
    fx_for_damped_proj: Optional[Dict[str, Any]] = None,
    damped_alpha: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Dual-Clock Mask CTMC + 2D OT-CFM sampling via batched ONNX CPU inference (paper7 §4.2–4.3).

    Schedule: t_k = k / steps, s_k = min(k / unmask_steps, 1.0) for k = 0..steps-1.
    Last (steps - unmask_steps) = 4 steps run with ALL discrete poses revealed (s=1.0),
    purely refining 2D coordinates with optional late-stage damped projection at k = 12, 14.

    Returns:
      - y_out: [K, N_mov, 5] assembled canonical poses (dx, dy, cos, sin, same_layer)
      - z_out: [K, N_mov] int64 committed discrete tokens in 0..7
    """
    unmask_steps = max(1, min(int(unmask_steps), int(steps)))
    cond, adj = build_flow_cond_and_adj(sample)
    fixed_p = sample["fixed_pose"]
    n_tot = int(sample["n_total"])
    n_mov = int(sample["n_mov"])

    rng = np.random.default_rng(seed)
    # Diverse K=8 portfolio: mode-seeking, tangential/radial perturbations, dual-layer, wide exploration
    temps_xy = np.array([0.0, 0.25, 0.45, 0.65, 0.80, 0.95, 0.85, 1.10], dtype=np.float32)
    temps_z = np.array([0.05, 0.35, 0.60, 0.80, 0.90, 1.00, 0.85, 1.05], dtype=np.float32)
    t_xy = np.resize(temps_xy, k).astype(np.float32)
    t_z = np.resize(temps_z, k).astype(np.float32)
    t_xy[: min(k, len(temps_xy))] = temps_xy[: min(k, len(temps_xy))]
    t_z[: min(k, len(temps_z))] = temps_z[: min(k, len(temps_z))]

    mu_0 = make_flow_v3_x0_mean_np(cond[1 : 1 + n_mov])  # [N_mov, 2]
    pnorm = cond[1 : 1 + n_mov, 41:43]                   # [N_mov, 2]
    ptang = np.stack([-pnorm[:, 1], pnorm[:, 0]], axis=-1)

    xy = np.zeros((k, n_tot, 2), dtype=np.float32)
    noise = rng.standard_normal((k, n_mov, 2), dtype=np.float32) * np.float32(SIGMA_XY)
    xy[:, 1 : 1 + n_mov, :] = mu_0[None, :, :] + noise * t_xy[:, None, None]
    # Tangential +/- branch diversification on k=2,3 (paper7 §4.3 anti-symmetry-collapse!)
    if k >= 4:
        xy[2, 1 : 1 + n_mov, :] += 0.12 * ptang
        xy[3, 1 : 1 + n_mov, :] -= 0.12 * ptang

    # All movable poses start masked (⊥ = 8)
    z_cur = np.full((k, n_mov), MASK_POSE_TOKEN, dtype=np.int64)

    # Legal token mask [K, N_mov, 8]: first `same_layer_quota` trajectories restrict to same-layer {0..3}
    legal_mask = np.ones((k, n_mov, NUM_POSE_TOKENS), dtype=bool)
    for ki in range(min(k, same_layer_quota)):
        legal_mask[ki, :, 4:8] = False

    mov_mask = np.zeros((1, n_tot, 1), dtype=np.float32)
    mov_mask[0, 1 : 1 + n_mov, 0] = 1.0
    h = np.float32(1.0 / float(steps))

    for step in range(steps):
        t_k = step / float(steps)
        s_k = min(1.0, step / float(unmask_steps))
        s_next = min(1.0, (step + 1) / float(unmask_steps))

        z_oh = np.zeros((k, n_tot, 9), dtype=np.float32)
        for ki in range(k):
            z_oh[ki, 1 + np.arange(n_mov), z_cur[ki]] = 1.0

        ts_emb = make_ts_embedding_np(t_k, s_k, T_EMBED_DIM)
        v_xy, z_logits = flow_sess.run(
            None,
            {
                "cond_feats": cond,
                "fixed_pose": fixed_p,
                "mov_xy_t": xy,
                "mov_z_oh": z_oh,
                "ts_embed": ts_emb,
                "adj": adj,
            },
        )
        v_xy = v_xy * mov_mask
        z_mov_logits = z_logits[:, 1 : 1 + n_mov, :].copy()  # [K, N_mov, 8]
        z_mov_logits[~legal_mask] = -1e9

        # Unmask remaining ⊥ tokens with probability (s_next - s_k) / (1 - s_k)
        if s_k < 1.0:
            p_reveal = 1.0 if s_next >= 1.0 - 1e-9 else (s_next - s_k) / max(1e-6, 1.0 - s_k)
            is_hid = z_cur == MASK_POSE_TOKEN
            if np.any(is_hid):
                u_draw = rng.random((k, n_mov))
                reveal = is_hid & (u_draw < p_reveal)
                if s_next >= 1.0 - 1e-9:
                    reveal = is_hid
                for ki in range(k):
                    rev_idxs = np.where(reveal[ki])[0]
                    if len(rev_idxs) == 0:
                        continue
                    if ki == 0:
                        # Deterministic MAP pose for k=0 mode trajectory (over legal classes only)
                        lm_row = legal_mask[ki, rev_idxs]
                        z_leg = np.where(lm_row, z_mov_logits[ki, rev_idxs], -np.inf)
                        z_cur[ki, rev_idxs] = np.argmax(z_leg, axis=-1)
                    else:
                        lm_row = legal_mask[ki, rev_idxs]
                        probs = _softmax_np(z_mov_logits[ki, rev_idxs], temp=float(t_z[ki]), legal_mask=lm_row)
                        for j_local, m_i in enumerate(rev_idxs):
                            p_row = probs[j_local]
                            p_row = np.where(lm_row[j_local], p_row, 0.0)
                            p_row = p_row / np.sum(p_row)
                            z_cur[ki, m_i] = int(rng.choice(NUM_POSE_TOKENS, p=p_row))

        # 2D coordinate Euler step + optional late-stage damped projection at k=12, 14
        xy_next = (xy + h * v_xy) * mov_mask
        if (
            fx_for_damped_proj is not None
            and damped_alpha > 0.0
            and step in (unmask_steps, steps - 2)
            and np.all(z_cur < NUM_POSE_TOKENS)
        ):
            from .v3_p0_diagnostics import snap_flow_output_checked

            u_clean = xy[:, 1 : 1 + n_mov, :] + np.float32(1.0 - t_k) * v_xy[:, 1 : 1 + n_mov, :]
            denom = max(float(h), 1.0 - t_k)
            damp_scale = np.float32(damped_alpha * float(h) / denom)
            for ki in range(k):
                c_k, s_k_vec, l_k = zrel_to_cs_lay_np(z_cur[ki])
                y5_u = np.stack([u_clean[ki, :, 0], u_clean[ki, :, 1], c_k, s_k_vec, l_k], axis=-1)
                _, y_leg, leg_info = snap_flow_output_checked(
                    fx_for_damped_proj,
                    y5_u,
                    legalize=True,
                    enforce_polarity=False,
                    force_anchor_layer=(ki < same_layer_quota),
                    enforce_chains=False,
                )
                if leg_info["status"] == "ok":
                    delta_xy = np.clip(y_leg[:, 0:2] - u_clean[ki], -0.4, 0.4)
                    xy_next[ki, 1 : 1 + n_mov, :] += damp_scale * delta_xy

        xy = xy_next

    # Assemble [K, N_mov, 5]
    c_all, s_all, l_all = zrel_to_cs_lay_np(z_cur)
    y_out = np.stack([xy[:, 1 : 1 + n_mov, 0], xy[:, 1 : 1 + n_mov, 1], c_all, s_all, l_all], axis=-1).astype(np.float32)
    return y_out, z_cur
