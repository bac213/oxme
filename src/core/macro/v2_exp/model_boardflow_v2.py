"""BoardFlow-HG v2 Hypothesis Verification Modules (Strictly Isolated in v2_exp/).

Implements:
1. `BoardFlowHGv2SchAdapter`:
   - Wraps a 100% FROZEN pretrained Arm A (`BoardFlowHG(agg_mode='hier_bounded', use_sch=False)`).
   - Injects a zero-initialized gated residual `SchEncoderV2` at BOTH input `h0` AND a post-backbone
     spatial-aware `SchCrossProp` that propagates frozen Arm A's PCB-anchored `(h_final, q_base)`
     across the 3 schematic weak relations `(A_near, same_cluster, DAG fwd/rev flow)`!
   - Guarantees EXACT BIT-FOR-BIT identity (`diff == 0.0`) to Arm A at init AND whenever `has_sch == 0`.
   - Includes training-only auxiliary heads (`aux_prox_proj` & `aux_order_head`) for Paper 8 §4.4
     schematic cluster/proximity & DAG flow-order supervision (zero inference/ONNX overhead!).
2. `BoardFlowHGv2PoseAdapter`:
   - Wraps frozen Arm A spatial features + neighbor-centroid directional cues computed purely from
     predicted `q_base` and canonical library pad offsets `pad_local_q` (ZERO GT leakage!).
   - Supports $C_2$ 180-deg symmetry-aware pose loss on symmetric 2-pin unpolarized passives
     (`R, C, L, FB` with `pin_count <= 2`) + differentiable pad-to-neighbor cosine alignment loss.
3. Clean Opset-17 ONNX export wrapper for `BoardFlowHGv2SchAdapter`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LAB_ROOT = Path(__file__).resolve().parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from src.model_boardflow_hg import (
    BoardFlowHG,
    NET_CLASS_GND,
    scatter_add_2d,
)


# ---------------------------------------------------------------------------
# Hypothesis 1: Spatial-Aware Two-Stage Zero-Init Schematic Cross-Adapter
# ---------------------------------------------------------------------------

class SchEncoderV2(nn.Module):
    """2-layer 64-dim schematic weak-relation encoder + training-only aux heads (Paper 8 §4.4)."""

    def __init__(self, in_dim: int = 12, edge_dim: int = 6, sch_dim: int = 64) -> None:
        super().__init__()
        self.sch_dim = sch_dim
        self.in_mlp = nn.Sequential(
            nn.Linear(in_dim, sch_dim),
            nn.SiLU(),
            nn.Linear(sch_dim, sch_dim),
        )
        self.msg1 = nn.Sequential(
            nn.Linear(sch_dim * 2 + edge_dim, sch_dim),
            nn.SiLU(),
            nn.Linear(sch_dim, sch_dim),
        )
        self.norm1 = nn.LayerNorm(sch_dim)
        self.msg2 = nn.Sequential(
            nn.Linear(sch_dim * 2 + edge_dim, sch_dim),
            nn.SiLU(),
            nn.Linear(sch_dim, sch_dim),
        )
        self.norm2 = nn.LayerNorm(sch_dim)

        # Training-only auxiliary heads (NEVER exported to ONNX):
        # 1) Contrastive/cluster proximity embedding
        self.aux_prox_proj = nn.Linear(sch_dim, 32)
        # 2) Scalar DAG flow order score (Paper 8 §4.4)
        self.aux_order_head = nn.Linear(sch_dim, 1)

    def forward(
        self,
        Xs: torch.Tensor,             # [V, 12]
        sch_valid: torch.Tensor,      # [V, 1]
        sch_edge_index: torch.Tensor, # [2, E]
        sch_edge_attr: torch.Tensor,  # [E, 6]
    ) -> torch.Tensor:
        V = Xs.size(0)
        valid = sch_valid.to(Xs.dtype)
        z = self.in_mlp(Xs) * valid

        src = sch_edge_index[0]
        dst = sch_edge_index[1]
        # Combine edge_conf with A_near + same_cluster + flow strength for richer attention weighting
        e_attr = sch_edge_attr.to(Xs.dtype)
        e_w = e_attr[:, 5:6].clamp(min=0.0) * (0.35 + 0.65 * e_attr[:, 1:2].clamp(min=0.0) + 0.45 * e_attr[:, 0:1].clamp(min=0.0))
        w_raw = scatter_add_2d(e_w, dst, V)
        w_sum = w_raw.clamp(min=1.0)
        has_e = (w_raw > 1e-6).to(Xs.dtype)

        m1 = self.msg1(torch.cat([z[src], z[dst], e_attr], dim=-1)) * e_w
        agg1 = (scatter_add_2d(m1, dst, V) / w_sum) * has_e
        z = self.norm1(z + agg1) * valid

        m2 = self.msg2(torch.cat([z[src], z[dst], e_attr], dim=-1)) * e_w
        agg2 = (scatter_add_2d(m2, dst, V) / w_sum) * has_e
        z = self.norm2(z + agg2) * valid

        return torch.where(valid > 0.5, torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(z))


class SchSpatialCrossProp(nn.Module):
    """Propagates frozen Arm A's PCB-anchored (h_final, q_base) across schematic weak-relation edges!

    Key insight: Schematic XY alone has unknown rotation relative to PCB. By propagating Arm A's
    already-anchored PCB spatial embeddings and coordinates across (A_near, same_cluster, DAG flow)
    edges, functionally related schematic neighbors pull directly toward each other's PCB region
    with 100% schematic-rotation invariance!
    """

    def __init__(self, hidden_dim: int = 128, sch_dim: int = 64, edge_dim: int = 6) -> None:
        super().__init__()
        ctx_in = hidden_dim + 2 + sch_dim  # h_final + q_base + z_sch
        self.proj_in = nn.Sequential(
            nn.Linear(ctx_in, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Edge message receives src state, dst state, relative Arm A PCB vector (q_src - q_dst), dist, & R_sch
        self.edge_mlp1 = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 3 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_gate1 = nn.Linear(hidden_dim * 2 + 3 + edge_dim, 1)
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.edge_mlp2 = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 3 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_gate2 = nn.Linear(hidden_dim * 2 + 3 + edge_dim, 1)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h_final: torch.Tensor,        # [V, H]
        q_base: torch.Tensor,         # [V, 2]
        z_sch: torch.Tensor,          # [V, 64]
        sch_valid: torch.Tensor,      # [V, 1]
        sch_edge_index: torch.Tensor, # [2, E]
        sch_edge_attr: torch.Tensor,  # [E, 6]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (m_sch [V, H], q_neighbor_pull [V, 2]) where q_neighbor_pull is attention-weighted
        displacement toward schematic neighbors' Arm A coordinates."""
        V = h_final.size(0)
        valid = sch_valid.to(h_final.dtype)
        s = self.proj_in(torch.cat([h_final, q_base, z_sch], dim=-1)) * valid

        src = sch_edge_index[0]
        dst = sch_edge_index[1]
        e_attr = sch_edge_attr.to(h_final.dtype)
        dq = q_base[src] - q_base[dst]                                   # [E, 2]
        dist = torch.sqrt((dq * dq).sum(dim=-1, keepdim=True) + 1e-6)    # [E, 1]
        e_conf = e_attr[:, 5:6].clamp(min=0.0)

        # Layer 1
        ef1 = torch.cat([s[src], s[dst], dq, dist, e_attr], dim=-1)
        w1 = e_conf * torch.sigmoid(self.edge_gate1(ef1))
        w1_raw = scatter_add_2d(w1, dst, V)
        has_e = (w1_raw > 1e-6).to(h_final.dtype)
        agg1 = (scatter_add_2d(self.edge_mlp1(ef1) * w1, dst, V) / w1_raw.clamp(min=1e-4)) * has_e
        s = self.norm1(s + agg1) * valid

        # Layer 2 + explicit attention-weighted coordinate pull toward schematic neighbors
        ef2 = torch.cat([s[src], s[dst], dq, dist, e_attr], dim=-1)
        w2 = e_conf * torch.sigmoid(self.edge_gate2(ef2))
        w2_raw = scatter_add_2d(w2, dst, V)
        has_e2 = (w2_raw > 1e-6).to(h_final.dtype)
        agg2 = (scatter_add_2d(self.edge_mlp2(ef2) * w2, dst, V) / w2_raw.clamp(min=1e-4)) * has_e2
        s = self.norm2(s + agg2) * valid

        q_pull = (scatter_add_2d(dq * w2, dst, V) / w2_raw.clamp(min=1e-4)) * has_e2 * valid
        return s, q_pull


class BoardFlowHGv2SchAdapter(nn.Module):
    """Two-stage frozen-Arm-A + Zero-Init Spatial SchCrossAdapter.

    Guarantees:
    - Backbone (`base_model`) weights stay 100% FROZEN -> zero forgetting on pure-netlist boards!
    - When `has_sch == 0` (or `force_drop_sch=True`) OR at initialization:
      outputs `q_pred`, `pose_logits`, `halo_log_pred` are BIT-FOR-BIT IDENTICAL to `base_model`!
    """

    def __init__(
        self,
        base_model: BoardFlowHG,
        sch_dim: int = 64,
        sch_dropout: float = 0.30,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.hidden_dim = base_model.hidden_dim
        self.sch_dim = sch_dim
        self.sch_dropout = sch_dropout
        self.freeze_backbone = freeze_backbone

        if freeze_backbone:
            for p in self.base_model.parameters():
                p.requires_grad_(False)

        self.sch_enc = SchEncoderV2(in_dim=12, edge_dim=6, sch_dim=sch_dim)
        self.cross_prop = SchSpatialCrossProp(hidden_dim=self.hidden_dim, sch_dim=sch_dim, edge_dim=6)

        # Zero-initialized gated residual adapters (bias=False, EXACT ZERO weight init!)
        # 1) Feature residual on h_final -> refines pose & halo & coord via frozen heads + delta heads
        self.w_gate_h = nn.Linear(self.hidden_dim * 2, self.hidden_dim)
        self.w_proj_h = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        nn.init.zeros_(self.w_proj_h.weight)

        # 2) Direct zero-init coordinate refinement residual using (m_sch, q_pull)
        self.w_gate_q = nn.Linear(self.hidden_dim * 2 + 2, 2)
        self.w_proj_q = nn.Linear(self.hidden_dim + 2, 2, bias=False)
        nn.init.zeros_(self.w_proj_q.weight)

        # 3) Direct zero-init pose residual
        self.w_gate_p = nn.Linear(self.hidden_dim * 2, 8)
        self.w_proj_p = nn.Linear(self.hidden_dim, 8, bias=False)
        nn.init.zeros_(self.w_proj_p.weight)

        # 4) Direct zero-init halo residual
        self.w_gate_hl = nn.Linear(self.hidden_dim * 2, 4)
        self.w_proj_hl = nn.Linear(self.hidden_dim, 4, bias=False)
        nn.init.zeros_(self.w_proj_hl.weight)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.base_model.eval()
        return self

    def forward(
        self,
        Xv: torch.Tensor,
        Xu: torch.Tensor,
        Xp: torch.Tensor,
        b: torch.Tensor,
        pad_comp: torch.Tensor,
        pad_net: torch.Tensor,
        pad_role: torch.Tensor,
        pad_to_nc: torch.Tensor,
        nc_comp: torch.Tensor,
        nc_net: torch.Tensor,
        nc_to_nm: torch.Tensor,
        nm_net: torch.Tensor,
        nc_same_mod_cnt: torch.Tensor,
        net_type: torch.Tensor,
        net_deg_pad: torch.Tensor,
        net_deg_comp: torch.Tensor,
        net_deg_mod: torch.Tensor,
        group: torch.Tensor,
        mod_board_id: torch.Tensor,
        node_board_id: torch.Tensor,
        lock_mask: torch.Tensor,
        q_lock: torch.Tensor,
        pose_lock: torch.Tensor,
        Xs: torch.Tensor,
        sch_valid: torch.Tensor,
        sch_q: torch.Tensor,
        sch_edge_index: torch.Tensor,
        sch_edge_attr: torch.Tensor,
        has_sch: torch.Tensor,
        force_drop_sch: bool = False,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B = b.size(0)
        # Step 1: Run frozen Arm A pure-netlist backbone
        if self.freeze_backbone:
            with torch.no_grad():
                base_out = self.base_model(
                    Xv=Xv, Xu=Xu, Xp=Xp, b=b,
                    pad_comp=pad_comp, pad_net=pad_net, pad_role=pad_role, pad_to_nc=pad_to_nc,
                    nc_comp=nc_comp, nc_net=nc_net, nc_to_nm=nc_to_nm, nm_net=nm_net,
                    nc_same_mod_cnt=nc_same_mod_cnt, net_type=net_type,
                    net_deg_pad=net_deg_pad, net_deg_comp=net_deg_comp, net_deg_mod=net_deg_mod,
                    group=group, mod_board_id=mod_board_id, node_board_id=node_board_id,
                    lock_mask=lock_mask, q_lock=q_lock, pose_lock=pose_lock,
                    force_drop_sch=True, return_diags=False,
                )
        else:
            base_out = self.base_model(
                Xv=Xv, Xu=Xu, Xp=Xp, b=b,
                pad_comp=pad_comp, pad_net=pad_net, pad_role=pad_role, pad_to_nc=pad_to_nc,
                nc_comp=nc_comp, nc_net=nc_net, nc_to_nm=nc_to_nm, nm_net=nm_net,
                nc_same_mod_cnt=nc_same_mod_cnt, net_type=net_type,
                net_deg_pad=net_deg_pad, net_deg_comp=net_deg_comp, net_deg_mod=net_deg_mod,
                group=group, mod_board_id=mod_board_id, node_board_id=node_board_id,
                lock_mask=lock_mask, q_lock=q_lock, pose_lock=pose_lock,
                force_drop_sch=True, return_diags=False,
            )

        q_base = base_out["q_pred"]
        pose_base = base_out["pose_logits"]
        halo_base = base_out["halo_log_pred"]
        h_base = base_out["h_node"]

        if force_drop_sch:
            keep_b = torch.zeros((B, 1), dtype=h_base.dtype, device=h_base.device)
        else:
            has_sch_b = has_sch.to(torch.bool).view(B, 1)
            if self.training and self.sch_dropout > 0.0:
                keep_b = ((torch.rand((B, 1), device=h_base.device) >= self.sch_dropout) & has_sch_b).to(h_base.dtype)
            else:
                keep_b = has_sch_b.to(h_base.dtype)

        keep_node = keep_b[node_board_id] * sch_q.view(-1, 1).to(h_base.dtype)  # [V, 1]

        # Step 2: Encode 3 schematic weak relations + Spatial Cross-Propagation over Arm A embeddings
        z_sch = self.sch_enc(Xs, sch_valid.view(-1, 1), sch_edge_index, sch_edge_attr)
        m_sch, q_pull = self.cross_prop(h_base, q_base, z_sch, sch_valid.view(-1, 1), sch_edge_index, sch_edge_attr)

        # Step 3: Exact Zero-Init Gated Residuals (when keep_node == 0 OR W_proj == 0 -> EXACT 0.0 delta!)
        h_cat = torch.cat([h_base, m_sch], dim=-1)
        gate_h = keep_node * torch.sigmoid(self.w_gate_h(h_cat))
        h_new = h_base + gate_h * self.w_proj_h(m_sch)

        q_cat_g = torch.cat([h_new, m_sch, q_pull], dim=-1)
        q_cat_p = torch.cat([m_sch, q_pull], dim=-1)
        delta_q = keep_node * torch.sigmoid(self.w_gate_q(q_cat_g)) * self.w_proj_q(q_cat_p)
        # Add bounded delta_q to q_base (clamped smoothly to [-0.65, 0.65]), then EXACT Lock Inpainting!
        lk_f = lock_mask.to(torch.bool)
        q_cand = torch.clamp(q_base + delta_q, -0.65, 0.65)
        q_pred = torch.where(lk_f.unsqueeze(-1), q_lock, q_cand)

        delta_pose = keep_node * torch.sigmoid(self.w_gate_p(torch.cat([h_new, m_sch], dim=-1))) * self.w_proj_p(m_sch)
        locked_onehot = F.one_hot(pose_lock.clamp(0, 7), num_classes=8).to(pose_base.dtype) * 40.0 - 20.0
        pose_logits = torch.where(lk_f.unsqueeze(-1), locked_onehot, pose_base + delta_pose)

        delta_halo = keep_node * torch.sigmoid(self.w_gate_hl(torch.cat([h_new, m_sch], dim=-1))) * self.w_proj_hl(m_sch)
        halo_log_pred = torch.clamp(halo_base + delta_halo, min=0.0)

        out: Dict[str, torch.Tensor] = {
            "q_pred": q_pred,
            "pose_logits": pose_logits,
            "halo_log_pred": halo_log_pred,
            "h_node": h_new,
        }
        if return_aux:
            out["z_sch"] = z_sch
            out["aux_prox_emb"] = F.normalize(self.sch_enc.aux_prox_proj(z_sch), dim=-1)
            out["aux_order_score"] = self.sch_enc.aux_order_head(z_sch).squeeze(-1)
            out["keep_node"] = keep_node.squeeze(-1)
        return out


class BoardFlowHGv2OnnxWrapper(nn.Module):
    """Flat-tuple Opset-17 ONNX export wrapper for BoardFlowHGv2SchAdapter (strips aux heads!)."""

    def __init__(self, model: BoardFlowHGv2SchAdapter) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        Xv: torch.Tensor, Xu: torch.Tensor, Xp: torch.Tensor, b: torch.Tensor,
        pad_comp: torch.Tensor, pad_net: torch.Tensor, pad_role: torch.Tensor, pad_to_nc: torch.Tensor,
        nc_comp: torch.Tensor, nc_net: torch.Tensor, nc_to_nm: torch.Tensor, nm_net: torch.Tensor,
        nc_same_mod_cnt: torch.Tensor, net_type: torch.Tensor,
        net_deg_pad: torch.Tensor, net_deg_comp: torch.Tensor, net_deg_mod: torch.Tensor,
        group: torch.Tensor, mod_board_id: torch.Tensor, node_board_id: torch.Tensor,
        lock_mask: torch.Tensor, q_lock: torch.Tensor, pose_lock: torch.Tensor,
        Xs: torch.Tensor, sch_valid: torch.Tensor, sch_q: torch.Tensor,
        sch_edge_index: torch.Tensor, sch_edge_attr: torch.Tensor, has_sch: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        res = self.model(
            Xv=Xv, Xu=Xu, Xp=Xp, b=b,
            pad_comp=pad_comp, pad_net=pad_net, pad_role=pad_role, pad_to_nc=pad_to_nc,
            nc_comp=nc_comp, nc_net=nc_net, nc_to_nm=nc_to_nm, nm_net=nm_net,
            nc_same_mod_cnt=nc_same_mod_cnt, net_type=net_type,
            net_deg_pad=net_deg_pad, net_deg_comp=net_deg_comp, net_deg_mod=net_deg_mod,
            group=group, mod_board_id=mod_board_id, node_board_id=node_board_id,
            lock_mask=lock_mask, q_lock=q_lock, pose_lock=pose_lock,
            Xs=Xs, sch_valid=sch_valid, sch_q=sch_q,
            sch_edge_index=sch_edge_index, sch_edge_attr=sch_edge_attr, has_sch=has_sch,
            force_drop_sch=False, return_aux=False,
        )
        return res["q_pred"], res["pose_logits"], res["halo_log_pred"]


def export_v2_sch_onnx(model: BoardFlowHGv2SchAdapter, sample_inputs: Dict[str, torch.Tensor], onnx_path: str) -> None:
    model.eval()
    wrapper = BoardFlowHGv2OnnxWrapper(model).eval()
    keys = [
        "Xv", "Xu", "Xp", "b",
        "pad_comp", "pad_net", "pad_role", "pad_to_nc",
        "nc_comp", "nc_net", "nc_to_nm", "nm_net", "nc_same_mod_cnt",
        "net_type", "net_deg_pad", "net_deg_comp", "net_deg_mod",
        "group", "mod_board_id", "node_board_id",
        "lock_mask", "q_lock", "pose_lock",
        "Xs", "sch_valid", "sch_q", "sch_edge_index", "sch_edge_attr", "has_sch",
    ]
    args = tuple(sample_inputs[k] for k in keys)
    dyn_axes = {
        "Xv": {0: "V"}, "Xu": {0: "U"}, "Xp": {0: "P"}, "b": {0: "B"},
        "pad_comp": {0: "P"}, "pad_net": {0: "P"}, "pad_role": {0: "P"}, "pad_to_nc": {0: "P"},
        "nc_comp": {0: "M_nc"}, "nc_net": {0: "M_nc"}, "nc_to_nm": {0: "M_nc"},
        "nm_net": {0: "M_nm"}, "nc_same_mod_cnt": {0: "M_nc"},
        "net_type": {0: "U"}, "net_deg_pad": {0: "U"}, "net_deg_comp": {0: "U"}, "net_deg_mod": {0: "U"},
        "group": {0: "V"}, "mod_board_id": {0: "K"}, "node_board_id": {0: "V"},
        "lock_mask": {0: "V"}, "q_lock": {0: "V"}, "pose_lock": {0: "V"},
        "Xs": {0: "V"}, "sch_valid": {0: "V"}, "sch_q": {0: "V"},
        "sch_edge_index": {1: "E"}, "sch_edge_attr": {0: "E"}, "has_sch": {0: "B"},
        "q_pred": {0: "V"}, "pose_logits": {0: "V"}, "halo_log_pred": {0: "V"},
    }
    torch.onnx.export(
        wrapper, args, onnx_path,
        input_names=keys, output_names=["q_pred", "pose_logits", "halo_log_pred"],
        dynamic_axes=dyn_axes, opset_version=17, do_constant_folding=True, dynamo=False,
    )


# ---------------------------------------------------------------------------
# Hypothesis 2C: C_2 180-deg Symmetry-Aware + Pad-Vector-Aligned Pose Head
# ---------------------------------------------------------------------------

class PadAwarePoseV2Head(nn.Module):
    """Computes explicit 8-pose pad-to-neighbor geometric alignment scores from predicted q_pred
    and fuses them with frozen Arm A node features `h_final` to predict 8-state C_4 x Z_2 poses.

    ZERO GT leakage: uses ONLY predicted `q_pred`, netlist topology, and canonical `pad_local_q`!
    """

    def __init__(self, hidden_dim: int = 128) -> None:
        super().__init__()
        # Input per node: h_final [H] + Xv [32] + 8-pose explicit wirelength-alignment score [8]
        # + mean neighbor direction vector (dx, dy, |dx|, |dy|) [4] + is_sym2pin flag [1]
        in_dim = hidden_dim + 32 + 8 + 4 + 1
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 8),
        )
        # Learnable temperature scaling the analytical 8-pose pad-alignment score directly into logits
        self.align_scale = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def compute_sym2pin_mask(Xv: torch.Tensor) -> torch.Tensor:
        """Identify symmetric 2-pin unpolarized passives (R, C, L, FB with pin_count <= 2).
        Xv[:, 1..4] are one-hot for (R, C, L, FB); Xv[:, 15] = log1p(pin_count)/5.0 (<= log1p(2)/5 = 0.2197)."""
        is_rclf = (Xv[:, 1] + Xv[:, 2] + Xv[:, 3] + Xv[:, 4]) > 0.5
        is_2pin = Xv[:, 15] <= (math.log1p(2.0) / 5.0 + 1e-3)
        return is_rclf & is_2pin

    @staticmethod
    def compute_pad_alignment_features(
        q_pred: torch.Tensor,      # [V, 2]
        pad_comp: torch.Tensor,    # [P]
        pad_net: torch.Tensor,     # [P]
        pad_local_q: torch.Tensor, # [P, 2]
        net_type: torch.Tensor,    # [U]
        net_deg_comp: torch.Tensor,# [U]
        U: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """For each component v and each candidate pose z in 0..7, compute how well rotating v's pads
        by A_z aligns each pad toward the centroid of the OTHER components on the same non-GND net!"""
        V = q_pred.size(0)
        # Compute net centroids of predicted component coords (non-GND, deg <= 32)
        valid_p = (net_type[pad_net] != NET_CLASS_GND) & (net_deg_comp[pad_net] >= 2) & (net_deg_comp[pad_net] <= 32)
        vf = valid_p.to(q_pred.dtype).unsqueeze(1)
        net_sum = scatter_add_2d(q_pred[pad_comp] * vf, pad_net, U)
        net_cnt = scatter_add_2d(vf, pad_net, U).clamp(min=1.0)
        net_cent = net_sum / net_cnt  # [U, 2]

        # Vector from component center to net centroid (excluding self if cnt > 1)
        cnt_p = net_cnt[pad_net]
        other_cent = (net_sum[pad_net] - q_pred[pad_comp]) / (cnt_p - 1.0).clamp(min=1.0)
        dir_vec = other_cent - q_pred[pad_comp]  # [P, 2]
        dir_norm = torch.sqrt((dir_vec * dir_vec).sum(dim=-1, keepdim=True) + 1e-6)
        dir_unit = (dir_vec / dir_norm) * vf

        # Rotated pad offsets for all 8 poses z = 0..7
        lx, ly = pad_local_q[:, 0], pad_local_q[:, 1]
        ox = torch.stack([lx, -ly, -lx, ly, -lx, -ly, lx, ly], dim=-1)  # [P, 8]
        oy = torch.stack([ly, lx, -ly, -lx, ly, -lx, -ly, lx], dim=-1)  # [P, 8]
        plen = torch.sqrt(lx * lx + ly * ly + 1e-8).unsqueeze(-1)
        # Positive dot product = pad points TOWARD its connected net neighbors!
        dot_z = ((ox * dir_unit[:, 0:1] + oy * dir_unit[:, 1:2]) / plen) * vf  # [P, 8]
        p_cnt_v = scatter_add_2d(vf, pad_comp, V).clamp(min=1.0)
        pose_align_8 = scatter_add_2d(dot_z, pad_comp, V) / p_cnt_v            # [V, 8]

        # Mean neighbor axis vector [dx, dy, |dx|, |dy|] (strong cue for 0 vs 90 deg!)
        nb_vec = scatter_add_2d(dir_unit, pad_comp, V) / p_cnt_v               # [V, 2]
        nb_abs = scatter_add_2d(dir_unit.abs(), pad_comp, V) / p_cnt_v         # [V, 2]
        nb_feat = torch.cat([nb_vec, nb_abs], dim=-1)                          # [V, 4]
        return pose_align_8, nb_feat

    def forward(
        self,
        h_final: torch.Tensor,
        Xv: torch.Tensor,
        q_pred: torch.Tensor,
        pad_comp: torch.Tensor,
        pad_net: torch.Tensor,
        pad_local_q: torch.Tensor,
        net_type: torch.Tensor,
        net_deg_comp: torch.Tensor,
        U: int,
        lock_mask: torch.Tensor,
        pose_lock: torch.Tensor,
    ) -> torch.Tensor:
        pose_align_8, nb_feat = self.compute_pad_alignment_features(
            q_pred, pad_comp, pad_net, pad_local_q, net_type, net_deg_comp, U
        )
        sym_f = self.compute_sym2pin_mask(Xv).to(h_final.dtype).unsqueeze(-1)
        feat = torch.cat([h_final, Xv, pose_align_8, nb_feat, sym_f], dim=-1)
        logits = self.mlp(feat) + self.align_scale * pose_align_8

        lk_f = lock_mask.to(torch.bool)
        locked_onehot = F.one_hot(pose_lock.clamp(0, 7), num_classes=8).to(logits.dtype) * 40.0 - 20.0
        return torch.where(lk_f.unsqueeze(-1), locked_onehot, logits)


def compute_c2_symmetry_pose_loss(
    pose_logits: torch.Tensor,  # [V, 8]
    Y_pose: torch.Tensor,       # [V] long (0..7)
    Xv: torch.Tensor,           # [V, 32]
    mov_mask: torch.Tensor,     # [V] bool
    c2_tiebreak_w: float = 0.25,
) -> torch.Tensor:
    """$C_2$ 180-deg symmetry-aware pose loss:
    - For asymmetric / >=3-pin components: exact 8-state cross-entropy.
    - For symmetric 2-pin unpolarized passives (R/C/L/FB): marginal C_2 log-likelihood
      -log(P(z) + P(z ^ 2)) + mild exact tie-breaker so horizontal vs vertical & top vs bottom
      get clean gradients without 0°/180° label noise!
    """
    logits = pose_logits[mov_mask]
    y = Y_pose[mov_mask]
    sym = PadAwarePoseV2Head.compute_sym2pin_mask(Xv)[mov_mask]

    ce_exact = F.cross_entropy(logits, y, reduction="none")
    if sym.any():
        log_p = F.log_softmax(logits[sym], dim=-1)
        y_s = y[sym]
        # Flip rotation by 180 deg keeping side bit b unchanged: k -> (k + 2) % 4 => z ^ 2!
        y_180 = y_s ^ 2
        lp0 = log_p.gather(1, y_s.unsqueeze(1)).squeeze(1)
        lp1 = log_p.gather(1, y_180.unsqueeze(1)).squeeze(1)
        c2_nll = -torch.logaddexp(lp0, lp1)
        loss_vec = ce_exact.clone()
        loss_vec[sym] = (1.0 - c2_tiebreak_w) * c2_nll + c2_tiebreak_w * ce_exact[sym]
        return loss_vec.mean()
    return ce_exact.mean()
