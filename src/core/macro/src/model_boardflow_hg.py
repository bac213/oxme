"""BoardFlow-HG (V3 Constitution) + Sch-Conditioned Placement Backbone.

Implements all mandatory architectural guarantees from:
- V3 Master Roadmap Constitution #2 & #4
- Paper 3 (`paper3_hypergraph_macro_blueprint.md`) & Followup (`paper3_followup.md`)
- Paper 8 §4.4 (`paper8_pcb_engine_routing_blueprint.md`)

Key components:
1. Hierarchical Mean Aggregation (`pad -> comp -> module -> net`) + explicit counts `log1p(d)`
   + Bounded Power Broadcast `a(e) = min(1, sqrt(32 / max(1, d_comp(e))))`,
     `P(i) = sum_e [a(e) * B(msg(e, i))] / max(1, num_incident_pwr_nets(i))`,
     `h'(i) = LN(h(i) + sig(i) + local(i) + 0.25 * sigmoid(g(i)) * P(i))`
   + Global GND shortcut isolation (no dynamic broadcast on GND nets).
2. Controlled `agg_mode="raw_sum"` mode (classic unnormalized DE-HNN sum) for fair
   parameter-matched high-fanout ablation (`<=32 / 33-199 / 200+`).
3. Two-level Virtual Nodes (Module VN -> Board Super-VN) with strict per-board isolation.
4. Hard edge-lock Inpainting `where(lock_mask, x_lock, x)` guaranteeing EXACT 0.0 lock drift.
5. Optional `SchEncoder` (3 schematic weak relations) with zero-initialized gated residual
   `h2 = h + gate * Wz(z)` (`Wz` bias=False, zero-init) + 30% whole-board modality dropout
   guaranteeing byte-for-byte identity to pure-netlist baseline when `has_sch == 0`.
6. Clean Opset-17 ONNX export wrapper (Gather + MatMul + Sigmoid + LayerNorm + ScatterElements(add)).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

NET_CLASS_POWER = 1
NET_CLASS_GND = 2
NET_CLASS_HI_UNK = 8


# ---------------------------------------------------------------------------
# Deterministic Topology-Only Hierarchical Index Builder (Host / Precompute)
# ---------------------------------------------------------------------------

def build_hier_indices(
    pad_comp: torch.Tensor,   # [P] int64
    pad_net: torch.Tensor,    # [P] int64
    group: torch.Tensor,      # [V] int64 (global module IDs across batch)
    num_nets: int,
    num_comps: int,
) -> Dict[str, torch.Tensor]:
    """Build deterministic CSR-like grouping indices for `pad -> (net,comp) -> (net,mod) -> net`.

    Runs strictly on topology integer indices (zero coordinates, zero GT).
    Eliminates any `torch.unique` inside the ONNX graph!
    """
    device = pad_comp.device
    P = pad_comp.numel()
    if P == 0:
        z = torch.zeros(0, dtype=torch.long, device=device)
        return {
            "pad_to_nc": z,
            "nc_comp": z,
            "nc_net": z,
            "nc_to_nm": z,
            "nm_net": z,
            "nc_same_mod_pwr_cnt": torch.zeros(0, dtype=torch.float32, device=device),
        }

    # Unique (net, comp) pairs
    nc_key = pad_net.to(torch.int64) * (num_comps + 1) + pad_comp.to(torch.int64)
    uniq_nc, pad_to_nc = torch.unique(nc_key, sorted=True, return_inverse=True)
    nc_net = torch.div(uniq_nc, num_comps + 1, rounding_mode="floor")
    nc_comp = uniq_nc % (num_comps + 1)

    # Unique (net, module) pairs from (net, comp) pairs
    nc_mod = group[nc_comp].to(torch.int64)
    num_mods = int(group.max().item()) + 1 if group.numel() > 0 else 1
    nm_key = nc_net * (num_mods + 1) + nc_mod
    uniq_nm, nc_to_nm = torch.unique(nm_key, sorted=True, return_inverse=True)
    nm_net = torch.div(uniq_nm, num_mods + 1, rounding_mode="floor")

    # Count how many distinct components in the same module share each (net, module) pair
    ones_nc = torch.ones(nc_net.numel(), dtype=torch.float32, device=device)
    nm_comp_cnt = torch.zeros(uniq_nm.numel(), dtype=torch.float32, device=device)
    nm_comp_cnt.index_add_(0, nc_to_nm, ones_nc)
    nc_same_mod_cnt = nm_comp_cnt[nc_to_nm]  # >= 2 implies local intra-module partner on same net

    return {
        "pad_to_nc": pad_to_nc.to(torch.long),
        "nc_comp": nc_comp.to(torch.long),
        "nc_net": nc_net.to(torch.long),
        "nc_to_nm": nc_to_nm.to(torch.long),
        "nm_net": nm_net.to(torch.long),
        "nc_same_mod_cnt": nc_same_mod_cnt,
    }


def scatter_add_2d(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """ONNX Opset-17 friendly 2D scatter-add (branch-free, supports empty E=0 tensors)."""
    out = torch.zeros((dim_size, src.size(1)), dtype=src.dtype, device=src.device)
    idx_exp = index.unsqueeze(1).expand(-1, src.size(1))
    return out.scatter_add(0, idx_exp, src)


def rms_bound(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """B(x) = x / max(1, RMS(x)) along last dimension (Paper 3 Followup §1.2)."""
    rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
    return x / torch.clamp(rms, min=1.0)


# ---------------------------------------------------------------------------
# BoardFlow-HG Hypergraph + Two-Level Virtual Node Layer
# ---------------------------------------------------------------------------

class BoardFlowHGLayer(nn.Module):
    """Single BoardFlow-HG layer supporting both `hier_bounded` (V3) and `raw_sum` (DE-HNN baseline)."""

    def __init__(
        self,
        hidden_dim: int = 128,
        pin_dim: int = 32,
        agg_mode: str = "hier_bounded",
        pwr_deg_scale: float = 32.0,
        pwr_res_cap: float = 0.25,
    ) -> None:
        super().__init__()
        assert agg_mode in ("hier_bounded", "raw_sum"), f"Unknown agg_mode: {agg_mode}"
        self.hidden_dim = hidden_dim
        self.pin_dim = pin_dim
        self.agg_mode = agg_mode
        self.pwr_deg_scale = pwr_deg_scale
        self.pwr_res_cap = pwr_res_cap

        # Net -> Component message projections
        self.w_z2v = nn.Linear(hidden_dim, hidden_dim)
        self.w_p2v = nn.Linear(pin_dim, hidden_dim)

        # Signal branch node update
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Local short-range power/decoupling branch (intra-module / low-fanout power rails)
        self.local_pwr_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Independent per-node bounded power gate g(i)
        self.pwr_gate = nn.Linear(hidden_dim, hidden_dim)
        self.norm_v = nn.LayerNorm(hidden_dim)

        # Component + Pin -> Net update
        self.phi_v2u = nn.Sequential(
            nn.Linear(hidden_dim + pin_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # 3 role slots (src, sink, unk) + 3 explicit log1p counts + 3 role presence bits = 3*H + 6
        self.net_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 4 + 6, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm_u = nn.LayerNorm(hidden_dim)

        # Two-level Virtual Nodes (Module VN -> Board Super-VN)
        self.mod_vn_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.board_vn_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.vn_down_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm_out = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,                # [V, H]
        z: torch.Tensor,                # [U, H]
        p: torch.Tensor,                # [P, Hp]
        pad_comp: torch.Tensor,         # [P]
        pad_net: torch.Tensor,          # [P]
        pad_role: torch.Tensor,         # [P, 3] (src, sink, unk)
        pad_to_nc: torch.Tensor,        # [P]
        nc_comp: torch.Tensor,          # [M_nc]
        nc_net: torch.Tensor,           # [M_nc]
        nc_to_nm: torch.Tensor,         # [M_nc]
        nm_net: torch.Tensor,           # [M_nm]
        nc_same_mod_cnt: torch.Tensor,  # [M_nc]
        net_type: torch.Tensor,         # [U]
        net_deg_pad: torch.Tensor,      # [U] float
        net_deg_comp: torch.Tensor,     # [U] float
        net_deg_mod: torch.Tensor,      # [U] float
        group: torch.Tensor,            # [V]
        mod_board_id: torch.Tensor,     # [K_tot]
        node_board_id: torch.Tensor,    # [V]
        num_mods: int,
        num_boards: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        V = h.size(0)
        U = z.size(0)
        M_nc = nc_comp.size(0)
        M_nm = nm_net.size(0)

        # ---- Stage 1: Net -> Component Propagation ----
        if self.agg_mode == "hier_bounded":
            # Deduplicated pad-to-(net,comp) mean so duplicate/stacked pads never amplify global msg
            ones_p = torch.ones((p.size(0), 1), dtype=h.dtype, device=h.device)
            p_nc_cnt = scatter_add_2d(ones_p, pad_to_nc, M_nc).clamp(min=1.0)
            p_nc = scatter_add_2d(p, pad_to_nc, M_nc) / p_nc_cnt  # [M_nc, Hp]

            raw_msg = self.w_z2v(z)[nc_net] * torch.sigmoid(self.w_p2v(p_nc))  # [M_nc, H]

            nc_ntype = net_type[nc_net]
            is_gnd_nc = (nc_ntype == NET_CLASS_GND)
            is_pwr_nc = (nc_ntype == NET_CLASS_POWER) | (nc_ntype == NET_CLASS_HI_UNK)
            is_sig_nc = (~is_gnd_nc) & (~is_pwr_nc)

            # 1a. Signal channel (mean over incident signal nets + explicit log count)
            sig_mask_f = is_sig_nc.to(h.dtype).unsqueeze(1)
            sig_sum = scatter_add_2d(raw_msg * sig_mask_f, nc_comp, V)
            sig_cnt = scatter_add_2d(sig_mask_f, nc_comp, V)
            sig_agg = sig_sum / sig_cnt.clamp(min=1.0)
            sig_branch = self.node_mlp(torch.cat([h, sig_agg, torch.log1p(sig_cnt) / 4.0], dim=-1))

            # 1b. Global bounded power broadcast (Paper 3 Followup §1.2 exact formula!)
            #     a(e) = min(1, sqrt(32 / max(1, d_comp(e))))
            #     P(i) = sum_e [a(e) * B(msg(e, i))] / max(1, num_incident_pwr_nets(i))
            pwr_mask_f = is_pwr_nc.to(h.dtype).unsqueeze(1)
            d_eff = net_deg_comp[nc_net].to(h.dtype).clamp(min=1.0).unsqueeze(1)
            a_e = torch.clamp(torch.sqrt(self.pwr_deg_scale / d_eff), max=1.0)
            bounded_pwr_msg = a_e * rms_bound(raw_msg) * pwr_mask_f
            pwr_sum = scatter_add_2d(bounded_pwr_msg, nc_comp, V)
            pwr_cnt = scatter_add_2d(pwr_mask_f, nc_comp, V)
            P_i = pwr_sum / pwr_cnt.clamp(min=1.0)
            pwr_res = self.pwr_res_cap * torch.sigmoid(self.pwr_gate(h)) * P_i

            # 1c. Local short-range power/decoupling channel (intra-module or low-fanout d <= 12)
            is_local_pwr = is_pwr_nc & ((d_eff.squeeze(1) <= 12.0) | (nc_same_mod_cnt >= 2.0))
            loc_mask_f = is_local_pwr.to(h.dtype).unsqueeze(1)
            loc_sum = scatter_add_2d(rms_bound(raw_msg) * loc_mask_f, nc_comp, V)
            loc_cnt = scatter_add_2d(loc_mask_f, nc_comp, V)
            loc_agg = loc_sum / loc_cnt.clamp(min=1.0)
            loc_has = (loc_cnt > 0.5).to(h.dtype)
            local_branch = 0.25 * loc_has * self.local_pwr_mlp(torch.cat([h, loc_agg], dim=-1))

            # Global GND produces ZERO dynamic broadcast!
            h1 = self.norm_v(h + sig_branch + local_branch + pwr_res)

            # Diagnostics for anti-swamping verification
            diag_pwr_rms = torch.sqrt(torch.mean(pwr_res * pwr_res, dim=-1) + 1e-12)
            diag_sig_rms = torch.sqrt(torch.mean(sig_branch * sig_branch, dim=-1) + 1e-12)
        else:
            # Classic DE-HNN unnormalized sum over ALL pad incidences (including power & GND)
            raw_msg_p = self.w_z2v(z)[pad_net] * torch.sigmoid(self.w_p2v(p))  # [P, H]
            ones_p = torch.ones((p.size(0), 1), dtype=h.dtype, device=h.device)
            all_sum = scatter_add_2d(raw_msg_p, pad_comp, V)
            all_cnt = scatter_add_2d(ones_p, pad_comp, V)
            sig_branch = self.node_mlp(torch.cat([h, all_sum, torch.log1p(all_cnt) / 4.0], dim=-1))
            h1 = self.norm_v(h + sig_branch)

            # Track power contribution RMS in raw_sum mode for fair comparison
            p_is_pwr = ((net_type[pad_net] == NET_CLASS_POWER) | (net_type[pad_net] == NET_CLASS_GND)).to(h.dtype).unsqueeze(1)
            pwr_raw_sum = scatter_add_2d(raw_msg_p * p_is_pwr, pad_comp, V)
            diag_pwr_rms = torch.sqrt(torch.mean(pwr_raw_sum * pwr_raw_sum, dim=-1) + 1e-12)
            diag_sig_rms = torch.sqrt(torch.mean(sig_branch * sig_branch, dim=-1) + 1e-12)

        # ---- Stage 2: Component + Pin -> Net Update ----
        x_p = self.phi_v2u(torch.cat([h1[pad_comp], p], dim=-1))  # [P, H]

        if self.agg_mode == "hier_bounded":
            # Hierarchical Mean: Pad -> (Net, Comp) -> (Net, Module) -> Net for each role slot
            parts = []
            presences = []
            for j in range(3):
                w_p = pad_role[:, j : j + 1].to(h.dtype)  # [P, 1]
                # Level 1: Pad -> (Net, Comp) weighted mean
                num_nc = scatter_add_2d(x_p * w_p, pad_to_nc, M_nc)
                den_nc = scatter_add_2d(w_p, pad_to_nc, M_nc)
                has_nc = (den_nc > 1e-6).to(h.dtype)
                m_nc = num_nc / den_nc.clamp(min=1e-6)
                # Level 2: Comp -> (Net, Module) equal-weight mean
                num_nm = scatter_add_2d(m_nc * has_nc, nc_to_nm, M_nm)
                den_nm = scatter_add_2d(has_nc, nc_to_nm, M_nm)
                has_nm = (den_nm > 1e-6).to(h.dtype)
                m_nm = num_nm / den_nm.clamp(min=1e-6)
                # Level 3: Module -> Net equal-weight mean
                num_u = scatter_add_2d(m_nm * has_nm, nm_net, U)
                den_u = scatter_add_2d(has_nm, nm_net, U)
                has_u = (den_u > 1e-6).to(h.dtype)
                part_u = num_u / den_u.clamp(min=1.0)
                parts.append(part_u)
                presences.append(has_u)
        else:
            # Classic DE-HNN unnormalized sum per role slot (no hierarchical mean)
            parts = []
            presences = []
            for j in range(3):
                w_p = pad_role[:, j : j + 1].to(h.dtype)
                sum_u = scatter_add_2d(x_p * w_p, pad_net, U)
                cnt_u = scatter_add_2d(w_p, pad_net, U)
                parts.append(sum_u)
                presences.append((cnt_u > 1e-6).to(h.dtype))

        counts_feat = torch.stack(
            [
                torch.log1p(net_deg_pad.to(h.dtype)) / 6.0,
                torch.log1p(net_deg_comp.to(h.dtype)) / 6.0,
                torch.log1p(net_deg_mod.to(h.dtype)) / 5.0,
            ],
            dim=-1,
        )  # [U, 3]
        net_in = torch.cat([z, parts[0], parts[1], parts[2], counts_feat, presences[0], presences[1], presences[2]], dim=-1)
        z1 = self.norm_u(z + self.net_mlp(net_in))

        # ---- Stage 3: Two-Level Virtual Nodes (Module VN -> Board Super-VN) ----
        ones_v = torch.ones((V, 1), dtype=h.dtype, device=h.device)
        mod_cnt = scatter_add_2d(ones_v, group, num_mods).clamp(min=1.0)
        mod_mean = scatter_add_2d(h1, group, num_mods) / mod_cnt
        g_mod = self.mod_vn_mlp(mod_mean)  # [K_tot, H]

        ones_m = torch.ones((num_mods, 1), dtype=h.dtype, device=h.device)
        brd_cnt = scatter_add_2d(ones_m, mod_board_id, num_boards).clamp(min=1.0)
        brd_mean = scatter_add_2d(g_mod, mod_board_id, num_boards) / brd_cnt
        g_brd = self.board_vn_mlp(brd_mean)  # [B, H]

        h_out = self.norm_out(h1 + self.vn_down_mlp(torch.cat([h1, g_mod[group], g_brd[node_board_id]], dim=-1)))

        diags = {
            "pwr_res_rms": diag_pwr_rms,
            "sig_rms": diag_sig_rms,
        }
        return h_out, z1, diags


# ---------------------------------------------------------------------------
# Optional SchEncoder (Paper 8 §4.4: 2-layer 32-dim + Zero-Init Gated Residual)
# ---------------------------------------------------------------------------

class SchEncoder(nn.Module):
    """Encodes the 3 schematic weak relations (A_near, non-public-net cluster, trusted DAG flow)."""

    def __init__(self, in_dim: int = 12, edge_dim: int = 6, sch_dim: int = 32, hidden_dim: int = 128) -> None:
        super().__init__()
        self.sch_dim = sch_dim
        self.in_mlp = nn.Sequential(
            nn.Linear(in_dim, sch_dim),
            nn.SiLU(),
            nn.Linear(sch_dim, sch_dim),
        )
        self.msg1 = nn.Sequential(
            nn.Linear(sch_dim + edge_dim, sch_dim),
            nn.SiLU(),
            nn.Linear(sch_dim, sch_dim),
        )
        self.norm1 = nn.LayerNorm(sch_dim)
        self.msg2 = nn.Sequential(
            nn.Linear(sch_dim + edge_dim, sch_dim),
            nn.SiLU(),
            nn.Linear(sch_dim, sch_dim),
        )
        self.norm2 = nn.LayerNorm(sch_dim)

        # Paper 8 §4.4 zero-initialized gated residual fusion:
        # gate = keep[board] * q * sigmoid(Wg([h, z]))
        # h2   = h + gate * Wz(z)   (Wz bias=False, ZERO-INIT!)
        self.w_gate = nn.Linear(hidden_dim + sch_dim, hidden_dim)
        self.w_proj = nn.Linear(sch_dim, hidden_dim, bias=False)
        nn.init.zeros_(self.w_proj.weight)

    def encode(
        self,
        Xs: torch.Tensor,            # [V, 12]
        sch_valid: torch.Tensor,     # [V, 1]
        sch_edge_index: torch.Tensor,# [2, E]
        sch_edge_attr: torch.Tensor, # [E, 6]
    ) -> torch.Tensor:
        V = Xs.size(0)
        valid = sch_valid.to(Xs.dtype)
        z = self.in_mlp(Xs) * valid

        # Branch-free sparse message passing (works cleanly for E >= 0 in PyTorch & ONNX Opset-17)
        src = sch_edge_index[0]
        dst = sch_edge_index[1]
        econf = sch_edge_attr[:, 5:6].to(Xs.dtype).clamp(min=0.0)
        w_raw = scatter_add_2d(econf, dst, V)
        w_sum = w_raw.clamp(min=1.0)
        has_e = (w_raw > 1e-6).to(Xs.dtype)

        m1 = self.msg1(torch.cat([z[src], sch_edge_attr.to(Xs.dtype)], dim=-1)) * econf
        agg1 = (scatter_add_2d(m1, dst, V) / w_sum) * has_e
        z = self.norm1(z + agg1) * valid

        m2 = self.msg2(torch.cat([z[src], sch_edge_attr.to(Xs.dtype)], dim=-1)) * econf
        agg2 = (scatter_add_2d(m2, dst, V) / w_sum) * has_e
        z = self.norm2(z + agg2) * valid

        return torch.where(valid > 0.5, torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(z))

    def fuse(
        self,
        h: torch.Tensor,          # [V, H]
        z_sch: torch.Tensor,      # [V, 32]
        sch_q: torch.Tensor,      # [V, 1]
        keep_board: torch.Tensor, # [B, 1] float (0 or 1)
        node_board_id: torch.Tensor, # [V]
    ) -> torch.Tensor:
        keep_node = keep_board[node_board_id].to(h.dtype)  # [V, 1]
        gate = keep_node * sch_q.to(h.dtype) * torch.sigmoid(self.w_gate(torch.cat([h, z_sch], dim=-1)))
        return h + gate * self.w_proj(z_sch)


# ---------------------------------------------------------------------------
# Full BoardFlow-HG Model
# ---------------------------------------------------------------------------

class BoardFlowHG(nn.Module):
    """V3 Constitution BoardFlow-HG macro placement & halo predictor."""

    def __init__(
        self,
        node_in_dim: int = 32,
        net_in_dim: int = 16,
        pin_in_dim: int = 16,
        board_in_dim: int = 72,
        hidden_dim: int = 128,
        pin_dim: int = 32,
        num_layers: int = 4,
        agg_mode: str = "hier_bounded",
        use_sch: bool = False,
        sch_dropout: float = 0.30,
        pwr_deg_scale: float = 32.0,
        pwr_res_cap: float = 0.25,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pin_dim = pin_dim
        self.num_layers = num_layers
        self.agg_mode = agg_mode
        self.use_sch = use_sch
        self.sch_dropout = sch_dropout

        # Input encoders
        self.enc_v = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.enc_b = nn.Sequential(
            nn.Linear(board_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.enc_u = nn.Sequential(
            nn.Linear(net_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.enc_p = nn.Sequential(
            nn.Linear(pin_in_dim, pin_dim),
            nn.SiLU(),
            nn.Linear(pin_dim, pin_dim),
        )

        # Optional Schematic Branch (Paper 8 §4.4)
        self.sch_encoder = SchEncoder(in_dim=12, edge_dim=6, sch_dim=32, hidden_dim=hidden_dim) if use_sch else None

        # Stacked BoardFlow-HG layers
        self.layers = nn.ModuleList(
            [
                BoardFlowHGLayer(
                    hidden_dim=hidden_dim,
                    pin_dim=pin_dim,
                    agg_mode=agg_mode,
                    pwr_deg_scale=pwr_deg_scale,
                    pwr_res_cap=pwr_res_cap,
                )
                for _ in range(num_layers)
            ]
        )

        # Prediction heads
        self.head_q = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 2),
        )
        self.head_pose = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 8),
        )
        self.head_halo = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 4),
        )

    def forward(
        self,
        Xv: torch.Tensor,               # [V, 32]
        Xu: torch.Tensor,               # [U, 16]
        Xp: torch.Tensor,               # [P, 16]
        b: torch.Tensor,                # [B, 72]
        pad_comp: torch.Tensor,         # [P] long
        pad_net: torch.Tensor,          # [P] long
        pad_role: torch.Tensor,         # [P, 3]
        pad_to_nc: torch.Tensor,        # [P] long
        nc_comp: torch.Tensor,          # [M_nc] long
        nc_net: torch.Tensor,           # [M_nc] long
        nc_to_nm: torch.Tensor,         # [M_nc] long
        nm_net: torch.Tensor,           # [M_nm] long
        nc_same_mod_cnt: torch.Tensor,  # [M_nc] float
        net_type: torch.Tensor,         # [U] long
        net_deg_pad: torch.Tensor,      # [U] float
        net_deg_comp: torch.Tensor,     # [U] float
        net_deg_mod: torch.Tensor,      # [U] float
        group: torch.Tensor,            # [V] long
        mod_board_id: torch.Tensor,     # [K_tot] long
        node_board_id: torch.Tensor,    # [V] long
        lock_mask: torch.Tensor,        # [V] float/bool (1=locked, 0=movable)
        q_lock: torch.Tensor,           # [V, 2]
        pose_lock: torch.Tensor,        # [V] long (0..7)
        Xs: Optional[torch.Tensor] = None,             # [V, 12]
        sch_valid: Optional[torch.Tensor] = None,      # [V, 1]
        sch_q: Optional[torch.Tensor] = None,          # [V, 1]
        sch_edge_index: Optional[torch.Tensor] = None, # [2, E]
        sch_edge_attr: Optional[torch.Tensor] = None,  # [E, 6]
        has_sch: Optional[torch.Tensor] = None,        # [B, 1] float/bool
        force_drop_sch: bool = False,
        return_diags: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B = b.size(0)
        K_tot = mod_board_id.size(0)

        h = self.enc_v(Xv) + self.enc_b(b)[node_board_id]
        z = self.enc_u(Xu)
        p = self.enc_p(Xp)

        # Optional Schematic Zero-Init Gated Residual (Paper 8 §4.4)
        if self.sch_encoder is not None and Xs is not None and sch_valid is not None and sch_q is not None and not force_drop_sch:
            if has_sch is None:
                has_sch_b = torch.ones((B, 1), dtype=torch.bool, device=h.device)
            else:
                has_sch_b = has_sch.to(torch.bool).view(B, 1)

            if self.training and self.sch_dropout > 0.0:
                keep_b = ((torch.rand((B, 1), device=h.device) >= self.sch_dropout) & has_sch_b).to(h.dtype)
            else:
                keep_b = has_sch_b.to(h.dtype)

            e_idx = sch_edge_index if sch_edge_index is not None else torch.zeros((2, 0), dtype=torch.long, device=h.device)
            e_attr = sch_edge_attr if sch_edge_attr is not None else torch.zeros((0, 6), dtype=h.dtype, device=h.device)
            z_sch = self.sch_encoder.encode(Xs, sch_valid.view(-1, 1), e_idx, e_attr)
            h = self.sch_encoder.fuse(h, z_sch, sch_q.view(-1, 1), keep_b, node_board_id)

        layer_diags = []
        for layer in self.layers:
            h, z, diag = layer(
                h=h,
                z=z,
                p=p,
                pad_comp=pad_comp,
                pad_net=pad_net,
                pad_role=pad_role,
                pad_to_nc=pad_to_nc,
                nc_comp=nc_comp,
                nc_net=nc_net,
                nc_to_nm=nc_to_nm,
                nm_net=nm_net,
                nc_same_mod_cnt=nc_same_mod_cnt,
                net_type=net_type,
                net_deg_pad=net_deg_pad,
                net_deg_comp=net_deg_comp,
                net_deg_mod=net_deg_mod,
                group=group,
                mod_board_id=mod_board_id,
                node_board_id=node_board_id,
                num_mods=K_tot,
                num_boards=B,
            )
            if return_diags:
                layer_diags.append(diag)

        # Output predictions + HARD Inpainting `where(lock_mask, x_lock, x)`
        q_raw = 0.65 * torch.tanh(self.head_q(h))
        lk_f = lock_mask.to(torch.bool)
        q_pred = torch.where(lk_f.unsqueeze(-1), q_lock, q_raw)

        pose_raw = self.head_pose(h)
        locked_onehot = F.one_hot(pose_lock.clamp(0, 7), num_classes=8).to(pose_raw.dtype) * 40.0 - 20.0
        pose_logits = torch.where(lk_f.unsqueeze(-1), locked_onehot, pose_raw)

        halo_log_pred = F.softplus(self.head_halo(h))

        out: Dict[str, torch.Tensor] = {
            "q_pred": q_pred,
            "pose_logits": pose_logits,
            "halo_log_pred": halo_log_pred,
            "h_node": h,
        }
        if return_diags:
            out["pwr_res_rms_layers"] = torch.stack([d["pwr_res_rms"] for d in layer_diags], dim=0)
            out["sig_rms_layers"] = torch.stack([d["sig_rms"] for d in layer_diags], dim=0)
        return out


# ---------------------------------------------------------------------------
# Clean Single-Board Opset-17 ONNX Export Wrapper
# ---------------------------------------------------------------------------

class BoardFlowHGOnnxWrapper(nn.Module):
    """Flat-tuple single-board wrapper for Opset-17 ONNX export (zero Python dicts / dynamic ops)."""

    def __init__(self, model: BoardFlowHG, include_sch: bool = False) -> None:
        super().__init__()
        self.model = model
        self.include_sch = include_sch and (model.sch_encoder is not None)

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
        Xs: Optional[torch.Tensor] = None,
        sch_valid: Optional[torch.Tensor] = None,
        sch_q: Optional[torch.Tensor] = None,
        sch_edge_index: Optional[torch.Tensor] = None,
        sch_edge_attr: Optional[torch.Tensor] = None,
        has_sch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        res = self.model(
            Xv=Xv,
            Xu=Xu,
            Xp=Xp,
            b=b,
            pad_comp=pad_comp,
            pad_net=pad_net,
            pad_role=pad_role,
            pad_to_nc=pad_to_nc,
            nc_comp=nc_comp,
            nc_net=nc_net,
            nc_to_nm=nc_to_nm,
            nm_net=nm_net,
            nc_same_mod_cnt=nc_same_mod_cnt,
            net_type=net_type,
            net_deg_pad=net_deg_pad,
            net_deg_comp=net_deg_comp,
            net_deg_mod=net_deg_mod,
            group=group,
            mod_board_id=mod_board_id,
            node_board_id=node_board_id,
            lock_mask=lock_mask,
            q_lock=q_lock,
            pose_lock=pose_lock,
            Xs=Xs if self.include_sch else None,
            sch_valid=sch_valid if self.include_sch else None,
            sch_q=sch_q if self.include_sch else None,
            sch_edge_index=sch_edge_index if self.include_sch else None,
            sch_edge_attr=sch_edge_attr if self.include_sch else None,
            has_sch=has_sch if self.include_sch else None,
            force_drop_sch=not self.include_sch,
            return_diags=False,
        )
        return res["q_pred"], res["pose_logits"], res["halo_log_pred"]


def export_boardflow_onnx(
    model: BoardFlowHG,
    sample_inputs: Dict[str, torch.Tensor],
    onnx_path: str,
    include_sch: bool = False,
) -> None:
    """Export BoardFlow-HG to Opset-17 ONNX with dynamic node/net/pad/module axes."""
    model.eval()
    wrapper = BoardFlowHGOnnxWrapper(model, include_sch=include_sch).eval()

    base_keys = [
        "Xv", "Xu", "Xp", "b",
        "pad_comp", "pad_net", "pad_role", "pad_to_nc",
        "nc_comp", "nc_net", "nc_to_nm", "nm_net", "nc_same_mod_cnt",
        "net_type", "net_deg_pad", "net_deg_comp", "net_deg_mod",
        "group", "mod_board_id", "node_board_id",
        "lock_mask", "q_lock", "pose_lock",
    ]
    sch_keys = ["Xs", "sch_valid", "sch_q", "sch_edge_index", "sch_edge_attr", "has_sch"]
    keys = base_keys + (sch_keys if wrapper.include_sch else [])
    args = tuple(sample_inputs[k] for k in keys)

    dyn_axes = {
        "Xv": {0: "V"},
        "Xu": {0: "U"},
        "Xp": {0: "P"},
        "b": {0: "B"},
        "pad_comp": {0: "P"},
        "pad_net": {0: "P"},
        "pad_role": {0: "P"},
        "pad_to_nc": {0: "P"},
        "nc_comp": {0: "M_nc"},
        "nc_net": {0: "M_nc"},
        "nc_to_nm": {0: "M_nc"},
        "nm_net": {0: "M_nm"},
        "nc_same_mod_cnt": {0: "M_nc"},
        "net_type": {0: "U"},
        "net_deg_pad": {0: "U"},
        "net_deg_comp": {0: "U"},
        "net_deg_mod": {0: "U"},
        "group": {0: "V"},
        "mod_board_id": {0: "K"},
        "node_board_id": {0: "V"},
        "lock_mask": {0: "V"},
        "q_lock": {0: "V"},
        "pose_lock": {0: "V"},
        "q_pred": {0: "V"},
        "pose_logits": {0: "V"},
        "halo_log_pred": {0: "V"},
    }
    if wrapper.include_sch:
        dyn_axes.update({
            "Xs": {0: "V"},
            "sch_valid": {0: "V"},
            "sch_q": {0: "V"},
            "sch_edge_index": {1: "E"},
            "sch_edge_attr": {0: "E"},
            "has_sch": {0: "B"},
        })

    torch.onnx.export(
        wrapper,
        args,
        onnx_path,
        input_names=keys,
        output_names=["q_pred", "pose_logits", "halo_log_pred"],
        dynamic_axes=dyn_axes,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
