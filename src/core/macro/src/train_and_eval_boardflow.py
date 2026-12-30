"""BoardFlow-HG Training, 4-Arm Controlled Ablation, Paper 7 §4.5 Analytical Refinement,
Honest Bucketed Evaluation, and Opset-17 ONNX Export Pipeline.

Designed to run locally on CPU for smoke-testing (`--smoke`) and on Google Colab A100/L4 GPU
for full 4-arm controlled experiments:
  - Arm A: `hier_bounded` pure netlist (V3 Constitution BoardFlow-HG)
  - Arm B: `hier_bounded` + `SchEncoder` (30% whole-board modality dropout; eval both Sch-ON & Sch-OFF)
  - Arm C: `hier_bounded` + `Shuffled-Sch` (causal negative control: identical params/dropout, shuffled sch)
  - Arm D: `raw_sum` pure netlist (DE-HNN pure-sum aggregation ablation across <=32 / 33-199 / 200+)

Also runs an equal-budget deterministic physical baseline + Paper 7 §4.5 bounded analytical
multi-physics refinement (WA-WL + legality/outline + dimensionless thermal proximity + A/D isolation).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_ROOT = SCRIPT_DIR.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from src.model_boardflow_hg import (
    BoardFlowHG,
    NET_CLASS_GND,
    NET_CLASS_POWER,
    build_hier_indices,
    export_boardflow_onnx,
)


# ---------------------------------------------------------------------------
# Reproducibility & Dataset Loading
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_bundle(bundle_path: Path) -> Dict[str, Any]:
    if str(bundle_path).endswith(".gz"):
        with gzip.open(bundle_path, "rb") as gz:
            return torch.load(gz, map_location="cpu", weights_only=False)
    return torch.load(bundle_path, map_location="cpu", weights_only=False)


def unpack_split_to_boards(split_csr: Dict[str, Any], max_boards: int = 0) -> List[Dict[str, Any]]:
    """Unpack contiguous CSR split dict into fast per-board CPU tensor dicts + precomputed hier indices."""
    B = split_csr["num_boards"]
    if max_boards > 0:
        B = min(B, max_boards)

    v_ptr = split_csr["v_ptr"].numpy()
    u_ptr = split_csr["u_ptr"].numpy()
    p_ptr = split_csr["p_ptr"].numpy()
    e_ptr = split_csr["e_ptr"].numpy()
    d_ptr = split_csr["d_ptr"].numpy()
    metas = split_csr["metas"]

    boards: List[Dict[str, Any]] = []
    for bi in range(B):
        vs, ve = int(v_ptr[bi]), int(v_ptr[bi + 1])
        us, ue = int(u_ptr[bi]), int(u_ptr[bi + 1])
        ps, pe = int(p_ptr[bi]), int(p_ptr[bi + 1])
        es, ee = int(e_ptr[bi]), int(e_ptr[bi + 1])
        ds, de = int(d_ptr[bi]), int(d_ptr[bi + 1])

        V = ve - vs
        U = ue - us
        pad_comp = split_csr["pad_comp"][ps:pe].long()
        pad_net = split_csr["pad_net"][ps:pe].long()
        group = split_csr["group"][vs:ve].long()
        K = int(group.max().item()) + 1 if V > 0 else 1

        hi = build_hier_indices(pad_comp, pad_net, group, num_nets=U, num_comps=V)

        # Precompute canonical library pad offsets normalized by board diagonal D
        meta = metas[bi]
        D = float(meta["D_mm"])
        pad_local_xy = split_csr["pad_local_xy"][ps:pe].float()

        boards.append(
            {
                "meta": meta,
                "V": V,
                "U": U,
                "P": pe - ps,
                "K": K,
                "Xv": split_csr["Xv"][vs:ve].float(),
                "Xu": split_csr["Xu"][us:ue].float(),
                "Xp": split_csr["Xp"][ps:pe].float(),
                "b": split_csr["b"][bi : bi + 1].float(),
                "pad_comp": pad_comp,
                "pad_net": pad_net,
                "pad_role": split_csr["pad_role"][ps:pe].float(),
                "pad_local_xy": pad_local_xy,
                "pad_local_q": pad_local_xy / max(D, 1.0),
                **hi,
                "net_type": split_csr["net_type"][us:ue].long(),
                "net_deg_pad": split_csr["net_deg_pad"][us:ue].float(),
                "net_deg_comp": split_csr["net_deg_comp"][us:ue].float(),
                "net_deg_mod": split_csr["net_deg_mod"][us:ue].float(),
                "group": group,
                "lock_mask": split_csr["lock_mask"][vs:ve].float(),
                "q_lock": split_csr["q_lock"][vs:ve].float(),
                "pose_lock": split_csr["pose_lock"][vs:ve].long(),
                "Y_q": split_csr["Y_q"][vs:ve].float(),
                "Y_pose": split_csr["Y_pose"][vs:ve].long(),
                "Y_halo": split_csr["Y_halo"][vs:ve].float(),
                "halo_mask": split_csr["halo_mask"][vs:ve].float(),
                "comp_size_mm": split_csr["comp_size_mm"][vs:ve].float(),
                "heat_weight": split_csr["heat_weight"][vs:ve].float(),
                "domain_id": split_csr["domain_id"][vs:ve].long(),
                "decoup_pairs": split_csr["decoup_pairs"][ds:de].long(),
                "Xs": split_csr["Xs"][vs:ve].float(),
                "sch_valid": split_csr["sch_valid"][vs:ve].float().unsqueeze(-1),
                "sch_q": split_csr["sch_q"][vs:ve].float().unsqueeze(-1),
                "sch_edge_index": split_csr["sch_edge_index"][:, es:ee].long(),
                "sch_edge_attr": split_csr["sch_edge_attr"][es:ee].float(),
                "has_sch": torch.tensor([[1.0 if meta["has_sch"] else 0.0]], dtype=torch.float32),
            }
        )
    return boards


# ---------------------------------------------------------------------------
# Exact Right-Handed 90-deg Rotation Augmentation & Shuffled-Sch Control
# ---------------------------------------------------------------------------

def _rot90_xy(xy: torch.Tensor, k: int) -> torch.Tensor:
    if k == 0:
        return xy
    x, y = xy[..., 0], xy[..., 1]
    if k == 1:
        return torch.stack([-y, x], dim=-1)
    if k == 2:
        return torch.stack([-x, -y], dim=-1)
    return torch.stack([y, -x], dim=-1)


def _compose_rot90_pose(pose: torch.Tensor, k: int) -> torch.Tensor:
    """Exact V3 dihedral left-composition: R(k*pi/2) * (R(k0*pi/2) * M_x^b) = R((k0+k)%4) * M_x^b."""
    if k == 0:
        return pose
    k0 = pose & 3
    b0 = pose & 4
    return ((k0 + k) & 3) | b0


def augment_board_train(board: Dict[str, Any], rng: random.Random, shuffle_sch: bool = False) -> Dict[str, Any]:
    """Apply exact 90-deg board rotation + optional partial-lock conditioning + optional shuffled-sch."""
    k = rng.randint(0, 3)
    # Shallow copy tensors we might modify
    out = dict(board)
    Xv = board["Xv"].clone()
    Xp = board["Xp"].clone()
    b = board["b"].clone()
    q_lock = board["q_lock"].clone()
    pose_lock = board["pose_lock"].clone()
    lock_mask = board["lock_mask"].clone()
    Y_q = board["Y_q"].clone()
    Y_pose = board["Y_pose"].clone()

    if k != 0:
        Y_q = _rot90_xy(Y_q, k)
        Y_pose = _compose_rot90_pose(Y_pose, k)
        q_lock = _rot90_xy(q_lock, k)
        pose_lock = _compose_rot90_pose(pose_lock, k)
        # Rotate locked inputs in Xv[:, 19:21] (q_lock), Xv[:, 21:23] (cos, sin), Xv[:, 24:26] (inward_n)
        lk = lock_mask > 0.5
        if lk.any():
            Xv[lk, 19:21] = q_lock[lk]
            Xv[lk, 21:23] = _rot90_xy(Xv[lk, 21:23], k)
            Xv[lk, 24:26] = _rot90_xy(Xv[lk, 24:26], k)
        # Rotate locked pad anchor coords in Xp[:, 14:16]
        plk = Xp[:, 13] > 0.5
        if plk.any():
            Xp[plk, 14:16] = _rot90_xy(Xp[plk, 14:16], k)
        # Rotate 8x8 board outline grid in b[0, :64] (stored as meshgrid[y, x] where row 0 is ymin, col 0 is xmin)
        grid = b[0, :64].view(8, 8)
        # In right-handed (x=col, y=row), CCW 90-deg maps (x, y) -> (-y, x) => rot90(grid, k, dims=(1, 0))
        grid_r = torch.rot90(grid, k=k, dims=(1, 0)).reshape(64)
        b[0, :64] = grid_r
        if k in (1, 3):
            wd, hd = b[0, 64].clone(), b[0, 65].clone()
            b[0, 64], b[0, 65] = hd, wd

    # Partial-lock conditioning augmentation (Paper 3 §4.1: 25% prob add 15% random extra anchor locks)
    if rng.random() < 0.25:
        mov_idx = (lock_mask < 0.5).nonzero(as_tuple=False).view(-1)
        if mov_idx.numel() >= 8:
            n_extra = max(1, int(0.15 * mov_idx.numel()))
            perm = torch.randperm(mov_idx.numel())[:n_extra]
            extra = mov_idx[perm]
            lock_mask[extra] = 1.0
            q_lock[extra] = Y_q[extra]
            pose_lock[extra] = Y_pose[extra]
            Xv[extra, 18] = 1.0
            Xv[extra, 19:21] = Y_q[extra]
            ang = (Y_pose[extra] & 3).float() * (math.pi * 0.5)
            Xv[extra, 21] = torch.cos(ang)
            Xv[extra, 22] = torch.sin(ang)
            Xv[extra, 23] = ((Y_pose[extra] & 4) > 0).float()
            # Update locked pad anchor features for newly locked pads
            pad_c = board["pad_comp"]
            new_plk = lock_mask[pad_c] > 0.5
            if new_plk.any():
                Xp[new_plk, 13] = 1.0
                # Approximate rigid pad anchor from canonical Y_pose
                p_off = apply_pose_batch_vec(board["pad_local_q"][new_plk], Y_pose[pad_c[new_plk]])
                Xp[new_plk, 14:16] = Y_q[pad_c[new_plk]] + p_off
            b[0, 70] = float(lock_mask.mean().item())

    out["Xv"] = Xv
    out["Xp"] = Xp
    out["b"] = b
    out["lock_mask"] = lock_mask
    out["q_lock"] = q_lock
    out["pose_lock"] = pose_lock
    out["Y_q"] = Y_q
    out["Y_pose"] = Y_pose
    out["k_aug"] = k

    if shuffle_sch and board["has_sch"].item() > 0.5:
        out = apply_shuffled_sch(out, seed=rng.randint(0, 2**31 - 1))
    return out


def apply_shuffled_sch(board: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """Arm C causal negative control: destroy true schematic-to-PCB node alignment while preserving
    exact feature distributions, edge statistics, valid count, and parameter count!"""
    if board["has_sch"].item() < 0.5:
        return board
    V = board["V"]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(V, generator=g)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(V)

    out = dict(board)
    out["Xs"] = board["Xs"][perm]
    out["sch_valid"] = board["sch_valid"][perm]
    out["sch_q"] = board["sch_q"][perm]
    if board["sch_edge_index"].size(1) > 0:
        out["sch_edge_index"] = inv_perm[board["sch_edge_index"]]
    return out


def apply_pose_batch_vec(local_xy: torch.Tensor, pose_z: torch.Tensor) -> torch.Tensor:
    """Vectorized exact V3 dihedral transform A_z = R(k*pi/2) * M_x^b on [N, 2] offsets."""
    lx = local_xy[:, 0]
    ly = local_xy[:, 1]
    is_b = (pose_z & 4) != 0
    x = torch.where(is_b, -lx, lx)
    y = ly
    k = pose_z & 3
    rx = torch.where(k == 0, x, torch.where(k == 1, -y, torch.where(k == 2, -x, y)))
    ry = torch.where(k == 0, y, torch.where(k == 1, x, torch.where(k == 2, -y, -x)))
    return torch.stack([rx, ry], dim=-1)


def apply_soft_pose_offsets(local_xy: torch.Tensor, pose_probs: torch.Tensor) -> torch.Tensor:
    """Expected physical pad offset under 8-state pose distribution pose_probs [N, 8]."""
    lx, ly = local_xy[:, 0], local_xy[:, 1]
    # 8 poses: k=0,1,2,3 for b=0 (x=lx), then k=0,1,2,3 for b=1 (x=-lx)
    ox = torch.stack([lx, -ly, -lx, ly, -lx, -ly, lx, ly], dim=-1)   # [N, 8]
    oy = torch.stack([ly, lx, -ly, -lx, ly, -lx, -ly, lx], dim=-1)   # [N, 8]
    ex = (ox * pose_probs).sum(dim=-1)
    ey = (oy * pose_probs).sum(dim=-1)
    return torch.stack([ex, ey], dim=-1)


# ---------------------------------------------------------------------------
# Batched Sparse Collation (Zero Cross-Board Bleed!)
# ---------------------------------------------------------------------------

def collate_macro_batch(boards: List[Dict[str, Any]], device: torch.device) -> Dict[str, Any]:
    """Collate variable-sized boards into a single disjoint block-diagonal sparse hypergraph batch."""
    v_off = u_off = nc_off = nm_off = m_off = 0
    Xv_l, Xu_l, Xp_l, b_l = [], [], [], []
    pc_l, pn_l, pr_l, plq_l = [], [], [], []
    p2nc_l, ncc_l, ncn_l, nc2nm_l, nmn_l, ncsmc_l = [], [], [], [], [], []
    nt_l, ndp_l, ndc_l, ndm_l = [], [], [], []
    grp_l, mbid_l, nbid_l = [], [], []
    lm_l, ql_l, pl_l = [], [], []
    yq_l, yp_l, yh_l, hm_l, csz_l = [], [], [], [], []
    xs_l, sv_l, sq_l, sei_l, sea_l, hs_l = [], [], [], [], [], []
    wd_l, hd_l, d_l = [], [], []

    for bi, bd in enumerate(boards):
        V, U, K = bd["V"], bd["U"], bd["K"]
        M_nc = bd["nc_comp"].numel()
        M_nm = bd["nm_net"].numel()

        Xv_l.append(bd["Xv"])
        Xu_l.append(bd["Xu"])
        Xp_l.append(bd["Xp"])
        b_l.append(bd["b"])

        pc_l.append(bd["pad_comp"] + v_off)
        pn_l.append(bd["pad_net"] + u_off)
        pr_l.append(bd["pad_role"])
        plq_l.append(bd["pad_local_q"])

        p2nc_l.append(bd["pad_to_nc"] + nc_off)
        ncc_l.append(bd["nc_comp"] + v_off)
        ncn_l.append(bd["nc_net"] + u_off)
        nc2nm_l.append(bd["nc_to_nm"] + nm_off)
        nmn_l.append(bd["nm_net"] + u_off)
        ncsmc_l.append(bd["nc_same_mod_cnt"])

        nt_l.append(bd["net_type"])
        ndp_l.append(bd["net_deg_pad"])
        ndc_l.append(bd["net_deg_comp"])
        ndm_l.append(bd["net_deg_mod"])

        grp_l.append(bd["group"] + m_off)
        mbid_l.append(torch.full((K,), bi, dtype=torch.long))
        nbid_l.append(torch.full((V,), bi, dtype=torch.long))

        lm_l.append(bd["lock_mask"])
        ql_l.append(bd["q_lock"])
        pl_l.append(bd["pose_lock"])

        yq_l.append(bd["Y_q"])
        yp_l.append(bd["Y_pose"])
        yh_l.append(bd["Y_halo"])
        hm_l.append(bd["halo_mask"])
        # Normalized component size (w/D, h/D) adjusted for k_aug
        D = float(bd["meta"]["D_mm"])
        csz = bd["comp_size_mm"] / max(D, 1.0)
        csz_l.append(csz)

        wd_l.append(float(bd["b"][0, 64].item()))
        hd_l.append(float(bd["b"][0, 65].item()))
        d_l.append(D)

        xs_l.append(bd["Xs"])
        sv_l.append(bd["sch_valid"])
        sq_l.append(bd["sch_q"])
        sei_l.append(bd["sch_edge_index"] + v_off)
        sea_l.append(bd["sch_edge_attr"])
        hs_l.append(bd["has_sch"])

        v_off += V
        u_off += U
        nc_off += M_nc
        nm_off += M_nm
        m_off += K

    batch = {
        "B": len(boards),
        "Xv": torch.cat(Xv_l, 0).to(device, non_blocking=True),
        "Xu": torch.cat(Xu_l, 0).to(device, non_blocking=True),
        "Xp": torch.cat(Xp_l, 0).to(device, non_blocking=True),
        "b": torch.cat(b_l, 0).to(device, non_blocking=True),
        "pad_comp": torch.cat(pc_l, 0).to(device, non_blocking=True),
        "pad_net": torch.cat(pn_l, 0).to(device, non_blocking=True),
        "pad_role": torch.cat(pr_l, 0).to(device, non_blocking=True),
        "pad_local_q": torch.cat(plq_l, 0).to(device, non_blocking=True),
        "pad_to_nc": torch.cat(p2nc_l, 0).to(device, non_blocking=True),
        "nc_comp": torch.cat(ncc_l, 0).to(device, non_blocking=True),
        "nc_net": torch.cat(ncn_l, 0).to(device, non_blocking=True),
        "nc_to_nm": torch.cat(nc2nm_l, 0).to(device, non_blocking=True),
        "nm_net": torch.cat(nmn_l, 0).to(device, non_blocking=True),
        "nc_same_mod_cnt": torch.cat(ncsmc_l, 0).to(device, non_blocking=True),
        "net_type": torch.cat(nt_l, 0).to(device, non_blocking=True),
        "net_deg_pad": torch.cat(ndp_l, 0).to(device, non_blocking=True),
        "net_deg_comp": torch.cat(ndc_l, 0).to(device, non_blocking=True),
        "net_deg_mod": torch.cat(ndm_l, 0).to(device, non_blocking=True),
        "group": torch.cat(grp_l, 0).to(device, non_blocking=True),
        "mod_board_id": torch.cat(mbid_l, 0).to(device, non_blocking=True),
        "node_board_id": torch.cat(nbid_l, 0).to(device, non_blocking=True),
        "lock_mask": torch.cat(lm_l, 0).to(device, non_blocking=True),
        "q_lock": torch.cat(ql_l, 0).to(device, non_blocking=True),
        "pose_lock": torch.cat(pl_l, 0).to(device, non_blocking=True),
        "Y_q": torch.cat(yq_l, 0).to(device, non_blocking=True),
        "Y_pose": torch.cat(yp_l, 0).to(device, non_blocking=True),
        "Y_halo": torch.cat(yh_l, 0).to(device, non_blocking=True),
        "halo_mask": torch.cat(hm_l, 0).to(device, non_blocking=True),
        "comp_size_q": torch.cat(csz_l, 0).to(device, non_blocking=True),
        "board_wd": torch.tensor(wd_l, dtype=torch.float32, device=device),
        "board_hd": torch.tensor(hd_l, dtype=torch.float32, device=device),
        "Xs": torch.cat(xs_l, 0).to(device, non_blocking=True),
        "sch_valid": torch.cat(sv_l, 0).to(device, non_blocking=True),
        "sch_q": torch.cat(sq_l, 0).to(device, non_blocking=True),
        "sch_edge_index": torch.cat(sei_l, 1).to(device, non_blocking=True),
        "sch_edge_attr": torch.cat(sea_l, 0).to(device, non_blocking=True),
        "has_sch": torch.cat(hs_l, 0).to(device, non_blocking=True),
    }
    return batch


# ---------------------------------------------------------------------------
# Multi-Task Loss (Identical Across All 4 Arms!)
# ---------------------------------------------------------------------------

def compute_macro_loss(
    out: Dict[str, torch.Tensor],
    batch: Dict[str, Any],
    geom_weight: float = 0.30,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    q_pred = out["q_pred"]
    pose_logits = out["pose_logits"]
    halo_log_pred = out["halo_log_pred"]

    mov = batch["lock_mask"] < 0.5
    mov_f = mov.float()
    n_mov = mov_f.sum().clamp(min=1.0)

    # 1. Normalized coordinate Huber loss on movable components
    l_q = F.huber_loss(q_pred[mov], batch["Y_q"][mov], delta=0.05)

    # 2. 8-state joint pose (C_4 x Z_2) cross-entropy
    l_pose = F.cross_entropy(pose_logits[mov], batch["Y_pose"][mov])

    # 3. 4-side Peripheral Halo 0.9-quantile pinball loss in log1p(mm) domain (Paper 3 §4.3)
    hm = batch["halo_mask"] > 0.5
    if hm.any():
        target_h = torch.log1p(batch["Y_halo"][hm].clamp(min=0.0))
        delta = target_h - halo_log_pred[hm]
        l_halo = torch.maximum(0.9 * delta, -0.1 * delta).mean()
    else:
        l_halo = q_pred.new_tensor(0.0)

    # 4. Real-Pad Non-GND Differentiable Wirelength Match + Efficiency Loss
    #    Reconstruct predicted & GT physical pad coordinates on all non-GND nets
    non_gnd_net = (batch["net_type"] != NET_CLASS_GND) & (batch["net_deg_comp"] >= 2)
    pad_net = batch["pad_net"]
    pad_comp = batch["pad_comp"]
    p_active = non_gnd_net[pad_net]
    if p_active.any():
        p_net_a = pad_net[p_active]
        p_comp_a = pad_comp[p_active]
        pose_probs = F.softmax(pose_logits, dim=-1)
        p_off_pred = apply_soft_pose_offsets(batch["pad_local_q"][p_active], pose_probs[p_comp_a])
        p_xy_pred = q_pred[p_comp_a] + p_off_pred

        p_off_gt = apply_pose_batch_vec(batch["pad_local_q"][p_active], batch["Y_pose"][p_comp_a])
        p_xy_gt = batch["Y_q"][p_comp_a] + p_off_gt

        U = batch["Xu"].size(0)
        # Fast exact differentiable span via scatter_reduce (amin/amax) for HPWL
        # PyTorch 2.x scatter_reduce_ supports gradients cleanly to the argmin/argmax pads!
        def _net_hpwl(xy: torch.Tensor) -> torch.Tensor:
            inf_t = torch.full((U, 2), 1e4, dtype=xy.dtype, device=xy.device)
            ninf_t = torch.full((U, 2), -1e4, dtype=xy.dtype, device=xy.device)
            idx2 = p_net_a.unsqueeze(1).expand(-1, 2)
            mn = inf_t.scatter_reduce(0, idx2, xy, reduce="amin", include_self=False)
            mx = ninf_t.scatter_reduce(0, idx2, xy, reduce="amax", include_self=False)
            return (mx - mn).clamp(min=0.0).sum(dim=-1)

        wl_pred = _net_hpwl(p_xy_pred)[non_gnd_net]
        wl_gt = _net_hpwl(p_xy_gt)[non_gnd_net].detach()
        prio = batch["Xu"][non_gnd_net, 9].clamp(min=0.1)
        # Penalize excess over GT wirelength + smooth matching (weighted by net priority)
        wl_err = F.smooth_l1_loss(wl_pred, wl_gt, beta=0.05, reduction="none") + 0.35 * F.relu(wl_pred - wl_gt)
        l_wl = (wl_err * prio).sum() / prio.sum().clamp(min=1.0)
    else:
        l_wl = q_pred.new_tensor(0.0)

    # 4b. Training-only Relative Geometry Supervision L_rel (Paper 3 §4.3 — ZERO inference overhead!)
    #     Supervises relative displacement (q_j - q_i) & distance ||q_j - q_i|| on non-GND net edges
    #     to prevent center-collapse and preserve sharp spatial structure!
    l_rel = q_pred.new_tensor(0.0)
    if p_active.any():
        # Sort active pads by net so adjacent entries in the same net form connected pairs (O(P log P))
        order_n = torch.argsort(p_net_a)
        sn = p_net_a[order_n]
        sc = p_comp_a[order_n]
        rel_terms = []
        for shift in (1, 2):
            if sn.numel() <= shift:
                break
            same_net = (sn[:-shift] == sn[shift:]) & (sc[:-shift] != sc[shift:])
            if same_net.any():
                u_i = sc[:-shift][same_net]
                u_j = sc[shift:][same_net]
                # Weight inversely by net comp degree so low-fanout signal nets dominate over huge power rails
                n_id = sn[:-shift][same_net]
                w_pair = (1.0 / batch["net_deg_comp"][n_id].clamp(min=2.0)) * batch["Xu"][n_id, 9].clamp(min=0.1)
                dv_pred = q_pred[u_j] - q_pred[u_i]
                dv_gt = batch["Y_q"][u_j] - batch["Y_q"][u_i]
                d_pred = torch.sqrt((dv_pred * dv_pred).sum(dim=-1) + 1e-6)
                d_gt = torch.sqrt((dv_gt * dv_gt).sum(dim=-1) + 1e-6)
                err_vec = F.smooth_l1_loss(dv_pred, dv_gt, beta=0.05, reduction="none").sum(dim=-1)
                err_len = F.smooth_l1_loss(d_pred, d_gt, beta=0.05, reduction="none")
                rel_terms.append(((err_vec + err_len) * w_pair).sum() / w_pair.sum().clamp(min=1e-6))
        if rel_terms:
            l_rel = torch.stack(rel_terms).mean()

    # 5. Geometry legality penalty (out-of-board bbox + soft same-board pairwise overlap repulsion)
    nb = batch["node_board_id"]
    half_w = 0.5 * batch["board_wd"][nb]
    half_h = 0.5 * batch["board_hd"][nb]
    oob_x = F.relu(q_pred[:, 0].abs() - half_w)
    oob_y = F.relu(q_pred[:, 1].abs() - half_h)
    l_oob = ((oob_x.pow(2) + oob_y.pow(2)) * mov_f).sum() / n_mov

    # Fast soft intra-board overlap repulsion along BOTH sorted-X and sorted-Y (O(V log V))
    l_ov = q_pred.new_tensor(0.0)
    if geom_weight > 0.0:
        p_bot = F.softmax(pose_logits, dim=-1)[:, 4:].sum(dim=-1)
        r_eff = 0.48 * torch.sqrt((batch["comp_size_q"][:, 0] * batch["comp_size_q"][:, 1]).clamp(min=1e-6))
        ov_terms = []
        for axis in (0, 1):
            sort_key = nb.float() * 10.0 + q_pred[:, axis].detach()
            order = torch.argsort(sort_key)
            for shift in (1, 2, 3, 4, 5, 6):
                if order.numel() <= shift:
                    break
                i1 = order[:-shift]
                i2 = order[shift:]
                same_b = (nb[i1] == nb[i2]) & ((mov[i1]) | (mov[i2]))
                if same_b.any():
                    u1, u2 = i1[same_b], i2[same_b]
                    same_lay = p_bot[u1] * p_bot[u2] + (1.0 - p_bot[u1]) * (1.0 - p_bot[u2])
                    dist = torch.sqrt(((q_pred[u1] - q_pred[u2]).pow(2)).sum(dim=-1) + 1e-6)
                    min_d = r_eff[u1] + r_eff[u2]
                    pen = same_lay * F.relu(min_d - dist).pow(2)
                    ov_terms.append(pen.mean())
        if ov_terms:
            l_ov = torch.stack(ov_terms).mean() * 45.0

    l_geom = l_oob * 10.0 + l_ov
    total = 1.8 * l_q + 0.55 * l_rel + 0.30 * l_wl + 0.25 * l_pose + 0.35 * l_halo + geom_weight * l_geom
    stats = {
        "loss": float(total.item()),
        "l_q": float(l_q.item()),
        "l_rel": float(l_rel.item()),
        "l_wl": float(l_wl.item()),
        "l_pose": float(l_pose.item()),
        "l_halo": float(l_halo.item()),
        "l_geom": float(l_geom.item()),
    }
    return total, stats


# ---------------------------------------------------------------------------
# Deterministic Baseline + Paper 7 §4.5 Multi-Physics Analytical Refinement
# ---------------------------------------------------------------------------

def deterministic_initial_placement(board: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic non-neural macro baseline (Paper 3 §4.4):
    Area-descending greedy placement on board grid minimizing incremental non-GND HPWL,
    strictly preserving all locked edge connectors."""
    V = board["V"]
    W = float(board["meta"]["W_mm"])
    H = float(board["meta"]["H_mm"])
    D = float(board["meta"]["D_mm"])
    lock_mask = board["lock_mask"].numpy() > 0.5
    q = np.zeros((V, 2), dtype=np.float32)
    q[lock_mask] = board["q_lock"].numpy()[lock_mask]
    pose = np.zeros(V, dtype=np.int64)
    pose[lock_mask] = board["pose_lock"].numpy()[lock_mask]

    # Build non-GND component adjacency
    pad_c = board["pad_comp"].numpy()
    pad_n = board["pad_net"].numpy()
    ntype = board["net_type"].numpy()
    net_comps: Dict[int, List[int]] = defaultdict(list)
    for c, n in zip(pad_c, pad_n):
        if ntype[n] != NET_CLASS_GND:
            net_comps[int(n)].append(int(c))
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(V)]
    for n, cs in net_comps.items():
        uc = list(set(cs))
        if 2 <= len(uc) <= 32:
            w = 1.0 / (len(uc) - 1)
            for a in uc:
                for b in uc:
                    if a != b:
                        adj[a].append((b, w))

    # Candidate valid grid points inside 8x8 available-area outline
    grid8 = board["b"].numpy()[0, :64].reshape(8, 8)
    cand_pts = []
    for r in range(8):
        for c in range(8):
            if grid8[r, c] >= 0.35:
                qx = ((c + 0.5) / 8.0 - 0.5) * (W / D)
                qy = ((r + 0.5) / 8.0 - 0.5) * (H / D)
                cand_pts.append((qx, qy))
    if not cand_pts:
        cand_pts = [(0.0, 0.0)]
    cand_arr = np.asarray(cand_pts, dtype=np.float32)  # [M, 2]

    areas = (board["comp_size_mm"][:, 0] * board["comp_size_mm"][:, 1]).numpy()
    placed = lock_mask.copy()
    mov_order = [i for i in np.argsort(-areas) if not lock_mask[i]]

    # Spread factor to avoid stacking everything at one grid cell
    occ = np.zeros(len(cand_pts), dtype=np.float32)
    for i in mov_order:
        nbs = [(nb, w) for nb, w in adj[i] if placed[nb]]
        if nbs:
            nb_xy = np.asarray([q[nb] for nb, _ in nbs], dtype=np.float32)
            nb_w = np.asarray([w for _, w in nbs], dtype=np.float32)
            # Manhattan distance from each grid candidate to placed neighbors
            dists = np.abs(cand_arr[:, None, 0] - nb_xy[None, :, 0]) + np.abs(cand_arr[:, None, 1] - nb_xy[None, :, 1])
            cost = (dists * nb_w[None, :]).sum(axis=1) + 0.08 * occ
        else:
            cost = np.hypot(cand_arr[:, 0], cand_arr[:, 1]) * 0.1 + 0.08 * occ
        best = int(np.argmin(cost))
        q[i] = cand_arr[best]
        occ[best] += max(0.2, float(areas[i]) / max(W * H / 64.0, 1.0))
        placed[i] = True
    return q, pose


def analytical_refine_paper7(
    board: Dict[str, Any],
    q_init: np.ndarray,
    pose_pred: np.ndarray,
    steps: int = 25,
    enable_multiphysics: bool = True,
) -> np.ndarray:
    """Paper 7 §4.5 Bounded Analytical Multi-Physics Refinement (pure NumPy/CPU-fast, lock-exact!).

    Optimizes free movable coordinates ONLY (locked components strictly restored every step!):
      g0 = grad(E_leg + lambda_w * E_wl_wa)
      g_T = grad(E_T)   (dimensionless thermal proximity island spread, Paper 7 §4.5 Eq. ①)
      g_AD = grad(E_AD) (analog/digital separation repulsion, Paper 7 §4.5 Eq. ③)
    With Paper 7 §4.5 RMS-capped gating:
      target_j = clip(r_j * R / (RMS(g_j) + eps), 0, cap_j), disabled if g_j . g_leg < 0!
    """
    V = board["V"]
    W = float(board["meta"]["W_mm"])
    H = float(board["meta"]["H_mm"])
    D = float(board["meta"]["D_mm"])
    lock_mask = board["lock_mask"].numpy() > 0.5
    mov = ~lock_mask
    if not mov.any() or steps <= 0:
        return q_init.copy()

    # Work in real mm centered at (0, 0) for physical clarity
    p = q_init.astype(np.float64) * D
    p_lock = board["q_lock"].numpy().astype(np.float64) * D
    p[lock_mask] = p_lock[lock_mask]

    # Precompute rotated physical pad offsets in mm under predicted pose_pred
    local_xy = board["pad_local_xy"].numpy().astype(np.float64)
    pad_c = board["pad_comp"].numpy()
    pad_n = board["pad_net"].numpy()
    ntype = board["net_type"].numpy()
    prio = board["Xu"][:, 9].numpy().astype(np.float64)

    pz = pose_pred[pad_c]
    is_b = (pz & 4) != 0
    kx = np.where(is_b, -local_xy[:, 0], local_xy[:, 0])
    ky = local_xy[:, 1]
    kr = pz & 3
    off_x = np.where(kr == 0, kx, np.where(kr == 1, -ky, np.where(kr == 2, -kx, ky)))
    off_y = np.where(kr == 0, ky, np.where(kr == 1, kx, np.where(kr == 2, -ky, -kx)))

    # Group non-GND pads by net (only nets with 2..48 pads for WA-WL; global GND excluded!)
    active_nets: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    net_buckets: Dict[int, List[int]] = defaultdict(list)
    for pidx, u in enumerate(pad_n):
        if ntype[u] != NET_CLASS_GND:
            net_buckets[int(u)].append(pidx)
    for u, pidxs in net_buckets.items():
        if 2 <= len(pidxs) <= 48:
            arr = np.asarray(pidxs, dtype=np.int32)
            active_nets.append((pad_c[arr], off_x[arr], off_y[arr], float(max(0.1, prio[u]))))

    # Effective component half-extents (rotated by pose_pred) & layer bits
    csz = board["comp_size_mm"].numpy().astype(np.float64)
    rot_odd = (pose_pred & 1) == 1
    hw = 0.5 * np.where(rot_odd, csz[:, 1], csz[:, 0])
    hh = 0.5 * np.where(rot_odd, csz[:, 0], csz[:, 1])
    is_bot_c = ((pose_pred & 4) != 0).astype(np.int32)
    same_layer_mat = (is_bot_c[:, None] == is_bot_c[None, :])
    np.fill_diagonal(same_layer_mat, False)

    # Thermal weights & A/D domain masks
    heat_w = board["heat_weight"].numpy().astype(np.float64)
    hot_idx = np.where(heat_w > 0.1)[0]
    ell_T = max(8.0, 0.12 * D)

    dom = board["domain_id"].numpy()
    ana_idx = np.where(dom == 1)[0]
    dig_idx = np.where(dom == 2)[0]
    r_ad = 6.0  # mm isolation target

    half_W = 0.5 * W
    half_H = 0.5 * H
    gamma = max(1.5, 0.03 * D)
    step_mm = max(0.4, min(2.5, 0.025 * D))
    lam_T = 0.0
    lam_AD = 0.0

    # Precompute valid cell centers from 8x8 real board outline for concave/cutout boards
    grid8 = board["b"].numpy()[0, :64].reshape(8, 8)
    valid_cells = []
    for r in range(8):
        for c in range(8):
            if grid8[r, c] >= 0.40:
                valid_cells.append((((c + 0.5) / 8.0 - 0.5) * W, ((r + 0.5) / 8.0 - 0.5) * H))
    valid_xy = np.asarray(valid_cells, dtype=np.float64) if valid_cells else np.zeros((1, 2), dtype=np.float64)
    has_cutout_cells = bool((grid8 < 0.15).any())

    for st in range(steps):
        g_wl = np.zeros((V, 2), dtype=np.float64)
        g_leg = np.zeros((V, 2), dtype=np.float64)

        # 1. Exact WA-WL analytical gradient (Paper 7 §4.5 Eq. 19)
        for cs, ox, oy, w_net in active_nets:
            px = p[cs, 0] + ox
            py = p[cs, 1] + oy
            for ax, coords in ((0, px), (1, py)):
                z_p = (coords - coords.max()) / gamma
                ep = np.exp(np.clip(z_p, -40.0, 0.0))
                sp = ep / ep.sum()
                A_p = float((sp * coords).sum())
                dA_p = sp * (1.0 + (coords - A_p) / gamma)
                z_n = (coords.min() - coords) / gamma
                en = np.exp(np.clip(z_n, -40.0, 0.0))
                sn = en / en.sum()
                A_n = float((sn * coords).sum())
                dA_n = sn * (1.0 - (coords - A_n) / gamma)
                grad_c = (w_net / D) * (dA_p - dA_n)
                np.add.at(g_wl[:, ax], cs, grad_c)

        # 2. Boundary legality + concave cutout repulsion + pairwise same-layer overlap repulsion
        oob_xp = np.maximum(0.0, (p[:, 0] + hw) - half_W)
        oob_xm = np.maximum(0.0, -half_W - (p[:, 0] - hw))
        oob_yp = np.maximum(0.0, (p[:, 1] + hh) - half_H)
        oob_ym = np.maximum(0.0, -half_H - (p[:, 1] - hh))
        g_leg[:, 0] += 6.0 * (oob_xp - oob_xm) / D
        g_leg[:, 1] += 6.0 * (oob_yp - oob_ym) / D

        if has_cutout_cells:
            gx_i = np.clip(((p[:, 0] / max(W, 1.0) + 0.5) * 8.0).astype(int), 0, 7)
            gy_i = np.clip(((p[:, 1] / max(H, 1.0) + 0.5) * 8.0).astype(int), 0, 7)
            in_void = (grid8[gy_i, gx_i] < 0.15) & mov
            if in_void.any():
                vi_idx = np.where(in_void)[0]
                diff_v = p[vi_idx, None, :] - valid_xy[None, :, :]
                d2_v = (diff_v * diff_v).sum(axis=-1)
                nearest = np.argmin(d2_v, axis=1)
                g_leg[vi_idx] += 5.0 * (p[vi_idx] - valid_xy[nearest]) / D

        # Pairwise same-layer box overlap repulsion (stronger schedule to resolve overlaps cleanly)
        dx = p[:, 0:1] - p[None, :, 0]
        dy = p[:, 1:2] - p[None, :, 1]
        ov_x = (hw[:, None] + hw[None, :] + 0.25) - np.abs(dx)
        ov_y = (hh[:, None] + hh[None, :] + 0.25) - np.abs(dy)
        coll = same_layer_mat & (ov_x > 0.0) & (ov_y > 0.0)
        if coll.any():
            push_x = coll & (ov_x <= ov_y)
            push_y = coll & (ov_x > ov_y)
            # Break exact-coincident symmetry deterministically by index
            idx_tie = np.where(np.arange(V)[:, None] > np.arange(V)[None, :], 1.0, -1.0)
            sx = np.where(np.abs(dx) > 1e-4, np.where(dx >= 0.0, 1.0, -1.0), idx_tie)
            sy = np.where(np.abs(dy) > 1e-4, np.where(dy >= 0.0, 1.0, -1.0), idx_tie)
            fx = -np.where(push_x, sx * ov_x, 0.0).sum(axis=1)
            fy = -np.where(push_y, sy * ov_y, 0.0).sum(axis=1)
            ov_gain = 10.0 if st < int(steps * 0.7) else 14.0
            g_leg[:, 0] += ov_gain * fx / D
            g_leg[:, 1] += ov_gain * fy / D

        # Weight WA-WL slightly lower early while overlaps clear, then sharpen wirelength
        wl_w = 0.65 if st < int(steps * 0.5) else 1.15
        g0 = g_leg + wl_w * g_wl
        g_tot = g0.copy()

        # 3. Paper 7 §4.5 Bounded Multi-Physics Terms (Thermal Island + A/D Isolation)
        if enable_multiphysics:
            g0_mov = g0[mov]
            R = max(float(np.sqrt(np.mean(g0_mov * g0_mov) + 1e-12)), 1e-3)

            # ① Thermal Island Spread (includes cross-side coupling K_opp=0.65 so hotspots don't stack on back!)
            if len(hot_idx) >= 2:
                g_T = np.zeros((V, 2), dtype=np.float64)
                hp = p[hot_idx]
                hw_s = heat_w[hot_idx]
                hb = is_bot_c[hot_idx]
                K_mat = np.where(hb[:, None] == hb[None, :], 1.0, 0.65)
                np.fill_diagonal(K_mat, 0.0)
                ddx = hp[:, 0:1] - hp[None, :, 0]
                ddy = hp[:, 1:2] - hp[None, :, 1]
                d2 = ddx * ddx + ddy * ddy
                kern = K_mat * hw_s[None, :] * np.exp(-d2 / (2.0 * ell_T * ell_T))
                T_i = hw_s + kern.sum(axis=1)
                tau = max(0.5, 0.25 * float(np.std(T_i)) + 1e-3)
                zt = (T_i - T_i.max()) / tau
                wt = np.exp(np.clip(zt, -30.0, 0.0))
                wt = 0.5 * (wt / wt.sum()) + 0.5 / len(hot_idx)
                # d(T_i)/d(c_i) = sum_j kern_{ij} * (c_j - c_i) / ell^2
                w_pair = (wt[:, None] + wt[None, :]) * kern / (ell_T * ell_T)
                g_T[hot_idx, 0] = -(w_pair * ddx).sum(axis=1)
                g_T[hot_idx, 1] = -(w_pair * ddy).sum(axis=1)

                rms_T = float(np.sqrt(np.mean(g_T[mov] * g_T[mov]) + 1e-12))
                if rms_T > 1e-9:
                    tgt_T = min(0.20 * R / (rms_T + 1e-9), 2.0)
                    lam_T = tgt_T if st == 0 else (0.9 * lam_T + 0.1 * tgt_T)
                    # Gate off if thermal opposes legality when legality is violated!
                    dot_leg = float((g_T[mov] * g_leg[mov]).sum())
                    leg_norm = float(np.linalg.norm(g_leg[mov]))
                    if not (dot_leg < 0.0 and leg_norm > 0.1):
                        g_tot += lam_T * g_T

            # ③ Analog / Digital Separation
            if len(ana_idx) >= 1 and len(dig_idx) >= 1:
                g_AD = np.zeros((V, 2), dtype=np.float64)
                pa = p[ana_idx]
                pd = p[dig_idx]
                ddx = pa[:, 0:1] - pd[None, :, 0]
                ddy = pa[:, 1:2] - pd[None, :, 1]
                dist = np.sqrt(ddx * ddx + ddy * ddy + 0.25)
                viol = np.maximum(0.0, r_ad - dist)
                if (viol > 0.0).any():
                    coef = -2.0 * viol / (r_ad * r_ad * dist)
                    g_AD[ana_idx, 0] += (coef * ddx).sum(axis=1)
                    g_AD[ana_idx, 1] += (coef * ddy).sum(axis=1)
                    g_AD[dig_idx, 0] -= (coef * ddx).sum(axis=0)
                    g_AD[dig_idx, 1] -= (coef * ddy).sum(axis=0)
                    rms_AD = float(np.sqrt(np.mean(g_AD[mov] * g_AD[mov]) + 1e-12))
                    if rms_AD > 1e-9:
                        tgt_AD = min(0.20 * R / (rms_AD + 1e-9), 2.0)
                        lam_AD = tgt_AD if st == 0 else (0.9 * lam_AD + 0.1 * tgt_AD)
                        dot_leg = float((g_AD[mov] * g_leg[mov]).sum())
                        leg_norm = float(np.linalg.norm(g_leg[mov]))
                        if not (dot_leg < 0.0 and leg_norm > 0.1):
                            g_tot += lam_AD * g_AD

        # Per-node clipped update on movable parts ONLY (Paper 7 §4.5)
        lr = step_mm * (0.96 ** st)
        delta = -lr * g_tot * D
        dnorm = np.hypot(delta[:, 0], delta[:, 1])
        cap = max(0.8, 0.045 * D)
        scale = np.minimum(1.0, cap / (dnorm + 1e-12))
        p[mov] += delta[mov] * scale[mov, None]

        # Clamp strictly inside board box + EXACT lock restoration!
        p[mov, 0] = np.clip(p[mov, 0], -half_W + np.minimum(hw[mov], 0.45 * W), half_W - np.minimum(hw[mov], 0.45 * W))
        p[mov, 1] = np.clip(p[mov, 1], -half_H + np.minimum(hh[mov], 0.45 * H), half_H - np.minimum(hh[mov], 0.45 * H))
        p[lock_mask] = p_lock[lock_mask]

    return (p / D).astype(np.float32)


# ---------------------------------------------------------------------------
# Comprehensive Single-Board Physical Metrics (Honest & Zero-Leakage)
# ---------------------------------------------------------------------------

def evaluate_single_placement(
    board: Dict[str, Any],
    q_pred: np.ndarray,          # [V, 2]
    pose_pred: np.ndarray,       # [V] int
    halo_mm_pred: Optional[np.ndarray] = None,  # [V, 4]
) -> Dict[str, float]:
    V = board["V"]
    W = float(board["meta"]["W_mm"])
    H = float(board["meta"]["H_mm"])
    D = float(board["meta"]["D_mm"])
    lock_mask = board["lock_mask"].numpy() > 0.5
    mov = ~lock_mask

    Y_q = board["Y_q"].numpy()
    Y_pose = board["Y_pose"].numpy()
    q_lock = board["q_lock"].numpy()

    # 1. Exact lock drift (MUST BE 0.0!)
    lock_drift_mm = float(np.max(np.abs(q_pred[lock_mask] - q_lock[lock_mask])) * D) if lock_mask.any() else 0.0

    # 2. Coordinate MAE (normalized & mm) on movable components
    dist_norm = np.hypot(q_pred[mov, 0] - Y_q[mov, 0], q_pred[mov, 1] - Y_q[mov, 1])
    coord_mae_norm = float(dist_norm.mean())
    coord_mae_mm = float(coord_mae_norm * D)

    # 3. 8-state C_4 x Z_2 pose accuracy
    pose_acc_8 = float((pose_pred[mov] == Y_pose[mov]).mean())
    rot_acc_4 = float(((pose_pred[mov] & 3) == (Y_pose[mov] & 3)).mean())
    side_acc_2 = float((((pose_pred[mov] & 4) == (Y_pose[mov] & 4))).mean())

    # 4. Exact Real-Pad Non-GND Weighted HPWL (pred vs Human GT)
    pad_c = board["pad_comp"].numpy()
    pad_n = board["pad_net"].numpy()
    ntype = board["net_type"].numpy()
    prio = board["Xu"][:, 9].numpy()
    local_xy = board["pad_local_xy"].numpy()

    def _calc_pad_hpwl(q_arr: np.ndarray, pz_arr: np.ndarray) -> Tuple[float, np.ndarray]:
        pz = pz_arr[pad_c]
        is_b = (pz & 4) != 0
        kx = np.where(is_b, -local_xy[:, 0], local_xy[:, 0])
        ky = local_xy[:, 1]
        kr = pz & 3
        ox = np.where(kr == 0, kx, np.where(kr == 1, -ky, np.where(kr == 2, -kx, ky)))
        oy = np.where(kr == 0, ky, np.where(kr == 1, kx, np.where(kr == 2, -ky, -kx)))
        px = q_arr[pad_c, 0] * D + ox
        py = q_arr[pad_c, 1] * D + oy
        wl_sum = 0.0
        w_tot = 0.0
        net_pts: Dict[int, List[int]] = defaultdict(list)
        for pidx, u in enumerate(pad_n):
            if ntype[u] != NET_CLASS_GND:
                net_pts[int(u)].append(pidx)
        for u, pidxs in net_pts.items():
            if len(pidxs) >= 2:
                xs = px[pidxs]
                ys = py[pidxs]
                hpwl = float((xs.max() - xs.min()) + (ys.max() - ys.min()))
                w = float(max(0.1, prio[u]))
                wl_sum += w * hpwl
                w_tot += w
        return wl_sum / max(w_tot, 1e-6), np.stack([px, py], axis=-1)

    wl_pred, pad_xy_pred = _calc_pad_hpwl(q_pred, pose_pred)
    wl_gt, _ = _calc_pad_hpwl(Y_q, Y_pose)
    hpwl_ratio = wl_pred / max(wl_gt, 1.0)

    # 5. Decoupling cap -> paired IC power pin P95 distance (mm)
    dpairs = board["decoup_pairs"].numpy()
    decoup_p95_mm = float("nan")
    if len(dpairs) > 0:
        # Map (comp, net) -> pad coordinates for exact pin-to-pin distance
        cn_to_pts: Dict[Tuple[int, int], List[np.ndarray]] = defaultdict(list)
        for pidx, (c, u) in enumerate(zip(pad_c, pad_n)):
            cn_to_pts[(int(c), int(u))].append(pad_xy_pred[pidx])
        dists_d = []
        for cap_i, ic_i, u_pwr in dpairs:
            pts_c = cn_to_pts.get((int(cap_i), int(u_pwr)))
            pts_ic = cn_to_pts.get((int(ic_i), int(u_pwr)))
            if pts_c and pts_ic:
                d_min = min(float(np.hypot(a[0] - b[0], a[1] - b[1])) for a in pts_c for b in pts_ic)
                dists_d.append(d_min)
        if dists_d:
            decoup_p95_mm = float(np.percentile(dists_d, 95))

    # 6. Out-of-board & cutout violation rate + same-layer overlap rate
    p_mm = q_pred * D
    half_W, half_H = 0.5 * W, 0.5 * H
    oob_box = (np.abs(p_mm[mov, 0]) > half_W + 0.5) | (np.abs(p_mm[mov, 1]) > half_H + 0.5)
    # Also check 8x8 real available-area outline grid for concave/cutout boards!
    grid8 = board["b"].numpy()[0, :64].reshape(8, 8)
    gx_idx = np.clip(((p_mm[mov, 0] / max(W, 1.0) + 0.5) * 8.0).astype(int), 0, 7)
    gy_idx = np.clip(((p_mm[mov, 1] / max(H, 1.0) + 0.5) * 8.0).astype(int), 0, 7)
    oob_cutout = grid8[gy_idx, gx_idx] < 0.15
    oob_rate = float((oob_box | oob_cutout).mean())

    csz = board["comp_size_mm"].numpy()
    rot_odd = (pose_pred & 1) == 1
    hw = 0.5 * np.where(rot_odd, csz[:, 1], csz[:, 0])
    hh = 0.5 * np.where(rot_odd, csz[:, 0], csz[:, 1])
    is_bot_c = (pose_pred & 4) != 0
    dx = np.abs(p_mm[:, 0:1] - p_mm[None, :, 0])
    dy = np.abs(p_mm[:, 1:2] - p_mm[None, :, 1])
    same_l = (is_bot_c[:, None] == is_bot_c[None, :])
    np.fill_diagonal(same_l, False)
    ov_mat = same_l & (dx < (hw[:, None] + hw[None, :])) & (dy < (hh[:, None] + hh[None, :]))
    # Fraction of movable components having at least one same-layer overlap
    overlap_comp_rate = float(ov_mat[mov].any(axis=1).mean())

    # 7. Paper 7 §4.5 Dimensionless Thermal Proximity Peak & A/D Violation Rate
    heat_w = board["heat_weight"].numpy()
    hot_idx = np.where(heat_w > 0.1)[0]
    thermal_peak = float("nan")
    if len(hot_idx) >= 2:
        ell_T = max(8.0, 0.12 * D)
        hp = p_mm[hot_idx]
        hw_s = heat_w[hot_idx]
        hb = is_bot_c[hot_idx]
        K_mat = np.where(hb[:, None] == hb[None, :], 1.0, 0.65)
        np.fill_diagonal(K_mat, 0.0)
        d2 = (hp[:, 0:1] - hp[None, :, 0]) ** 2 + (hp[:, 1:2] - hp[None, :, 1]) ** 2
        T_i = hw_s + (K_mat * hw_s[None, :] * np.exp(-d2 / (2.0 * ell_T * ell_T))).sum(axis=1)
        thermal_peak = float(T_i.max())

    dom = board["domain_id"].numpy()
    ana_idx = np.where(dom == 1)[0]
    dig_idx = np.where(dom == 2)[0]
    ad_viol_rate = float("nan")
    if len(ana_idx) >= 1 and len(dig_idx) >= 1:
        pa, pd = p_mm[ana_idx], p_mm[dig_idx]
        d_ad = np.hypot(pa[:, 0:1] - pd[None, :, 0], pa[:, 1:2] - pd[None, :, 1])
        ad_viol_rate = float((d_ad < 5.0).mean())

    # 8. 4-side Halo 0.9-quantile coverage & over-reservation
    halo_cov = float("nan")
    halo_over_mm = float("nan")
    hm = board["halo_mask"].numpy() > 0.5
    if halo_mm_pred is not None and hm.any():
        yh = board["Y_halo"].numpy()[hm]
        ph = halo_mm_pred[hm]
        halo_cov = float((ph >= yh - 0.1).mean())
        halo_over_mm = float(np.maximum(0.0, ph - yh).mean())

    return {
        "lock_drift_mm": lock_drift_mm,
        "coord_mae_norm": coord_mae_norm,
        "coord_mae_mm": coord_mae_mm,
        "pose_acc_8": pose_acc_8,
        "rot_acc_4": rot_acc_4,
        "side_acc_2": side_acc_2,
        "wl_pred_mm": wl_pred,
        "wl_gt_mm": wl_gt,
        "hpwl_ratio": hpwl_ratio,
        "decoup_p95_mm": decoup_p95_mm,
        "oob_rate": oob_rate,
        "overlap_comp_rate": overlap_comp_rate,
        "thermal_peak": thermal_peak,
        "ad_viol_rate": ad_viol_rate,
        "halo_cov": halo_cov,
        "halo_over_mm": halo_over_mm,
    }


def summarize_metrics(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    out: Dict[str, Any] = {"n": len(rows)}
    keys = [
        "lock_drift_mm", "coord_mae_norm", "coord_mae_mm",
        "pose_acc_8", "rot_acc_4", "side_acc_2",
        "hpwl_ratio", "decoup_p95_mm", "oob_rate", "overlap_comp_rate",
        "thermal_peak", "ad_viol_rate", "halo_cov", "halo_over_mm",
        "pwr_res_rms", "cross_mod_cos",
    ]
    for k in keys:
        vals = [r[k] for r in rows if k in r and not math.isnan(r[k])]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        out[k] = {
            "mean": round(float(arr.mean()), 4),
            "median": round(float(np.median(arr)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "n": len(vals),
        }
    return out


def compute_bucketed_summary(
    boards: List[Dict[str, Any]],
    rows: List[Dict[str, float]],
) -> Dict[str, Dict[str, Any]]:
    """Compute ALL mandatory bucketed breakdowns (fanout, comps, AR, outline, lock, sch)."""
    buckets: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        "max_net_pad_deg": {"<=32": [], "33-199": [], "200+": []},
        "num_comps": {"<=79": [], "80-199": [], "200+": []},
        "aspect_ratio": {"[1,1.5)": [], "[1.5,3)": [], ">=3": []},
        "board_shape": {"rect": [], "concave_cutout": []},
        "lock_regime": {"edge_locked": [], "zero_lock": []},
        "sch_avail": {"has_sch": [], "no_sch": []},
    }
    for bd, r in zip(boards, rows):
        m = bd["meta"]
        d = m["max_net_pad_deg"]
        buckets["max_net_pad_deg"]["<=32" if d <= 32 else ("33-199" if d <= 199 else "200+")].append(r)
        v = m["num_comps"]
        buckets["num_comps"]["<=79" if v <= 79 else ("80-199" if v <= 199 else "200+")].append(r)
        ar = m["aspect_ratio"]
        buckets["aspect_ratio"]["[1,1.5)" if ar < 1.5 else ("[1.5,3)" if ar < 3.0 else ">=3")].append(r)
        buckets["board_shape"]["concave_cutout" if m["is_concave_or_cutout"] else "rect"].append(r)
        buckets["lock_regime"]["edge_locked" if m["num_locked"] > 0 else "zero_lock"].append(r)
        buckets["sch_avail"]["has_sch" if m["has_sch"] else "no_sch"].append(r)

    return {
        cat: {bname: summarize_metrics(brows) for bname, brows in bmap.items()}
        for cat, bmap in buckets.items()
    }


def paired_repo_bootstrap_ci(
    boards: List[Dict[str, Any]],
    rows_a: List[Dict[str, float]],
    rows_b: List[Dict[str, float]],
    metric: str,
    filter_fn=None,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI resampled by REPO (board family) for delta = B - A."""
    by_repo: Dict[str, List[float]] = defaultdict(list)
    for bd, ra, rb in zip(boards, rows_a, rows_b):
        if filter_fn is not None and not filter_fn(bd):
            continue
        va, vb = ra.get(metric, float("nan")), rb.get(metric, float("nan"))
        if math.isnan(va) or math.isnan(vb):
            continue
        by_repo[bd["meta"]["repo"] or bd["meta"]["board_id"]].append(vb - va)

    repos = sorted(by_repo.keys())
    if not repos:
        return {"n_boards": 0, "n_repos": 0}
    all_diffs = [x for r in repos for x in by_repo[r]]
    rng = np.random.default_rng(seed)
    boot_means = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(repos), size=len(repos))
        samp = [x for i in idx for x in by_repo[repos[int(i)]]]
        boot_means.append(float(np.mean(samp)))
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_boards": len(all_diffs),
        "n_repos": len(repos),
        "mean_delta": round(float(np.mean(all_diffs)), 5),
        "median_delta": round(float(np.median(all_diffs)), 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
    }


# ---------------------------------------------------------------------------
# Model Evaluation Loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_model_on_split(
    model: BoardFlowHG,
    boards: List[Dict[str, Any]],
    device: torch.device,
    force_drop_sch: bool = False,
    shuffle_sch: bool = False,
    run_refine: bool = False,
    refine_steps: int = 25,
    enable_multiphysics: bool = True,
) -> Tuple[List[Dict[str, float]], Optional[List[Dict[str, float]]]]:
    model.eval()
    raw_rows: List[Dict[str, float]] = []
    preds_for_ref: List[Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, float, float]] = []

    for bi, bd in enumerate(boards):
        bd_eval = apply_shuffled_sch(bd, seed=10000 + bi) if shuffle_sch else bd
        batch = collate_macro_batch([bd_eval], device=device)
        out = model(
            Xv=batch["Xv"],
            Xu=batch["Xu"],
            Xp=batch["Xp"],
            b=batch["b"],
            pad_comp=batch["pad_comp"],
            pad_net=batch["pad_net"],
            pad_role=batch["pad_role"],
            pad_to_nc=batch["pad_to_nc"],
            nc_comp=batch["nc_comp"],
            nc_net=batch["nc_net"],
            nc_to_nm=batch["nc_to_nm"],
            nm_net=batch["nm_net"],
            nc_same_mod_cnt=batch["nc_same_mod_cnt"],
            net_type=batch["net_type"],
            net_deg_pad=batch["net_deg_pad"],
            net_deg_comp=batch["net_deg_comp"],
            net_deg_mod=batch["net_deg_mod"],
            group=batch["group"],
            mod_board_id=batch["mod_board_id"],
            node_board_id=batch["node_board_id"],
            lock_mask=batch["lock_mask"],
            q_lock=batch["q_lock"],
            pose_lock=batch["pose_lock"],
            Xs=batch["Xs"],
            sch_valid=batch["sch_valid"],
            sch_q=batch["sch_q"],
            sch_edge_index=batch["sch_edge_index"],
            sch_edge_attr=batch["sch_edge_attr"],
            has_sch=batch["has_sch"],
            force_drop_sch=force_drop_sch,
            return_diags=True,
        )
        q_pred = out["q_pred"].cpu().numpy()
        pose_pred = out["pose_logits"].argmax(dim=-1).cpu().numpy()
        halo_mm = np.expm1(np.clip(out["halo_log_pred"].cpu().numpy(), 0.0, 5.0))

        # Representation health diagnostics (power residual RMS & cross-module cosine similarity)
        pwr_rms = float(out["pwr_res_rms_layers"].mean().item())
        h_norm = F.normalize(out["h_node"], dim=-1)
        grp = batch["group"]
        if bd["K"] >= 2:
            cos_mat = h_norm @ h_norm.T
            diff_mod = grp.unsqueeze(0) != grp.unsqueeze(1)
            cross_cos = float(cos_mat[diff_mod].mean().item()) if diff_mod.any() else float("nan")
        else:
            cross_cos = float("nan")

        r_raw = evaluate_single_placement(bd, q_pred, pose_pred, halo_mm)
        r_raw["pwr_res_rms"] = pwr_rms
        r_raw["cross_mod_cos"] = cross_cos
        raw_rows.append(r_raw)
        if run_refine:
            preds_for_ref.append((bd, q_pred, pose_pred, halo_mm, pwr_rms, cross_cos))

    ref_rows: Optional[List[Dict[str, float]]] = None
    if run_refine:
        def _ref_one(item):
            bd, qp, pp, hm, prms, ccos = item
            qr = analytical_refine_paper7(bd, qp, pp, steps=refine_steps, enable_multiphysics=enable_multiphysics)
            rr = evaluate_single_placement(bd, qr, pp, hm)
            rr["pwr_res_rms"] = prms
            rr["cross_mod_cos"] = ccos
            return rr

        n_thr = min(8, os.cpu_count() or 4)
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_thr) as ex:
            ref_rows = list(ex.map(_ref_one, preds_for_ref))

    return raw_rows, ref_rows


# ---------------------------------------------------------------------------
# Training Loop for One Arm
# ---------------------------------------------------------------------------

def train_one_arm(
    arm_name: str,
    agg_mode: str,
    use_sch: bool,
    shuffle_sch: bool,
    train_boards: List[Dict[str, Any]],
    val_boards: List[Dict[str, Any]],
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 24,
    lr: float = 8e-4,
    hidden_dim: int = 128,
    pin_dim: int = 32,
    num_layers: int = 4,
    seed: int = 42,
    out_dir: Path = Path("artifacts"),
) -> Tuple[BoardFlowHG, Dict[str, Any]]:
    seed_everything(seed)
    model = BoardFlowHG(
        hidden_dim=hidden_dim,
        pin_dim=pin_dim,
        num_layers=num_layers,
        agg_mode=agg_mode,
        use_sch=use_sch,
        sch_dropout=0.30,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[{arm_name}] Starting training: agg={agg_mode}, use_sch={use_sch}, shuffle_sch={shuffle_sch}, params={n_params:,}, epochs={epochs}, device={device}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    rng = random.Random(seed)
    use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    print(f"  [{arm_name}] Precision: {'bf16' if use_bf16 else 'fp32'}")

    best_score = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0
    history: List[Dict[str, Any]] = []
    t_start = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_boards)))
        rng.shuffle(order)
        geom_w = 0.30 * min(1.0, ep / 5.0)
        ep_losses: Dict[str, List[float]] = defaultdict(list)

        for i in range(0, len(order), batch_size):
            idxs = order[i : i + batch_size]
            aug_b = [augment_board_train(train_boards[j], rng, shuffle_sch=shuffle_sch) for j in idxs]
            batch = collate_macro_batch(aug_b, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    Xv=batch["Xv"],
                    Xu=batch["Xu"],
                    Xp=batch["Xp"],
                    b=batch["b"],
                    pad_comp=batch["pad_comp"],
                    pad_net=batch["pad_net"],
                    pad_role=batch["pad_role"],
                    pad_to_nc=batch["pad_to_nc"],
                    nc_comp=batch["nc_comp"],
                    nc_net=batch["nc_net"],
                    nc_to_nm=batch["nc_to_nm"],
                    nm_net=batch["nm_net"],
                    nc_same_mod_cnt=batch["nc_same_mod_cnt"],
                    net_type=batch["net_type"],
                    net_deg_pad=batch["net_deg_pad"],
                    net_deg_comp=batch["net_deg_comp"],
                    net_deg_mod=batch["net_deg_mod"],
                    group=batch["group"],
                    mod_board_id=batch["mod_board_id"],
                    node_board_id=batch["node_board_id"],
                    lock_mask=batch["lock_mask"],
                    q_lock=batch["q_lock"],
                    pose_lock=batch["pose_lock"],
                    Xs=batch["Xs"],
                    sch_valid=batch["sch_valid"],
                    sch_q=batch["sch_q"],
                    sch_edge_index=batch["sch_edge_index"],
                    sch_edge_attr=batch["sch_edge_attr"],
                    has_sch=batch["has_sch"],
                )
            # Compute loss strictly in FP32 for numerical precision
            out_fp32 = {k: v.float() for k, v in out.items()}
            loss, st = compute_macro_loss(out_fp32, batch, geom_weight=geom_w)
            if not torch.isfinite(loss):
                print(f"  [WARN] Non-finite loss at ep {ep} step {i}, skipping step")
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            for k, v in st.items():
                ep_losses[k].append(v)

        sched.step()

        # Evaluate on val every 5 epochs + last epoch (or every epoch in smoke mode)
        if ep % 5 == 0 or ep == epochs or epochs <= 5:
            val_rows, _ = evaluate_model_on_split(
                model, val_boards, device=device, force_drop_sch=not use_sch, shuffle_sch=shuffle_sch, run_refine=False
            )
            vs = summarize_metrics(val_rows)
            v_mae = vs["coord_mae_norm"]["mean"]
            v_hpwl = vs["hpwl_ratio"]["median"]
            v_pose = vs["pose_acc_8"]["mean"]
            v_halo = vs["halo_cov"]["mean"] if "halo_cov" in vs else 0.0
            # Composite model-selection score (lower is better): coordinate MAE + 0.15 * HPWL ratio - 0.05 * pose_acc
            sel_score = v_mae + 0.15 * v_hpwl - 0.05 * v_pose
            if sel_score < best_score:
                best_score = sel_score
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            rec = {
                "epoch": ep,
                "train_loss": round(float(np.mean(ep_losses["loss"])), 4),
                "val_coord_mae_norm": v_mae,
                "val_hpwl_ratio_med": v_hpwl,
                "val_pose_acc_8": v_pose,
                "val_halo_cov": v_halo,
                "sel_score": round(sel_score, 4),
                "elapsed_s": round(time.time() - t_start, 1),
            }
            history.append(rec)
            print(
                f"  [{arm_name}] ep={ep:02d}/{epochs} train_loss={rec['train_loss']:.4f} "
                f"val_mae={v_mae:.4f} val_hpwl_med={v_hpwl:.3f} val_pose={v_pose:.3f} "
                f"val_halo_cov={v_halo:.3f} best_ep={best_epoch} ({rec['elapsed_s']}s)"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
        ckpt_path = out_dir / f"ckpt_{arm_name}.pt"
        torch.save({"arm": arm_name, "agg_mode": agg_mode, "use_sch": use_sch, "state_dict": best_state, "best_epoch": best_epoch}, ckpt_path)

    return model, {
        "arm": arm_name,
        "agg_mode": agg_mode,
        "use_sch": use_sch,
        "shuffle_sch": shuffle_sch,
        "num_params": n_params,
        "best_epoch": best_epoch,
        "train_time_s": round(time.time() - t_start, 1),
        "history": history,
    }


# ---------------------------------------------------------------------------
# Main Full 4-Arm Controlled Experiment + ONNX Export
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="BoardFlow-HG 4-Arm Controlled Training & Evaluation.")
    parser.add_argument("--bundle", type=str, required=True, help="Path to boardflow_macro_v1.pt.gz")
    parser.add_argument("--out-dir", type=str, default=str(LAB_ROOT / "artifacts"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--pin-dim", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refine-steps", type=int, default=25)
    parser.add_argument("--smoke", action="store_true", help="Fast CPU smoke test on tiny subset")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[main] Device={device}, CUDA_avail={torch.cuda.is_available()}")
    if device.type == "cuda":
        print(f"[main] GPU={torch.cuda.get_device_name(0)}, VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB")

    t0 = time.time()
    bundle = load_bundle(Path(args.bundle))
    max_tr = 40 if args.smoke else 0
    max_ev = 20 if args.smoke else 0
    epochs = 2 if args.smoke else args.epochs
    bs = 8 if args.smoke else args.batch_size
    ref_steps = 8 if args.smoke else args.refine_steps

    train_boards = unpack_split_to_boards(bundle["train"], max_boards=max_tr)
    val_boards = unpack_split_to_boards(bundle["val"], max_boards=max_ev)
    test_boards = unpack_split_to_boards(bundle["test"], max_boards=max_ev)
    print(f"[main] Loaded train={len(train_boards)}, val={len(val_boards)}, test={len(test_boards)} in {time.time()-t0:.1f}s")

    results: Dict[str, Any] = {
        "config": vars(args),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "counts": {"train": len(train_boards), "val": len(val_boards), "test": len(test_boards)},
        "train_logs": {},
        "eval_val": {},
        "eval_test": {},
        "buckets_test": {},
        "buckets_val": {},
        "bootstrap_ci_test": {},
    }

    # ---- Baseline 0: Deterministic Non-Neural Baseline (Raw & Equal-Budget Refined) ----
    print("\n[Baseline] Evaluating Deterministic Greedy + Paper 7 §4.5 Refined Baseline on Test...")
    def _eval_det_one(bd):
        q0, p0 = deterministic_initial_placement(bd)
        r_raw = evaluate_single_placement(bd, q0, p0)
        q_nomp = analytical_refine_paper7(bd, q0, p0, steps=ref_steps, enable_multiphysics=False)
        r_nomp = evaluate_single_placement(bd, q_nomp, p0)
        q_mp = analytical_refine_paper7(bd, q0, p0, steps=ref_steps, enable_multiphysics=True)
        r_mp = evaluate_single_placement(bd, q_mp, p0)
        return r_raw, r_nomp, r_mp

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        det_tuples = list(ex.map(_eval_det_one, test_boards))
    det_raw_test = [t[0] for t in det_tuples]
    det_ref_nomp_test = [t[1] for t in det_tuples]
    det_ref_test = [t[2] for t in det_tuples]

    results["eval_test"]["det_raw"] = summarize_metrics(det_raw_test)
    results["eval_test"]["det_refined_nomp"] = summarize_metrics(det_ref_nomp_test)
    results["eval_test"]["det_refined_mp"] = summarize_metrics(det_ref_test)
    results["buckets_test"]["det_refined_mp"] = compute_bucketed_summary(test_boards, det_ref_test)

    # Also compute Human GT physical reference metrics (thermal peak, decoup P95, A/D viol, overlap)
    gt_test_rows = [
        evaluate_single_placement(bd, bd["Y_q"].numpy(), bd["Y_pose"].numpy())
        for bd in test_boards
    ]
    results["eval_test"]["human_gt_ref"] = summarize_metrics(gt_test_rows)

    # ---- Train All 4 Controlled Arms (Identical Budget & Seed!) ----
    arms = [
        ("armA_netlist_hier", "hier_bounded", False, False),
        ("armB_sch_cond", "hier_bounded", True, False),
        ("armC_sch_shuffled", "hier_bounded", True, True),
        ("armD_netlist_rawsum", "raw_sum", False, False),
    ]
    trained_models: Dict[str, BoardFlowHG] = {}
    test_raw_by_arm: Dict[str, List[Dict[str, float]]] = {}
    test_ref_by_arm: Dict[str, List[Dict[str, float]]] = {}

    for arm_name, agg_mode, use_sch, shuf_sch in arms:
        model, tlog = train_one_arm(
            arm_name=arm_name,
            agg_mode=agg_mode,
            use_sch=use_sch,
            shuffle_sch=shuf_sch,
            train_boards=train_boards,
            val_boards=val_boards,
            device=device,
            epochs=epochs,
            batch_size=bs,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            pin_dim=args.pin_dim,
            num_layers=args.num_layers,
            seed=args.seed,
            out_dir=out_dir,
        )
        trained_models[arm_name] = model
        results["train_logs"][arm_name] = tlog

        # Evaluate on Val (raw)
        val_raw, _ = evaluate_model_on_split(
            model, val_boards, device=device, force_drop_sch=not use_sch, shuffle_sch=shuf_sch, run_refine=False
        )
        results["eval_val"][arm_name] = summarize_metrics(val_raw)
        results["buckets_val"][arm_name] = compute_bucketed_summary(val_boards, val_raw)

        # Evaluate on Test (raw + equal-budget Paper 7 §4.5 multi-physics refinement!)
        t_raw, t_ref = evaluate_model_on_split(
            model, test_boards, device=device, force_drop_sch=not use_sch, shuffle_sch=shuf_sch,
            run_refine=True, refine_steps=ref_steps, enable_multiphysics=True,
        )
        test_raw_by_arm[arm_name] = t_raw
        test_ref_by_arm[arm_name] = t_ref
        results["eval_test"][f"{arm_name}_raw"] = summarize_metrics(t_raw)
        results["eval_test"][f"{arm_name}_refined"] = summarize_metrics(t_ref)
        results["buckets_test"][f"{arm_name}_raw"] = compute_bucketed_summary(test_boards, t_raw)
        results["buckets_test"][f"{arm_name}_refined"] = compute_bucketed_summary(test_boards, t_ref)

        # For Arm B, also evaluate:
        #   1) Arm B with Sch explicitly DROPPED (`force_drop_sch=True`) -> verify zero degradation without Sch!
        #   2) Arm B refined WITHOUT multi-physics (`enable_multiphysics=False`) -> isolate Paper 7 §4.5 thermal/AD gain!
        if arm_name == "armB_sch_cond":
            b_drop_raw, b_drop_ref = evaluate_model_on_split(
                model, test_boards, device=device, force_drop_sch=True, shuffle_sch=False,
                run_refine=True, refine_steps=ref_steps, enable_multiphysics=True,
            )
            test_raw_by_arm["armB_nosch_drop"] = b_drop_raw
            test_ref_by_arm["armB_nosch_drop"] = b_drop_ref
            results["eval_test"]["armB_nosch_drop_raw"] = summarize_metrics(b_drop_raw)
            results["eval_test"]["armB_nosch_drop_refined"] = summarize_metrics(b_drop_ref)
            results["buckets_test"]["armB_nosch_drop_raw"] = compute_bucketed_summary(test_boards, b_drop_raw)

            # Verify exact 0.0 difference on `has_sch==0` boards between Arm B (Sch-ON) and Arm B (Sch-OFF)!
            nosch_diffs = [
                abs(r1["coord_mae_norm"] - r2["coord_mae_norm"])
                for bd, r1, r2 in zip(test_boards, t_raw, b_drop_raw)
                if not bd["meta"]["has_sch"]
            ]
            results["armB_nosch_exact_equiv_max_diff"] = float(max(nosch_diffs)) if nosch_diffs else 0.0

            # Isolate Paper 7 §4.5 thermal + A/D analytical feedback vs WA-WL+legality only
            _, b_ref_nomp = evaluate_model_on_split(
                model, test_boards, device=device, force_drop_sch=False, shuffle_sch=False,
                run_refine=True, refine_steps=ref_steps, enable_multiphysics=False,
            )
            results["eval_test"]["armB_refined_nomp"] = summarize_metrics(b_ref_nomp)
            test_ref_by_arm["armB_refined_nomp"] = b_ref_nomp

    # ---- Paired Repo-Clustered Bootstrap 95% CIs on Held-Out Test ----
    is_sch_fn = lambda bd: bool(bd["meta"]["has_sch"])
    for metric in ("coord_mae_norm", "hpwl_ratio", "pose_acc_8"):
        results["bootstrap_ci_test"][f"armB_vs_armA_raw_sch_subset_{metric}"] = paired_repo_bootstrap_ci(
            test_boards, test_raw_by_arm["armA_netlist_hier"], test_raw_by_arm["armB_sch_cond"], metric, filter_fn=is_sch_fn
        )
        results["bootstrap_ci_test"][f"armB_vs_armC_raw_sch_subset_{metric}"] = paired_repo_bootstrap_ci(
            test_boards, test_raw_by_arm["armC_sch_shuffled"], test_raw_by_arm["armB_sch_cond"], metric, filter_fn=is_sch_fn
        )
        results["bootstrap_ci_test"][f"armA_vs_armD_raw_all_{metric}"] = paired_repo_bootstrap_ci(
            test_boards, test_raw_by_arm["armD_netlist_rawsum"], test_raw_by_arm["armA_netlist_hier"], metric
        )
        results["bootstrap_ci_test"][f"armB_ref_vs_det_ref_all_{metric}"] = paired_repo_bootstrap_ci(
            test_boards, det_ref_test, test_ref_by_arm["armB_sch_cond"], metric
        )
    results["bootstrap_ci_test"]["armB_mp_vs_nomp_thermal_peak"] = paired_repo_bootstrap_ci(
        test_boards, test_ref_by_arm["armB_refined_nomp"], test_ref_by_arm["armB_sch_cond"], "thermal_peak"
    )
    results["bootstrap_ci_test"]["armB_mp_vs_nomp_hpwl_ratio"] = paired_repo_bootstrap_ci(
        test_boards, test_ref_by_arm["armB_refined_nomp"], test_ref_by_arm["armB_sch_cond"], "hpwl_ratio"
    )

    # ---- Export Opset-17 ONNX Models (Pure Netlist Arm A + Sch-Conditioned Arm B) & Verify Parity! ----
    import onnx
    import onnxruntime as ort

    sample_bd = next((bd for bd in test_boards if bd["meta"]["has_sch"] and bd["sch_edge_index"].size(1) > 0), test_boards[0])
    sample_cpu = collate_macro_batch([sample_bd], device=torch.device("cpu"))
    onnx_parity: Dict[str, Any] = {}
    for arm_name, inc_sch, fname in (
        ("armA_netlist_hier", False, "boardflow_hg_v1_netlist.onnx"),
        ("armB_sch_cond", True, "boardflow_hg_v1_sch.onnx"),
    ):
        m_cpu = trained_models[arm_name].to("cpu").eval()
        onnx_path = out_dir / fname
        export_boardflow_onnx(m_cpu, sample_cpu, str(onnx_path), include_sch=inc_sch)
        om = onnx.load(str(onnx_path))
        onnx.checker.check_model(om)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_names = [i.name for i in sess.get_inputs()]

        max_err = 0.0
        max_lk_err = 0.0
        n_check = min(15, len(test_boards))
        for chk_bd in test_boards[:n_check]:
            c_cpu = collate_macro_batch([chk_bd], device=torch.device("cpu"))
            with torch.no_grad():
                pt_o = m_cpu(
                    Xv=c_cpu["Xv"], Xu=c_cpu["Xu"], Xp=c_cpu["Xp"], b=c_cpu["b"],
                    pad_comp=c_cpu["pad_comp"], pad_net=c_cpu["pad_net"], pad_role=c_cpu["pad_role"],
                    pad_to_nc=c_cpu["pad_to_nc"], nc_comp=c_cpu["nc_comp"], nc_net=c_cpu["nc_net"],
                    nc_to_nm=c_cpu["nc_to_nm"], nm_net=c_cpu["nm_net"], nc_same_mod_cnt=c_cpu["nc_same_mod_cnt"],
                    net_type=c_cpu["net_type"], net_deg_pad=c_cpu["net_deg_pad"],
                    net_deg_comp=c_cpu["net_deg_comp"], net_deg_mod=c_cpu["net_deg_mod"],
                    group=c_cpu["group"], mod_board_id=c_cpu["mod_board_id"], node_board_id=c_cpu["node_board_id"],
                    lock_mask=c_cpu["lock_mask"], q_lock=c_cpu["q_lock"], pose_lock=c_cpu["pose_lock"],
                    Xs=c_cpu["Xs"], sch_valid=c_cpu["sch_valid"], sch_q=c_cpu["sch_q"],
                    sch_edge_index=c_cpu["sch_edge_index"], sch_edge_attr=c_cpu["sch_edge_attr"],
                    has_sch=c_cpu["has_sch"], force_drop_sch=not inc_sch,
                )
            feed = {k: c_cpu[k].numpy() for k in in_names}
            oq, op, oh = sess.run(None, feed)
            max_err = max(
                max_err,
                float(np.max(np.abs(pt_o["q_pred"].numpy() - oq))),
                float(np.max(np.abs(pt_o["pose_logits"].numpy() - op))),
                float(np.max(np.abs(pt_o["halo_log_pred"].numpy() - oh))),
            )
            lk = c_cpu["lock_mask"].numpy() > 0.5
            if lk.any():
                max_lk_err = max(max_lk_err, float(np.max(np.abs(oq[lk] - c_cpu["q_lock"].numpy()[lk]))))

        onnx_parity[fname] = {
            "opset": om.opset_import[0].version,
            "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
            "checked_real_boards": n_check,
            "max_fp32_err": max_err,
            "max_lock_drift": max_lk_err,
        }
        print(f"[ONNX] Verified {fname}: opset={om.opset_import[0].version}, size={onnx_parity[fname]['size_mb']} MB, max_fp32_err={max_err:.2e}, lock_drift={max_lk_err:.1f}")
    results["onnx_parity"] = onnx_parity
    results["total_wall_sec"] = round(time.time() - t0, 1)

    res_path = out_dir / "boardflow_eval_results.json"
    res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved complete results to {res_path} in {results['total_wall_sec']}s!")


if __name__ == "__main__":
    main()
