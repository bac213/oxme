"""BoardFlow-HG v2 Targeted Hypothesis Verification & Ablation Runner (Strictly Isolated in v2_exp/).

Tests two surgical v2 hypotheses against archived v1 Arm A (`ckpt_armA_netlist_hier.pt`):
  - Hypothesis 1: Frozen-Arm-A Two-Stage Spatial `SchCrossAdapter` + Paper 8 §4.4 Aux Losses
    with strict 3-arm causal ablation (`Arm A Frozen` vs `Arm B_v2 +Sch` vs `Arm C_v2 Shuffled-Sch`)
    and paired repo-clustered Bootstrap 95% CIs on Held-Out Test (`has_sch=1, n=350`).
  - Hypothesis 2:
      (2A) Thermal island weight tuning (`r_T = 0.20 -> 0.08`)
      (2B) Local `(cap, ic_pwr_pad)` decoupling short-range spring in analytical refiner
      (2C) $C_2$ 180-deg symmetry-aware + pad-aligned `PoseV2` head evaluated on BOTH
           original unrotated test AND 90-deg rotated test (anti-memorization audit!).

Only exports `boardflow_hg_v2_sch.onnx` if `Arm B_v2` statistically beats BOTH `Arm A` and `Arm C_v2`!
"""

from __future__ import annotations

import argparse
import concurrent.futures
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

V2_DIR = Path(__file__).resolve().parent
LAB_ROOT = V2_DIR.parent
for p in (str(LAB_ROOT), str(V2_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.model_boardflow_hg import BoardFlowHG, NET_CLASS_GND
from src.train_and_eval_boardflow import (
    apply_shuffled_sch,
    augment_board_train,
    collate_macro_batch,
    compute_macro_loss,
    deterministic_initial_placement,
    evaluate_single_placement,
    load_bundle,
    paired_repo_bootstrap_ci,
    seed_everything,
    summarize_metrics,
    unpack_split_to_boards,
    _rot90_xy,
    _compose_rot90_pose,
)
from v2_exp.model_boardflow_v2 import (
    BoardFlowHGv2SchAdapter,
    PadAwarePoseV2Head,
    compute_c2_symmetry_pose_loss,
    export_v2_sch_onnx,
)


# ---------------------------------------------------------------------------
# Hypothesis 2A + 2B: Upgraded Paper 7 §4.5 Analytical Refiner v2
# ---------------------------------------------------------------------------

def analytical_refine_v2(
    board: Dict[str, Any],
    q_init: np.ndarray,
    pose_pred: np.ndarray,
    steps: int = 25,
    r_T: float = 0.08,
    r_AD: float = 0.15,
    w_decoup: float = 1.5,
    d_decoup_target_mm: float = 2.5,
) -> np.ndarray:
    """Paper 7 §4.5 Analytical Refiner v2:
      - Tunable thermal proximity weight `r_T` (0.0 = off, 0.08 = v2 Pareto, 0.20 = v1)
      - Tunable A/D separation weight `r_AD`
      - Explicit local `(cap_pwr_pad, ic_pwr_pad)` decoupling short-range spring (`w_decoup`)
        so decoupling caps hug their topology-paired IC power pins (Paper 3 Followup §1.2 Rule 3!)
      - Hard edge-lock restoration (`lock_drift == 0.000000 mm` guaranteed every step!)
    """
    V = board["V"]
    W = float(board["meta"]["W_mm"])
    H = float(board["meta"]["H_mm"])
    D = float(board["meta"]["D_mm"])
    lock_mask = board["lock_mask"].numpy() > 0.5
    mov = ~lock_mask
    if not mov.any() or steps <= 0:
        return q_init.copy()

    p = q_init.astype(np.float64) * D
    p_lock = board["q_lock"].numpy().astype(np.float64) * D
    p[lock_mask] = p_lock[lock_mask]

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

    # Non-GND nets for WA-WL (2..48 pads)
    active_nets: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    net_buckets: Dict[int, List[int]] = defaultdict(list)
    cn_to_offs: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)
    for pidx, (c, u) in enumerate(zip(pad_c, pad_n)):
        cn_to_offs[(int(c), int(u))].append((float(off_x[pidx]), float(off_y[pidx])))
        if ntype[u] != NET_CLASS_GND:
            net_buckets[int(u)].append(pidx)
    for u, pidxs in net_buckets.items():
        if 2 <= len(pidxs) <= 48:
            arr = np.asarray(pidxs, dtype=np.int32)
            active_nets.append((pad_c[arr], off_x[arr], off_y[arr], float(max(0.1, prio[u]))))

    # Precompute topology-paired decoupling cap -> IC power pad spring anchors (ZERO GT!)
    decoup_springs: List[Tuple[int, int, float, float, List[Tuple[float, float]]]] = []
    if w_decoup > 0.0 and board["decoup_pairs"].numel() > 0:
        dpairs = board["decoup_pairs"].numpy()
        for cap_i, ic_i, u_pwr in dpairs:
            c_offs = cn_to_offs.get((int(cap_i), int(u_pwr)))
            ic_offs = cn_to_offs.get((int(ic_i), int(u_pwr)))
            if c_offs and ic_offs:
                decoup_springs.append((int(cap_i), int(ic_i), c_offs[0][0], c_offs[0][1], ic_offs))

    csz = board["comp_size_mm"].numpy().astype(np.float64)
    rot_odd = (pose_pred & 1) == 1
    hw = 0.5 * np.where(rot_odd, csz[:, 1], csz[:, 0])
    hh = 0.5 * np.where(rot_odd, csz[:, 0], csz[:, 1])
    is_bot_c = ((pose_pred & 4) != 0).astype(np.int32)
    same_layer_mat = (is_bot_c[:, None] == is_bot_c[None, :])
    np.fill_diagonal(same_layer_mat, False)

    heat_w = board["heat_weight"].numpy().astype(np.float64)
    hot_idx = np.where(heat_w > 0.1)[0]
    ell_T = max(8.0, 0.12 * D)

    dom = board["domain_id"].numpy()
    ana_idx = np.where(dom == 1)[0]
    dig_idx = np.where(dom == 2)[0]
    r_ad_mm = 6.0

    half_W, half_H = 0.5 * W, 0.5 * H
    gamma = max(1.5, 0.03 * D)
    step_mm = max(0.4, min(2.5, 0.025 * D))
    lam_T = 0.0
    lam_AD = 0.0

    grid8 = board["b"].numpy()[0, :64].reshape(8, 8)
    valid_cells = [
        (((c + 0.5) / 8.0 - 0.5) * W, ((r + 0.5) / 8.0 - 0.5) * H)
        for r in range(8) for c in range(8) if grid8[r, c] >= 0.40
    ]
    valid_xy = np.asarray(valid_cells, dtype=np.float64) if valid_cells else np.zeros((1, 2), dtype=np.float64)
    has_cutout_cells = bool((grid8 < 0.15).any())

    for st in range(steps):
        g_wl = np.zeros((V, 2), dtype=np.float64)
        g_leg = np.zeros((V, 2), dtype=np.float64)

        # 1. Exact WA-WL analytical gradient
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
                np.add.at(g_wl[:, ax], cs, (w_net / D) * (dA_p - dA_n))

        # 1b. Local Decoupling Cap -> IC Power Pin Short-Range Spring (Paper 3 Followup §1.2 Rule 3!)
        if decoup_springs:
            for cap_i, ic_i, cox, coy, ic_offs in decoup_springs:
                cpx = p[cap_i, 0] + cox
                cpy = p[cap_i, 1] + coy
                # Pick nearest power pad on the paired IC
                best_dx = best_dy = 0.0
                best_d2 = 1e18
                for iox, ioy in ic_offs:
                    dx_p = cpx - (p[ic_i, 0] + iox)
                    dy_p = cpy - (p[ic_i, 1] + ioy)
                    d2_p = dx_p * dx_p + dy_p * dy_p
                    if d2_p < best_d2:
                        best_d2 = d2_p
                        best_dx, best_dy = dx_p, dy_p
                dist_p = math.sqrt(best_d2 + 0.04)
                # Minimum clear edge-to-edge target so cap hugs IC without overlapping IC body!
                d_tgt = max(d_decoup_target_mm, 0.6 * (max(hw[cap_i], hh[cap_i]) + min(hw[ic_i], hh[ic_i])))
                if dist_p > d_tgt:
                    excess = (dist_p - d_tgt) / D
                    ux = best_dx / dist_p
                    uy = best_dy / dist_p
                    # Cap pulls strongly toward IC power pin; heavy IC only moves mildly (0.15)
                    grad_mag = w_decoup * min(excess * 4.0, 1.5)
                    g_wl[cap_i, 0] += grad_mag * ux
                    g_wl[cap_i, 1] += grad_mag * uy
                    g_wl[ic_i, 0] -= 0.15 * grad_mag * ux
                    g_wl[ic_i, 1] -= 0.15 * grad_mag * uy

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
                nearest = np.argmin((diff_v * diff_v).sum(axis=-1), axis=1)
                g_leg[vi_idx] += 5.0 * (p[vi_idx] - valid_xy[nearest]) / D

        dx = p[:, 0:1] - p[None, :, 0]
        dy = p[:, 1:2] - p[None, :, 1]
        ov_x = (hw[:, None] + hw[None, :] + 0.25) - np.abs(dx)
        ov_y = (hh[:, None] + hh[None, :] + 0.25) - np.abs(dy)
        coll = same_layer_mat & (ov_x > 0.0) & (ov_y > 0.0)
        if coll.any():
            push_x = coll & (ov_x <= ov_y)
            push_y = coll & (ov_x > ov_y)
            idx_tie = np.where(np.arange(V)[:, None] > np.arange(V)[None, :], 1.0, -1.0)
            sx = np.where(np.abs(dx) > 1e-4, np.where(dx >= 0.0, 1.0, -1.0), idx_tie)
            sy = np.where(np.abs(dy) > 1e-4, np.where(dy >= 0.0, 1.0, -1.0), idx_tie)
            fx = -np.where(push_x, sx * ov_x, 0.0).sum(axis=1)
            fy = -np.where(push_y, sy * ov_y, 0.0).sum(axis=1)
            ov_gain = 10.0 if st < int(steps * 0.7) else 14.0
            g_leg[:, 0] += ov_gain * fx / D
            g_leg[:, 1] += ov_gain * fy / D

        wl_w = 0.65 if st < int(steps * 0.5) else 1.15
        g0 = g_leg + wl_w * g_wl
        g_tot = g0.copy()

        # 3. Paper 7 §4.5 Bounded Multi-Physics Terms (Tuned r_T + r_AD)
        if r_T > 0.0 or r_AD > 0.0:
            g0_mov = g0[mov]
            R = max(float(np.sqrt(np.mean(g0_mov * g0_mov) + 1e-12)), 1e-3)

            if r_T > 0.0 and len(hot_idx) >= 2:
                g_T = np.zeros((V, 2), dtype=np.float64)
                hp = p[hot_idx]
                hw_s = heat_w[hot_idx]
                hb = is_bot_c[hot_idx]
                K_mat = np.where(hb[:, None] == hb[None, :], 1.0, 0.65)
                np.fill_diagonal(K_mat, 0.0)
                ddx = hp[:, 0:1] - hp[None, :, 0]
                ddy = hp[:, 1:2] - hp[None, :, 1]
                kern = K_mat * hw_s[None, :] * np.exp(-(ddx * ddx + ddy * ddy) / (2.0 * ell_T * ell_T))
                T_i = hw_s + kern.sum(axis=1)
                tau = max(0.5, 0.25 * float(np.std(T_i)) + 1e-3)
                wt = np.exp(np.clip((T_i - T_i.max()) / tau, -30.0, 0.0))
                wt = 0.5 * (wt / wt.sum()) + 0.5 / len(hot_idx)
                w_pair = (wt[:, None] + wt[None, :]) * kern / (ell_T * ell_T)
                g_T[hot_idx, 0] = -(w_pair * ddx).sum(axis=1)
                g_T[hot_idx, 1] = -(w_pair * ddy).sum(axis=1)

                rms_T = float(np.sqrt(np.mean(g_T[mov] * g_T[mov]) + 1e-12))
                if rms_T > 1e-9:
                    tgt_T = min(r_T * R / (rms_T + 1e-9), 2.0)
                    lam_T = tgt_T if st == 0 else (0.9 * lam_T + 0.1 * tgt_T)
                    if not (float((g_T[mov] * g_leg[mov]).sum()) < 0.0 and float(np.linalg.norm(g_leg[mov])) > 0.1):
                        g_tot += lam_T * g_T

            if r_AD > 0.0 and len(ana_idx) >= 1 and len(dig_idx) >= 1:
                g_AD = np.zeros((V, 2), dtype=np.float64)
                pa, pd = p[ana_idx], p[dig_idx]
                ddx = pa[:, 0:1] - pd[None, :, 0]
                ddy = pa[:, 1:2] - pd[None, :, 1]
                dist = np.sqrt(ddx * ddx + ddy * ddy + 0.25)
                viol = np.maximum(0.0, r_ad_mm - dist)
                if (viol > 0.0).any():
                    coef = -2.0 * viol / (r_ad_mm * r_ad_mm * dist)
                    g_AD[ana_idx, 0] += (coef * ddx).sum(axis=1)
                    g_AD[ana_idx, 1] += (coef * ddy).sum(axis=1)
                    g_AD[dig_idx, 0] -= (coef * ddx).sum(axis=0)
                    g_AD[dig_idx, 1] -= (coef * ddy).sum(axis=0)
                    rms_AD = float(np.sqrt(np.mean(g_AD[mov] * g_AD[mov]) + 1e-12))
                    if rms_AD > 1e-9:
                        tgt_AD = min(r_AD * R / (rms_AD + 1e-9), 2.0)
                        lam_AD = tgt_AD if st == 0 else (0.9 * lam_AD + 0.1 * tgt_AD)
                        if not (float((g_AD[mov] * g_leg[mov]).sum()) < 0.0 and float(np.linalg.norm(g_leg[mov])) > 0.1):
                            g_tot += lam_AD * g_AD

        lr = step_mm * (0.96 ** st)
        delta = -lr * g_tot * D
        dnorm = np.hypot(delta[:, 0], delta[:, 1])
        cap = max(0.8, 0.045 * D)
        scale = np.minimum(1.0, cap / (dnorm + 1e-12))
        p[mov] += delta[mov] * scale[mov, None]

        p[mov, 0] = np.clip(p[mov, 0], -half_W + np.minimum(hw[mov], 0.45 * W), half_W - np.minimum(hw[mov], 0.45 * W))
        p[mov, 1] = np.clip(p[mov, 1], -half_H + np.minimum(hh[mov], 0.45 * H), half_H - np.minimum(hh[mov], 0.45 * H))
        p[lock_mask] = p_lock[lock_mask]

    return (p / D).astype(np.float32)


# ---------------------------------------------------------------------------
# Paper 8 §4.4 Schematic Auxiliary Supervision (Same-Cluster/Prox + DAG Order)
# ---------------------------------------------------------------------------

def compute_sch_aux_loss(out: Dict[str, torch.Tensor], batch: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Explicit gradient signal for SchEncoderV2 (training-only, 0 inference overhead!):
      1) Contrastive PCB-proximity + same-cluster alignment on schematic edges vs random intra-board negatives.
      2) Trusted DAG flow-order pairwise ranking loss (Paper 8 §4.4: 0.05 * softplus(-sign(d_j - d_i)*(s_j - s_i))).
    """
    emb = out["aux_prox_emb"]         # [V, 32] unit-norm
    order_s = out["aux_order_score"]  # [V]
    keep = out["keep_node"] > 0.05    # [V] bool (active sch nodes)
    e_idx = batch["sch_edge_index"]
    e_attr = batch["sch_edge_attr"]
    Y_q = batch["Y_q"]

    zero = emb.new_tensor(0.0)
    if e_idx.size(1) == 0 or not keep.any():
        return zero, {"aux_cluster": 0.0, "aux_order": 0.0}

    src = e_idx[0]
    dst = e_idx[1]
    e_active = keep[src] & keep[dst] & (src != dst)
    if not e_active.any():
        return zero, {"aux_cluster": 0.0, "aux_order": 0.0}

    s_a = src[e_active]
    d_a = dst[e_active]
    ea = e_attr[e_active]

    # 1) Same-cluster & PCB spatial proximity BCE on schematic edges + random in-board negative pairs
    pcb_dist = torch.sqrt(((Y_q[s_a] - Y_q[d_a]).pow(2)).sum(dim=-1) + 1e-6)
    pos_target = ((ea[:, 0] > 0.5) & (pcb_dist < 0.22)).float()
    # Continuous soft proximity target blended with same_cluster
    soft_target = 0.5 * pos_target + 0.5 * torch.exp(-pcb_dist.pow(2) / (2.0 * 0.16 * 0.16))
    sim_e = (emb[s_a] * emb[d_a]).sum(dim=-1) * 4.0
    l_edge = F.binary_cross_entropy_with_logits(sim_e, soft_target.detach())

    # Random intra-board negative pairs so emb cannot collapse to constant vector
    nb = batch["node_board_id"]
    perm_neg = torch.randperm(s_a.numel(), device=emb.device)
    d_neg = d_a[perm_neg]
    same_b_neg = (nb[s_a] == nb[d_neg]) & (s_a != d_neg)
    if same_b_neg.any():
        sn, dn = s_a[same_b_neg], d_neg[same_b_neg]
        neg_dist = torch.sqrt(((Y_q[sn] - Y_q[dn]).pow(2)).sum(dim=-1) + 1e-6)
        neg_tgt = torch.exp(-neg_dist.pow(2) / (2.0 * 0.16 * 0.16))
        sim_n = (emb[sn] * emb[dn]).sum(dim=-1) * 4.0
        l_neg = F.binary_cross_entropy_with_logits(sim_n, neg_tgt.detach())
        l_cluster = 0.5 * (l_edge + l_neg)
    else:
        l_cluster = l_edge

    # 2) Trusted DAG flow ordering loss on directed edges (ea[:, 2] == fwd_flow)
    fwd_m = ea[:, 2] > 0.5
    if fwd_m.any():
        sf = s_a[fwd_m]
        df = d_a[fwd_m]
        l_order = F.softplus(-(order_s[df] - order_s[sf])).mean()
    else:
        # Fallback: supervise scalar order score directly against normalized flow_depth Xs[:, 4] where dir_conf > 0
        has_dir = keep & (batch["Xs"][:, 9] > 0.05)
        if has_dir.any():
            l_order = F.smooth_l1_loss(torch.sigmoid(order_s[has_dir]), batch["Xs"][has_dir, 4])
        else:
            l_order = zero

    total_aux = 0.15 * l_cluster + 0.05 * l_order
    return total_aux, {"aux_cluster": float(l_cluster.item()), "aux_order": float(l_order.item())}


# ---------------------------------------------------------------------------
# Experiment 1: Two-Stage Frozen-Arm-A Schematic Adapter Training & Eval
# ---------------------------------------------------------------------------

def load_frozen_armA(ckpt_path: Path, device: torch.device) -> BoardFlowHG:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    # Infer hidden_dim / pin_dim / num_layers cleanly from checkpoint shapes
    h_dim = sd["enc_v.0.weight"].shape[0]
    p_dim = sd["enc_p.0.weight"].shape[0]
    n_layers = max(int(k.split(".")[1]) for k in sd if k.startswith("layers.")) + 1
    model = BoardFlowHG(
        hidden_dim=h_dim, pin_dim=p_dim, num_layers=n_layers,
        agg_mode="hier_bounded", use_sch=False,
    )
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def train_v2_sch_arm(
    arm_name: str,
    armA_ckpt: Path,
    shuffle_sch: bool,
    train_boards: List[Dict[str, Any]],
    val_boards: List[Dict[str, Any]],
    device: torch.device,
    epochs: int = 25,
    batch_size: int = 48,
    lr: float = 1.5e-3,
    seed: int = 42,
    out_dir: Path = V2_DIR / "artifacts",
) -> Tuple[BoardFlowHGv2SchAdapter, Dict[str, Any]]:
    seed_everything(seed)
    base_a = load_frozen_armA(armA_ckpt, device=device)
    model = BoardFlowHGv2SchAdapter(base_a, sch_dim=64, sch_dropout=0.30, freeze_backbone=True).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    # Focus training on schematic-paired boards (3,045 boards) with 30% modality dropout so every batch carries real Sch signal
    sch_train = [bd for bd in train_boards if bd["meta"]["has_sch"]]
    sch_val = [bd for bd in val_boards if bd["meta"]["has_sch"]]
    print(
        f"\n[{arm_name}] Frozen-ArmA Two-Stage SchAdapter: shuffle_sch={shuffle_sch}, "
        f"trainable={n_train:,}/{n_total:,}, sch_train={len(sch_train)}, sch_val={len(sch_val)}, epochs={epochs}"
    )

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    rng = random.Random(seed)
    use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()

    # Evaluate frozen Arm A baseline on sch_val first!
    a_val_rows = eval_v2_model_raw(model, sch_val, device=device, force_drop_sch=True, shuffle_sch=False)
    a_val_sum = summarize_metrics(a_val_rows)
    base_sel = a_val_sum["coord_mae_norm"]["mean"] + 0.15 * a_val_sum["hpwl_ratio"]["median"] - 0.05 * a_val_sum["pose_acc_8"]["mean"]
    print(
        f"  [{arm_name}] Frozen ArmA baseline on sch_val: mae={a_val_sum['coord_mae_norm']['mean']:.4f} "
        f"hpwl_med={a_val_sum['hpwl_ratio']['median']:.4f} pose={a_val_sum['pose_acc_8']['mean']:.4f} sel={base_sel:.4f}"
    )

    best_score = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0
    history: List[Dict[str, Any]] = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(sch_train)))
        rng.shuffle(order)
        ep_loss, ep_aux = [], []

        for i in range(0, len(order), batch_size):
            idxs = order[i : i + batch_size]
            aug_b = [augment_board_train(sch_train[j], rng, shuffle_sch=shuffle_sch) for j in idxs]
            batch = collate_macro_batch(aug_b, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    Xv=batch["Xv"], Xu=batch["Xu"], Xp=batch["Xp"], b=batch["b"],
                    pad_comp=batch["pad_comp"], pad_net=batch["pad_net"], pad_role=batch["pad_role"],
                    pad_to_nc=batch["pad_to_nc"], nc_comp=batch["nc_comp"], nc_net=batch["nc_net"],
                    nc_to_nm=batch["nc_to_nm"], nm_net=batch["nm_net"], nc_same_mod_cnt=batch["nc_same_mod_cnt"],
                    net_type=batch["net_type"], net_deg_pad=batch["net_deg_pad"],
                    net_deg_comp=batch["net_deg_comp"], net_deg_mod=batch["net_deg_mod"],
                    group=batch["group"], mod_board_id=batch["mod_board_id"], node_board_id=batch["node_board_id"],
                    lock_mask=batch["lock_mask"], q_lock=batch["q_lock"], pose_lock=batch["pose_lock"],
                    Xs=batch["Xs"], sch_valid=batch["sch_valid"], sch_q=batch["sch_q"],
                    sch_edge_index=batch["sch_edge_index"], sch_edge_attr=batch["sch_edge_attr"],
                    has_sch=batch["has_sch"], force_drop_sch=False, return_aux=True,
                )
            out_fp32 = {k: v.float() for k, v in out.items()}
            l_main, _ = compute_macro_loss(out_fp32, batch, geom_weight=0.30)
            l_aux, aux_st = compute_sch_aux_loss(out_fp32, batch)
            loss = l_main + l_aux
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            ep_loss.append(float(l_main.item()))
            ep_aux.append(float(l_aux.item()))

        sched.step()

        if ep % 5 == 0 or ep == epochs or epochs <= 5:
            vrows = eval_v2_model_raw(model, sch_val, device=device, force_drop_sch=False, shuffle_sch=shuffle_sch)
            vs = summarize_metrics(vrows)
            v_mae = vs["coord_mae_norm"]["mean"]
            v_hpwl = vs["hpwl_ratio"]["median"]
            v_pose = vs["pose_acc_8"]["mean"]
            sel = v_mae + 0.15 * v_hpwl - 0.05 * v_pose
            if sel < best_score:
                best_score = sel
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            w_q_norm = float(model.w_proj_q.weight.abs().mean().item())
            rec = {
                "epoch": ep,
                "train_main": round(float(np.mean(ep_loss)), 4),
                "train_aux": round(float(np.mean(ep_aux)), 4),
                "val_mae": v_mae,
                "val_hpwl_med": v_hpwl,
                "val_pose": v_pose,
                "sel": round(sel, 4),
                "w_proj_q_mean": round(w_q_norm, 5),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(
                f"  [{arm_name}] ep={ep:02d}/{epochs} main={rec['train_main']:.4f} aux={rec['train_aux']:.4f} "
                f"sch_val_mae={v_mae:.4f} (d={v_mae - a_val_sum['coord_mae_norm']['mean']:+.4f}) "
                f"hpwl={v_hpwl:.4f} pose={v_pose:.4f} w_q={w_q_norm:.4f} best_ep={best_epoch} ({rec['elapsed_s']}s)"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save({"arm": arm_name, "shuffle_sch": shuffle_sch, "best_epoch": best_epoch, "state_dict": best_state}, out_dir / f"ckpt_{arm_name}.pt")

    return model, {
        "arm": arm_name,
        "shuffle_sch": shuffle_sch,
        "trainable_params": n_train,
        "total_params": n_total,
        "best_epoch": best_epoch,
        "train_time_s": round(time.time() - t0, 1),
        "history": history,
    }


@torch.no_grad()
def predict_v2_boards(
    model: BoardFlowHGv2SchAdapter,
    boards: List[Dict[str, Any]],
    device: torch.device,
    force_drop_sch: bool = False,
    shuffle_sch: bool = False,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    model.eval()
    preds = []
    for bi, bd in enumerate(boards):
        bd_e = apply_shuffled_sch(bd, seed=10000 + bi) if shuffle_sch else bd
        batch = collate_macro_batch([bd_e], device=device)
        out = model(
            Xv=batch["Xv"], Xu=batch["Xu"], Xp=batch["Xp"], b=batch["b"],
            pad_comp=batch["pad_comp"], pad_net=batch["pad_net"], pad_role=batch["pad_role"],
            pad_to_nc=batch["pad_to_nc"], nc_comp=batch["nc_comp"], nc_net=batch["nc_net"],
            nc_to_nm=batch["nc_to_nm"], nm_net=batch["nm_net"], nc_same_mod_cnt=batch["nc_same_mod_cnt"],
            net_type=batch["net_type"], net_deg_pad=batch["net_deg_pad"],
            net_deg_comp=batch["net_deg_comp"], net_deg_mod=batch["net_deg_mod"],
            group=batch["group"], mod_board_id=batch["mod_board_id"], node_board_id=batch["node_board_id"],
            lock_mask=batch["lock_mask"], q_lock=batch["q_lock"], pose_lock=batch["pose_lock"],
            Xs=batch["Xs"], sch_valid=batch["sch_valid"], sch_q=batch["sch_q"],
            sch_edge_index=batch["sch_edge_index"], sch_edge_attr=batch["sch_edge_attr"],
            has_sch=batch["has_sch"], force_drop_sch=force_drop_sch, return_aux=False,
        )
        q_p = out["q_pred"].cpu().numpy()
        p_p = out["pose_logits"].argmax(dim=-1).cpu().numpy()
        h_p = np.expm1(np.clip(out["halo_log_pred"].cpu().numpy(), 0.0, 5.0))
        preds.append((q_p, p_p, h_p))
    return preds


def eval_v2_model_raw(
    model: BoardFlowHGv2SchAdapter,
    boards: List[Dict[str, Any]],
    device: torch.device,
    force_drop_sch: bool = False,
    shuffle_sch: bool = False,
) -> List[Dict[str, float]]:
    preds = predict_v2_boards(model, boards, device=device, force_drop_sch=force_drop_sch, shuffle_sch=shuffle_sch)
    return [evaluate_single_placement(bd, qp, pp, hp) for bd, (qp, pp, hp) in zip(boards, preds)]


def eval_preds_with_refiner(
    boards: List[Dict[str, Any]],
    preds: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    steps: int,
    r_T: float,
    r_AD: float,
    w_decoup: float,
) -> List[Dict[str, float]]:
    def _one(item):
        bd, (qp, pp, hp) = item
        qr = analytical_refine_v2(bd, qp, pp, steps=steps, r_T=r_T, r_AD=r_AD, w_decoup=w_decoup)
        return evaluate_single_placement(bd, qr, pp, hp)

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        return list(ex.map(_one, zip(boards, preds)))


# ---------------------------------------------------------------------------
# Experiment 2C: C_2 Symmetry-Aware + Pad-Aligned PoseV2 Training & Honest Eval
# ---------------------------------------------------------------------------

def rotate_board_deterministic(board: Dict[str, Any], k: int) -> Dict[str, Any]:
    """Deterministic exact 90*k deg board rotation for anti-memorization pose testing."""
    if k % 4 == 0:
        return board
    out = dict(board)
    Xv = board["Xv"].clone()
    Xp = board["Xp"].clone()
    b = board["b"].clone()
    lock_mask = board["lock_mask"]
    lk = lock_mask > 0.5

    Y_q = _rot90_xy(board["Y_q"], k)
    Y_pose = _compose_rot90_pose(board["Y_pose"], k)
    q_lock = _rot90_xy(board["q_lock"], k)
    pose_lock = _compose_rot90_pose(board["pose_lock"], k)

    if lk.any():
        Xv[lk, 19:21] = q_lock[lk]
        Xv[lk, 21:23] = _rot90_xy(Xv[lk, 21:23], k)
        Xv[lk, 24:26] = _rot90_xy(Xv[lk, 24:26], k)
    plk = Xp[:, 13] > 0.5
    if plk.any():
        Xp[plk, 14:16] = _rot90_xy(Xp[plk, 14:16], k)
    grid = b[0, :64].view(8, 8)
    b[0, :64] = torch.rot90(grid, k=k, dims=(1, 0)).reshape(64)
    if k in (1, 3):
        b[0, 64], b[0, 65] = b[0, 65].clone(), b[0, 64].clone()

    out.update({"Xv": Xv, "Xp": Xp, "b": b, "q_lock": q_lock, "pose_lock": pose_lock, "Y_q": Y_q, "Y_pose": Y_pose})
    return out


def eval_pose_metrics(
    boards: List[Dict[str, Any]],
    q_preds: List[np.ndarray],
    pose_preds: List[np.ndarray],
) -> Dict[str, Any]:
    """Transparent 4-way pose audit: strict 8-state, C_2 physical-equiv, asymmetric-only (>=3-pin), side-2, real-pad HPWL."""
    strict_l, phys_l, asym_l, side_l, hpwl_l = [], [], [], [], []
    for bd, qp, pp in zip(boards, q_preds, pose_preds):
        mov = bd["lock_mask"].numpy() < 0.5
        if not mov.any():
            continue
        yp = bd["Y_pose"].numpy()
        sym = PadAwarePoseV2Head.compute_sym2pin_mask(bd["Xv"]).numpy()

        exact = (pp == yp)
        c2_eq = exact | (sym & ((pp ^ 2) == yp))
        strict_l.append(float(exact[mov].mean()))
        phys_l.append(float(c2_eq[mov].mean()))
        side_l.append(float(((pp[mov] & 4) == (yp[mov] & 4)).mean()))

        asym_mov = mov & (~sym)
        if asym_mov.any():
            asym_l.append(float(exact[asym_mov].mean()))

        m = evaluate_single_placement(bd, qp, pp)
        hpwl_l.append(m["hpwl_ratio"])

    return {
        "n_boards": len(strict_l),
        "pose_acc_8_strict": round(float(np.mean(strict_l)), 4),
        "pose_acc_phys_c2": round(float(np.mean(phys_l)), 4),
        "pose_acc_asym_strict": round(float(np.mean(asym_l)), 4) if asym_l else 0.0,
        "side_acc_2": round(float(np.mean(side_l)), 4),
        "hpwl_ratio_med": round(float(np.median(hpwl_l)), 4),
    }


def train_pose_v2(
    tag: str,
    base_model: BoardFlowHG,
    train_boards: List[Dict[str, Any]],
    val_boards: List[Dict[str, Any]],
    device: torch.device,
    rot_prob: float = 1.0,  # 1.0 = uniform 4-way rot (strict equivariant); 0.5 = 50% unrotated / 50% rotated mix
    epochs: int = 20,
    batch_size: int = 48,
    lr: float = 2e-3,
    seed: int = 42,
) -> Tuple[PadAwarePoseV2Head, Dict[str, Any]]:
    seed_everything(seed)
    base_model.eval()
    head = PadAwarePoseV2Head(hidden_dim=base_model.hidden_dim).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    rng = random.Random(seed)
    t0 = time.time()

    best_score = -1.0
    best_state = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        head.train()
        order = list(range(len(train_boards)))
        rng.shuffle(order)
        ep_losses = []
        for i in range(0, len(order), batch_size):
            idxs = order[i : i + batch_size]
            bds = []
            for j in idxs:
                bd = train_boards[j]
                if rng.random() < rot_prob:
                    k = rng.randint(0, 3)
                    bd = rotate_board_deterministic(bd, k)
                bds.append(bd)
            batch = collate_macro_batch(bds, device=device)

            with torch.no_grad():
                bo = base_model(
                    Xv=batch["Xv"], Xu=batch["Xu"], Xp=batch["Xp"], b=batch["b"],
                    pad_comp=batch["pad_comp"], pad_net=batch["pad_net"], pad_role=batch["pad_role"],
                    pad_to_nc=batch["pad_to_nc"], nc_comp=batch["nc_comp"], nc_net=batch["nc_net"],
                    nc_to_nm=batch["nc_to_nm"], nm_net=batch["nm_net"], nc_same_mod_cnt=batch["nc_same_mod_cnt"],
                    net_type=batch["net_type"], net_deg_pad=batch["net_deg_pad"],
                    net_deg_comp=batch["net_deg_comp"], net_deg_mod=batch["net_deg_mod"],
                    group=batch["group"], mod_board_id=batch["mod_board_id"], node_board_id=batch["node_board_id"],
                    lock_mask=batch["lock_mask"], q_lock=batch["q_lock"], pose_lock=batch["pose_lock"],
                    force_drop_sch=True, return_diags=False,
                )

            opt.zero_grad(set_to_none=True)
            logits = head(
                h_final=bo["h_node"], Xv=batch["Xv"], q_pred=bo["q_pred"],
                pad_comp=batch["pad_comp"], pad_net=batch["pad_net"], pad_local_q=batch["pad_local_q"],
                net_type=batch["net_type"], net_deg_comp=batch["net_deg_comp"],
                U=batch["Xu"].size(0), lock_mask=batch["lock_mask"], pose_lock=batch["pose_lock"],
            )
            mov = batch["lock_mask"] < 0.5
            # C_2 180-deg symmetry-aware loss + gentle pad-alignment reward
            l_c2 = compute_c2_symmetry_pose_loss(logits, batch["Y_pose"], batch["Xv"], mov, c2_tiebreak_w=0.30)
            # Differentiable pad-to-neighbor alignment bonus (encourage pose minimizing physical pad detour!)
            align8, _ = PadAwarePoseV2Head.compute_pad_alignment_features(
                bo["q_pred"], batch["pad_comp"], batch["pad_net"], batch["pad_local_q"],
                batch["net_type"], batch["net_deg_comp"], batch["Xu"].size(0),
            )
            probs = F.softmax(logits[mov], dim=-1)
            l_align = -(probs * align8[mov]).sum(dim=-1).mean()
            loss = l_c2 + 0.15 * l_align
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            ep_losses.append(float(loss.item()))

        sched.step()
        if ep % 5 == 0 or ep == epochs or epochs <= 5:
            q_v, p_v = infer_pose_v2(base_model, head, val_boards, device)
            vm = eval_pose_metrics(val_boards, q_v, p_v)
            sc = vm["pose_acc_8_strict"] + 0.5 * vm["pose_acc_phys_c2"] + 0.5 * vm["pose_acc_asym_strict"]
            if sc > best_score:
                best_score = sc
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            print(
                f"  [{tag}] ep={ep:02d}/{epochs} loss={np.mean(ep_losses):.4f} "
                f"val_strict={vm['pose_acc_8_strict']:.4f} val_c2={vm['pose_acc_phys_c2']:.4f} "
                f"val_asym={vm['pose_acc_asym_strict']:.4f} best_ep={best_ep} ({time.time()-t0:.1f}s)"
            )

    if best_state is not None:
        head.load_state_dict(best_state)
    return head, {"tag": tag, "rot_prob": rot_prob, "best_ep": best_ep, "train_time_s": round(time.time() - t0, 1)}


@torch.no_grad()
def infer_pose_v2(
    base_model: BoardFlowHG,
    head: Optional[PadAwarePoseV2Head],
    boards: List[Dict[str, Any]],
    device: torch.device,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    base_model.eval()
    if head is not None:
        head.eval()
    qs, ps = [], []
    for bd in boards:
        batch = collate_macro_batch([bd], device=device)
        bo = base_model(
            Xv=batch["Xv"], Xu=batch["Xu"], Xp=batch["Xp"], b=batch["b"],
            pad_comp=batch["pad_comp"], pad_net=batch["pad_net"], pad_role=batch["pad_role"],
            pad_to_nc=batch["pad_to_nc"], nc_comp=batch["nc_comp"], nc_net=batch["nc_net"],
            nc_to_nm=batch["nc_to_nm"], nm_net=batch["nm_net"], nc_same_mod_cnt=batch["nc_same_mod_cnt"],
            net_type=batch["net_type"], net_deg_pad=batch["net_deg_pad"],
            net_deg_comp=batch["net_deg_comp"], net_deg_mod=batch["net_deg_mod"],
            group=batch["group"], mod_board_id=batch["mod_board_id"], node_board_id=batch["node_board_id"],
            lock_mask=batch["lock_mask"], q_lock=batch["q_lock"], pose_lock=batch["pose_lock"],
            force_drop_sch=True, return_diags=False,
        )
        if head is None:
            logits = bo["pose_logits"]
        else:
            logits = head(
                h_final=bo["h_node"], Xv=batch["Xv"], q_pred=bo["q_pred"],
                pad_comp=batch["pad_comp"], pad_net=batch["pad_net"], pad_local_q=batch["pad_local_q"],
                net_type=batch["net_type"], net_deg_comp=batch["net_deg_comp"],
                U=batch["Xu"].size(0), lock_mask=batch["lock_mask"], pose_lock=batch["pose_lock"],
            )
        qs.append(bo["q_pred"].cpu().numpy())
        ps.append(logits.argmax(dim=-1).cpu().numpy())
    return qs, ps


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="BoardFlow-HG v2 Targeted Hypothesis Ablation.")
    parser.add_argument("--bundle", type=str, required=True)
    parser.add_argument("--armA-ckpt", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default=str(V2_DIR / "artifacts"))
    parser.add_argument("--sch-epochs", type=int, default=25)
    parser.add_argument("--pose-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--refine-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    print(f"[v2] Device={device}, GPU={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")

    t0 = time.time()
    bundle = load_bundle(Path(args.bundle))
    max_tr = 45 if args.smoke else 0
    max_ev = 20 if args.smoke else 0
    sch_ep = 2 if args.smoke else args.sch_epochs
    pose_ep = 2 if args.smoke else args.pose_epochs
    bs = 8 if args.smoke else args.batch_size
    ref_steps = 8 if args.smoke else args.refine_steps

    train_boards = unpack_split_to_boards(bundle["train"], max_boards=max_tr)
    val_boards = unpack_split_to_boards(bundle["val"], max_boards=max_ev)
    test_boards = unpack_split_to_boards(bundle["test"], max_boards=max_ev)
    print(f"[v2] Loaded train={len(train_boards)}, val={len(val_boards)}, test={len(test_boards)} in {time.time()-t0:.1f}s")

    armA_ckpt = Path(args.armA_ckpt)
    results: Dict[str, Any] = {
        "config": vars(args),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "exp1_sch_ablation": {},
        "exp2_refiner_ablation": {},
        "exp2c_pose_ablation": {},
        "onnx_export": {},
    }

    # =========================================================================
    # EXPERIMENT 1: Frozen Arm A vs Arm B_v2 (+Sch) vs Arm C_v2 (Shuffled-Sch)
    # =========================================================================
    print("\n================ EXP 1: TWO-STAGE SCHEMATIC CAUSAL ABLATION ================")
    model_B, log_B = train_v2_sch_arm(
        "armB_v2_sch", armA_ckpt, False, train_boards, val_boards, device,
        epochs=sch_ep, batch_size=bs, lr=1.5e-3, seed=args.seed, out_dir=out_dir,
    )
    model_C, log_C = train_v2_sch_arm(
        "armC_v2_shuffled", armA_ckpt, True, train_boards, val_boards, device,
        epochs=sch_ep, batch_size=bs, lr=1.5e-3, seed=args.seed, out_dir=out_dir,
    )

    preds_A = predict_v2_boards(model_B, test_boards, device=device, force_drop_sch=True, shuffle_sch=False)
    preds_B = predict_v2_boards(model_B, test_boards, device=device, force_drop_sch=False, shuffle_sch=False)
    preds_C = predict_v2_boards(model_C, test_boards, device=device, force_drop_sch=False, shuffle_sch=True)

    raw_A = [evaluate_single_placement(bd, qp, pp, hp) for bd, (qp, pp, hp) in zip(test_boards, preds_A)]
    raw_B = [evaluate_single_placement(bd, qp, pp, hp) for bd, (qp, pp, hp) in zip(test_boards, preds_B)]
    raw_C = [evaluate_single_placement(bd, qp, pp, hp) for bd, (qp, pp, hp) in zip(test_boards, preds_C)]

    # Verify exact 0.0 difference on `has_sch == 0` boards between Arm B_v2 and Frozen Arm A!
    nosch_max_q_diff = max(
        (float(np.max(np.abs(preds_A[i][0] - preds_B[i][0]))) for i, bd in enumerate(test_boards) if not bd["meta"]["has_sch"]),
        default=0.0,
    )
    nosch_max_pose_diff = max(
        (int(np.sum(preds_A[i][1] != preds_B[i][1])) for i, bd in enumerate(test_boards) if not bd["meta"]["has_sch"]),
        default=0,
    )

    # Also evaluate equal-budget refined (v2 Refiner: r_T=0.08, w_decoup=1.5) for all 3 arms!
    refv2_A = eval_preds_with_refiner(test_boards, preds_A, steps=ref_steps, r_T=0.08, r_AD=0.15, w_decoup=1.5)
    refv2_B = eval_preds_with_refiner(test_boards, preds_B, steps=ref_steps, r_T=0.08, r_AD=0.15, w_decoup=1.5)
    refv2_C = eval_preds_with_refiner(test_boards, preds_C, steps=ref_steps, r_T=0.08, r_AD=0.15, w_decoup=1.5)

    is_sch = lambda bd: bool(bd["meta"]["has_sch"])
    sch_idx = [i for i, bd in enumerate(test_boards) if bd["meta"]["has_sch"]]
    nosch_idx = [i for i, bd in enumerate(test_boards) if not bd["meta"]["has_sch"]]

    exp1_ci = {}
    for metric in ("coord_mae_norm", "coord_mae_mm", "hpwl_ratio", "pose_acc_8", "decoup_p95_mm", "overlap_comp_rate"):
        exp1_ci[f"raw_B_vs_A_sch_{metric}"] = paired_repo_bootstrap_ci(test_boards, raw_A, raw_B, metric, filter_fn=is_sch)
        exp1_ci[f"raw_B_vs_C_sch_{metric}"] = paired_repo_bootstrap_ci(test_boards, raw_C, raw_B, metric, filter_fn=is_sch)
        exp1_ci[f"refv2_B_vs_A_sch_{metric}"] = paired_repo_bootstrap_ci(test_boards, refv2_A, refv2_B, metric, filter_fn=is_sch)
        exp1_ci[f"refv2_B_vs_C_sch_{metric}"] = paired_repo_bootstrap_ci(test_boards, refv2_C, refv2_B, metric, filter_fn=is_sch)

    results["exp1_sch_ablation"] = {
        "train_logs": {"armB_v2": log_B, "armC_v2": log_C},
        "nosch_exact_equiv": {"max_q_diff": nosch_max_q_diff, "pose_mismatches": nosch_max_pose_diff, "n_nosch": len(nosch_idx)},
        "test_all": {
            "armA_raw": summarize_metrics(raw_A), "armB_v2_raw": summarize_metrics(raw_B), "armC_v2_raw": summarize_metrics(raw_C),
            "armA_refv2": summarize_metrics(refv2_A), "armB_v2_refv2": summarize_metrics(refv2_B), "armC_v2_refv2": summarize_metrics(refv2_C),
        },
        "test_has_sch": {
            "armA_raw": summarize_metrics([raw_A[i] for i in sch_idx]),
            "armB_v2_raw": summarize_metrics([raw_B[i] for i in sch_idx]),
            "armC_v2_raw": summarize_metrics([raw_C[i] for i in sch_idx]),
            "armA_refv2": summarize_metrics([refv2_A[i] for i in sch_idx]),
            "armB_v2_refv2": summarize_metrics([refv2_B[i] for i in sch_idx]),
            "armC_v2_refv2": summarize_metrics([refv2_C[i] for i in sch_idx]),
        },
        "bootstrap_ci_sch_subset": exp1_ci,
    }

    print(f"\n[EXP 1 SUMMARY on has_sch=1 (n={len(sch_idx)})]")
    for k in ("raw_B_vs_A_sch_coord_mae_norm", "raw_B_vs_C_sch_coord_mae_norm", "raw_B_vs_A_sch_hpwl_ratio", "raw_B_vs_C_sch_hpwl_ratio", "refv2_B_vs_A_sch_coord_mae_norm", "refv2_B_vs_C_sch_coord_mae_norm", "refv2_B_vs_A_sch_hpwl_ratio", "refv2_B_vs_C_sch_hpwl_ratio"):
        c = exp1_ci[k]
        print(f"  {k:40s}: mean={c['mean_delta']:+.5f} CI95=[{c['ci95_lo']:+.5f}, {c['ci95_hi']:+.5f}]")
    print(f"  has_sch=0 exact equiv: max_q_diff={nosch_max_q_diff:.2e}, pose_mismatches={nosch_max_pose_diff}")

    # =========================================================================
    # EXPERIMENT 2A & 2B: Refiner 3-Piece Ablation (r_T=0.20->0.08 & Decoup Spring)
    # =========================================================================
    print("\n================ EXP 2A/2B: REFINER THERMAL & DECOUP SPRING ABLATION ================")
    ref_configs = [
        ("ref0_nomp_nodecoup", 0.00, 0.00, 0.0),
        ("ref1_v1_rT020_nodecoup", 0.20, 0.20, 0.0),
        ("ref2_rT008_nodecoup", 0.08, 0.15, 0.0),
        ("ref3_nomp_decoup15", 0.00, 0.00, 1.5),
        ("ref4_v2_rT008_decoup15", 0.08, 0.15, 1.5),
        ("ref5_v2_rT008_decoup30", 0.08, 0.15, 3.0),
    ]
    ref_rows_A: Dict[str, List[Dict[str, float]]] = {}
    for rname, rt, rad, wd in ref_configs:
        rows = refv2_A if (rt == 0.08 and rad == 0.15 and wd == 1.5) else eval_preds_with_refiner(
            test_boards, preds_A, steps=ref_steps, r_T=rt, r_AD=rad, w_decoup=wd
        )
        ref_rows_A[rname] = rows
        sm = summarize_metrics(rows)
        print(
            f"  [ArmA + {rname:24s}] hpwl_med={sm['hpwl_ratio']['median']:.4f} "
            f"decoup_p95_med={sm['decoup_p95_mm']['median']:.2f}mm T_med={sm['thermal_peak']['median']:.2f} "
            f"ad_viol={sm['ad_viol_rate']['mean']:.4f} ov={sm['overlap_comp_rate']['mean']:.4f} "
            f"oob={sm['oob_rate']['mean']:.4f} lk={sm['lock_drift_mm']['p95']:.1f}"
        )

    # Also test Det Baseline + ref4_v2 for apple-to-apple comparison!
    det_preds = [(deterministic_initial_placement(bd)[0], deterministic_initial_placement(bd)[1], None) for bd in test_boards]
    det_refv2 = eval_preds_with_refiner(test_boards, det_preds, steps=ref_steps, r_T=0.08, r_AD=0.15, w_decoup=1.5)
    gt_rows = [evaluate_single_placement(bd, bd["Y_q"].numpy(), bd["Y_pose"].numpy()) for bd in test_boards]

    ref_ci = {
        "rT008_vs_v1_rT020_hpwl": paired_repo_bootstrap_ci(test_boards, ref_rows_A["ref1_v1_rT020_nodecoup"], ref_rows_A["ref2_rT008_nodecoup"], "hpwl_ratio"),
        "rT008_vs_nomp_thermal": paired_repo_bootstrap_ci(test_boards, ref_rows_A["ref0_nomp_nodecoup"], ref_rows_A["ref2_rT008_nodecoup"], "thermal_peak"),
        "v2_full_vs_v1_decoup_p95": paired_repo_bootstrap_ci(test_boards, ref_rows_A["ref1_v1_rT020_nodecoup"], ref_rows_A["ref4_v2_rT008_decoup15"], "decoup_p95_mm"),
        "v2_full_vs_v1_hpwl": paired_repo_bootstrap_ci(test_boards, ref_rows_A["ref1_v1_rT020_nodecoup"], ref_rows_A["ref4_v2_rT008_decoup15"], "hpwl_ratio"),
        "v2_decoup30_vs_v1_decoup_p95": paired_repo_bootstrap_ci(test_boards, ref_rows_A["ref1_v1_rT020_nodecoup"], ref_rows_A["ref5_v2_rT008_decoup30"], "decoup_p95_mm"),
        "armA_refv2_vs_det_refv2_hpwl": paired_repo_bootstrap_ci(test_boards, det_refv2, ref_rows_A["ref4_v2_rT008_decoup15"], "hpwl_ratio"),
        "armA_refv2_vs_det_refv2_decoup": paired_repo_bootstrap_ci(test_boards, det_refv2, ref_rows_A["ref4_v2_rT008_decoup15"], "decoup_p95_mm"),
    }
    results["exp2_refiner_ablation"] = {
        "armA_configs": {k: summarize_metrics(v) for k, v in ref_rows_A.items()},
        "det_refv2": summarize_metrics(det_refv2),
        "human_gt": summarize_metrics(gt_rows),
        "bootstrap_ci": ref_ci,
    }

    # =========================================================================
    # EXPERIMENT 2C: C_2 Symmetry-Aware + Pad-Aligned PoseV2 (Original & Rotated Test!)
    # =========================================================================
    print("\n================ EXP 2C: C2-AWARE + PAD-ALIGNED POSE V2 ================")
    base_a = load_frozen_armA(armA_ckpt, device=device)
    pose_eq, log_peq = train_pose_v2("poseV2_eq_rot100", base_a, train_boards, val_boards, device, rot_prob=1.0, epochs=pose_ep, batch_size=bs, seed=args.seed)
    pose_mix, log_pmix = train_pose_v2("poseV2_priormix_rot50", base_a, train_boards, val_boards, device, rot_prob=0.5, epochs=pose_ep, batch_size=bs, seed=args.seed)
    pose_norot, log_pnorot = train_pose_v2("poseV2_canonical_rot0", base_a, train_boards, val_boards, device, rot_prob=0.0, epochs=pose_ep, batch_size=bs, seed=args.seed)

    # Create deterministic 90-deg rotated copy of Held-Out Test (k = (i % 3) + 1 in {1,2,3}) for anti-memorization audit!
    test_boards_rot = [rotate_board_deterministic(bd, k=(i % 3) + 1) for i, bd in enumerate(test_boards)]

    pose_eval: Dict[str, Any] = {}
    for split_lbl, eval_bds in (("orig_test", test_boards), ("rot90_test", test_boards_rot)):
        q_a, p_a_v1 = infer_pose_v2(base_a, None, eval_bds, device)
        # Constant 0-deg baseline (preserving locked poses!)
        p_const0 = [np.where(bd["lock_mask"].numpy() > 0.5, bd["pose_lock"].numpy(), 0) for bd in eval_bds]
        _, p_eq = infer_pose_v2(base_a, pose_eq, eval_bds, device)
        _, p_mix = infer_pose_v2(base_a, pose_mix, eval_bds, device)
        _, p_nr = infer_pose_v2(base_a, pose_norot, eval_bds, device)

        pose_eval[split_lbl] = {
            "const0_baseline": eval_pose_metrics(eval_bds, q_a, p_const0),
            "armA_v1_pose": eval_pose_metrics(eval_bds, q_a, p_a_v1),
            "poseV2_eq_rot100": eval_pose_metrics(eval_bds, q_a, p_eq),
            "poseV2_priormix_rot50": eval_pose_metrics(eval_bds, q_a, p_mix),
            "poseV2_canonical_rot0": eval_pose_metrics(eval_bds, q_a, p_nr),
        }
        print(f"  --- Pose Eval on {split_lbl} (n={len(eval_bds)}) ---")
        for mname, mv in pose_eval[split_lbl].items():
            print(
                f"    {mname:24s} strict8={mv['pose_acc_8_strict']:.4f} c2_phys={mv['pose_acc_phys_c2']:.4f} "
                f"asym8={mv['pose_acc_asym_strict']:.4f} side2={mv['side_acc_2']:.4f} hpwl_med={mv['hpwl_ratio_med']:.4f}"
            )

    results["exp2c_pose_ablation"] = {
        "train_logs": [log_peq, log_pmix, log_pnorot],
        "eval": pose_eval,
    }
    torch.save(pose_mix.state_dict(), out_dir / "poseV2_priormix.pt")
    torch.save(pose_eq.state_dict(), out_dir / "poseV2_eq.pt")

    # =========================================================================
    # CONDITIONAL ONNX EXPORT (ONLY IF Arm B_v2 STATISTICALLY BEATS Arm A AND Arm C_v2!)
    # =========================================================================
    ci_ba_mae = exp1_ci["raw_B_vs_A_sch_coord_mae_norm"]
    ci_bc_mae = exp1_ci["raw_B_vs_C_sch_coord_mae_norm"]
    ci_ba_ref = exp1_ci["refv2_B_vs_A_sch_coord_mae_norm"]
    ci_bc_ref = exp1_ci["refv2_B_vs_C_sch_coord_mae_norm"]
    wins_raw = (ci_ba_mae["ci95_hi"] < 0.0) and (ci_bc_mae["ci95_hi"] < 0.0)
    wins_ref = (ci_ba_ref["ci95_hi"] < 0.0) and (ci_bc_ref["ci95_hi"] < 0.0)
    sch_go = (wins_raw or wins_ref) and (nosch_max_q_diff < 1e-6) and (nosch_max_pose_diff == 0)

    results["onnx_export"]["sch_v2_go_decision"] = bool(sch_go)
    results["onnx_export"]["wins_raw_ci95"] = bool(wins_raw)
    results["onnx_export"]["wins_ref_ci95"] = bool(wins_ref)

    if sch_go:
        import onnx
        import onnxruntime as ort

        print("\n[ONNX] Arm B_v2 PASSED strict causal gate (beats Arm A AND Arm C_v2 with 95% CI)! Exporting Opset-17 ONNX...")
        sample_bd = next((bd for bd in test_boards if bd["meta"]["has_sch"] and bd["sch_edge_index"].size(1) > 0), test_boards[0])
        sample_cpu = collate_macro_batch([sample_bd], device=torch.device("cpu"))
        m_cpu = model_B.to("cpu").eval()
        onnx_path = out_dir / "boardflow_hg_v2_sch.onnx"
        export_v2_sch_onnx(m_cpu, sample_cpu, str(onnx_path))
        om = onnx.load(str(onnx_path))
        onnx.checker.check_model(om)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_names = [i.name for i in sess.get_inputs()]

        max_err = 0.0
        max_lk = 0.0
        n_chk = min(15, len(test_boards))
        for bd in test_boards[:n_chk]:
            c = collate_macro_batch([bd], device=torch.device("cpu"))
            with torch.no_grad():
                pt_o = m_cpu(
                    Xv=c["Xv"], Xu=c["Xu"], Xp=c["Xp"], b=c["b"],
                    pad_comp=c["pad_comp"], pad_net=c["pad_net"], pad_role=c["pad_role"],
                    pad_to_nc=c["pad_to_nc"], nc_comp=c["nc_comp"], nc_net=c["nc_net"],
                    nc_to_nm=c["nc_to_nm"], nm_net=c["nm_net"], nc_same_mod_cnt=c["nc_same_mod_cnt"],
                    net_type=c["net_type"], net_deg_pad=c["net_deg_pad"],
                    net_deg_comp=c["net_deg_comp"], net_deg_mod=c["net_deg_mod"],
                    group=c["group"], mod_board_id=c["mod_board_id"], node_board_id=c["node_board_id"],
                    lock_mask=c["lock_mask"], q_lock=c["q_lock"], pose_lock=c["pose_lock"],
                    Xs=c["Xs"], sch_valid=c["sch_valid"], sch_q=c["sch_q"],
                    sch_edge_index=c["sch_edge_index"], sch_edge_attr=c["sch_edge_attr"], has_sch=c["has_sch"],
                )
            oq, op, oh = sess.run(None, {k: c[k].numpy() for k in in_names})
            max_err = max(
                max_err,
                float(np.max(np.abs(pt_o["q_pred"].numpy() - oq))),
                float(np.max(np.abs(pt_o["pose_logits"].numpy() - op))),
                float(np.max(np.abs(pt_o["halo_log_pred"].numpy() - oh))),
            )
            lk = c["lock_mask"].numpy() > 0.5
            if lk.any():
                max_lk = max(max_lk, float(np.max(np.abs(oq[lk] - c["q_lock"].numpy()[lk]))))

        results["onnx_export"]["boardflow_hg_v2_sch.onnx"] = {
            "opset": om.opset_import[0].version,
            "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
            "checked_boards": n_chk,
            "max_fp32_err": max_err,
            "max_lock_drift": max_lk,
        }
        print(f"[ONNX] Verified boardflow_hg_v2_sch.onnx: opset=17, size={results['onnx_export']['boardflow_hg_v2_sch.onnx']['size_mb']}MB, max_fp32_err={max_err:.2e}, lock_drift={max_lk:.1f}")
    else:
        print("\n[ONNX] Arm B_v2 did NOT pass strict causal gate (must beat BOTH Arm A and Arm C_v2 with 95% CI). Skipping v2 ONNX export per honest NO-GO rule!")

    results["total_wall_sec"] = round(time.time() - t0, 1)
    res_p = out_dir / "v2_ablation_results.json"
    res_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[v2 DONE] Saved {res_p} in {results['total_wall_sec']}s!")


if __name__ == "__main__":
    main()
