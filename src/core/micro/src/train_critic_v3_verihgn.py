"""V3.6 Unified Critic Trainer for Ablations A1 (`Critic v2.7-ListCal`), A2 (`Critic v3-VeriHGN`), and A3-R4 (`Critic v3-R4`).

Implements `deep3_critic_verihgn_beat_human_kitty.md` §3.5 verbatim:
  1. Board-Group Mini-Batch (`B_fx=8 x K=8 = 64` unique-pose graphs) + 50/50 Copper-Variance Stratified Sampling.
  2. Lexicographic Copper-First Utility:
       u(c) = 4.0*feas300 + 3.0*(c_res/n_tot) - 0.12*log1p(vias) - 0.015*(wire/mean_wire)
  3. Composite Loss:
       0.45*ListNet(tau=0.10) + 0.35*PL-Top2 + 0.50*CuFirst-LambdaPair + 0.25*HardCuMargin
       + 0.45*AuxBal(3.5*cu + 0.45*via) + CalReg(2e-3*s^2 + 0.05*ReLU(0.40 - std(s))) + Synth + DetachedPref
  4. Weight EMA (decay=0.985), separate backbone/pref grad clipping, S5 fixed 90-deg C4 augmentation.
  5. 248-board Same-Generator Validation Pool (`r3_val + r2_val[v3_ctmc] + r2_val[v3_5d] [+ r4_val]`):
       hard gates (`ECE_same_gen <= 0.040`, `macro_node_auc >= 0.86`) + exact `S_val` objective
       + Same-Generator Joint Temperature Calibration `min_T [NLL(T) + 2.0 * ECE_10(T)]`.
  6. Strict pre-replace Opset-17 ONNX gate (`0` unsafe ops, `<= 6.0 MB`, 200 cands FP32 diff `< 2e-5`).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

LAB_ROOT = Path(__file__).resolve().parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from src.critic_dataset import apply_degradation_modes, build_fixed_critic_eval_set, find_applicable_defects
from src.layout_tensors import (
    COND_DIM,
    NUM_RELATIONS_GEN,
    apply_c4_rotation,
    assemble_full_pose,
    build_cond_and_adj,
)
from src.model_critic_v25 import PCBLayoutCriticV25
from src.model_critic_v3_verihgn import PCBLayoutCriticV3
from src.train_critic_v2 import (
    PURE_RUST_SAFE_OPS,
    _compute_ece10,
    cand_phys_rank_key,
    collate_pref_pair_batch,
    collate_synth_batch,
)
from src.train_critic_v25_dagger import evaluate_v25_synthetic


def _normalize_cand(c: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(c)
    tot = max(1, int(out.get("total_conns", 1)))
    res = int(out.get("resolved_conns", round(float(out.get("resolved_ratio", out.get("copper_ratio", 0.0))) * tot)))
    rr = float(out.get("resolved_ratio", out.get("copper_ratio", res / tot)))
    out["total_conns"] = tot
    out["resolved_conns"] = res
    out["resolved_ratio"] = rr
    out["zero_collision_300um"] = bool(out.get("zero_collision_300um", True))
    out["zero_collision_0mm"] = bool(out.get("zero_collision_0mm", out["zero_collision_300um"]))
    out["strict_feasible_300um"] = bool(out.get("strict_feasible_300um", out["zero_collision_300um"]))
    out["num_vias"] = int(out.get("num_vias", 0))
    out["wirelength_mm"] = float(out.get("wirelength_mm", 30.0))
    out["proj_disp_mm"] = float(out.get("proj_disp_mm", 0.0))
    return out


def _extract_step_num(src: str) -> Optional[int]:
    m = re.search(r"_s(\d+)_", str(src))
    return int(m.group(1)) if m else None


def prepare_board_groups(
    routed_list: List[Dict[str, Any]],
    source_tag: str,
    pool_prefix: Optional[str] = None,
    max_step_filter: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Deduplicate poses per fixture and build clean board groups with precomputed copper-variance flags."""
    groups: List[Dict[str, Any]] = []
    for entry in routed_list:
        cands_raw = [_normalize_cand(c) for c in entry.get("candidates", [])]
        if pool_prefix is not None:
            cands_raw = [c for c in cands_raw if str(c.get("source", "")).startswith(pool_prefix)]
        if max_step_filter is not None:
            # Keep candidates from step <= max_step_filter + top 2 best candidates from later steps (mixed near-best)
            early = []
            late = []
            for c in cands_raw:
                st = _extract_step_num(c.get("source", ""))
                if st is None or st <= max_step_filter:
                    early.append(c)
                else:
                    late.append(c)
            if early:
                late.sort(key=cand_phys_rank_key, reverse=True)
                cands_raw = early + late[:2]
        # Deduplicate exact poses keeping highest physical rank representative
        by_pose: Dict[bytes, Dict[str, Any]] = {}
        for c in cands_raw:
            key = np.ascontiguousarray(c["y_mov"], dtype=np.float32).tobytes()
            if key not in by_pose or cand_phys_rank_key(c) > cand_phys_rank_key(by_pose[key]):
                by_pose[key] = c
        uniq = list(by_pose.values())
        if len(uniq) < 2:
            continue
        cus = [c["resolved_conns"] for c in uniq]
        feas_vals = [1 if c["strict_feasible_300um"] else 0 for c in uniq]
        has_cu_var = (max(cus) > min(cus)) or (max(feas_vals) > min(feas_vals))
        groups.append(
            {
                "fixture_id": str(entry.get("fixture_id", "")),
                "source_tag": source_tag,
                "sample": entry["sample"],
                "candidates": uniq,
                "has_cu_var": has_cu_var,
            }
        )
    return groups


def compute_board_utilities(cands: List[Dict[str, Any]]) -> np.ndarray:
    """Exact §3.5 eq. (274) lexicographic copper-first utility u(c)."""
    mean_wire = max(1.0, float(np.mean([c["wirelength_mm"] for c in cands])))
    u = np.zeros(len(cands), dtype=np.float32)
    for k, c in enumerate(cands):
        feas = 1.0 if c["strict_feasible_300um"] else 0.0
        cu_r = float(c["resolved_conns"]) / max(1, int(c["total_conns"]))
        vias = float(max(0, int(c["num_vias"])))
        wire = float(c["wirelength_mm"])
        u[k] = 4.0 * feas + 3.0 * cu_r - 0.12 * math.log1p(vias) - 0.015 * (wire / mean_wire)
    return u


def _sample_k_from_group(cands: List[Dict[str, Any]], k_max: int, rng: np.random.Generator) -> List[Dict[str, Any]]:
    """Select up to k_max unique candidates preserving copper extremes + top physical winners."""
    if len(cands) <= k_max:
        idx = rng.permutation(len(cands))
        return [cands[int(i)] for i in idx]
    ranked = sorted(range(len(cands)), key=lambda i: cand_phys_rank_key(cands[i]), reverse=True)
    # Always keep top-2 winners and worst copper/feas candidate so group retains full ranking signal
    chosen = {ranked[0], ranked[1], ranked[-1]}
    # Also ensure at least one low-via lower-copper adversarial candidate if present!
    best_cu = cands[ranked[0]]["resolved_conns"]
    best_vias = cands[ranked[0]]["num_vias"]
    adv_cands = [i for i in ranked if cands[i]["resolved_conns"] < best_cu and cands[i]["num_vias"] < best_vias]
    if adv_cands:
        chosen.add(adv_cands[0])
    rem = [i for i in range(len(cands)) if i not in chosen]
    need = k_max - len(chosen)
    if need > 0 and rem:
        picked = rng.choice(rem, size=min(need, len(rem)), replace=False)
        chosen.update(int(x) for x in picked)
    out = [cands[i] for i in chosen]
    rng.shuffle(out)
    return out


def collate_board_group_batch(
    board_groups: List[Dict[str, Any]],
    k_group: int,
    rng: np.random.Generator,
    augment_c4: bool = True,
    pose_jitter: float = 0.004,
) -> Dict[str, Any]:
    """Collate B_fx boards x K_group candidates -> flat [B_fx * K_group, N_max, ...] tensors + group metadata."""
    b_fx = len(board_groups)
    picked_lists: List[List[Dict[str, Any]]] = []
    samps_rot: List[Dict[str, Any]] = []
    rot_ks: List[int] = []

    for bg in board_groups:
        rk = int(rng.integers(0, 4)) if augment_c4 else 0
        s_rot = apply_c4_rotation(bg["sample"], rk) if rk != 0 else bg["sample"]
        samps_rot.append(s_rot)
        rot_ks.append(rk)
        picked_lists.append(_sample_k_from_group(bg["candidates"], k_group, rng))

    n_max = max(int(s["n_total"]) for s in samps_rot)
    flat_n = b_fx * k_group
    cond = np.zeros((flat_n, n_max, COND_DIM), dtype=np.float32)
    adj = np.zeros((flat_n, NUM_RELATIONS_GEN, n_max, n_max), dtype=np.float32)
    pose = np.zeros((flat_n, n_max, 5), dtype=np.float32)
    nm = np.zeros((flat_n, n_max), dtype=np.float32)
    mm = np.zeros((flat_n, n_max), dtype=np.float32)

    cand_mask = np.zeros((b_fx, k_group), dtype=np.float32)
    util = np.zeros((b_fx, k_group), dtype=np.float32)
    aux_tgt = np.zeros((b_fx, k_group, 2), dtype=np.float32)
    feas_arr = np.zeros((b_fx, k_group), dtype=np.int32)
    cu_arr = np.zeros((b_fx, k_group), dtype=np.int32)
    via_arr = np.zeros((b_fx, k_group), dtype=np.int32)
    rank_keys_per_board: List[List[Tuple]] = []

    for bi, (s_rot, rk, cands) in enumerate(zip(samps_rot, rot_ks, picked_lists)):
        c_mat, a_mat = build_cond_and_adj(s_rot)
        nt, n_mov = int(s_rot["n_total"]), int(s_rot["n_mov"])
        u_vec = compute_board_utilities(cands)
        rks: List[Tuple] = []
        for ki, cand in enumerate(cands):
            row = bi * k_group + ki
            y_mov = np.asarray(cand["y_mov"], dtype=np.float32).copy()
            if rk != 0:
                from src.layout_tensors import _d4_transform_2d
                y_mov[:, 0:2] = _d4_transform_2d(y_mov[:, 0:2], rk, False)
                y_mov[:, 2:4] = _d4_transform_2d(y_mov[:, 2:4], rk, False)
            if pose_jitter > 0.0:
                y_mov[:, 0:2] = y_mov[:, 0:2] + rng.normal(0.0, pose_jitter, size=(n_mov, 2)).astype(np.float32)
            p_full = assemble_full_pose(s_rot, y_mov)
            cond[row, :nt] = c_mat
            adj[row, :, :nt, :nt] = a_mat
            pose[row, :nt] = p_full
            nm[row, :nt] = 1.0
            mm[row, 1 : 1 + n_mov] = 1.0

            cand_mask[bi, ki] = 1.0
            util[bi, ki] = u_vec[ki]
            aux_tgt[bi, ki, 0] = float(cand["resolved_ratio"])
            aux_tgt[bi, ki, 1] = math.log1p(max(0, int(cand["num_vias"])))
            feas_arr[bi, ki] = 1 if cand["strict_feasible_300um"] else 0
            cu_arr[bi, ki] = int(cand["resolved_conns"])
            via_arr[bi, ki] = int(cand["num_vias"])
            rks.append(cand_phys_rank_key(cand))
        # Pad remaining slots with dummy valid graph copy (masked out by cand_mask=0)
        for ki in range(len(cands), k_group):
            row = bi * k_group + ki
            cond[row, :nt] = c_mat
            adj[row, :, :nt, :nt] = a_mat
            pose[row, :nt] = s_rot["fixed_pose"]
            nm[row, :nt] = 1.0
            mm[row, 1 : 1 + n_mov] = 1.0
        rank_keys_per_board.append(rks)

    return {
        "cond": torch.from_numpy(cond),
        "adj": torch.from_numpy(adj),
        "pose": torch.from_numpy(pose),
        "node_mask": torch.from_numpy(nm),
        "mov_mask": torch.from_numpy(mm),
        "cand_mask": torch.from_numpy(cand_mask),
        "util": torch.from_numpy(util),
        "aux_tgt": torch.from_numpy(aux_tgt),
        "feas": feas_arr,
        "cu": cu_arr,
        "vias": via_arr,
        "rank_keys": rank_keys_per_board,
        "b_fx": b_fx,
        "k_group": k_group,
    }


def compute_v3_listwise_composite_loss(
    scores_flat: torch.Tensor,
    aux_flat: torch.Tensor,
    batch: Dict[str, Any],
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact §3.5 composite Listwise + PL-Top2 + CuFirst-LambdaPair + HardCuMargin + AuxBal + CalReg loss."""
    b_fx = int(batch["b_fx"])
    k_g = int(batch["k_group"])
    s_mat = scores_flat.reshape(b_fx, k_g)              # [B_fx, K]
    aux_mat = aux_flat.reshape(b_fx, k_g, 2)            # [B_fx, K, 2]
    cm = batch["cand_mask"].to(device)                  # [B_fx, K]
    u_mat = batch["util"].to(device)                    # [B_fx, K]
    aux_tgt = batch["aux_tgt"].to(device)               # [B_fx, K, 2]

    neg_inf_mask = (1.0 - cm) * (-1e9)

    # 1. ListNet CE (tau_u = 0.10)
    q = torch.softmax((u_mat / 0.10) + neg_inf_mask, dim=-1)
    log_p = F.log_softmax(s_mat + neg_inf_mask, dim=-1)
    loss_listnet = -(q * log_p * cm).sum(dim=-1).mean()

    # 2. Plackett-Luce Top-2 NLL + 3. CuFirst-LambdaPair + 4. HardCuMargin (per board in group)
    pl_losses: List[torch.Tensor] = []
    pair_loss_num = torch.zeros((), device=device)
    pair_loss_den = torch.zeros((), device=device)
    margin_terms: List[torch.Tensor] = []
    cal_std_terms: List[torch.Tensor] = []

    feas_np = batch["feas"]
    cu_np = batch["cu"]
    via_np = batch["vias"]
    u_np = batch["util"].numpy()
    s_det_np = s_mat.detach().cpu().numpy()

    for bi in range(b_fx):
        rks = batch["rank_keys"][bi]
        kv = len(rks)
        if kv < 2:
            continue
        sb = s_mat[bi, :kv]
        # CalReg anti-collapse std floor per board (VeriHGN §3.5)
        cal_std_terms.append(torch.relu(0.40 - sb.std(unbiased=False)))

        # Sort by exact physical rank key
        ord_true = sorted(range(kv), key=lambda idx: rks[idx], reverse=True)
        top1_rk = rks[ord_true[0]]
        top1_idxs = [i for i in ord_true if rks[i] == top1_rk]

        # PL Top-1 (equal-weight average over ties) + PL Top-2
        lp1 = F.log_softmax(sb, dim=0)
        l_p1 = -torch.stack([lp1[i] for i in top1_idxs]).mean()
        # Choose second-best after removing representative k1 = ord_true[0]
        k1 = ord_true[0]
        rem_idxs = [i for i in ord_true if i != k1]
        sb_rem = sb[rem_idxs]
        lp2 = F.log_softmax(sb_rem, dim=0)
        rk2 = rks[rem_idxs[0]]
        top2_local = [loc for loc, orig_i in enumerate(rem_idxs) if rks[orig_i] == rk2]
        l_p2 = -torch.stack([lp2[loc] for loc in top2_local]).mean()
        pl_losses.append(l_p1 + 0.5 * l_p2)

        # Predicted rank positions (1-based) for |Delta_NDCG|
        ord_pred = np.argsort(-s_det_np[bi, :kv])
        pred_pos = np.empty(kv, dtype=np.int32)
        for p_idx, orig_i in enumerate(ord_pred):
            pred_pos[orig_i] = p_idx + 1
        # Gain from utility rescaled into [0, 4]
        u_b = u_np[bi, :kv]
        u_min, u_max = float(u_b.min()), float(u_b.max())
        rel = np.clip((u_b - u_min) / max(1e-4, u_max - u_min) * 4.0, 0.0, 4.0)
        gains = np.power(2.0, rel) - 1.0
        # Ideal DCG
        idcg = sum(gains[orig_i] / math.log2(pos + 2) for pos, orig_i in enumerate(ord_true))
        idcg = max(1e-4, float(idcg))

        for a in range(kv):
            for b in range(kv):
                if a == b or rks[a] <= rks[b]:
                    continue
                d_feas = int(feas_np[bi, a]) - int(feas_np[bi, b])
                d_cu = int(cu_np[bi, a]) - int(cu_np[bi, b])
                d_via = int(via_np[bi, b]) - int(via_np[bi, a])  # positive when winner a has fewer vias
                # |Delta_NDCG_ab|
                d_ndcg = abs((gains[a] - gains[b]) * (1.0 / math.log2(pred_pos[a] + 1) - 1.0 / math.log2(pred_pos[b] + 1))) / idcg
                w_base = max(0.05, float(d_ndcg))
                w_mult = (
                    1.0
                    + (4.5 if d_feas > 0 else 0.0)
                    + (4.0 * min(3, d_cu) if d_cu > 0 else 0.0)
                    + (0.45 * min(4, max(0, d_via)) if (d_cu == 0 and d_feas == 0) else 0.0)
                )
                w_ij = w_base * w_mult
                # ZERO smoothing on copper or feasibility winners; 0.03 only on pure wire ties!
                y_tgt = 1.0 if (d_feas > 0 or d_cu > 0 or d_via > 0) else 0.97
                diff_s = sb[a] - sb[b]
                bce_ab = F.binary_cross_entropy_with_logits(diff_s, torch.tensor(y_tgt, device=device))
                pair_loss_num = pair_loss_num + w_ij * bce_ab
                pair_loss_den = pair_loss_den + w_ij

                # Hard adversarial counterexample: winner has MORE copper but MORE vias (feas_a >= feas_b, cu_a > cu_b, via_a > via_b)!
                if d_feas >= 0 and d_cu > 0 and int(via_np[bi, a]) > int(via_np[bi, b]):
                    margin_terms.append(torch.relu(0.60 - diff_s))

    loss_pl = torch.stack(pl_losses).mean() if pl_losses else torch.zeros((), device=device)
    loss_pair = pair_loss_num / (pair_loss_den + 1e-6)
    loss_margin = torch.stack(margin_terms).mean() if margin_terms else torch.zeros((), device=device)

    # 5. Scale-rebalanced phys_aux (3.5 * copper + 0.45 * log1p(vias))
    l_aux_cu = (F.smooth_l1_loss(aux_mat[..., 0], aux_tgt[..., 0], beta=0.03, reduction="none") * cm).sum() / (cm.sum() + 1e-6)
    l_aux_via = (F.smooth_l1_loss(aux_mat[..., 1], aux_tgt[..., 1], beta=0.15, reduction="none") * cm).sum() / (cm.sum() + 1e-6)
    loss_aux = 3.5 * l_aux_cu + 0.45 * l_aux_via

    # 6. CalReg: logit L2 + anti-collapse std floor
    l_logit_l2 = ((s_mat * s_mat) * cm).sum() / (cm.sum() + 1e-6)
    l_std_floor = torch.stack(cal_std_terms).mean() if cal_std_terms else torch.zeros((), device=device)
    loss_cal = 2e-3 * l_logit_l2 + 0.05 * l_std_floor

    total = (
        0.45 * loss_listnet
        + 0.35 * loss_pl
        + 0.50 * loss_pair
        + 0.25 * loss_margin
        + 0.45 * loss_aux
        + loss_cal
    )
    return total, {
        "listnet": float(loss_listnet.item()),
        "pl_top2": float(loss_pl.item()),
        "pair": float(loss_pair.item()),
        "hard_margin": float(loss_margin.item()),
        "aux": float(loss_aux.item()),
        "cal": float(loss_cal.item()),
    }


@torch.no_grad()
def evaluate_same_gen_val_pool(
    model: nn.Module,
    val_groups: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate strictly within-generator metrics on 248-board `val_same_gen` pool (§3.5 eq. 296–302)."""
    model.eval()
    pair_diffs: List[float] = []
    pair_labels: List[float] = []
    top1_cu_regrets: List[float] = []
    top2_cu_regrets: List[float] = []
    top2_via_regrets: List[float] = []
    top1_hits = 0
    top2_hits = 0
    spearmans: List[float] = []

    for bg in val_groups:
        s = bg["sample"]
        cands = bg["candidates"]
        if len(cands) < 2:
            continue
        c_mat, a_mat = build_cond_and_adj(s)
        k_n = len(cands)
        nt = int(s["n_total"])
        c_b = torch.from_numpy(np.broadcast_to(c_mat[None], (k_n, nt, COND_DIM)).copy()).to(device)
        a_b = torch.from_numpy(np.broadcast_to(a_mat[None], (k_n, NUM_RELATIONS_GEN, nt, nt)).copy()).to(device)
        p_b = torch.from_numpy(np.stack([assemble_full_pose(s, c["y_mov"]) for c in cands], axis=0)).to(device)
        nm_b = torch.ones((k_n, nt), device=device)
        scores, _, _, _ = model.forward_batch(c_b, p_b, a_b, node_mask=nm_b, detach_pref=True)
        sc = scores.squeeze(-1).cpu().numpy()

        rks = [cand_phys_rank_key(c) for c in cands]
        u_vec = compute_board_utilities(cands)
        ord_pred = sorted(range(k_n), key=lambda i: (-float(sc[i]), i))
        ord_true = sorted(range(k_n), key=lambda i: rks[i], reverse=True)

        # Best feasible-first copper & via baseline
        feas_cands = [i for i in range(k_n) if cands[i]["strict_feasible_300um"]]
        pool_orc = feas_cands if feas_cands else list(range(k_n))
        best_orc_i = max(pool_orc, key=lambda i: rks[i])
        best_cu_r = cands[best_orc_i]["resolved_ratio"]
        best_vias = cands[best_orc_i]["num_vias"]

        c_t1 = cands[ord_pred[0]]
        c_t2 = max([cands[ord_pred[0]], cands[ord_pred[1]]], key=cand_phys_rank_key)
        top1_cu_regrets.append(max(0.0, best_cu_r - c_t1["resolved_ratio"]))
        top2_cu_regrets.append(max(0.0, best_cu_r - c_t2["resolved_ratio"]))
        top2_via_regrets.append(float(c_t2["num_vias"] - best_vias))

        best_tier = (1 if cands[best_orc_i]["strict_feasible_300um"] else 0, cands[best_orc_i]["resolved_conns"])
        t1_tier = (1 if c_t1["strict_feasible_300um"] else 0, c_t1["resolved_conns"])
        t2_tier = (1 if c_t2["strict_feasible_300um"] else 0, c_t2["resolved_conns"])
        if t1_tier == best_tier:
            top1_hits += 1
        if t2_tier == best_tier:
            top2_hits += 1

        if float(np.std(u_vec)) > 1e-8 and float(np.std(sc)) > 1e-8:
            rho = float(spearmanr(sc, u_vec).statistic)
            if np.isfinite(rho):
                spearmans.append(rho)

        for a in range(k_n):
            for b in range(k_n):
                if a != b and rks[a] != rks[b]:
                    pair_diffs.append(float(sc[a] - sc[b]))
                    pair_labels.append(1.0 if rks[a] > rks[b] else 0.0)

    diffs_np = np.asarray(pair_diffs, dtype=np.float64)
    lbls_np = np.asarray(pair_labels, dtype=np.float64)
    acc = float(np.mean((diffs_np > 0) == (lbls_np > 0.5))) if len(diffs_np) else 0.0
    probs_raw = 1.0 / (1.0 + np.exp(-np.clip(diffs_np, -30.0, 30.0)))
    ece_raw = _compute_ece10(probs_raw, lbls_np) if len(diffs_np) else 0.0

    # Same-generator joint temperature calibration: min_T [NLL(T) + 2.0 * ECE_10(T)] (§3.5 eq. 302)
    best_t, best_cal_obj, best_ece_cal = 1.0, 1e9, ece_raw
    if len(diffs_np) > 0:
        for t_cand in np.geomspace(0.25, 4.0, 120):
            z = np.clip(diffs_np / t_cand, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            nll = float(np.mean(np.logaddexp(0.0, z) - lbls_np * z))
            ece_t = _compute_ece10(p, lbls_np)
            obj_t = nll + 2.0 * ece_t
            if obj_t < best_cal_obj:
                best_cal_obj = obj_t
                best_t = float(t_cand)
                best_ece_cal = float(ece_t)

    n_fx = max(1, len(top1_cu_regrets))
    reg_cu_t1 = float(np.mean(top1_cu_regrets)) if top1_cu_regrets else 0.0
    reg_cu_t2 = float(np.mean(top2_cu_regrets)) if top2_cu_regrets else 0.0
    reg_via_t2 = float(np.mean(top2_via_regrets)) if top2_via_regrets else 0.0
    t1_hit = top1_hits / n_fx
    t2_hit = top2_hits / n_fx
    sp_mean = float(np.mean(spearmans)) if spearmans else 0.0

    # Exact §3.5 eq. (300) validation selection score S_val
    s_val = (
        -15.0 * reg_cu_t1
        - 25.0 * reg_cu_t2
        + 0.40 * t1_hit
        + 0.35 * t2_hit
        + 0.25 * sp_mean
        - 1.50 * best_ece_cal
        - 0.04 * max(0.0, reg_via_t2)
    )
    return {
        "num_boards": n_fx,
        "non_tied_pairs": len(diffs_np),
        "pair_acc": round(acc, 4),
        "ece_raw": round(ece_raw, 4),
        "ece_cal": round(best_ece_cal, 4),
        "calib_temperature": round(best_t, 4),
        "top1_cu_regret": round(reg_cu_t1, 5),
        "top2_cu_regret": round(reg_cu_t2, 5),
        "top2_via_regret": round(reg_via_t2, 3),
        "top1_hit": round(t1_hit, 4),
        "top2_hit": round(t2_hit, 4),
        "spearman": round(sp_mean, 4),
        "s_val": round(s_val, 5),
    }


def export_and_verify_critic_onnx_strict(
    model: nn.Module,
    test_samples: List[Dict[str, Any]],
    val_groups: List[Dict[str, Any]],
    onnx_path: Path,
    max_mb_gate: float = 6.0,
    max_diff_gate: float = 2e-5,
) -> Dict[str, Any]:
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    s0 = test_samples[0]
    c0, a0 = build_cond_and_adj(s0)
    p0 = assemble_full_pose(s0, s0["y_gt"])

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = onnx_path.with_suffix(".onnx.tmp")
    torch.onnx.export(
        model_cpu,
        (torch.from_numpy(c0), torch.from_numpy(p0), torch.from_numpy(a0)),
        str(tmp),
        dynamo=False,
        opset_version=17,
        do_constant_folding=True,
        input_names=["cond_feats", "pose", "adj"],
        output_names=["layout_score", "node_defect_logits", "phys_aux", "pref_score"],
        dynamic_axes={
            "cond_feats": {0: "num_nodes"},
            "pose": {0: "num_nodes"},
            "adj": {1: "num_nodes", 2: "num_nodes"},
            "node_defect_logits": {0: "num_nodes"},
        },
    )

    om = onnx.load(str(tmp))
    onnx.checker.check_model(om)
    op_types = sorted({n.op_type for n in om.graph.node})
    non_safe = sorted(set(op_types) - PURE_RUST_SAFE_OPS)
    if non_safe:
        raise RuntimeError(f"ONNX gate rejected unsafe ops: {non_safe}")
    sz_bytes = tmp.stat().st_size
    sz_mb = sz_bytes / (1024.0 * 1024.0)
    if sz_mb > max_mb_gate:
        raise RuntimeError(f"ONNX gate rejected size={sz_mb:.3f}MB > {max_mb_gate:.1f}MB")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(tmp), sess_options=so, providers=["CPUExecutionProvider"])

    max_diff = 0.0
    checked = 0
    with torch.no_grad():
        for bg in val_groups:
            s = bg["sample"]
            cn, an = build_cond_and_adj(s)
            for cand in bg["candidates"][:8]:
                pn = assemble_full_pose(s, cand["y_mov"])
                pt_outs = model_cpu(torch.from_numpy(cn), torch.from_numpy(pn), torch.from_numpy(an))
                ort_outs = sess.run(None, {"cond_feats": cn, "pose": pn, "adj": an})
                for pto, oro in zip(pt_outs, ort_outs):
                    if not np.all(np.isfinite(oro)):
                        raise RuntimeError("ONNX gate rejected non-finite output!")
                    max_diff = max(max_diff, float(np.max(np.abs(pto.numpy() - oro))))
                checked += 1
                if checked >= 200:
                    break
            if checked >= 200:
                break

    if not np.isfinite(max_diff) or max_diff >= max_diff_gate:
        raise RuntimeError(f"ONNX gate rejected max_diff={max_diff:.2e} >= {max_diff_gate:.2e}")

    os.replace(tmp, onnx_path)
    return {
        "onnx_path": str(onnx_path),
        "size_bytes": int(sz_bytes),
        "size_mb": round(sz_mb, 3),
        "opset": 17,
        "op_types": op_types,
        "non_safe_ops": non_safe,
        "checked_candidates": checked,
        "max_abs_diff_all": max_diff,
    }


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def main() -> None:
    parser = argparse.ArgumentParser(description="V3.6 Critic Trainer (A1 ListCal v2.7 / A2 VeriHGN v3 / A3-R4 v3).")
    parser.add_argument("--arch", type=str, choices=("v25", "v3"), required=True)
    parser.add_argument("--data-dir", type=str, required=True, help="Stage 2 pack dir")
    parser.add_argument("--dagger2-dir", type=str, required=True, help="Phase 3 R2 pack dir")
    parser.add_argument("--dagger3-dir", type=str, required=True, help="Full-120 R3 pack dir")
    parser.add_argument("--dagger4-dir", type=str, default="", help="Optional V3.6 R4 pack dir")
    parser.add_argument("--init-ckpt", type=str, default="", help="Warm-start ckpt for A1 or R4")
    parser.add_argument("--freeze-first-layers", type=int, default=0, help="Freeze first N GPS blocks (A1 warm-start=2)")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--out-prefix", type=str, required=True, help="e.g. critic_v27_listcal / critic_v3_verihgn / critic_v3_r4")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--steps-per-epoch", type=int, default=110)
    parser.add_argument("--boards-per-batch", type=int, default=8)
    parser.add_argument("--k-group", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--weight-decay", type=float, default=2.5e-2)
    parser.add_argument("--ema-decay", type=float, default=0.985)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--synth-def-weight", type=float, default=-1.0)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=202636)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    data_dir, d2_dir, d3_dir = Path(args.data_dir), Path(args.dagger2_dir), Path(args.dagger3_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_s = pickle.load((data_dir / "v3_layout_train.pkl").open("rb"))
    val_s = pickle.load((data_dir / "v3_layout_val.pkl").open("rb"))
    test_s = pickle.load((data_dir / "v3_layout_test.pkl").open("rb"))
    r1_train_raw = pickle.load((data_dir / "v3_critic_routed_train.pkl").open("rb"))
    r2_train_raw = pickle.load((d2_dir / "v3_phase3_dagger_train.pkl").open("rb"))
    r2_val_raw = pickle.load((d2_dir / "v3_phase3_dagger_val.pkl").open("rb"))
    r3_train_raw = pickle.load((d3_dir / "dagger_r3_grpo_train.pkl").open("rb"))
    r3_val_raw = pickle.load((d3_dir / "dagger_r3_grpo_val.pkl").open("rb"))
    pref_rows = json.loads((data_dir / "v3_same_l2_prefs.json").read_text(encoding="utf-8")).get("train_pairs", [])

    r4_train_raw, r4_val_raw = [], []
    if args.dagger4_dir and (Path(args.dagger4_dir) / "dagger_r4_v36_train.pkl").exists():
        r4_train_raw = pickle.load((Path(args.dagger4_dir) / "dagger_r4_v36_train.pkl").open("rb"))
        r4_val_raw = pickle.load((Path(args.dagger4_dir) / "dagger_r4_v36_val.pkl").open("rb"))

    if args.max_samples > 0:
        train_s = train_s[: args.max_samples]
        val_s = val_s[: max(8, args.max_samples // 2)]
        test_s = test_s[: max(8, args.max_samples // 2)]
        r1_train_raw = r1_train_raw[: max(4, args.max_samples // 4)]
        r2_train_raw = r2_train_raw[: max(4, args.max_samples // 4)]
        r2_val_raw = r2_val_raw[: max(4, args.max_samples // 4)]
        r3_train_raw = r3_train_raw[: max(4, args.max_samples // 4)]
        r3_val_raw = r3_val_raw[: max(4, args.max_samples // 4)]
        if r4_train_raw:
            r4_train_raw = r4_train_raw[: max(4, args.max_samples // 4)]
            r4_val_raw = r4_val_raw[: max(4, args.max_samples // 4)]
        pref_rows = [r for r in pref_rows if r["winner_idx"] < len(train_s) and r["loser_idx"] < len(train_s)]

    # Build deduplicated board groups (filter R3 to step <= 60 + top-2 mixed to avoid plateau collapse!)
    tr_groups = (
        prepare_board_groups(r1_train_raw, "r1")
        + prepare_board_groups(r2_train_raw, "r2")
        + prepare_board_groups(r3_train_raw, "r3", max_step_filter=60)
        + (prepare_board_groups(r4_train_raw, "r4") if r4_train_raw else [])
    )
    cu_var_pool = [g for g in tr_groups if g["has_cu_var"]]
    via_ref_pool = [g for g in tr_groups if not g["has_cu_var"]]
    if not cu_var_pool:
        cu_var_pool = tr_groups
    if not via_ref_pool:
        via_ref_pool = tr_groups

    # 248-board (+ R4 if present) strictly same-generator validation pool!
    val_same_gen = (
        prepare_board_groups(r3_val_raw, "r3_val")
        + prepare_board_groups(r2_val_raw, "r2_ctmc", pool_prefix="v3_ctmc")
        + prepare_board_groups(r2_val_raw, "r2_5d", pool_prefix="v3_5d")
        + (prepare_board_groups(r4_val_raw, "r4_val") if r4_val_raw else [])
    )

    if args.arch == "v25":
        model: nn.Module = PCBLayoutCriticV25(cond_dim=COND_DIM, hidden_dim=128, num_layers=4, dropout=0.25).to(device)
    else:
        model = PCBLayoutCriticV3(cond_dim=COND_DIM, hidden_dim=128, grid_dim=64, num_layers=args.num_layers, dropout=0.25).to(device)

    if args.init_ckpt and Path(args.init_ckpt).exists():
        ck0 = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["state_dict"])
        with torch.no_grad():
            model.score_inv_temp.fill_(1.0)
        print(f"[{args.out_prefix}] Warm-started from {args.init_ckpt} (reset score_inv_temp=1.0)", flush=True)

    if args.freeze_first_layers > 0:
        for p in model.input_proj.parameters():
            p.requires_grad = False
        for p in model.input_norm.parameters():
            p.requires_grad = False
        for li in range(min(args.freeze_first_layers, len(model.layers))):
            for p in model.layers[li].parameters():
                p.requires_grad = False

    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad = False

    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("pref_")]
    pref_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("pref_")]
    opt = torch.optim.AdamW(bb_params + pref_params, lr=args.lr, weight_decay=args.weight_decay)

    warmup_eps = min(2, max(1, args.epochs // 5))
    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_eps:
            return float(ep_idx + 1) / float(warmup_eps)
        prog = (ep_idx - warmup_eps) / max(1, args.epochs - warmup_eps)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    synth_pool = train_s[: min(len(train_s), 4500)]
    app_cache = [find_applicable_defects(s) for s in synth_pool]
    val_synth_eval = build_fixed_critic_eval_set(val_s[: min(len(val_s), 450)], max_per_mode=70, seed=202636)
    test_synth_eval = build_fixed_critic_eval_set(test_s[: min(len(test_s), 450)], max_per_mode=70, seed=202637)

    n_params = sum(p.numel() for p in model.parameters())
    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[{args.out_prefix}] arch={args.arch} device={device} params={n_params:,} (trainable={n_train_p:,}) | "
        f"train_groups={len(tr_groups)} (cu_var={len(cu_var_pool)}, via_ref={len(via_ref_pool)}) | "
        f"val_same_gen={len(val_same_gen)} boards | epochs={args.epochs} x {args.steps_per_epoch} steps",
        flush=True,
    )

    ckpt_path = out_dir / f"best_{args.out_prefix}.pt"
    best_key = (-1, -1e9)  # (passes_hard_gate, s_val)
    t0 = time.perf_counter()

    # Evaluate Epoch 0 if warm-started
    if args.init_ckpt:
        v0 = evaluate_same_gen_val_pool(ema_model, val_same_gen, device)
        sv0 = evaluate_v25_synthetic(ema_model, val_synth_eval, device)
        g0 = 1 if (v0["ece_cal"] <= 0.040 and sv0["macro_node_auc"] >= 0.86) else 0
        best_key = (g0, v0["s_val"])
        torch.save(
            {"state_dict": ema_model.state_dict(), "arch": args.arch, "num_layers": args.num_layers, "epoch": 0, "val_same_gen": v0, "val_synth": sv0},
            ckpt_path,
        )
        print(
            f"  [{args.out_prefix} Ep  0 INIT] S_val={v0['s_val']:+.4f} gate={g0} | "
            f"CuReg(T1={v0['top1_cu_regret']:.4f}, T2={v0['top2_cu_regret']:.4f}) "
            f"Hit(T1={100*v0['top1_hit']:.1f}%, T2={100*v0['top2_hit']:.1f}%) "
            f"PairAcc={100*v0['pair_acc']:.1f}% ECE_cal={v0['ece_cal']:.4f} AUC={sv0['macro_node_auc']:.4f}",
            flush=True,
        )

    b_cu = max(1, args.boards_per_batch // 2)
    b_via = max(1, args.boards_per_batch - b_cu)
    pref_order = rng.permutation(len(pref_rows)) if pref_rows else np.array([], dtype=np.int64)
    pref_cursor = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss_sum = 0.0
        ep_margin_sum = 0.0
        valid_synth_idxs = [i for i, a in enumerate(app_cache) if a]

        for step in range(args.steps_per_epoch):
            opt.zero_grad(set_to_none=True)

            # 50/50 copper-variance stratified board-group sampling (§3.5 #1)
            picked_cu = [cu_var_pool[int(i)] for i in rng.integers(0, len(cu_var_pool), size=b_cu)]
            picked_via = [via_ref_pool[int(i)] for i in rng.integers(0, len(via_ref_pool), size=b_via)]
            bg_batch = picked_cu + picked_via
            gb = collate_board_group_batch(bg_batch, k_group=args.k_group, rng=rng, augment_c4=True, pose_jitter=0.004 if args.max_samples == 0 else 0.0)

            scores_f, _, aux_f, _ = model.forward_batch(
                gb["cond"].to(device),
                gb["pose"].to(device),
                gb["adj"].to(device),
                node_mask=gb["node_mask"].to(device),
                mov_mask=gb["mov_mask"].to(device),
                detach_pref=True,
            )
            l_list, parts = compute_v3_listwise_composite_loss(scores_f, aux_f, gb, device)
            step_loss = l_list

            # Surgical 8-mode defect batch (preserves sharp NodeAUC >= 0.87)
            if valid_synth_idxs:
                def_w = float(args.synth_def_weight) if args.synth_def_weight > 0 else (0.95 if args.arch == "v3" else 0.55)
                s_items = []
                for si in rng.choice(valid_synth_idxs, size=min(24, len(valid_synth_idxs)), replace=False):
                    app = app_cache[int(si)]
                    avail = list(app.keys())
                    pk = [int(rng.choice(avail))] if (rng.random() < 0.65 or len(avail) == 1) else [int(x) for x in rng.choice(avail, size=2, replace=False)]
                    yn, dlbl, sev, _ = apply_degradation_modes(synth_pool[int(si)], pk, rng, applicable=app)
                    s_items.append({"sample": synth_pool[int(si)], "y_pos": synth_pool[int(si)]["y_gt"], "y_neg": yn, "defect_labels_neg": dlbl, "severity": sev})
                sbd = collate_synth_batch(s_items, rng=rng, augment_c4=True)
                sc, sa_adj = sbd["cond"].to(device), sbd["adj"].to(device)
                snm, smm = sbd["node_mask"].to(device), sbd["mov_mask"].to(device)
                sp, dp, _, _ = model.forward_batch(sc, sbd["pose_pos"].to(device), sa_adj, node_mask=snm, mov_mask=smm, detach_pref=True)
                sn, dn, _, _ = model.forward_batch(sc, sbd["pose_neg"].to(device), sa_adj, node_mask=snm, mov_mask=smm, detach_pref=True)
                l_s_rank = F.softplus(-(sp - sn) + 0.3 * sbd["severity"].to(device)).mean()
                smm_e = smm.unsqueeze(-1)
                l_dp = (F.binary_cross_entropy_with_logits(dp, torch.zeros_like(dp), reduction="none") * smm_e).sum() / (smm.sum() * 8.0 + 1e-6)
                l_dn = (F.binary_cross_entropy_with_logits(dn, sbd["def_neg"].to(device), reduction="none") * smm_e).sum() / (smm.sum() * 8.0 + 1e-6)
                step_loss = step_loss + 0.14 * l_s_rank + def_w * (l_dp + l_dn)

            # Detached same-L2 preference head (zero gradient leak into backbone)
            if len(pref_order) >= 8:
                p_bs = min(20, len(pref_order))
                p_idxs = [int(pref_order[(pref_cursor + j) % len(pref_order)]) for j in range(p_bs)]
                pref_cursor = (pref_cursor + p_bs) % len(pref_order)
                pb_d = collate_pref_pair_batch([pref_rows[j] for j in p_idxs], train_s, rng=rng, augment_c4=True)
                _, _, _, pr_w = model.forward_batch(pb_d["w_cond"].to(device), pb_d["w_pose"].to(device), pb_d["w_adj"].to(device), node_mask=pb_d["w_nm"].to(device), mov_mask=pb_d["w_mm"].to(device), detach_pref=True)
                _, _, _, pr_l = model.forward_batch(pb_d["l_cond"].to(device), pb_d["l_pose"].to(device), pb_d["l_adj"].to(device), node_mask=pb_d["l_nm"].to(device), mov_mask=pb_d["l_mm"].to(device), detach_pref=True)
                pw = pb_d["weight"].to(device)
                step_loss = step_loss + 0.25 * ((F.softplus(-(pr_w - pr_l)) * pw).sum() / (pw.sum() + 1e-6))

            step_loss.backward()
            torch.nn.utils.clip_grad_norm_(bb_params, 1.5)
            torch.nn.utils.clip_grad_norm_(pref_params, 1.5)
            opt.step()
            _update_ema(ema_model, model, args.ema_decay)

            ep_loss_sum += float(l_list.item())
            ep_margin_sum += parts["hard_margin"]

        sched.step()
        # Evaluate EMA model every epoch on full 248-board same-generator val pool!
        ev_m = ema_model if ep >= 2 else model
        v = evaluate_same_gen_val_pool(ev_m, val_same_gen, device)
        sv = evaluate_v25_synthetic(ev_m, val_synth_eval, device)
        gate_ok = 1 if (v["ece_cal"] <= 0.040 and sv["macro_node_auc"] >= 0.86) else 0
        cur_key = (gate_ok, v["s_val"])
        tag = ""
        if cur_key > best_key or not ckpt_path.exists():
            best_key = cur_key
            tag = " *BEST*"
            torch.save(
                {
                    "state_dict": ev_m.state_dict(),
                    "arch": args.arch,
                    "num_layers": args.num_layers,
                    "epoch": ep,
                    "gate_ok": bool(gate_ok),
                    "val_same_gen": v,
                    "val_synth": sv,
                },
                ckpt_path,
            )
        print(
            f"  [{args.out_prefix} Ep {ep:2d}/{args.epochs}] ({time.perf_counter()-t0:.0f}s) L={ep_loss_sum/args.steps_per_epoch:.3f} (HM={ep_margin_sum/args.steps_per_epoch:.3f}) | "
            f"S_val={v['s_val']:+.4f} gate={gate_ok} | CuReg(T1={v['top1_cu_regret']:.4f}, T2={v['top2_cu_regret']:.4f}) "
            f"Hit(T1={100*v['top1_hit']:.1f}%, T2={100*v['top2_hit']:.1f}%) ViaR={v['top2_via_regret']:+.2f} "
            f"PairAcc={100*v['pair_acc']:.1f}% ECE_cal={v['ece_cal']:.4f} AUC={sv['macro_node_auc']:.4f}{tag}",
            flush=True,
        )

    # Reload best EMA ckpt, bake same-gen joint temperature calibration into score_inv_temp, export strict ONNX!
    best_ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if args.arch == "v25":
        best_model: nn.Module = PCBLayoutCriticV25(cond_dim=COND_DIM, hidden_dim=128, num_layers=4, dropout=0.25)
    else:
        best_model = PCBLayoutCriticV3(cond_dim=COND_DIM, hidden_dim=128, grid_dim=64, num_layers=args.num_layers, dropout=0.25)
    best_model.load_state_dict(best_ck["state_dict"])
    best_model.to(device)

    v_pre = evaluate_same_gen_val_pool(best_model, val_same_gen, device)
    t_star = max(0.25, float(v_pre["calib_temperature"]))
    with torch.no_grad():
        best_model.score_inv_temp.fill_(1.0 / t_star)
    v_post = evaluate_same_gen_val_pool(best_model, val_same_gen, device)
    sv_test = evaluate_v25_synthetic(best_model, test_synth_eval, device)

    torch.save(
        {
            "state_dict": best_model.state_dict(),
            "arch": args.arch,
            "num_layers": args.num_layers,
            "epoch": best_ck["epoch"],
            "baked_temperature": t_star,
            "val_same_gen": v_post,
            "test_synth": sv_test,
        },
        ckpt_path,
    )

    onnx_path = out_dir / f"{args.out_prefix}.onnx"
    onnx_info = export_and_verify_critic_onnx_strict(best_model, test_s, val_same_gen, onnx_path, max_mb_gate=6.0, max_diff_gate=2e-5)

    summary = {
        "out_prefix": args.out_prefix,
        "arch": args.arch,
        "num_layers": args.num_layers if args.arch == "v3" else 4,
        "num_params": n_params,
        "train_elapsed_sec": round(time.perf_counter() - t0, 1),
        "best_epoch": int(best_ck["epoch"]),
        "passed_val_hard_gate": bool(best_ck.get("gate_ok", False)),
        "baked_temperature": round(t_star, 4),
        "val_same_gen": v_post,
        "test_synth": sv_test,
        "onnx_verification": onnx_info,
    }
    (out_dir / f"{args.out_prefix}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[{args.out_prefix} DONE in {summary['train_elapsed_sec']}s] ep={summary['best_epoch']} T={t_star:.3f} "
        f"val_PairAcc={100*v_post['pair_acc']:.2f}% ECE_raw={v_post['ece_raw']:.4f} "
        f"CuReg(T1={v_post['top1_cu_regret']:.4f}, T2={v_post['top2_cu_regret']:.4f}) "
        f"TestAUC={sv_test['macro_node_auc']:.4f} | ONNX={onnx_info['size_mb']}MB diff={onnx_info['max_abs_diff_all']:.2e} unsafe={onnx_info['non_safe_ops']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
