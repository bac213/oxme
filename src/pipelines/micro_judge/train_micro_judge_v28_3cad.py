# -*- coding: utf-8 -*-
r"""Wave 3 3-CAD `Micro-Judge` Trainer (`v2.8` Classic v25 + `v3.1-VeriHGN` Hierarchical Congestion Grid).

Upgrades BOTH production Micro-Judge tiers (`Balanced` & `Copper`) on 3-CAD (`KiCad + AD26 + JLC 2x`)
using historical DAgger R1–R4 + all fresh `Micro v4.0` 3-CAD `DAgger-R5` real-Rust routed pools:
  - 100% drop-in production ONNX Opset-17 contract:
      Inputs : `cond_feats[N,66], pose[N,5], adj[6,N,N]`
      Outputs: `layout_score[1], node_defect_logits[N,8], phys_aux[2], pref_score[1]`
      Ops    : 100% `PURE_RUST_SAFE_OPS`, `size <= 6.0 MB`, FP32 diff `< 2e-5` across 200 3-CAD cands.
  - Fixes the legacy `v3-VeriHGN` `macro_node_auc = 0.7759` bug via positive-weighted BCE (`pos_weight=6.0`)
    on sparse 8-mode synthetic defects + 3-CAD synthetic pool (`KiCad + AD26 + 2x JLC`) + 26-ep cosine
    schedule with linear warmup & EMA warmup (`ep >= 4`).
  - Dual-tier objectives (`--objective copper | balanced`), strictly evaluated on BOTH:
      (a) Legacy 296-board KiCad `val_kicad_296` (R2 + R3 + R4), AND
      (b) Brand-new 3-CAD `val_r5_3cad` (broken down by `kicad / ad26 / jlc`), AND
      (c) Locked KiCad synthetic 8-defect test (`macro_node_auc >= 0.86` hard gate).
  - Locked `jlc_upsample = 2x` across both DAgger R5 training pools and synthetic defect pools.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr


def _setup_layout_lab_import(layout_lab_dir: Path) -> None:
    p = str(layout_lab_dir.resolve())
    if p not in sys.path:
        sys.path.insert(0, p)


def _sample_key(s: Dict[str, Any]) -> Tuple[str, str]:
    return (str(s.get("board_id", "")), str(s.get("ic_ref", "")))


def _infer_cad_source(entry: Dict[str, Any]) -> str:
    src = str(entry.get("cad_source") or entry.get("sample", {}).get("cad_source") or "").strip().lower()
    if src in ("kicad", "ad26", "jlc"):
        return src
    bid = str(entry.get("sample", {}).get("board_id", "") or entry.get("fixture_id", "")).lower()
    if bid.startswith("jlc") or "epro" in bid:
        return "jlc"
    if bid.startswith("ad_") or bid.startswith("ad26") or "altium" in bid:
        return "ad26"
    return "kicad"


def compute_board_utilities_mode(cands: List[Dict[str, Any]], objective: str) -> np.ndarray:
    """Compute utility vector for `copper` (copper-first) or `balanced` (lower-via/compact)."""
    mean_wire = max(1.0, float(np.mean([c["wirelength_mm"] for c in cands])))
    u = np.zeros(len(cands), dtype=np.float32)
    for k, c in enumerate(cands):
        feas = 1.0 if c["strict_feasible_300um"] else 0.0
        cu_r = float(c["resolved_conns"]) / max(1, int(c["total_conns"]))
        vias = float(max(0, int(c["num_vias"])))
        wire = float(c["wirelength_mm"])
        if objective == "balanced":
            u[k] = 4.0 * feas + 2.4 * cu_r - 0.28 * math.log1p(vias) - 0.040 * (wire / mean_wire)
        else:
            u[k] = 4.0 * feas + 3.0 * cu_r - 0.12 * math.log1p(vias) - 0.015 * (wire / mean_wire)
    return u


def _rank_key_for_objective(c: Dict[str, Any], objective: str, cand_phys_rank_key_fn: Any) -> Tuple:
    if objective != "balanced":
        return cand_phys_rank_key_fn(c)
    # Balanced rank key: strict feasibility first, then copper quantized slightly or exact + stronger via/WL tiebreak
    # Keep strict copper rank for evaluation apples-to-apples, but utility drives training;
    # for balanced evaluation we still measure true copper regret AND via/WL regret directly.
    return cand_phys_rank_key_fn(c)


def _collate_board_group_batch_obj(
    board_groups: List[Dict[str, Any]],
    k_group: int,
    rng: np.random.Generator,
    objective: str,
    T_mod: Any,
    augment_c4: bool = True,
    pose_jitter: float = 0.004,
) -> Dict[str, Any]:
    gb = T_mod.collate_board_group_batch(
        board_groups,
        k_group=k_group,
        rng=rng,
        augment_c4=augment_c4,
        pose_jitter=pose_jitter,
    )
    if objective == "balanced":
        # [P0-1 FIX] cand_phys_rank_key = (feas300, feas0, resolved_conns, -num_vias, -wirelength_mm, -proj_disp_mm)
        # => -wirelength_mm is rk[4], NOT rk[3]!
        b_fx = int(gb["b_fx"])
        k_g = int(gb["k_group"])
        util_new = np.zeros((b_fx, k_g), dtype=np.float32)
        for bi in range(b_fx):
            rks = gb["rank_keys"][bi]
            kv = len(rks)
            if kv == 0:
                continue
            wls = [max(1.0, float(-rk[4])) for rk in rks]
            mean_wl = max(1.0, float(np.mean(wls)))
            for ki in range(kv):
                feas = float(gb["feas"][bi, ki])
                cu_r = float(gb["aux_tgt"][bi, ki, 0].item())
                vias = float(max(0, int(gb["vias"][bi, ki])))
                wl = wls[ki]
                util_new[bi, ki] = 4.0 * feas + 2.4 * cu_r - 0.28 * math.log1p(vias) - 0.040 * (wl / mean_wl)
        gb["util"] = torch.from_numpy(util_new)
    return gb


def compute_listwise_composite_loss_v31(
    scores_flat: torch.Tensor,
    aux_flat: torch.Tensor,
    batch: Dict[str, Any],
    device: torch.device,
    objective: str,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """[P0-1 + P1-4 FIX] Objective-aware ListNet + PL-Top2 + LambdaPair + HardMargin + Failure-Weighted Aux + Target-Adaptive Quad VarReg."""
    b_fx = int(batch["b_fx"])
    k_g = int(batch["k_group"])
    s_mat = scores_flat.reshape(b_fx, k_g)
    aux_mat = aux_flat.reshape(b_fx, k_g, 2)
    cm = batch["cand_mask"].to(device)
    u_mat = batch["util"].to(device)
    aux_tgt = batch["aux_tgt"].to(device)

    neg_inf_mask = (1.0 - cm) * (-1e9)
    q = torch.softmax((u_mat / 0.10) + neg_inf_mask, dim=-1)
    log_p = F.log_softmax(s_mat + neg_inf_mask, dim=-1)
    loss_listnet = -(q * log_p * cm).sum(dim=-1).mean()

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

    is_bal = (objective == "balanced")

    for bi in range(b_fx):
        rks = batch["rank_keys"][bi]
        kv = len(rks)
        if kv < 2:
            continue
        sb = s_mat[bi, :kv]
        ub = u_mat[bi, :kv]
        # [P1-4 FIX] VeriHGN official target-adaptive quadratic variance reg (utils/loss.py:17-23)
        u_std = float(ub.std(unbiased=False).item())
        tgt_std = min(0.60, max(0.05, 2.0 * u_std))
        cal_std_terms.append(torch.relu(tgt_std - sb.std(unbiased=False)).pow(2))

        if is_bal:
            ord_true = sorted(range(kv), key=lambda idx: (float(u_np[bi, idx]), rks[idx]), reverse=True)
        else:
            ord_true = sorted(range(kv), key=lambda idx: rks[idx], reverse=True)
        top1_idx = ord_true[0]
        top2_idx = ord_true[1]

        # Plackett-Luce Top-2 NLL
        lse_all = torch.logsumexp(sb, dim=0)
        pl_t1 = lse_all - sb[top1_idx]
        if kv >= 3:
            rem_idx = [j for j in range(kv) if j != top1_idx]
            sb_rem = sb[rem_idx]
            pos_t2 = rem_idx.index(top2_idx)
            pl_t2 = torch.logsumexp(sb_rem, dim=0) - sb_rem[pos_t2]
            pl_losses.append(0.65 * pl_t1 + 0.35 * pl_t2)
        else:
            pl_losses.append(pl_t1)

        # Objective-aware LambdaPair + HardMargin
        ord_pred = sorted(range(kv), key=lambda idx: float(s_det_np[bi, idx]), reverse=True)
        rank_of = {idx: r for r, idx in enumerate(ord_pred)}

        for a in range(kv):
            for b in range(kv):
                if a == b:
                    continue
                if is_bal:
                    du = float(u_np[bi, a] - u_np[bi, b])
                    if du <= 1e-4:
                        continue
                    tier_w = 2.0 if (feas_np[bi, a] > feas_np[bi, b]) else (1.5 if cu_np[bi, a] > cu_np[bi, b] else 1.0)
                    if cu_np[bi, a] == cu_np[bi, b] and via_np[bi, a] < via_np[bi, b]:
                        tier_w = max(tier_w, 1.35)
                else:
                    if not (rks[a] > rks[b]):
                        continue
                    du = max(0.05, float(u_np[bi, a] - u_np[bi, b]))
                    if feas_np[bi, a] > feas_np[bi, b]:
                        tier_w = 3.0
                    elif cu_np[bi, a] > cu_np[bi, b]:
                        tier_w = 2.2
                    else:
                        tier_w = 0.6
                inv_d = abs(1.0 / math.log2(rank_of[a] + 2.0) - 1.0 / math.log2(rank_of[b] + 2.0))
                w_ab = tier_w * max(0.05, du) * (0.4 + 2.0 * inv_d)
                pair_loss_num = pair_loss_num + w_ab * F.softplus(-(sb[a] - sb[b]))
                pair_loss_den = pair_loss_den + w_ab

                if is_bal:
                    # Hard margin when better balanced utility candidate is lower-scored
                    if du >= 0.15:
                        margin_terms.append(torch.relu(0.45 - (sb[a] - sb[b])))
                else:
                    # Hard copper-first margin (incl. low-via lower-copper adversarial trap)
                    if (feas_np[bi, a] > feas_np[bi, b]) or (feas_np[bi, a] == feas_np[bi, b] and cu_np[bi, a] > cu_np[bi, b]):
                        m_val = 0.75 if (via_np[bi, b] < via_np[bi, a]) else 0.55
                        margin_terms.append(torch.relu(m_val - (sb[a] - sb[b])))

    loss_pl = torch.stack(pl_losses).mean() if pl_losses else torch.zeros((), device=device)
    loss_pair = pair_loss_num / (pair_loss_den + 1e-6)
    loss_margin = torch.stack(margin_terms).mean() if margin_terms else torch.zeros((), device=device)

    # [P1-4 FIX] VeriHGN Eq. 15 failure-weighted copper MSE + objective-balanced via weight
    cu_err = (torch.sigmoid(aux_mat[..., 0]) - aux_tgt[..., 0]).pow(2)
    fail_w = 1.0 + 4.0 * (1.0 - aux_tgt[..., 0])
    l_aux_cu = (cu_err * fail_w * cm).sum() / (cm.sum() + 1e-6)
    via_err = (aux_mat[..., 1] - aux_tgt[..., 1]).pow(2)
    l_aux_via = (via_err * cm).sum() / (cm.sum() + 1e-6)
    loss_aux = (2.0 * l_aux_cu + 1.2 * l_aux_via) if is_bal else (3.5 * l_aux_cu + 0.45 * l_aux_via)

    l_logit_l2 = (s_mat.pow(2) * cm).sum() / (cm.sum() + 1e-6)
    l_std_floor = torch.stack(cal_std_terms).mean() if cal_std_terms else torch.zeros((), device=device)
    loss_cal = 2e-3 * l_logit_l2 + 0.08 * l_std_floor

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
def evaluate_groups_detailed(
    model: nn.Module,
    val_groups: List[Dict[str, Any]],
    device: torch.device,
    objective: str,
    T_mod: Any,
    LT_mod: Any,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate a list of board groups, returning metrics + raw (diffs, labels) for joint temp calibration."""
    model.eval()
    pair_diffs: List[float] = []
    pair_labels: List[float] = []
    top1_cu_regrets: List[float] = []
    top2_cu_regrets: List[float] = []
    top2_via_regrets: List[float] = []
    top2_wl_regrets: List[float] = []
    top1_hits = 0
    top2_hits = 0
    spearmans: List[float] = []

    for bg in val_groups:
        s = bg["sample"]
        cands = bg["candidates"]
        if len(cands) < 2:
            continue
        c_mat, a_mat = LT_mod.build_cond_and_adj(s)
        k_n = len(cands)
        nt = int(s["n_total"])
        c_b = torch.from_numpy(np.broadcast_to(c_mat[None], (k_n, nt, LT_mod.COND_DIM)).copy()).to(device)
        a_b = torch.from_numpy(np.broadcast_to(a_mat[None], (k_n, LT_mod.NUM_RELATIONS_GEN, nt, nt)).copy()).to(device)
        p_b = torch.from_numpy(np.stack([LT_mod.assemble_full_pose(s, c["y_mov"]) for c in cands], axis=0)).to(device)
        nm_b = torch.ones((k_n, nt), device=device)
        scores, _, _, _ = model.forward_batch(c_b, p_b, a_b, node_mask=nm_b, detach_pref=True)
        sc = scores.squeeze(-1).cpu().numpy()

        rks = [T_mod.cand_phys_rank_key(c) for c in cands]
        u_vec = compute_board_utilities_mode(cands, objective)
        ord_pred = sorted(range(k_n), key=lambda i: (-float(sc[i]), i))

        feas_cands = [i for i in range(k_n) if cands[i]["strict_feasible_300um"]]
        pool_orc = feas_cands if feas_cands else list(range(k_n))
        best_orc_i = max(pool_orc, key=lambda i: rks[i])
        best_cu_r = cands[best_orc_i]["resolved_ratio"]
        best_vias = cands[best_orc_i]["num_vias"]
        best_wl = float(cands[best_orc_i]["wirelength_mm"])

        c_t1 = cands[ord_pred[0]]
        c_t2 = max([cands[ord_pred[0]], cands[ord_pred[1]]], key=T_mod.cand_phys_rank_key)
        top1_cu_regrets.append(max(0.0, best_cu_r - c_t1["resolved_ratio"]))
        top2_cu_regrets.append(max(0.0, best_cu_r - c_t2["resolved_ratio"]))
        top2_via_regrets.append(float(c_t2["num_vias"] - best_vias))
        top2_wl_regrets.append(float(c_t2["wirelength_mm"] - best_wl))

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
    ece_raw = T_mod._compute_ece10(probs_raw, lbls_np) if len(diffs_np) else 0.0

    best_t, best_cal_obj, best_ece_cal = 1.0, 1e9, ece_raw
    if len(diffs_np) > 0:
        for t_cand in np.geomspace(0.25, 4.0, 120):
            z = np.clip(diffs_np / t_cand, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            nll = float(np.mean(np.logaddexp(0.0, z) - lbls_np * z))
            ece_t = T_mod._compute_ece10(p, lbls_np)
            obj_t = nll + 2.0 * ece_t
            if obj_t < best_cal_obj:
                best_cal_obj = obj_t
                best_t = float(t_cand)
                best_ece_cal = float(ece_t)

    n_fx = max(1, len(top1_cu_regrets))
    reg_cu_t1 = float(np.mean(top1_cu_regrets)) if top1_cu_regrets else 0.0
    reg_cu_t2 = float(np.mean(top2_cu_regrets)) if top2_cu_regrets else 0.0
    reg_via_t2 = float(np.mean(top2_via_regrets)) if top2_via_regrets else 0.0
    reg_wl_t2 = float(np.mean(top2_wl_regrets)) if top2_wl_regrets else 0.0
    t1_hit = top1_hits / n_fx
    t2_hit = top2_hits / n_fx
    sp_mean = float(np.mean(spearmans)) if spearmans else 0.0

    if objective == "balanced":
        s_val = (
            -12.0 * reg_cu_t1
            - 20.0 * reg_cu_t2
            + 0.35 * t1_hit
            + 0.30 * t2_hit
            + 0.25 * sp_mean
            - 1.50 * best_ece_cal
            - 0.12 * max(0.0, reg_via_t2)
            - 0.015 * max(0.0, reg_wl_t2)
        )
    else:
        s_val = (
            -15.0 * reg_cu_t1
            - 25.0 * reg_cu_t2
            + 0.40 * t1_hit
            + 0.35 * t2_hit
            + 0.25 * sp_mean
            - 1.50 * best_ece_cal
            - 0.04 * max(0.0, reg_via_t2)
        )

    metrics = {
        "num_boards": len(top1_cu_regrets),
        "non_tied_pairs": int(len(diffs_np)),
        "pair_acc": round(acc, 4),
        "ece_raw": round(ece_raw, 4),
        "ece_cal": round(best_ece_cal, 4),
        "calib_temperature": round(best_t, 4),
        "top1_cu_regret": round(reg_cu_t1, 5),
        "top2_cu_regret": round(reg_cu_t2, 5),
        "top2_via_regret": round(reg_via_t2, 3),
        "top2_wl_regret_mm": round(reg_wl_t2, 3),
        "top1_hit": round(t1_hit, 4),
        "top2_hit": round(t2_hit, 4),
        "spearman": round(sp_mean, 4),
        "s_val": round(s_val, 5),
    }
    return metrics, diffs_np, lbls_np


def _calibrate_joint_temp(diffs_list: List[np.ndarray], lbls_list: List[np.ndarray], T_mod: Any) -> Tuple[float, float]:
    diffs_np = np.concatenate([d for d in diffs_list if len(d) > 0]) if any(len(d) > 0 for d in diffs_list) else np.zeros(0)
    lbls_np = np.concatenate([y for y in lbls_list if len(y) > 0]) if any(len(y) > 0 for y in lbls_list) else np.zeros(0)
    if len(diffs_np) == 0:
        return 1.0, 0.0
    best_t, best_obj, best_ece = 1.0, 1e9, 1.0
    for t_cand in np.geomspace(0.25, 4.0, 120):
        z = np.clip(diffs_np / t_cand, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        nll = float(np.mean(np.logaddexp(0.0, z) - lbls_np * z))
        ece_t = T_mod._compute_ece10(p, lbls_np)
        obj_t = nll + 2.0 * ece_t
        if obj_t < best_obj:
            best_obj = obj_t
            best_t = float(t_cand)
            best_ece = float(ece_t)
    return best_t, best_ece


def _load_pkl_if_exists(p: Path) -> List[Any]:
    if not p.is_file():
        return []
    with p.open("rb") as f:
        obj = pickle.load(f)
    return list(obj) if isinstance(obj, (list, tuple)) else []


def _prepare_r5_groups(
    dagger5_dir: Path,
    split: str,
    T_mod: Any,
    max_samples_per_file: int = 0,
) -> List[Dict[str, Any]]:
    groups: List[Dict[str, Any]] = []
    if not dagger5_dir.is_dir():
        return groups
    for p in sorted(dagger5_dir.glob(f"dagger_r5_*_{split}.pkl")):
        raw = _load_pkl_if_exists(p)
        if max_samples_per_file > 0:
            raw = raw[:max_samples_per_file]
        tag = p.stem
        gs = T_mod.prepare_board_groups(raw, tag)
        # Attach canonical cad_source from raw entries
        raw_by_fx = {str(e.get("fixture_id", "")): _infer_cad_source(e) for e in raw}
        for g in gs:
            g["cad_source"] = raw_by_fx.get(g["fixture_id"], _infer_cad_source(g))
        groups.extend(gs)
    return groups


def _safe_find_applicable(sample: Dict[str, Any], find_fn: Any) -> Dict[int, Any]:
    try:
        return find_fn(sample)
    except Exception:
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 3 3-CAD Micro-Judge Trainer (v2.8 Classic + v3.1 VeriHGN).")
    parser.add_argument("--layout-lab-dir", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True, help="Dir with v3_layout_{train,val,test}.pkl, v3_critic_routed_train.pkl, v3_same_l2_prefs.json, ad/jlc micro pkls")
    parser.add_argument("--dagger-hist-dir", type=str, required=True, help="Dir with R2/R3/R4 DAgger pkls")
    parser.add_argument("--dagger5-dir", type=str, default="", help="Dir with 3-CAD dagger_r5_*_{train,val}.pkl files")
    parser.add_argument("--arch", type=str, choices=("v25", "v3"), required=True)
    parser.add_argument("--objective", type=str, choices=("copper", "balanced"), default="copper")
    parser.add_argument("--track", type=str, choices=("ft", "scratch"), required=True)
    parser.add_argument("--init-ckpt", type=str, default="")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--out-prefix", type=str, required=True)
    parser.add_argument("--num-layers", type=int, default=3, help="Used for arch=v3 (VeriHGN); arch=v25 is fixed L=4")
    parser.add_argument("--epochs", type=int, default=0, help="0 => auto (ft=14, scratch=26)")
    parser.add_argument("--steps-per-epoch", type=int, default=110)
    parser.add_argument("--boards-per-batch", type=int, default=8)
    parser.add_argument("--k-group", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0, help="0 => auto (ft=1.8e-4, scratch=3.2e-4)")
    parser.add_argument("--weight-decay", type=float, default=2.5e-2)
    parser.add_argument("--ema-decay", type=float, default=0.985)
    parser.add_argument("--synth-def-weight", type=float, default=0.0, help="0 => auto (ft=0.70, scratch=1.15)")
    parser.add_argument("--defect-pos-weight", type=float, default=6.0, help="Positive class boost for sparse 8-mode BCE")
    parser.add_argument("--jlc-upsample", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=0, help=">0 for fast CPU dry-run")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=202650)
    args = parser.parse_args()

    _setup_layout_lab_import(Path(args.layout_lab_dir))
    here_dir = str(Path(__file__).resolve().parent)
    if here_dir not in sys.path:
        sys.path.insert(0, here_dir)
    from src import layout_tensors as LT
    from src import train_critic_v3_verihgn as T_v3
    from src.critic_dataset import apply_degradation_modes, build_fixed_critic_eval_set, find_applicable_defects
    from src.model_critic_v25 import PCBLayoutCriticV25
    from model_critic_v31_verihgn import PCBLayoutCriticV31
    from src.train_critic_v2 import collate_pref_pair_batch, collate_synth_batch
    from src.train_critic_v25_dagger import evaluate_v25_synthetic

    if args.epochs <= 0:
        args.epochs = 14 if args.track == "ft" else 26
    if args.lr <= 0.0:
        args.lr = 1.8e-4 if args.track == "ft" else 3.2e-4
    if args.synth_def_weight <= 0.0:
        args.synth_def_weight = 0.70 if args.track == "ft" else 1.15

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    data_dir = Path(args.data_dir)
    dh_dir = Path(args.dagger_hist_dir)
    d5_dir = Path(args.dagger5_dir) if args.dagger5_dir else Path("")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load 3-CAD subcircuit pools for synthetic 8-mode defect localization
    train_k = _load_pkl_if_exists(data_dir / "v3_layout_train.pkl")
    val_k = _load_pkl_if_exists(data_dir / "v3_layout_val.pkl")
    test_k = _load_pkl_if_exists(data_dir / "v3_layout_test.pkl")
    ad_tr = _load_pkl_if_exists(data_dir / "ad_micro_train_v22_5gate.pkl")
    jlc_tr = _load_pkl_if_exists(data_dir / "jlc_micro_train_v2.pkl")
    jlc_va = _load_pkl_if_exists(data_dir / "jlc_micro_val_v2.pkl")

    # 2. Load historical DAgger R1–R4
    r1_tr = _load_pkl_if_exists(data_dir / "v3_critic_routed_train.pkl")
    r2_tr = _load_pkl_if_exists(dh_dir / "v3_phase3_dagger_train.pkl")
    r2_va = _load_pkl_if_exists(dh_dir / "v3_phase3_dagger_val.pkl")
    r3_tr = _load_pkl_if_exists(dh_dir / "dagger_r3_grpo_train.pkl")
    r3_va = _load_pkl_if_exists(dh_dir / "dagger_r3_grpo_val.pkl")
    r4_tr = _load_pkl_if_exists(dh_dir / "dagger_r4_v36_train.pkl")
    r4_va = _load_pkl_if_exists(dh_dir / "dagger_r4_v36_val.pkl")

    pref_path = data_dir / "v3_same_l2_prefs.json"
    pref_rows = json.loads(pref_path.read_text(encoding="utf-8")).get("train_pairs", []) if pref_path.is_file() else []

    if args.max_samples > 0:
        ms = args.max_samples
        train_k = train_k[:ms]
        val_k = val_k[: max(8, ms // 2)]
        test_k = test_k[: max(8, ms // 2)]
        ad_tr = ad_tr[:ms]
        jlc_tr = jlc_tr[:ms]
        jlc_va = jlc_va[: max(6, ms // 2)]
        r1_tr = r1_tr[: max(4, ms // 4)]
        r2_tr = r2_tr[: max(4, ms // 4)]
        r2_va = r2_va[: max(4, ms // 4)]
        r3_tr = r3_tr[: max(4, ms // 4)]
        r3_va = r3_va[: max(4, ms // 4)]
        r4_tr = r4_tr[: max(4, ms // 4)]
        r4_va = r4_va[: max(4, ms // 4)]
        pref_rows = [r for r in pref_rows if r["winner_idx"] < len(train_k) and r["loser_idx"] < len(train_k)]

    # 3. Build val pools first so we can enforce zero-leakage filtering on train!
    val_kicad_296 = (
        T_v3.prepare_board_groups(r3_va, "r3_val")
        + T_v3.prepare_board_groups(r2_va, "r2_ctmc", pool_prefix="v3_ctmc")
        + T_v3.prepare_board_groups(r2_va, "r2_5d", pool_prefix="v3_5d")
        + T_v3.prepare_board_groups(r4_va, "r4_val")
    )
    for g in val_kicad_296:
        g["cad_source"] = "kicad"

    val_r5_3cad = _prepare_r5_groups(d5_dir, "val", T_v3, max_samples_per_file=(max(6, args.max_samples // 3) if args.max_samples > 0 else 0))

    heldout_keys: Set[Tuple[str, str]] = set()
    heldout_fxs: Set[str] = set()
    for g in val_kicad_296 + val_r5_3cad:
        heldout_keys.add(_sample_key(g["sample"]))
        if g.get("fixture_id"):
            heldout_fxs.add(str(g["fixture_id"]))
    for s in val_k + test_k + jlc_va:
        heldout_keys.add(_sample_key(s))

    # 4. Build deduplicated 3-CAD DAgger train pool (with zero-leakage guard & 2x JLC upsampling!)
    hist_tr_groups = (
        T_v3.prepare_board_groups(r1_tr, "r1")
        + T_v3.prepare_board_groups(r2_tr, "r2")
        + T_v3.prepare_board_groups(r3_tr, "r3", max_step_filter=60)
        + T_v3.prepare_board_groups(r4_tr, "r4")
    )
    for g in hist_tr_groups:
        g["cad_source"] = "kicad"

    r5_tr_groups = _prepare_r5_groups(d5_dir, "train", T_v3, max_samples_per_file=(max(8, args.max_samples // 2) if args.max_samples > 0 else 0))

    # Zero-leakage filter
    raw_tr_all = hist_tr_groups + r5_tr_groups
    tr_groups_clean: List[Dict[str, Any]] = []
    n_leak_dropped = 0
    for g in raw_tr_all:
        sk = _sample_key(g["sample"])
        if sk in heldout_keys or (g.get("fixture_id") and str(g["fixture_id"]) in heldout_fxs):
            n_leak_dropped += 1
            continue
        tr_groups_clean.append(g)

    # Upsample JLC 2x (and ensure R5 3-CAD gets strong representation alongside R1-R4!)
    tr_groups: List[Dict[str, Any]] = []
    for g in tr_groups_clean:
        tr_groups.append(g)
        if g.get("cad_source") == "jlc":
            for _ in range(max(0, args.jlc_upsample - 1)):
                tr_groups.append(g)
        elif g.get("cad_source") == "ad26":
            # Mild 2x boost for AD26 R5 boards so 3-CAD stays well-balanced vs KiCad R1–R4
            tr_groups.append(g)

    cad_tr_counts = Counter(g.get("cad_source", "kicad") for g in tr_groups)
    cad_r5_val_counts = Counter(g.get("cad_source", "kicad") for g in val_r5_3cad)

    cu_var_pool = [g for g in tr_groups if g["has_cu_var"]] or tr_groups
    via_ref_pool = [g for g in tr_groups if not g["has_cu_var"]] or tr_groups

    # 5. Build 3-CAD synthetic 8-defect pool (with zero-leakage guard & 2x JLC upsample!)
    synth_pool: List[Dict[str, Any]] = []
    for s in train_k[: min(len(train_k), 4500)]:
        if _sample_key(s) not in heldout_keys:
            synth_pool.append(s)
    for s in ad_tr[: min(len(ad_tr), 2500)]:
        if _sample_key(s) not in heldout_keys:
            synth_pool.append(s)
    for s in jlc_tr:
        if _sample_key(s) not in heldout_keys:
            for _ in range(max(1, args.jlc_upsample)):
                synth_pool.append(s)

    app_cache = [_safe_find_applicable(s, find_applicable_defects) for s in synth_pool]
    valid_synth_idxs = [i for i, a in enumerate(app_cache) if a]

    mpm = 12 if args.max_samples > 0 else 70
    val_synth_eval = build_fixed_critic_eval_set(val_k[: min(len(val_k), 450)], max_per_mode=mpm, seed=202636)
    test_synth_eval = build_fixed_critic_eval_set(test_k[: min(len(test_k), 450)], max_per_mode=mpm, seed=202637)
    jlc_val_synth_eval = build_fixed_critic_eval_set(jlc_va[: min(len(jlc_va), 250)], max_per_mode=min(mpm, 40), seed=202638) if jlc_va else []

    # 6. Instantiate model (exact production contract: v25 L=4 OR VeriHGN v3.1 L=3 interleaved!)
    if args.arch == "v25":
        model: nn.Module = PCBLayoutCriticV25(cond_dim=LT.COND_DIM, hidden_dim=128, num_layers=4, dropout=0.25).to(device)
    else:
        model = PCBLayoutCriticV31(cond_dim=LT.COND_DIM, hidden_dim=128, grid_dim=64, num_layers=args.num_layers, dropout=0.25).to(device)

    if args.track == "ft":
        if not args.init_ckpt or not Path(args.init_ckpt).is_file():
            raise FileNotFoundError(f"Track=ft requires valid --init-ckpt, got: {args.init_ckpt}")
        ck0 = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["state_dict"])
        with torch.no_grad():
            model.score_inv_temp.fill_(1.0)
        print(f"[{args.out_prefix}] Warm-started from {args.init_ckpt} (all layers unfrozen, score_inv_temp=1.0)", flush=True)

    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    pref_params = [p for n, p in model.named_parameters() if n.startswith("pref_") and p.requires_grad]
    bb_params = [p for n, p in model.named_parameters() if not n.startswith("pref_") and p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": args.lr},
            {"params": pref_params, "lr": args.lr * 0.8},
        ],
        weight_decay=args.weight_decay,
    )

    warmup_ep = 1 if args.track == "ft" else 2
    def _lr_lambda(ep_idx: int) -> float:
        # ep_idx is 0-based epoch index
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(warmup_ep + 1)
        prog = float(ep_idx - warmup_ep) / float(max(1, args.epochs - warmup_ep))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[{args.out_prefix}] arch={args.arch}(L={args.num_layers if args.arch=='v3' else 4}) obj={args.objective} "
        f"track={args.track} params={n_params:,} dev={device} | "
        f"tr_groups={len(tr_groups)} (dropped_leak={n_leak_dropped}, cad={dict(cad_tr_counts)}, cu_var={len(cu_var_pool)}) | "
        f"val_k296={len(val_kicad_296)} val_r5_3cad={len(val_r5_3cad)} (cad={dict(cad_r5_val_counts)}) | "
        f"synth_3cad={len(valid_synth_idxs)} pos_w={args.defect_pos_weight:.1f} def_w={args.synth_def_weight:.2f} | "
        f"ep={args.epochs}x{args.steps_per_epoch}",
        flush=True,
    )

    def _eval_all(ev_m: nn.Module) -> Tuple[Dict[str, Any], Dict[str, Any], float, float, float]:
        vk, dk, yk = evaluate_groups_detailed(ev_m, val_kicad_296, device, args.objective, T_v3, LT)
        vr, dr, yr = evaluate_groups_detailed(ev_m, val_r5_3cad, device, args.objective, T_v3, LT) if val_r5_3cad else (vk, np.zeros(0), np.zeros(0))
        t_joint, ece_joint = _calibrate_joint_temp([dk, dr], [yk, yr], T_v3)
        sv = evaluate_v25_synthetic(ev_m, val_synth_eval, device)
        s_comb = 0.50 * vk["s_val"] + 0.50 * vr["s_val"] if val_r5_3cad else vk["s_val"]
        return vk, vr, float(s_comb), float(ece_joint), float(sv["macro_node_auc"])

    ckpt_path = out_dir / f"best_{args.out_prefix}.pt"
    best_key = (-1, -1e9)
    t0 = time.perf_counter()

    if args.track == "ft":
        vk0, vr0, sc0, ece0, auc0 = _eval_all(ema_model)
        g0 = 1 if (ece0 <= 0.040 and auc0 >= 0.86) else 0
        best_key = (g0, sc0)
        torch.save(
            {"state_dict": ema_model.state_dict(), "arch": args.arch, "num_layers": args.num_layers, "epoch": 0, "gate_ok": bool(g0), "s_comb": sc0},
            ckpt_path,
        )
        print(
            f"  [{args.out_prefix} Ep  0 INIT] S_comb={sc0:+.4f} (K296={vk0['s_val']:+.4f}, R5={vr0['s_val']:+.4f}) "
            f"gate={g0} | K296_T2CuR={vk0['top2_cu_regret']:.4f} R5_T2CuR={vr0['top2_cu_regret']:.4f} "
            f"ECE_j={ece0:.4f} AUC={auc0:.4f}",
            flush=True,
        )

    b_cu = max(1, args.boards_per_batch // 2)
    b_via = max(1, args.boards_per_batch - b_cu)
    pref_order = rng.permutation(len(pref_rows)) if pref_rows else np.array([], dtype=np.int64)
    pref_cursor = 0
    ema_warmup_ep = 2 if args.track == "ft" else 4

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss_sum = 0.0
        ep_def_sum = 0.0
        cur_ema = args.ema_decay if ep >= ema_warmup_ep else 0.0

        for _ in range(args.steps_per_epoch):
            opt.zero_grad(set_to_none=True)

            picked_cu = [cu_var_pool[int(i)] for i in rng.integers(0, len(cu_var_pool), size=b_cu)]
            picked_via = [via_ref_pool[int(i)] for i in rng.integers(0, len(via_ref_pool), size=b_via)]
            gb = _collate_board_group_batch_obj(
                picked_cu + picked_via,
                k_group=args.k_group,
                rng=rng,
                objective=args.objective,
                T_mod=T_v3,
                augment_c4=True,
                pose_jitter=0.004 if args.max_samples == 0 else 0.0,
            )

            scores_f, _, aux_f, _ = model.forward_batch(
                gb["cond"].to(device),
                gb["pose"].to(device),
                gb["adj"].to(device),
                node_mask=gb["node_mask"].to(device),
                mov_mask=gb["mov_mask"].to(device),
                detach_pref=True,
            )
            l_list, _ = compute_listwise_composite_loss_v31(scores_f, aux_f, gb, device, objective=args.objective)
            step_loss = l_list

            # Positive-weighted 3-CAD 8-mode synthetic defect supervision (fixes sparse BCE gradient collapse!)
            if valid_synth_idxs:
                s_items = []
                n_pick = min(24, len(valid_synth_idxs))
                for si in rng.choice(valid_synth_idxs, size=n_pick, replace=False):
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
                def_neg_t = sbd["def_neg"].to(device)
                pos_w = 1.0 + (float(args.defect_pos_weight) - 1.0) * def_neg_t
                l_dp = (F.binary_cross_entropy_with_logits(dp, torch.zeros_like(dp), reduction="none") * smm_e).sum() / (smm.sum() * 8.0 + 1e-6)
                l_dn = (F.binary_cross_entropy_with_logits(dn, def_neg_t, reduction="none") * pos_w * smm_e).sum() / (smm.sum() * 8.0 + 1e-6)
                l_def = l_dp + l_dn
                step_loss = step_loss + 0.14 * l_s_rank + float(args.synth_def_weight) * l_def
                ep_def_sum += float(l_def.item())

            if len(pref_order) >= 8:
                p_bs = min(20, len(pref_order))
                p_idxs = [int(pref_order[(pref_cursor + j) % len(pref_order)]) for j in range(p_bs)]
                pref_cursor = (pref_cursor + p_bs) % len(pref_order)
                pb_d = collate_pref_pair_batch([pref_rows[j] for j in p_idxs], train_k, rng=rng, augment_c4=True)
                _, _, _, pr_w = model.forward_batch(pb_d["w_cond"].to(device), pb_d["w_pose"].to(device), pb_d["w_adj"].to(device), node_mask=pb_d["w_nm"].to(device), mov_mask=pb_d["w_mm"].to(device), detach_pref=True)
                _, _, _, pr_l = model.forward_batch(pb_d["l_cond"].to(device), pb_d["l_pose"].to(device), pb_d["l_adj"].to(device), node_mask=pb_d["l_nm"].to(device), mov_mask=pb_d["l_mm"].to(device), detach_pref=True)
                pw = pb_d["weight"].to(device)
                step_loss = step_loss + 0.25 * ((F.softplus(-(pr_w - pr_l)) * pw).sum() / (pw.sum() + 1e-6))

            step_loss.backward()
            torch.nn.utils.clip_grad_norm_(bb_params, 1.5)
            torch.nn.utils.clip_grad_norm_(pref_params, 1.5)
            opt.step()
            T_v3._update_ema(ema_model, model, cur_ema)
            ep_loss_sum += float(l_list.item())

        sched.step()
        ev_m = ema_model if ep >= ema_warmup_ep else model
        vk, vr, s_comb, ece_j, auc_v = _eval_all(ev_m)
        gate_ok = 1 if (ece_j <= 0.040 and auc_v >= 0.86) else 0
        cur_key = (gate_ok, s_comb)
        tag = ""
        if cur_key > best_key or not ckpt_path.exists():
            best_key = cur_key
            tag = " *BEST*"
            torch.save(
                {
                    "state_dict": ev_m.state_dict(),
                    "arch": args.arch,
                    "objective": args.objective,
                    "track": args.track,
                    "num_layers": args.num_layers if args.arch == "v3" else 4,
                    "epoch": ep,
                    "gate_ok": bool(gate_ok),
                    "s_comb": s_comb,
                },
                ckpt_path,
            )
        print(
            f"  [{args.out_prefix} Ep {ep:2d}/{args.epochs}] ({time.perf_counter()-t0:.0f}s) "
            f"L={ep_loss_sum/args.steps_per_epoch:.3f} Def={ep_def_sum/args.steps_per_epoch:.3f} | "
            f"S_comb={s_comb:+.4f} (K296={vk['s_val']:+.4f}, R5={vr['s_val']:+.4f}) gate={gate_ok} | "
            f"K296(CuR2={vk['top2_cu_regret']:.4f},ViaR={vk['top2_via_regret']:+.2f},Acc={100*vk['pair_acc']:.1f}%) "
            f"R5(CuR2={vr['top2_cu_regret']:.4f},ViaR={vr['top2_via_regret']:+.2f},Acc={100*vr['pair_acc']:.1f}%) "
            f"ECE_j={ece_j:.4f} AUC={auc_v:.4f}{tag}",
            flush=True,
        )

    # 7. Reload best ckpt, bake joint temperature across K296 + R5_3CAD, evaluate per-CAD, and export strict ONNX!
    best_ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if args.arch == "v25":
        best_model: nn.Module = PCBLayoutCriticV25(cond_dim=LT.COND_DIM, hidden_dim=128, num_layers=4, dropout=0.25)
    else:
        best_model = PCBLayoutCriticV31(cond_dim=LT.COND_DIM, hidden_dim=128, grid_dim=64, num_layers=args.num_layers, dropout=0.25)
    best_model.load_state_dict(best_ck["state_dict"])
    best_model.to(device)

    _, dk_pre, yk_pre = evaluate_groups_detailed(best_model, val_kicad_296, device, args.objective, T_v3, LT)
    _, dr_pre, yr_pre = evaluate_groups_detailed(best_model, val_r5_3cad, device, args.objective, T_v3, LT) if val_r5_3cad else (None, np.zeros(0), np.zeros(0))
    t_star, _ = _calibrate_joint_temp([dk_pre, dr_pre], [yk_pre, yr_pre], T_v3)
    with torch.no_grad():
        best_model.score_inv_temp.fill_(1.0 / max(0.25, t_star))

    vk_post, dk_post, yk_post = evaluate_groups_detailed(best_model, val_kicad_296, device, args.objective, T_v3, LT)
    vr_post, dr_post, yr_post = evaluate_groups_detailed(best_model, val_r5_3cad, device, args.objective, T_v3, LT) if val_r5_3cad else (vk_post, np.zeros(0), np.zeros(0))
    _, ece_joint_post = _calibrate_joint_temp([dk_post, dr_post], [yk_post, yr_post], T_v3)

    val_r5_by_cad: Dict[str, Any] = {}
    for cad in ("kicad", "ad26", "jlc"):
        sub = [g for g in val_r5_3cad if g.get("cad_source") == cad]
        if sub:
            val_r5_by_cad[cad] = evaluate_groups_detailed(best_model, sub, device, args.objective, T_v3, LT)[0]

    sv_val = evaluate_v25_synthetic(best_model, val_synth_eval, device)
    sv_test = evaluate_v25_synthetic(best_model, test_synth_eval, device)
    sv_jlc = evaluate_v25_synthetic(best_model, jlc_val_synth_eval, device) if jlc_val_synth_eval else {}

    torch.save(
        {
            "state_dict": best_model.state_dict(),
            "arch": args.arch,
            "objective": args.objective,
            "track": args.track,
            "num_layers": args.num_layers if args.arch == "v3" else 4,
            "epoch": int(best_ck["epoch"]),
            "baked_temperature": float(t_star),
            "val_kicad_296": vk_post,
            "val_r5_3cad": vr_post,
            "val_r5_by_cad": val_r5_by_cad,
            "test_synth_kicad": sv_test,
        },
        ckpt_path,
    )

    onnx_path = out_dir / f"{args.out_prefix}.onnx"
    verify_groups = (val_r5_3cad[:20] + val_kicad_296[:20]) if val_r5_3cad else val_kicad_296[:40]
    onnx_info = T_v3.export_and_verify_critic_onnx_strict(best_model, test_k, verify_groups, onnx_path, max_mb_gate=6.0, max_diff_gate=2e-5)

    summary = {
        "out_prefix": args.out_prefix,
        "arch": args.arch,
        "objective": args.objective,
        "track": args.track,
        "num_layers": args.num_layers if args.arch == "v3" else 4,
        "num_params": int(n_params),
        "train_elapsed_sec": round(time.perf_counter() - t0, 1),
        "best_epoch": int(best_ck["epoch"]),
        "passed_val_hard_gate": bool(best_ck.get("gate_ok", False)),
        "baked_temperature": round(float(t_star), 4),
        "ece_joint_post": round(float(ece_joint_post), 4),
        "train_cad_groups": dict(cad_tr_counts),
        "val_r5_cad_groups": dict(cad_r5_val_counts),
        "leak_dropped": int(n_leak_dropped),
        "val_kicad_296": vk_post,
        "val_r5_3cad": vr_post,
        "val_r5_by_cad": val_r5_by_cad,
        "val_synth_kicad": sv_val,
        "test_synth_kicad": sv_test,
        "val_synth_jlc": sv_jlc,
        "onnx_verification": onnx_info,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / f"{args.out_prefix}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[{args.out_prefix} DONE in {summary['train_elapsed_sec']}s] ep={summary['best_epoch']} gate={summary['passed_val_hard_gate']} "
        f"T={t_star:.3f} | K296(S={vk_post['s_val']:+.4f},Acc={100*vk_post['pair_acc']:.1f}%,CuR2={vk_post['top2_cu_regret']:.4f}) "
        f"| R5(S={vr_post['s_val']:+.4f},Acc={100*vr_post['pair_acc']:.1f}%,CuR2={vr_post['top2_cu_regret']:.4f}) "
        f"| TestAUC={sv_test['macro_node_auc']:.4f} | ONNX={onnx_info['size_mb']}MB diff={onnx_info['max_abs_diff_all']:.2e} unsafe={onnx_info['non_safe_ops']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
