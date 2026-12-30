# -*- coding: utf-8 -*-
r"""OXME V4 Audited Sense v3 Trainer (`SubcircuitGPSv2`, exact 1,644,081 params, 20 pure-Rust ops, 6.36 MB).

Implements ALL V4 HTML Audit fixes (`research/reports/V4_ALGORITHM_HTML_AUDIT.md`):
  - O4       : Deduplicated global-C TAM margins (`c_global` on unique `k_tr+ad_tr+jlc_tr`) with
               zeroed diagonal before `+ np.eye` & capped off-diagonal `1.0` (fixes 3-5x self-loop bug!).
  - O5       : `OptComp-Lite` renormalizes `adj_m` rows after masking `gv`, sets `attn_mask_m[:, gv] = -1e4`,
               and selects 2 distinct non-GND-preferred nets (eliminates row-sum <1 shortcut leakage!).
  - O6       : Deletes dead wasted `S25.compute_gt_multitask_loss_v25` compute.
  - O7/O8/O12: Pure `AdamW` & FAMO OFF for Track A FT; `HybridNorMuonAdamW` (`allow_fc1=False`, strictly
               excluding unembedding `graph_fc1.weight` & raw-input-skip `*_fc1`!) + 2-layer `SiLU` `aux_role_cnt`.
  - O2/O3/O10: Track B Scratch `PriorSafeFAMO` uses matched deterministic `eval()` pre/post probes on
               identical `b`, masked-inactive Jacobian, entropy floors, and `role >= 0.55` weight floor!
  - O9       : Replaces passive-deleted InfoNCE with **NetTAG Eq. (7) Cross-Stage InfoNCE**
               (`emb_pcb` <-> `emb_paired`) + false-negative masking (`cos(hist_i, hist_j) > 0.95` or same board)!
  - O11      : Lowers `hn_w = 0.03`, disables TAM in Stage-2 Head FT (clean calibration pass recovering
               AD/JLC `diff_pair_leg`!), and uses `dropout=0.16, epochs=36` on Scratch!
  - R3/R7    : Uses Song et al. `unbiased_card_hsic_loss(normalize_cka=True)` instead of biased `cdist` HSIC.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
V4_ROOT = HERE.parent
PIPELINES_ROOT = V4_ROOT.parent
OXME_ROOT = PIPELINES_ROOT.parent.parent
for _p in (str(V4_ROOT), str(PIPELINES_ROOT / "draft_sense")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.losses_ranking_v4 import unbiased_card_hsic_loss  # noqa: E402
from common.optimizers_v4 import (  # noqa: E402
    HybridNorMuonAdamW,
    PriorSafeFAMO,
    build_clean_param_groups_v4,
)
import train_sense_v25 as S25  # noqa: E402


def _js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-9) -> float:
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log(np.clip(p, eps, 1.0) / np.clip(m, eps, 1.0))))
    kl_qm = float(np.sum(q * np.log(np.clip(q, eps, 1.0) / np.clip(m, eps, 1.0))))
    return math.sqrt(max(0.0, 0.5 * (kl_pm + kl_qm)))


def precompute_bipartite_tam_margins_v4(
    unique_subgraphs: List[Dict[str, Any]],
    num_roles: int = 10,
    alpha: float = 0.25,
    beta: float = 0.12,
    eps_lap: float = 1e-3,
) -> Dict[str, Any]:
    """O4 Fixed Bipartite TAM (2206.12917): deduplicated `c_global` + zeroed diagonal before `+ I` + unit cap."""
    c_sum = np.zeros((num_roles, num_roles), dtype=np.float64)
    c_cnt = np.zeros((num_roles,), dtype=np.float64)
    d_cache: List[Optional[np.ndarray]] = []

    for sg in unique_subgraphs:
        nm = np.asarray(sg["node_mask"], dtype=np.bool_)
        rl = np.asarray(sg["role_labels"], dtype=np.int64)
        idx = np.where(nm & (rl >= 0) & (rl < num_roles))[0]
        if len(idx) == 0:
            d_cache.append(None)
            continue
        adj = np.asarray(sg["adj"], dtype=np.float32)  # [4, N, N]
        a0 = (adj[0] > 0).astype(np.float32)
        a1 = (adj[1] > 0).astype(np.float32)
        a3 = (adj[3] > 0).astype(np.float32)
        a_pp_full = (a0 @ a0) + (a0 @ a3 @ a0) + 0.25 * (a1 @ a1)
        a_pp = a_pp_full[np.ix_(idx, idx)].copy()
        # O4 FIX: Zero inflated diagonal (2..5) BEFORE binarizing/capping off-diagonal and adding unit + I!
        np.fill_diagonal(a_pp, 0.0)
        a_pp = np.clip(a_pp, 0.0, 1.0) + np.eye(len(idx), dtype=np.float32)
        p_pp = a_pp / np.clip(a_pp.sum(axis=1, keepdims=True), 1e-6, None)

        y_oh = np.zeros((len(idx), num_roles), dtype=np.float64)
        y_oh[np.arange(len(idx)), rl[idx]] = 1.0
        d_mat = (p_pp.astype(np.float64) @ y_oh + eps_lap) / (1.0 + num_roles * eps_lap)
        d_cache.append(d_mat)
        for loc_i, y_c in enumerate(rl[idx]):
            c_sum[y_c] += d_mat[loc_i]
            c_cnt[y_c] += 1.0

    c_global = np.full((num_roles, num_roles), 1.0 / float(num_roles), dtype=np.float64)
    for k in range(num_roles):
        if c_cnt[k] > 0:
            c_global[k] = c_sum[k] / c_cnt[k] + eps_lap
            c_global[k] /= c_global[k].sum()

    js_cc = np.zeros((num_roles, num_roles), dtype=np.float64)
    for a in range(num_roles):
        for b in range(num_roles):
            if a != b:
                js_cc[a, b] = _js_divergence(c_global[a], c_global[b])

    n_labeled_total = 0
    margin_abs_sum = 0.0
    for sg, d_mat in zip(unique_subgraphs, d_cache):
        n_tot = int(np.asarray(sg["node_feats"]).shape[0])
        m_full = np.zeros((n_tot, num_roles), dtype=np.float32)
        if d_mat is not None:
            nm = np.asarray(sg["node_mask"], dtype=np.bool_)
            rl = np.asarray(sg["role_labels"], dtype=np.int64)
            idx = np.where(nm & (rl >= 0) & (rl < num_roles))[0]
            for loc_i, node_i in enumerate(idx):
                yv = int(rl[node_i])
                dv = d_mat[loc_i]
                cy = c_global[yv]
                js_dc = _js_divergence(dv, cy)
                for t in range(num_roles):
                    if t == yv:
                        continue
                    ratio = (cy[yv] / max(dv[yv], 1e-6)) * (dv[t] / max(cy[t], 1e-6))
                    m_acm = -max(math.log(max(ratio, 1e-6)), 0.0)
                    m_adm = 0.0
                    if js_dc > 1e-6 and js_cc[t, yv] > 1e-6:
                        js_dt = _js_divergence(dv, c_global[t])
                        cos_a = (js_dc * js_dc + js_cc[t, yv] * js_cc[t, yv] - js_dt * js_dt) / (2.0 * js_dc * js_cc[t, yv])
                        cos_a = max(-1.0, min(1.0, cos_a))
                        m_adm = -(js_dc * cos_a) / max(js_cc[t, yv], 1e-4)
                    val = float(alpha * m_acm + beta * m_adm)
                    m_full[node_i, t] = max(-2.5, min(2.5, val))
            n_labeled_total += len(idx)
            margin_abs_sum += float(np.abs(m_full[idx]).mean())
        sg["_tam_margin"] = m_full

    return {
        "n_unique_subgraphs": len(unique_subgraphs),
        "n_labeled": n_labeled_total,
        "mean_abs_tam_margin": round(margin_abs_sum / max(1, len(unique_subgraphs)), 4),
    }


def _compute_optcomp_and_nettag_v4_aux(
    model: nn.Module,
    aux_optcomp: nn.Module,
    aux_role_cnt: nn.Module,
    S_mod: Any,
    rows: List[Dict[str, Any]],
    b: Dict[str, Any],
    graph_embs: torch.Tensor,
    dev: torch.device,
    rng: np.random.Generator,
    run_optcomp: bool,
    run_cross_stage: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """O5 + O9 + O12 Fixed Aux Losses (0 ONNX ops!):
    1. NetTAG 2-layer MLP role-count regression (`l_cnt`).
    2. Leak-free `OptComp-Lite` (`l_opt`): renormalizes affected rows of `adj_m` after masking `gv`,
       sets `attn_mask_m[:, gv] = -1e4`, and samples 2 non-GND-preferred nets when `len(inc) > 2`.
    3. NetTAG Eq. (7) Cross-Stage InfoNCE (`l_con`): aligns PCB-only view (`sch_dropout=1.0`) vs
       Paired SCH+PCB view (`sch_dropout=0.0`) with false-negative masking for identical boards / `cos(hist) > 0.95`!
    """
    zero = graph_embs.new_tensor(0.0)
    cnt_tgt = torch.log1p(b["graph_hists"].float().clamp_min(0.0))
    l_cnt = F.smooth_l1_loss(aux_role_cnt(graph_embs.float()), cnt_tgt, beta=0.25)

    # 1. Leak-free OptComp-Lite (O5 FIX!)
    l_opt = zero
    if run_optcomp and len(rows) >= 4:
        nf_m = b["node_feats"].clone()
        adj_m = b["adj"].clone()
        attn_m = b["attn_mask"].clone()
        net_pairs: List[Tuple[int, int]] = []
        pair_tgts: List[int] = []
        for (s_idx, e_idx), sg in zip(b["graph_slices"], rows):
            nm = np.asarray(sg["node_mask"], dtype=np.bool_)
            rl = np.asarray(sg["role_labels"], dtype=np.int64)
            adj_np = np.asarray(sg["adj"], dtype=np.float32)
            cands = np.where(nm & (rl >= 0) & (rl < 10))[0]
            if len(cands) == 0:
                continue
            rng.shuffle(cands)
            for loc_v in cands:
                inc_non_gnd = np.where((adj_np[0, loc_v] + adj_np[1, loc_v]) > 0)[0]
                inc_all = np.where((adj_np[0, loc_v] + adj_np[1, loc_v] + adj_np[2, loc_v]) > 0)[0]
                if len(inc_all) < 2:
                    continue
                if len(inc_non_gnd) >= 2:
                    chosen = rng.choice(inc_non_gnd, size=2, replace=False)
                else:
                    chosen = rng.choice(inc_all, size=2, replace=False)
                gv = s_idx + int(loc_v)
                nf_m[gv] = 0.0
                adj_m[:, gv, :] = 0.0
                adj_m[:, :, gv] = 0.0
                # O5 FIX: Re-normalize affected incident rows so row-sum stays 1.0 (zero shortcut leak!)
                for r in range(adj_m.shape[0]):
                    row_sums = adj_m[r, s_idx:e_idx, s_idx:e_idx].sum(dim=-1, keepdim=True)
                    has_edge = row_sums > 1e-6
                    adj_m[r, s_idx:e_idx, s_idx:e_idx] = torch.where(
                        has_edge,
                        adj_m[r, s_idx:e_idx, s_idx:e_idx] / row_sums.clamp_min(1e-6),
                        adj_m[r, s_idx:e_idx, s_idx:e_idx],
                    )
                # O5 FIX: Mask deleted node `gv` out of Global MHSA attention!
                attn_m[:, gv] = -1e4
                attn_m[gv, :] = -1e4
                attn_m[gv, gv] = 0.0  # Keep self-slot finite for softmax stability
                net_pairs.append((s_idx + int(chosen[0]), s_idx + int(chosen[1])))
                pair_tgts.append(int(rl[loc_v]))
                break

        if net_pairs:
            h_m = model.encode(nf_m, adj_m, attn_mask=attn_m)
            idx_a = torch.tensor([p[0] for p in net_pairs], dtype=torch.long, device=dev)
            idx_b = torch.tensor([p[1] for p in net_pairs], dtype=torch.long, device=dev)
            ha, hb = h_m[idx_a], h_m[idx_b]
            pair_h = torch.cat([ha + hb, (ha - hb).abs()], dim=-1)
            tgt_t = torch.tensor(pair_tgts, dtype=torch.long, device=dev)
            l_opt = F.cross_entropy(aux_optcomp(pair_h), tgt_t, label_smoothing=0.04)

    # 2. NetTAG Eq. (7) Cross-Stage InfoNCE: PCB-only <-> Paired(SCH+PCB) with false-negative masking! (O9 FIX!)
    l_con = zero
    if run_cross_stage:
        paired_rows = [sg for sg in rows if bool(sg.get("has_sch"))]
        if len(paired_rows) >= 6:
            # Cap at 24 paired subgraphs per step to keep cost low
            if len(paired_rows) > 24:
                sel = rng.choice(len(paired_rows), size=24, replace=False)
                paired_rows = [paired_rows[int(i)] for i in sel]
            b_pcb = S_mod.collate_block_diagonal_v2(paired_rows, dev, sch_dropout_p=1.0, edge_drop_p=0.0)
            b_sch = S_mod.collate_block_diagonal_v2(paired_rows, dev, sch_dropout_p=0.0, edge_drop_p=0.0)
            h_pcb = model.encode(b_pcb["node_feats"], b_pcb["adj"], attn_mask=b_pcb["attn_mask"])
            h_sch = model.encode(b_sch["node_feats"], b_sch["adj"], attn_mask=b_sch["attn_mask"])
            e_pcb = model.forward_graph_embeddings(h_pcb, b_pcb["graph_slices"]).float()
            e_sch = model.forward_graph_embeddings(h_sch, b_sch["graph_slices"]).float()
            bsz = e_pcb.shape[0]
            logits = torch.matmul(e_pcb, e_sch.t()) / 0.15

            # O9 FIX: Mask false negatives (same board_id or nearly identical role histogram cos > 0.95)!
            hn = F.normalize(b_pcb["graph_hists"].float() + 1e-6, dim=-1)
            hist_sim = torch.matmul(hn, hn.t())
            eye = torch.eye(bsz, dtype=torch.bool, device=dev)
            same_bid = torch.zeros((bsz, bsz), dtype=torch.bool, device=dev)
            bids = [str(sg.get("board_id", "")) for sg in paired_rows]
            for i in range(bsz):
                for j in range(bsz):
                    if i != j and bids[i] and bids[i] == bids[j]:
                        same_bid[i, j] = True
            fn_mask = (~eye) & ((hist_sim > 0.95) | same_bid)
            logits_m = logits.masked_fill(fn_mask, -1e4)
            labels = torch.arange(bsz, device=dev, dtype=torch.long)
            l_con = 0.5 * (F.cross_entropy(logits_m, labels) + F.cross_entropy(logits_m.t(), labels))

    return l_opt, l_con, l_cnt


def compute_sense_v3_primary_and_aux(
    role_logits: torch.Tensor,
    own_logits: torch.Tensor,
    graph_embs: torch.Tensor,
    prior_out: torch.Tensor,
    b: Dict[str, Any],
    tam_margin_batch: Optional[torch.Tensor],
    cad_ids: List[int],
    class_weights: torch.Tensor,
    masked_smoothed_ce_fn: Any,
    dev: torch.device,
    focal_gamma: float = 1.25,
    label_smoothing: float = 0.04,
    parent_embs: Optional[torch.Tensor] = None,
    emb_anchor_weight: float = 0.0,
    w_hsic: float = 0.08,
    hn_w: float = 0.03,
    hn_margin: float = 0.45,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """O6 + O11 + R3/R7 Fixed Sense v3 primary & aux losses (zero wasted dead v25 compute!)."""
    mask = b["node_mask"]
    r_logits_m = role_logits[mask].float()
    r_targets_m = b["role_labels"][mask]
    r_logits_eff = (r_logits_m + tam_margin_batch[mask].float()) if tam_margin_batch is not None else r_logits_m

    loss_role = S25.compute_uniform_focal_role_loss(
        r_logits_eff, r_targets_m, class_weights=class_weights.float(),
        gamma=focal_gamma, label_smoothing=label_smoothing,
    )
    hn_mask = (r_targets_m == S25.PULL_BIAS_SERIES_IDX) | (r_targets_m == S25.OTHER_ROLE_IDX)
    if hn_mask.any() and hn_w > 0.0:
        hn_l = r_logits_m[hn_mask]
        hn_true = hn_l.gather(1, r_targets_m[hn_mask].unsqueeze(1)).squeeze(1)
        loss_role = loss_role + float(hn_w) * F.relu(hn_l[:, S25.DIFF_PAIR_LEG_IDX] - hn_true + float(hn_margin)).mean()

    # Ownership loss (O6: NO redundant dead compute!)
    own_f = own_logits.float()
    ov = b["own_valid"]
    has_own = bool(ov.any()) or (b["pin_pack"] is not None) or (b["ic_pack"] is not None)
    if ov.any():
        o_l = own_f[ov]
        o_y = b["own_labels"][ov].float()
        o_w = torch.where(b["own_shared"][ov], 2.0, 1.0)
        bce = F.binary_cross_entropy_with_logits(o_l, o_y, reduction="none")
        pm, nm_o = o_y > 0.5, ~(o_y > 0.5)
        l_pos = (bce[pm] * o_w[pm]).sum() / o_w[pm].sum().clamp_min(1.0) if pm.any() else o_l.new_tensor(0.0)
        l_neg = (bce[nm_o] * o_w[nm_o]).sum() / o_w[nm_o].sum().clamp_min(1.0) if nm_o.any() else o_l.new_tensor(0.0)
        l_bce = 0.5 * l_pos + 0.5 * l_neg
        if pm.any() and nm_o.any():
            ps, ns = o_l[pm], o_l[nm_o]
            if ps.numel() > 256:
                ps = ps[torch.randperm(ps.numel(), device=dev)[:256]]
            if ns.numel() > 512:
                ns = ns[torch.randperm(ns.numel(), device=dev)[:512]]
            l_auc = F.softplus(ns.unsqueeze(0) - ps.unsqueeze(1)).mean()
        else:
            l_auc = o_l.new_tensor(0.0)
    else:
        l_bce = l_auc = r_logits_m.new_tensor(0.0)
    if b["pin_pack"] is not None:
        pi, pm_p, pt, pw_p = b["pin_pack"]
        l_pin = masked_smoothed_ce_fn(own_f[pi].masked_fill(~pm_p, -1e4), pm_p, pt, pw_p, eps=0.05)
    else:
        l_pin = r_logits_m.new_tensor(0.0)
    if b["ic_pack"] is not None:
        ii, ipm, icm, it_ic, iw_ic = b["ic_pack"]
        ic_sc = (torch.logsumexp(own_f[ii].masked_fill(~ipm, -1e4) * 2.0, dim=-1) * 0.5).masked_fill(~icm, -1e4)
        l_ic = masked_smoothed_ce_fn(ic_sc, icm, it_ic, iw_ic, eps=0.05)
    else:
        l_ic = r_logits_m.new_tensor(0.0)
    loss_own = 0.85 * l_bce + 0.85 * l_auc + 0.70 * l_pin + 1.30 * l_ic

    # Prior loss
    pr_f = prior_out.float()
    pv = b["prior_valid"]
    has_prior = bool(pv.any())
    if has_prior:
        td = b["prior_dist_mm"][pv].float()
        l_d = F.smooth_l1_loss(pr_f[pv, 0], torch.log1p(td), beta=0.15) + 0.12 * F.smooth_l1_loss(torch.expm1(pr_f[pv, 0].clamp(-1.0, 4.0)), td, beta=1.0)
        l_lay = F.binary_cross_entropy_with_logits(pr_f[pv, 5], b["prior_same_layer"][pv].float())
        ov_m = pv & (b["prior_orient"] >= 0)
        l_ori = F.cross_entropy(pr_f[ov_m, 1:4], b["prior_orient"][ov_m], label_smoothing=0.08) if ov_m.any() else r_logits_m.new_tensor(0.0)
        cv_m = pv & (b["prior_chain_rank"] >= 0.0)
        l_ch = F.binary_cross_entropy_with_logits(pr_f[cv_m, 4], b["prior_chain_rank"][cv_m].float()) if cv_m.any() else r_logits_m.new_tensor(0.0)
        loss_prior = l_d + 0.70 * l_ori + 0.40 * l_ch + 0.50 * l_lay
    else:
        loss_prior = r_logits_m.new_tensor(0.0)

    # Aux regularizers: graph_emb histogram + parent anchor + unbiased CARD-CKA
    emb_f = graph_embs.float()
    if emb_f.shape[0] >= 4:
        hn = F.normalize(b["graph_hists"].float() + 1e-6, dim=-1)
        loss_emb = F.mse_loss(torch.matmul(emb_f, emb_f.t()), torch.matmul(hn, hn.t()))
    else:
        loss_emb = r_logits_m.new_tensor(0.0)
    loss_emb_anc = (
        (1.0 - F.cosine_similarity(emb_f, parent_embs.float().detach(), dim=-1)).mean()
        if (parent_embs is not None and emb_anchor_weight > 0.0 and emb_f.shape[0] > 0)
        else r_logits_m.new_tensor(0.0)
    )
    if w_hsic > 0.0 and emb_f.shape[0] >= 8:
        cad_oh = F.one_hot(torch.tensor(cad_ids, dtype=torch.long, device=dev).clamp(0, 2), num_classes=3).float()
        loss_hsic = unbiased_card_hsic_loss(emb_f, cat_onehot=cad_oh, normalize_cka=True)
    else:
        loss_hsic = r_logits_m.new_tensor(0.0)

    l_vec = torch.stack([loss_role, loss_own, loss_prior])
    v_mask = torch.tensor([True, has_own, has_prior], dtype=torch.bool, device=dev)
    aux_total = 0.20 * loss_emb + float(emb_anchor_weight) * loss_emb_anc + float(w_hsic) * loss_hsic
    return l_vec, v_mask, aux_total, {
        "role": float(loss_role.item()), "own": float(loss_own.item()), "prior": float(loss_prior.item()),
        "emb": float(loss_emb.item()), "hsic": float(loss_hsic.item()),
    }


PERM_SPDX_SENSE = {
    "MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "BSD-1-Clause",
    "CC0-1.0", "Unlicense", "ISC", "MIT-0", "CERN-OHL-P-2.0",
    "CC-BY-4.0", "CC-BY-3.0", "0BSD", "WTFPL", "Zlib", "BSL-1.0",
    "Public Domain", "MIT License",
}

GPL3_EXTRA_SPDX_SENSE = {
    "GPL-3.0", "GPL-3.0-only", "GPL-3.0-or-later",
    "LGPL-3.0", "LGPL-3.0-only", "LGPL-3.0-or-later",
    "LGPL-2.1", "LGPL-2.1-only", "LGPL-2.1-or-later",
    "CC-BY-SA-4.0", "CC BY-SA 4.0",
}


def _load_v4_permissive_filter(
    v4_gold_json: Optional[str],
    license_audit_json: Optional[str],
    sense_data_dir: Optional[Path] = None,
    license_zone: str = "apache2",
) -> Tuple[Optional[Set[str]], Set[str]]:
    """Return `(allowed_zone_raw_ids_or_None, gold_high_grade_keys)`.

    Combines BOTH `license_audit_v4.json` AND `sense_data/manifest_v2.json`:
      - `apache2`: strictly permissive SPDX ONLY (`17,245` KiCad subgraphs, 0 copyleft/SA).
      - `gpl3`   : permissive + GPL-3.0-compatible (`GPL-3.0/LGPL-3.0/LGPL-2.1/CC-BY-SA-4.0`,
                   `18,324` KiCad subgraphs; strictly excludes CERN-OHL-S/W/1.2, CC-BY-SA-3.0, NC, AGPL).
    """
    allowed_spdx = PERM_SPDX_SENSE if license_zone == "apache2" else (PERM_SPDX_SENSE | GPL3_EXTRA_SPDX_SENSE)
    allowed_ids: Optional[Set[str]] = None
    if license_audit_json and Path(license_audit_json).is_file():
        la = json.loads(Path(license_audit_json).read_text(encoding="utf-8")).get("projects", {})
        allowed_ids = set()
        for pid, info in la.items():
            spdx = str(info.get("license_spdx") or "").strip()
            ok = (info.get("is_permissive") is True) if license_zone == "apache2" else (spdx in allowed_spdx)
            if ok:
                allowed_ids.add(pid.lower())
                if info.get("raw_id"):
                    allowed_ids.add(str(info["raw_id"]).lower())
                if "__" in pid:
                    allowed_ids.add(pid.split("__", 1)[1].lower())
        if sense_data_dir is not None:
            man_p = sense_data_dir / "manifest_v2.json"
            if man_p.is_file():
                man = json.loads(man_p.read_text(encoding="utf-8"))
                for b in man.get("boards") or []:
                    spdx = str(b.get("license_spdx") or "").strip()
                    bid = str(b.get("board_id") or "").strip().lower()
                    if bid and spdx in allowed_spdx:
                        allowed_ids.add(bid)

    gold_keys: Set[str] = set()
    if v4_gold_json and Path(v4_gold_json).is_file():
        g = json.loads(Path(v4_gold_json).read_text(encoding="utf-8"))
        for sc in g.get("subcircuits") or []:
            if float(sc.get("cal_scheme_grade", 0.0)) >= 3.8:
                rid = str(sc.get("raw_id", "")).lower()
                ic = str(sc.get("anchor_ic_ref", "")).upper()
                if rid and ic:
                    gold_keys.add(f"{rid}::{ic}")
    return allowed_ids, gold_keys


def main() -> int:
    ap = argparse.ArgumentParser(description="OXME V4 Audited Sense v3 Trainer.")
    ap.add_argument("--track", choices=["ft", "scratch"], required=True)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--base", type=str, required=True)
    ap.add_argument("--sense-data-dir", type=str, default="")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--init-ckpt", type=str, default="")
    ap.add_argument("--v4-gold-json", type=str, default="", help="Optional v4_sense_gold_overrides.json for gold upweighting")
    ap.add_argument("--license-audit-json", type=str, default="", help="Optional license_audit_v4.json to enforce zone-clean KiCad/AD/JLC filtering")
    ap.add_argument("--license-zone", choices=["apache2", "gpl3"], default="apache2", help="License zone boundary (apache2=pure permissive, gpl3=permissive+GPL3-compat)")
    ap.add_argument("--export-embeddings-for-index", type=str, default="")
    ap.add_argument("--epochs", type=int, default=0, help="0 => auto (ft=12, scratch=36)")
    ap.add_argument("--stage2-head-epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--lr-backbone", type=float, default=-1.0)
    ap.add_argument("--lr-heads", type=float, default=-1.0)
    ap.add_argument("--use-normuon", action="store_true", help="Scratch ONLY (O7 blocks NorMuon on FT)")
    ap.add_argument("--use-famo", action="store_true", help="Scratch ONLY with deterministic matched pre/post eval probe (O2)")
    ap.add_argument("--famo-every", type=int, default=4)
    ap.add_argument("--tam-alpha", type=float, default=0.25)
    ap.add_argument("--tam-beta", type=float, default=0.12)
    ap.add_argument("--hn-w", type=float, default=0.03)
    ap.add_argument("--w-optcomp", type=float, default=0.15)
    ap.add_argument("--w-nettag-con", type=float, default=0.10)
    ap.add_argument("--w-nettag-cnt", type=float, default=0.05)
    ap.add_argument("--w-hsic", type=float, default=0.08)
    ap.add_argument("--emb-anchor-weight", type=float, default=-1.0)
    ap.add_argument("--jlc-upsample", type=int, default=2)
    ap.add_argument("--early-stop-patience", type=int, default=8)
    ap.add_argument("--early-stop-min-ep", type=int, default=18)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--dry-run-cpu", action="store_true")
    args = ap.parse_args()

    is_scratch = (args.track == "scratch")
    use_normuon = bool(args.use_normuon and is_scratch)
    use_famo = bool(args.use_famo and is_scratch)

    epochs = args.epochs if args.epochs > 0 else (36 if is_scratch else 12)
    warmup_epochs = 2 if is_scratch else 1
    batch_size = args.batch_size if args.batch_size > 0 else (64 if is_scratch else 32)
    lr_bb = args.lr_backbone if args.lr_backbone > 0 else (9.0e-4 if is_scratch else 1.5e-5)
    lr_hd = args.lr_heads if args.lr_heads > 0 else (9.0e-4 if is_scratch else 7.5e-5)
    dropout = 0.16 if is_scratch else 0.12  # O11: lowered from 0.22 -> 0.16 to recover rare AD/JLC diff_pair_leg!
    edge_drop_p = 0.12 if is_scratch else 0.06
    ema_decay = 0.997 if is_scratch else 0.996
    emb_anchor_w = args.emb_anchor_weight if args.emb_anchor_weight >= 0 else (0.0 if is_scratch else 0.15)

    t0 = time.monotonic()
    dev = S25._resolve_device(args.device, args.dry_run_cpu)
    rng = S25.seed_all(args.seed)
    base = Path(args.base)
    sdir = Path(args.sense_data_dir) if args.sense_data_dir else (base / "sense_data")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"sense_v3_{args.track}"

    S, SubcircuitGPSv2, NUM_ROLES, ROLE_CLASSES = S25._import_gnn_lab(base)
    k_va = pickle.loads((sdir / "val_subgraphs_v2.pkl").read_bytes())
    k_te = pickle.loads((sdir / "test_subgraphs_v2.pkl").read_bytes())
    ad_tr_raw = pickle.loads((sdir / "ad_sense_train_v22.pkl").read_bytes())
    ad_va = pickle.loads((sdir / "ad_sense_val_v22.pkl").read_bytes())
    jlc_tr_raw = pickle.loads((sdir / "jlc_sense_train_v2.pkl").read_bytes())
    jlc_va = pickle.loads((sdir / "jlc_sense_val_v2.pkl").read_bytes())
    ad_ext = pickle.loads((sdir / "external_45_subgraphs_v2.pkl").read_bytes())
    k_tr_raw = k_va[:96] if args.dry_run_cpu else pickle.loads((sdir / "train_subgraphs_v2.pkl").read_bytes())

    allowed_ids, gold_keys = _load_v4_permissive_filter(
        args.v4_gold_json, args.license_audit_json, sense_data_dir=sdir, license_zone=args.license_zone
    )
    if allowed_ids is not None:
        before_k = len(k_tr_raw)
        k_tr_raw = [sg for sg in k_tr_raw if str(sg.get("board_id", "")).lower() in allowed_ids]
        print(f"[ZONE FILTER:{args.license_zone}] KiCad train subgraphs: {before_k} -> {len(k_tr_raw)}", flush=True)

    vis_audit = base / "data" / "codex_visual_audit_boards.json"
    rag_p = base / "data" / "rag_manifest.jsonl" if (base / "data" / "rag_manifest.jsonl").is_file() else None
    pcb_flawed, _ = S25.load_pcb_flawed_boards(rag_p, vis_audit if vis_audit.is_file() else None)
    k_tr = [sg for sg in k_tr_raw if not S25._is_sg_pcb_flawed(sg, pcb_flawed)]
    ad_tr = [sg for sg in ad_tr_raw if not S25._is_sg_pcb_flawed(sg, pcb_flawed)]
    jlc_tr = [sg for sg in jlc_tr_raw if not S25._is_sg_pcb_flawed(sg, pcb_flawed)]

    for sg in k_tr:
        sg["_cad_id"] = 0
    for sg in ad_tr:
        sg["_cad_id"] = 1
    for sg in jlc_tr:
        sg["_cad_id"] = 2

    # O4 FIX: Precompute bipartite TAM margins strictly on DEDUPLICATED unique subgraphs!
    unique_tr = list(k_tr) + list(ad_tr) + list(jlc_tr)
    tam_stats = precompute_bipartite_tam_margins_v4(unique_tr, num_roles=NUM_ROLES, alpha=args.tam_alpha, beta=args.tam_beta)

    base_pool = list(k_tr) + list(ad_tr) + list(jlc_tr) * max(1, args.jlc_upsample)
    rare_bonus = [sg for sg in unique_tr if S25.subgraph_has_diff_pair_leg(sg)]
    gold_bonus = [
        sg for sg in unique_tr
        if f"{str(sg.get('board_id', '')).lower()}::{str(sg.get('anchor_ic_ref', '')).upper()}" in gold_keys
    ] if gold_keys else []
    class_weights, _ = S25.compute_inv_power_class_weights(base_pool, NUM_ROLES, dev, power=0.42, w_min=0.65, w_max=4.2)

    if args.dry_run_cpu:
        train_pool = list(k_tr[:24]) + list(ad_tr[:16]) + list(jlc_tr[:16])
        k_va, k_te, ad_va, jlc_va, ad_ext = k_va[:10], k_te[:10], ad_va[:10], jlc_va[:10], ad_ext[:10]
        epochs = 2
        args.stage2_head_epochs = 1
        batch_size = 16
    else:
        train_pool = list(base_pool) + list(rare_bonus) + list(gold_bonus)

    print(
        f"=== {run_name} | dev={dev} unique={len(unique_tr)} pool={len(train_pool)} (gold+={len(gold_bonus)}) "
        f"ep={epochs}+s2({args.stage2_head_epochs}) normuon={use_normuon} famo={use_famo} tam={tam_stats} ===",
        flush=True,
    )

    parent_frozen = None
    if not is_scratch:
        ck_p = Path(args.init_ckpt)
        model, _, _ = S25._load_sense_ckpt(ck_p, SubcircuitGPSv2, dev, dropout=dropout)
        if emb_anchor_w > 0.0:
            parent_frozen = copy.deepcopy(model).to(dev).eval()
            for p in parent_frozen.parameters():
                p.requires_grad_(False)
    else:
        model = SubcircuitGPSv2(hidden_dim=128, num_layers=6, num_heads=4, dropout=dropout).to(dev)

    assert sum(p.numel() for p in model.parameters()) == S25.PROD_SENSE_PARAMS

    # O12 FIX: 2-layer SiLU MLP for NetTAG role-count head (0 ONNX ops!)
    aux_optcomp = nn.Sequential(nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, NUM_ROLES)).to(dev)
    aux_role_cnt = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, NUM_ROLES)).to(dev)

    all_named = (
        list(model.named_parameters())
        + [(f"aux_optcomp.{n}", p) for n, p in aux_optcomp.named_parameters()]
        + [(f"aux_role_cnt.{n}", p) for n, p in aux_role_cnt.named_parameters()]
    )
    head_wd = {"own_fc": 1.2e-2, "prior_fc": 1.2e-2} if is_scratch else None
    head_lr = {"role_fc": lr_hd, "own_fc": lr_hd, "graph_fc": lr_hd, "prior_fc": lr_hd, "aux_": lr_hd} if not is_scratch else None
    pgs = build_clean_param_groups_v4(
        all_named,
        lr=lr_bb,
        weight_decay=(4e-3 if is_scratch else 1e-4),
        is_scratch=is_scratch,
        use_normuon=use_normuon,
        allow_fc1=False,  # O8: strictly excludes graph_fc1 + role/own/prior_fc1!
        head_wd_overrides=head_wd,
        head_lr_overrides=head_lr,
    )
    for pg in pgs:
        pg["base_lr"] = pg["lr"]
    opt = HybridNorMuonAdamW(pgs, lr=lr_bb, betas_adam=(0.9, 0.95), betas_muon=(0.95, 0.95))
    all_params = [p for _, p in all_named if p.requires_grad]
    ema = S25.ModelEMA(model, decay=ema_decay, warmup=is_scratch)

    # O10 FIX: Role weight floor >= 0.55 prevents FAMO from starving rare `diff_pair_leg`!
    famo = (
        PriorSafeFAMO(
            prior_weights=[2.4, 0.45, 0.45],
            device=dev,
            xi_lr=0.025,
            gamma=0.01,
            min_losses=[0.18, 0.10, 0.0],
            min_weight_overrides=[0.55, 0.12, 0.12],
        )
        if use_famo
        else None
    )
    w_fix = torch.tensor([2.4, 0.45, 0.45], dtype=torch.float32, device=dev)

    def ev_both(m: nn.Module, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "pcb": S.evaluate_models_v2([m], rows, dev, force_no_sch=True, batch_size=32),
            "paired": S.evaluate_models_v2([m], rows, dev, force_no_sch=False, batch_size=32),
        }

    def comp(md: Dict[str, Any]) -> float:
        return 0.65 * float(md["pcb"]["composite"]) + 0.35 * float(md["paired"]["composite"])

    def score_triple(kv: Dict[str, Any], av: Dict[str, Any], jv: Dict[str, Any]) -> float:
        return 0.45 * comp(kv) + 0.30 * comp(av) + 0.25 * comp(jv)

    def _lr_mult(frac: float) -> float:
        warm = float(warmup_epochs) / float(max(1, epochs))
        if warm > 0 and frac < warm:
            return 0.05 + 0.95 * (frac / warm)
        prog = min(1.0, max(0.0, (frac - warm) / max(1e-6, 1.0 - warm)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    best_sc = -1e9
    best_ep = 0
    best_src = "init"
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: List[Dict[str, Any]] = []
    no_imp = 0

    for ep in range(1, epochs + 1):
        t_ep = time.monotonic()
        model.train(); aux_optcomp.train(); aux_role_cnt.train()
        batches = S25.iter_batches(train_pool, batch_size, rng)
        if args.dry_run_cpu:
            batches = batches[:2]
        use_tam = (not is_scratch) or (ep > 2) or args.dry_run_cpu
        ep_losses = []

        for bi, rows in enumerate(batches):
            frac = ((ep - 1) + (bi / float(max(1, len(batches))))) / float(max(1, epochs))
            mult = _lr_mult(frac)
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * mult

            b = S.collate_block_diagonal_v2(rows, dev, sch_dropout_p=0.58, edge_drop_p=edge_drop_p)
            tam_b = torch.from_numpy(np.concatenate([sg["_tam_margin"] for sg in rows], axis=0)).to(dev) if use_tam else None
            cad_ids = [int(sg.get("_cad_id", 0)) for sg in rows]
            do_famo_probe = bool(famo is not None and ((bi + 1) % max(1, args.famo_every) == 0))

            # O2 FIX: Deterministic matched pre-step FAMO probe (`eval()` on exact same `b`)!
            if do_famo_probe:
                model.eval()
                with torch.no_grad():
                    r_p, o_p, e_p, p_p = model.forward_batch(b["node_feats"], b["adj"], b["pair_indices"], b["pair_feats"], b["attn_mask"], b["graph_slices"])
                    lv_pre, vm_pre, _, _ = compute_sense_v3_primary_and_aux(
                        r_p, o_p, e_p, p_p, b, tam_b, cad_ids, class_weights, S._masked_smoothed_ce, dev, w_hsic=0.0, hn_w=args.hn_w
                    )
                    famo.record_probe_pre(lv_pre, vm_pre)
                model.train()

            r, o, e, p = model.forward_batch(b["node_feats"], b["adj"], b["pair_indices"], b["pair_feats"], b["attn_mask"], b["graph_slices"])
            parent_e = None
            if parent_frozen is not None:
                with torch.no_grad():
                    _, _, parent_e, _ = parent_frozen.forward_batch(b["node_feats"], b["adj"], b["pair_indices"], b["pair_feats"], b["attn_mask"], b["graph_slices"])

            l_vec, v_mask, aux_l, _ = compute_sense_v3_primary_and_aux(
                r, o, e, p, b, tam_b, cad_ids, class_weights, S._masked_smoothed_ce, dev,
                parent_embs=parent_e, emb_anchor_weight=emb_anchor_w, w_hsic=args.w_hsic, hn_w=args.hn_w,
            )
            l_opt, l_con, l_cnt = _compute_optcomp_and_nettag_v4_aux(
                model, aux_optcomp, aux_role_cnt, S, rows, b, e, dev, rng,
                run_optcomp=(bi % 4 == 0), run_cross_stage=(bi % 4 == 2 or args.dry_run_cpu),
            )
            aux_extra = args.w_optcomp * l_opt + args.w_nettag_con * l_con + args.w_nettag_cnt * l_cnt

            if famo is not None:
                loss = 3.3 * famo.combine_losses(l_vec, v_mask, record_for_update=False) + aux_l + aux_extra
            else:
                loss = (w_fix * l_vec).sum() + aux_l + aux_extra

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0, error_if_nonfinite=True)
            opt.step()
            ema.update(model)

            # O2 FIX: Deterministic matched post-step FAMO probe (`eval()` on exact same `b`)!
            if do_famo_probe:
                model.eval()
                with torch.no_grad():
                    r2, o2, e2, p2 = model.forward_batch(b["node_feats"], b["adj"], b["pair_indices"], b["pair_feats"], b["attn_mask"], b["graph_slices"])
                    lv_post, vm_post, _, _ = compute_sense_v3_primary_and_aux(
                        r2, o2, e2, p2, b, tam_b, cad_ids, class_weights, S._masked_smoothed_ce, dev, w_hsic=0.0, hn_w=args.hn_w
                    )
                    famo.update(lv_post, vm_post)
                model.train()

            ep_losses.append(float(loss.item()))

        kv_r, av_r, jv_r = ev_both(model, k_va), ev_both(model, ad_va), ev_both(model, jlc_va)
        kv_e, av_e, jv_e = ev_both(ema.shadow, k_va), ev_both(ema.shadow, ad_va), ev_both(ema.shadow, jlc_va)
        sc_r, sc_e = score_triple(kv_r, av_r, jv_r), score_triple(kv_e, av_e, jv_e)
        if sc_e >= sc_r:
            ep_src, ep_sc, ep_sd = "ema", sc_e, ema.cpu_state_dict()
        else:
            ep_src, ep_sc, ep_sd = "raw", sc_r, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        tag = ""
        if ep_sc > best_sc:
            best_sc, best_ep, best_src, best_sd = ep_sc, ep, ep_src, ep_sd
            no_imp = 0
            tag = f" *BEST({ep_src})*"
        else:
            no_imp += 1

        fw = [round(x, 3) for x in famo.current_weights()] if famo is not None else []
        history.append({"epoch": ep, "src": ep_src, "loss": round(float(np.mean(ep_losses)), 4), "famo_w": fw, "raw_sc": round(sc_r, 5), "ema_sc": round(sc_e, 5)})
        print(f"  [{run_name} ep={ep:02d}/{epochs:02d}] ({time.monotonic()-t_ep:.1f}s) L={np.mean(ep_losses):.3f} fw={fw} raw={sc_r:.4f} ema={sc_e:.4f} best={best_sc:.4f}{tag}", flush=True)
        if not args.dry_run_cpu and is_scratch and ep >= args.early_stop_min_ep and no_imp >= args.early_stop_patience:
            print(f"  [{run_name}] Early stop at ep={ep}", flush=True)
            break

    # Stage 2: Clean Decoupled Head FT — O11 FIX: TAM OFF & hn_w=0.0 for clean rare-class calibration!
    if args.stage2_head_epochs > 0:
        s2_m = SubcircuitGPSv2(hidden_dim=128, num_layers=6, num_heads=4, dropout=0.10).to(dev)
        s2_m.load_state_dict(best_sd, strict=True)
        head_params = []
        for name, p in s2_m.named_parameters():
            if any(name.startswith(pref) for pref in ("role_", "own_", "prior_")):
                p.requires_grad = True
                head_params.append(p)
            else:
                p.requires_grad = False
        opt_s2 = torch.optim.AdamW(head_params, lr=1.2e-4, weight_decay=1e-4)
        for s2_ep in range(1, args.stage2_head_epochs + 1):
            s2_m.train()
            batches = S25.iter_batches(train_pool, batch_size, rng)
            if args.dry_run_cpu:
                batches = batches[:2]
            for rows in batches:
                b = S.collate_block_diagonal_v2(rows, dev, sch_dropout_p=0.58, edge_drop_p=0.04)
                r, o, e, p = s2_m.forward_batch(b["node_feats"], b["adj"], b["pair_indices"], b["pair_feats"], b["attn_mask"], b["graph_slices"])
                # O11 FIX: tam_margin_batch=None, hn_w=0.0 during Stage-2 head calibration!
                l_vec, _, _, _ = compute_sense_v3_primary_and_aux(
                    r, o, e, p, b, None, [0] * len(rows), class_weights, S._masked_smoothed_ce, dev, w_hsic=0.0, hn_w=0.0
                )
                loss_s2 = 2.4 * l_vec[0] + 0.45 * l_vec[1] + 0.45 * l_vec[2]
                opt_s2.zero_grad(set_to_none=True); loss_s2.backward()
                torch.nn.utils.clip_grad_norm_(head_params, 1.0); opt_s2.step()
            kv2, av2, jv2 = ev_both(s2_m, k_va), ev_both(s2_m, ad_va), ev_both(s2_m, jlc_va)
            sc2 = score_triple(kv2, av2, jv2)
            tag2 = ""
            if sc2 > best_sc:
                best_sc, best_src = sc2, f"stage2_ep{s2_ep}"
                best_sd = {k: v.detach().cpu().clone() for k, v in s2_m.state_dict().items()}
                tag2 = " *BEST(S2)*"
            print(f"  [{run_name} S2 ep={s2_ep}/{args.stage2_head_epochs}] sc={sc2:.4f} (best={best_sc:.4f}){tag2}", flush=True)

    win_m = SubcircuitGPSv2(hidden_dim=128, num_layers=6, num_heads=4, dropout=dropout).to(dev)
    win_m.load_state_dict(best_sd, strict=True)
    final_eval = {
        "kicad_val": ev_both(win_m, k_va),
        "kicad_test": ev_both(win_m, k_te),
        "ad_val": ev_both(win_m, ad_va),
        "jlc_val": ev_both(win_m, jlc_va),
        "ext45": ev_both(win_m, ad_ext),
    }

    S25._atomic_torch_save({"model_state": best_sd, "winner_source": best_src, "best_score": best_sc, "arch": {"hidden_dim": 128, "num_layers": 6, "num_heads": 4}}, out_dir / f"{run_name}.pt")
    onnx_path = out_dir / "subcircuit_gnn.onnx"
    ex = S25.export_and_verify_sense_onnx(win_m.cpu(), k_va[:3] + ad_va[:2] + jlc_va[:1], onnx_path, n_parity=6, run_bench=False, max_diff_tol=1e-4)

    if args.export_embeddings_for_index:
        emb_out = Path(args.export_embeddings_for_index)
        S25.export_embeddings_for_index(win_m.to(dev), S, k_tr + k_va, dev, emb_out, batch_size=64)

    report = {
        "name": run_name, "track": args.track, "winner_source": best_src, "best_epoch": best_ep,
        "best_score": round(best_sc, 6), "elapsed_sec": round(time.monotonic() - t0, 1),
        "permissive_filtered": allowed_ids is not None,
        "tam_stats": tam_stats, "final_eval": final_eval, "history": history, "export": ex,
    }
    S25.dump_json(out_dir / "metrics.json", report)
    k_te_mf1 = float(final_eval["kicad_test"]["pcb"].get("macro_f1", final_eval["kicad_test"]["pcb"].get("role_macro_f1", 0.0)))
    ext_mf1 = float(final_eval["ext45"]["pcb"].get("macro_f1", final_eval["ext45"]["pcb"].get("role_macro_f1", 0.0)))
    print(
        f"[{run_name} DONE in {report['elapsed_sec']}s] winner={best_src} sc={best_sc:.4f} | "
        f"k_te_mF1={k_te_mf1:.4f} ext45_mF1={ext_mf1:.4f} | ONNX={ex['size_mb']}MB ops={ex['num_ops']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
