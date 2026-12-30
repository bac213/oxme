"""P3: Train Exp A / Exp B / Exp C (3-Seed Large Teacher) / Exp D (Distilled Student),
fit Temperature Scaling on v2_val, and export winner ONNX opset 17 (<10 MB, pure-Rust safe).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

from .model_v2 import SubcircuitGPSv2, SubcircuitMPNNv2Base, count_parameters
from .schema import NODE_FEAT_DIM, NUM_RELATIONS, NUM_ROLES, ROLE_CLASSES
from .schema_v2 import PAIR_FEAT_DIM_V2
from .status_v2 import update_status_v2
from .train_and_export import compute_ownership_metrics, focal_cross_entropy
from .v2_contract_check import PURE_RUST_SAFE_OPS

LAB_ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def precompute_subgraph_collate_meta(sgs: List[Dict[str, Any]]) -> None:
    """Attach lightweight precomputed local ranking indices & histograms once per subgraph."""
    for sg in sgs:
        if "_precomp" in sg:
            continue
        hist = np.zeros(NUM_ROLES, dtype=np.float32)
        valid_r = sg["role_labels"][sg["node_mask"]]
        for r in valid_r:
            if 0 <= r < NUM_ROLES:
                hist[int(r)] += 1.0
        if hist.sum() > 0:
            hist = hist / hist.sum()

        pin_groups: List[Tuple[List[int], int, float]] = []
        ic_groups: List[Tuple[List[List[int]], int, float]] = []

        if sg["pair_feats"].shape[0] > 0:
            by_p: Dict[str, List[int]] = defaultdict(list)
            for k, pref in enumerate(sg["cand_passive_refs"]):
                if sg["own_valid"][k]:
                    by_p[pref].append(k)
            for _, ks in by_p.items():
                if len(ks) < 2:
                    continue
                pos_positions = [idx for idx, k in enumerate(ks) if sg["own_labels"][k] > 0.5]
                if len(pos_positions) != 1:
                    continue
                true_k = ks[pos_positions[0]]
                true_ic = sg["cand_ic_refs"][true_k]
                is_sh = bool(sg["own_is_shared_pwr"][true_k])
                # 2.0x weight on shared power rails per V2_SPEC.md
                pin_groups.append((ks, pos_positions[0], 2.0 if is_sh else 1.0))

                by_ic: Dict[str, List[int]] = defaultdict(list)
                for k in ks:
                    by_ic[sg["cand_ic_refs"][k]].append(k)
                if len(by_ic) >= 2:
                    ic_order = list(by_ic.keys())
                    true_ic_pos = ic_order.index(true_ic)
                    ic_pin_lists = [by_ic[ic_r] for ic_r in ic_order]
                    ic_groups.append((ic_pin_lists, true_ic_pos, 2.0 if is_sh else 1.0))

        rels, rows, cols = np.nonzero(sg["adj"])
        vals = sg["adj"][rels, rows, cols].astype(np.float32, copy=False)
        adj_coo = (
            rels.astype(np.int64, copy=False),
            rows.astype(np.int64, copy=False),
            cols.astype(np.int64, copy=False),
            vals,
        )
        sg["_precomp"] = (hist, pin_groups, ic_groups, adj_coo)


def collate_block_diagonal_v2(
    batch: List[Dict[str, Any]],
    device: torch.device,
    sch_dropout_p: float = 0.0,
    force_no_sch: bool = False,
    edge_drop_p: float = 0.0,
) -> Dict[str, Any]:
    """Pack variable-size subgraphs into exact block-diagonal tensors + attn_mask on target device."""
    n_tot = sum(sg["node_feats"].shape[0] for sg in batch)
    m_tot = sum(sg["pair_feats"].shape[0] for sg in batch)

    node_feats = np.zeros((n_tot, NODE_FEAT_DIM), dtype=np.float32)
    graph_ids = np.empty(n_tot, dtype=np.int32)
    coo_rels: List[np.ndarray] = []
    coo_rows: List[np.ndarray] = []
    coo_cols: List[np.ndarray] = []
    coo_vals: List[np.ndarray] = []
    pair_indices = np.zeros((max(m_tot, 1), 3), dtype=np.int64)
    pair_feats = np.zeros((max(m_tot, 1), PAIR_FEAT_DIM_V2), dtype=np.float32)

    role_labels = np.full(n_tot, -1, dtype=np.int64)
    node_mask = np.zeros(n_tot, dtype=np.bool_)
    own_labels = np.zeros(max(m_tot, 1), dtype=np.float32)
    own_valid = np.zeros(max(m_tot, 1), dtype=np.bool_)
    own_shared = np.zeros(max(m_tot, 1), dtype=np.bool_)

    prior_valid = np.zeros(n_tot, dtype=np.bool_)
    prior_dist_mm = np.zeros(n_tot, dtype=np.float32)
    prior_orient = np.full(n_tot, -1, dtype=np.int64)
    prior_chain_rank = np.full(n_tot, -1.0, dtype=np.float32)
    prior_same_layer = np.zeros(n_tot, dtype=np.float32)

    pin_groups_raw: List[Tuple[List[int], int, float]] = []
    ic_groups_raw: List[Tuple[List[List[int]], int, float]] = []
    graph_slices: List[Tuple[int, int]] = []
    graph_hists: List[np.ndarray] = []

    n_off = 0
    m_off = 0
    for g_idx, sg in enumerate(batch):
        n = sg["node_feats"].shape[0]
        m = sg["pair_feats"].shape[0]

        node_feats[n_off : n_off + n] = sg["node_feats"]
        graph_ids[n_off : n_off + n] = g_idx
        role_labels[n_off : n_off + n] = sg["role_labels"]
        node_mask[n_off : n_off + n] = sg["node_mask"]

        prior_valid[n_off : n_off + n] = sg["prior_valid"]
        prior_dist_mm[n_off : n_off + n] = sg["prior_dist_mm"]
        prior_orient[n_off : n_off + n] = sg["prior_orient"]
        prior_chain_rank[n_off : n_off + n] = sg["prior_chain_rank"]
        prior_same_layer[n_off : n_off + n] = sg["prior_same_layer"]

        if "_precomp" not in sg:
            precompute_subgraph_collate_meta([sg])
        hist, loc_pin_g, loc_ic_g, (ar, arow, acol, aval) = sg["_precomp"]
        if ar.size > 0:
            coo_rels.append(ar)
            coo_rows.append(arow + n_off)
            coo_cols.append(acol + n_off)
            coo_vals.append(aval)
        graph_slices.append((n_off, n_off + n))
        graph_hists.append(hist)

        if m > 0:
            pair_indices[m_off : m_off + m] = sg["pair_indices"] + n_off
            pf = sg["pair_feats"]
            drop_sch = force_no_sch or (sch_dropout_p > 0.0 and sg.get("has_sch", False) and random.random() < sch_dropout_p)
            if drop_sch:
                pf = pf.copy()
                pf[:, 16:20] = 0.0
            pair_feats[m_off : m_off + m] = pf
            own_labels[m_off : m_off + m] = sg["own_labels"]
            own_valid[m_off : m_off + m] = sg["own_valid"]
            own_shared[m_off : m_off + m] = sg["own_is_shared_pwr"]

            for ks, tpos, w in loc_pin_g:
                pin_groups_raw.append(([m_off + k for k in ks], tpos, w))
            for ic_lists, tpos, w in loc_ic_g:
                ic_groups_raw.append(([[m_off + k for k in pl] for pl in ic_lists], tpos, w))

        n_off += n
        m_off += m

    adj_t = torch.zeros((NUM_RELATIONS, n_tot, n_tot), dtype=torch.float32, device=device)
    if coo_rels:
        r_idx_t = torch.from_numpy(np.concatenate(coo_rels)).to(device)
        row_idx_t = torch.from_numpy(np.concatenate(coo_rows)).to(device)
        col_idx_t = torch.from_numpy(np.concatenate(coo_cols)).to(device)
        val_t = torch.from_numpy(np.concatenate(coo_vals)).to(device)
        if edge_drop_p > 0.0:
            keep_m = (torch.rand(val_t.shape[0], device=device) >= edge_drop_p) | (row_idx_t == col_idx_t)
            val_t = val_t * keep_m.float()
        adj_t[r_idx_t, row_idx_t, col_idx_t] = val_t

    gid_t = torch.from_numpy(graph_ids).to(device)
    attn_mask_t = torch.full((n_tot, n_tot), -1e4, dtype=torch.float32, device=device)
    attn_mask_t.masked_fill_(gid_t.unsqueeze(1).eq(gid_t.unsqueeze(0)), 0.0)

    if pin_groups_raw:
        gp = len(pin_groups_raw)
        kp = max(len(g[0]) for g in pin_groups_raw)
        pin_idx = np.zeros((gp, kp), dtype=np.int64)
        pin_mask = np.zeros((gp, kp), dtype=np.bool_)
        pin_tgt = np.zeros(gp, dtype=np.int64)
        pin_w = np.zeros(gp, dtype=np.float32)
        for i, (gks, tpos, w) in enumerate(pin_groups_raw):
            L = len(gks)
            pin_idx[i, :L] = gks
            pin_mask[i, :L] = True
            pin_tgt[i] = tpos
            pin_w[i] = w
        pin_pack = (
            torch.from_numpy(pin_idx).to(device),
            torch.from_numpy(pin_mask).to(device),
            torch.from_numpy(pin_tgt).to(device),
            torch.from_numpy(pin_w).to(device),
        )
    else:
        pin_pack = None

    if ic_groups_raw:
        gic = len(ic_groups_raw)
        cmax = max(len(g[0]) for g in ic_groups_raw)
        pmax = max(len(pl) for g in ic_groups_raw for pl in g[0])
        ic_idx = np.zeros((gic, cmax, pmax), dtype=np.int64)
        ic_pmask = np.zeros((gic, cmax, pmax), dtype=np.bool_)
        ic_cmask = np.zeros((gic, cmax), dtype=np.bool_)
        ic_tgt = np.zeros(gic, dtype=np.int64)
        ic_w = np.zeros(gic, dtype=np.float32)
        for i, (ic_lists, tpos, w) in enumerate(ic_groups_raw):
            for c_i, pl in enumerate(ic_lists):
                ic_cmask[i, c_i] = True
                L = len(pl)
                ic_idx[i, c_i, :L] = pl
                ic_pmask[i, c_i, :L] = True
            ic_tgt[i] = tpos
            ic_w[i] = w
        ic_pack = (
            torch.from_numpy(ic_idx).to(device),
            torch.from_numpy(ic_pmask).to(device),
            torch.from_numpy(ic_cmask).to(device),
            torch.from_numpy(ic_tgt).to(device),
            torch.from_numpy(ic_w).to(device),
        )
    else:
        ic_pack = None

    return {
        "node_feats": torch.from_numpy(node_feats).to(device),
        "adj": adj_t,
        "attn_mask": attn_mask_t,
        "pair_indices": torch.from_numpy(pair_indices).to(device),
        "pair_feats": torch.from_numpy(pair_feats).to(device),
        "role_labels": torch.from_numpy(role_labels).to(device),
        "node_mask": torch.from_numpy(node_mask).to(device),
        "own_labels": torch.from_numpy(own_labels).to(device),
        "own_valid": torch.from_numpy(own_valid).to(device),
        "own_shared": torch.from_numpy(own_shared).to(device),
        "prior_valid": torch.from_numpy(prior_valid).to(device),
        "prior_dist_mm": torch.from_numpy(prior_dist_mm).to(device),
        "prior_orient": torch.from_numpy(prior_orient).to(device),
        "prior_chain_rank": torch.from_numpy(prior_chain_rank).to(device),
        "prior_same_layer": torch.from_numpy(prior_same_layer).to(device),
        "pin_pack": pin_pack,
        "ic_pack": ic_pack,
        "graph_slices": graph_slices,
        "graph_hists": torch.from_numpy(np.stack(graph_hists, axis=0)).to(device),
        "m_tot": m_tot,
    }


def compute_class_weights_v2(train_sgs: List[Dict[str, Any]], device: torch.device) -> torch.Tensor:
    counts = np.zeros(NUM_ROLES, dtype=np.float64)
    for sg in train_sgs:
        lbls = sg["role_labels"][sg["node_mask"]]
        for r in lbls:
            if 0 <= r < NUM_ROLES:
                counts[int(r)] += 1.0
    total = counts.sum()
    weights = np.ones(NUM_ROLES, dtype=np.float32)
    for c in range(NUM_ROLES):
        if counts[c] > 0:
            w = (total / (NUM_ROLES * counts[c])) ** 0.36
            weights[c] = float(np.clip(w, 0.65, 4.0))
    return torch.from_numpy(weights).to(device)


def _masked_smoothed_ce(
    scores: torch.Tensor,
    mask: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    eps: float = 0.05,
) -> torch.Tensor:
    """Listwise cross-entropy with label smoothing strictly over valid (unmasked) candidates."""
    log_p = F.log_softmax(scores, dim=-1)
    tgt_lp = log_p.gather(1, target.unsqueeze(1)).squeeze(1)
    n_val = mask.sum(dim=-1).clamp_min(1).to(scores.dtype)
    uni_lp = torch.where(mask, log_p, torch.zeros_like(log_p)).sum(dim=-1) / n_val
    loss_vec = -((1.0 - eps) * tgt_lp + eps * uni_lp)
    return (loss_vec * weights).sum() / weights.sum().clamp_min(1.0)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.997) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for sp, mp in zip(self.shadow.parameters(), model.parameters()):
            sp.data.mul_(d).add_(mp.data, alpha=1.0 - d)
        for sb, mb in zip(self.shadow.buffers(), model.buffers()):
            sb.copy_(mb)


def compute_gt_multitask_loss(
    role_logits: torch.Tensor,
    own_logits: torch.Tensor,
    graph_embs: torch.Tensor,
    prior_out: torch.Tensor,
    batch: Dict[str, Any],
    class_weights: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    mask = batch["node_mask"]
    r_logits_m = role_logits[mask]
    r_targets_m = batch["role_labels"][mask]
    loss_role = focal_cross_entropy(
        r_logits_m, r_targets_m, class_weights, gamma=1.25, label_smoothing=0.05
    )
    # Hard-negative margin guard against pull_bias_series(8)/other(9) -> diff_pair_leg(3) false positives
    hn_mask = (r_targets_m == 8) | (r_targets_m == 9)
    if hn_mask.any():
        hn_logits = r_logits_m[hn_mask]
        hn_true = hn_logits.gather(1, r_targets_m[hn_mask].unsqueeze(1)).squeeze(1)
        hn_diff = hn_logits[:, 3]
        loss_role = loss_role + 0.14 * F.relu(hn_diff - hn_true + 0.6).mean()

    # Calibrated ownership loss: Pos/Neg balanced BCE + Pairwise Smooth-AUC + Pin/IC ranking
    ov = batch["own_valid"]
    if ov.any():
        o_logits = own_logits[ov]
        o_lbl = batch["own_labels"][ov]
        o_sh_w = torch.where(batch["own_shared"][ov], 2.0, 1.0)
        bce_raw = F.binary_cross_entropy_with_logits(o_logits, o_lbl, reduction="none")
        pos_m = o_lbl > 0.5
        neg_m = ~pos_m
        loss_pos = (
            (bce_raw[pos_m] * o_sh_w[pos_m]).sum() / o_sh_w[pos_m].sum().clamp_min(1.0)
            if pos_m.any()
            else o_logits.new_tensor(0.0)
        )
        loss_neg = (
            (bce_raw[neg_m] * o_sh_w[neg_m]).sum() / o_sh_w[neg_m].sum().clamp_min(1.0)
            if neg_m.any()
            else o_logits.new_tensor(0.0)
        )
        loss_bce = 0.5 * loss_pos + 0.5 * loss_neg
        if pos_m.any() and neg_m.any():
            pos_s = o_logits[pos_m]
            neg_s = o_logits[neg_m]
            k_p = min(256, int(pos_s.numel()))
            k_n = min(512, int(neg_s.numel()))
            if k_p < int(pos_s.numel()):
                pos_s = pos_s[torch.randperm(pos_s.numel(), device=o_logits.device)[:k_p]]
            if k_n < int(neg_s.numel()):
                neg_s = neg_s[torch.randperm(neg_s.numel(), device=o_logits.device)[:k_n]]
            loss_auc = F.softplus(neg_s.unsqueeze(0) - pos_s.unsqueeze(1)).mean()
        else:
            loss_auc = o_logits.new_tensor(0.0)
    else:
        loss_bce = role_logits.new_tensor(0.0)
        loss_auc = role_logits.new_tensor(0.0)

    if batch["pin_pack"] is not None:
        p_idx, p_mask, p_tgt, p_w = batch["pin_pack"]
        p_scores = own_logits[p_idx].masked_fill(~p_mask, -1e4)
        loss_pin_rank = _masked_smoothed_ce(p_scores, p_mask, p_tgt, p_w, eps=0.05)
    else:
        loss_pin_rank = role_logits.new_tensor(0.0)

    if batch["ic_pack"] is not None:
        ic_idx, ic_pmask, ic_cmask, ic_tgt, ic_w = batch["ic_pack"]
        ic_pin_scores = own_logits[ic_idx].masked_fill(~ic_pmask, -1e4)
        ic_scores = torch.logsumexp(ic_pin_scores * 2.0, dim=-1) * 0.5
        ic_scores = ic_scores.masked_fill(~ic_cmask, -1e4)
        loss_ic_rank = _masked_smoothed_ce(ic_scores, ic_cmask, ic_tgt, ic_w, eps=0.05)
    else:
        loss_ic_rank = role_logits.new_tensor(0.0)

    loss_own = 0.85 * loss_bce + 0.85 * loss_auc + 0.70 * loss_pin_rank + 1.30 * loss_ic_rank

    # Graph embedding alignment
    if graph_embs.shape[0] >= 4:
        h_norm = F.normalize(batch["graph_hists"] + 1e-6, dim=-1)
        sim_pred = torch.matmul(graph_embs, graph_embs.t())
        sim_tgt = torch.matmul(h_norm, h_norm.t())
        loss_emb = F.mse_loss(sim_pred, sim_tgt)
    else:
        loss_emb = role_logits.new_tensor(0.0)

    # Head 4 Placement Prior loss (log1p + Huber mm-space loss + smoothed orientation + layer)
    pv = batch["prior_valid"]
    if pv.any():
        tgt_dist = batch["prior_dist_mm"][pv]
        tgt_log_dist = torch.log1p(tgt_dist)
        loss_dist_log = F.smooth_l1_loss(prior_out[pv, 0], tgt_log_dist, beta=0.15)
        pred_dist_mm = torch.expm1(prior_out[pv, 0].clamp(-1.0, 4.0))
        loss_dist_mm = F.smooth_l1_loss(pred_dist_mm, tgt_dist, beta=1.0)
        loss_dist = loss_dist_log + 0.12 * loss_dist_mm
        loss_layer = F.binary_cross_entropy_with_logits(prior_out[pv, 5], batch["prior_same_layer"][pv])

        ov_m = pv & (batch["prior_orient"] >= 0)
        if ov_m.any():
            loss_orient = F.cross_entropy(
                prior_out[ov_m, 1:4], batch["prior_orient"][ov_m], label_smoothing=0.08
            )
        else:
            loss_orient = role_logits.new_tensor(0.0)

        cv_m = pv & (batch["prior_chain_rank"] >= 0.0)
        if cv_m.any():
            loss_chain = F.binary_cross_entropy_with_logits(prior_out[cv_m, 4], batch["prior_chain_rank"][cv_m])
        else:
            loss_chain = role_logits.new_tensor(0.0)

        loss_prior = 1.0 * loss_dist + 0.70 * loss_orient + 0.40 * loss_chain + 0.50 * loss_layer
    else:
        loss_prior = role_logits.new_tensor(0.0)

    total = 2.4 * loss_role + 0.45 * loss_own + 0.20 * loss_emb + 0.45 * loss_prior
    return total, {
        "role": float(loss_role.item()),
        "own": float(loss_own.item()),
        "emb": float(loss_emb.item()),
        "prior": float(loss_prior.item()),
    }


def compute_distill_loss(
    s_role: torch.Tensor,
    s_own: torch.Tensor,
    s_emb: torch.Tensor,
    s_prior: torch.Tensor,
    t_role: torch.Tensor,
    t_own: torch.Tensor,
    t_emb: torch.Tensor,
    t_prior: torch.Tensor,
    batch: Dict[str, Any],
    temp: float = 2.0,
) -> torch.Tensor:
    mask = batch["node_mask"]
    if mask.any():
        p_t = F.softmax(t_role[mask] / temp, dim=-1)
        log_p_s = F.log_softmax(s_role[mask] / temp, dim=-1)
        kl_role = F.kl_div(log_p_s, p_t, reduction="batchmean") * (temp * temp)
    else:
        kl_role = s_role.new_tensor(0.0)

    ov = batch["own_valid"]
    mse_own = F.mse_loss(s_own[ov], t_own[ov]) if ov.any() else s_role.new_tensor(0.0)
    if batch["pin_pack"] is not None:
        p_idx, p_mask, _, p_w = batch["pin_pack"]
        t_ps = t_own[p_idx].masked_fill(~p_mask, -1e4)
        s_ps = s_own[p_idx].masked_fill(~p_mask, -1e4)
        p_t_pin = F.softmax(t_ps / temp, dim=-1)
        diff_log = F.log_softmax(t_ps / temp, dim=-1) - F.log_softmax(s_ps / temp, dim=-1)
        kl_elem = torch.where(p_mask, p_t_pin * diff_log, torch.zeros_like(t_ps))
        kl_pin = kl_elem.sum(dim=-1)
        kl_own_list = (kl_pin * p_w).sum() / p_w.sum().clamp_min(1.0) * (temp * temp)
    else:
        kl_own_list = s_role.new_tensor(0.0)

    cos_emb = (1.0 - F.cosine_similarity(s_emb, t_emb, dim=-1)).mean()

    pv = batch["prior_valid"]
    if pv.any():
        dist_prior = F.smooth_l1_loss(s_prior[pv], t_prior[pv], beta=0.2)
    else:
        dist_prior = s_role.new_tensor(0.0)

    return 2.4 * kl_role + 0.45 * mse_own + 0.65 * kl_own_list + 0.3 * cos_emb + 0.35 * dist_prior


@torch.no_grad()
def evaluate_models_v2(
    models: List[nn.Module],
    subgraphs: List[Dict[str, Any]],
    device: torch.device,
    force_no_sch: bool = False,
    batch_size: int = 48,
    use_bf16: bool = False,
    return_raw: bool = False,
) -> Dict[str, Any]:
    """Evaluate single model or ensemble using exact block-diagonal masked inference."""
    for m in models:
        m.eval()

    y_true: List[int] = []
    y_pred: List[int] = []
    role_logits_all: List[np.ndarray] = []
    own_scores_list: List[np.ndarray] = []

    dist_preds: List[float] = []
    dist_trues: List[float] = []
    orient_preds: List[int] = []
    orient_trues: List[int] = []
    layer_preds: List[int] = []
    layer_trues: List[int] = []
    chain_preds: List[float] = []
    chain_trues: List[float] = []

    for start in range(0, len(subgraphs), batch_size):
        chunk = subgraphs[start : start + batch_size]
        batch = collate_block_diagonal_v2(chunk, device, sch_dropout_p=0.0, force_no_sch=force_no_sch)

        r_sum = None
        o_sum = None
        p_sum = None
        for m in models:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                r_l, o_l, _, p_l = m.forward_batch(
                    batch["node_feats"],
                    batch["adj"],
                    batch["pair_indices"],
                    batch["pair_feats"],
                    batch["attn_mask"],
                    batch["graph_slices"],
                )
            r_f = r_l.float()
            o_f = o_l.float()
            p_f = p_l.float()
            r_sum = r_f if r_sum is None else r_sum + r_f
            o_sum = o_f if o_sum is None else o_sum + o_f
            p_sum = p_f if p_sum is None else p_sum + p_f

        inv_k = 1.0 / float(len(models))
        r_mean = (r_sum * inv_k).cpu().numpy()
        o_mean = (o_sum * inv_k).cpu().numpy()
        p_mean = (p_sum * inv_k).cpu().numpy()

        m_off = 0
        for (s_idx, e_idx), sg in zip(batch["graph_slices"], chunk):
            r_sg = r_mean[s_idx:e_idx]
            p_sg = p_mean[s_idx:e_idx]
            mask = sg["node_mask"]
            y_true.extend(sg["role_labels"][mask].tolist())
            y_pred.extend(np.argmax(r_sg[mask], axis=-1).tolist())
            if return_raw:
                role_logits_all.append(r_sg[mask])

            m_len = sg["pair_feats"].shape[0]
            own_scores_list.append(o_mean[m_off : m_off + m_len])
            m_off += m_len

            pv = sg["prior_valid"]
            if pv.any():
                pred_dist = np.clip(np.expm1(p_sg[pv, 0]), 0.0, 50.0)
                dist_preds.extend(pred_dist.tolist())
                dist_trues.extend(sg["prior_dist_mm"][pv].tolist())

                pred_lay = (p_sg[pv, 5] > 0.0).astype(np.int64)
                layer_preds.extend(pred_lay.tolist())
                layer_trues.extend((sg["prior_same_layer"][pv] > 0.5).astype(np.int64).tolist())

                ov_m = pv & (sg["prior_orient"] >= 0)
                if ov_m.any():
                    orient_preds.extend(np.argmax(p_sg[ov_m, 1:4], axis=-1).tolist())
                    orient_trues.extend(sg["prior_orient"][ov_m].tolist())

                cv_m = pv & (sg["prior_chain_rank"] >= 0.0)
                if cv_m.any():
                    p_cr = 1.0 / (1.0 + np.exp(-np.clip(p_sg[cv_m, 4], -20.0, 20.0)))
                    chain_preds.extend(p_cr.tolist())
                    chain_trues.extend(sg["prior_chain_rank"][cv_m].tolist())

    macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(NUM_ROLES)), average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=list(range(NUM_ROLES)), average="weighted", zero_division=0))
    acc = float(np.mean(np.array(y_true) == np.array(y_pred))) if y_true else 0.0
    per_class_f1 = f1_score(y_true, y_pred, labels=list(range(NUM_ROLES)), average=None, zero_division=0)
    own_m = compute_ownership_metrics(subgraphs, own_scores_list)

    dist_mae = float(np.mean(np.abs(np.array(dist_preds) - np.array(dist_trues)))) if dist_preds else 0.0
    orient_acc = float(np.mean(np.array(orient_preds) == np.array(orient_trues))) if orient_preds else 0.0
    layer_acc = float(np.mean(np.array(layer_preds) == np.array(layer_trues))) if layer_preds else 0.0
    chain_mae = float(np.mean(np.abs(np.array(chain_preds) - np.array(chain_trues)))) if chain_preds else 0.0

    # Composite model selection metric aligned with V2_SPEC.md Gates G3/G4/G5
    composite = (
        0.50 * macro_f1
        + 0.20 * own_m["shared_pwr_pin_top1"]
        + 0.15 * own_m["shared_pwr_ic_top1"]
        + 0.15 * max(0.0, 1.0 - dist_mae / 5.0)
    )

    out: Dict[str, Any] = {
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "accuracy": round(acc, 4),
        "per_class_f1": {ROLE_CLASSES[i]: round(float(per_class_f1[i]), 4) for i in range(NUM_ROLES)},
        "ownership": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in own_m.items()},
        "placement_prior": {
            "dist_mae_mm": round(dist_mae, 4),
            "orient_acc": round(orient_acc, 4),
            "same_layer_acc": round(layer_acc, 4),
            "chain_rank_mae": round(chain_mae, 4),
            "n_dist": len(dist_preds),
            "n_orient": len(orient_preds),
            "n_chain": len(chain_preds),
        },
        "composite": round(composite, 4),
    }
    if not force_no_sch:
        sch_sgs_sub = []
        sch_sc_sub = []
        for sg_i, sc_i in zip(subgraphs, own_scores_list):
            if sg_i.get("has_sch", False):
                sch_sgs_sub.append(sg_i)
                sch_sc_sub.append(sc_i)
        if sch_sgs_sub:
            sch_own = compute_ownership_metrics(sch_sgs_sub, sch_sc_sub)
            out["sch_matched_ownership"] = {
                k: round(float(v), 4) if isinstance(v, float) else v for k, v in sch_own.items()
            }
    if return_raw:
        out["raw_role_logits"] = np.concatenate(role_logits_all, axis=0) if role_logits_all else np.zeros((0, NUM_ROLES), dtype=np.float32)
        out["raw_role_true"] = np.array(y_true, dtype=np.int64)
        out["raw_own_scores"] = own_scores_list
    return out


def compute_ece_multiclass(logits: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    if len(targets) == 0:
        return 0.0
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=-1, keepdims=True)
    confs = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    accs = (preds == targets).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(targets)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        in_bin = (confs >= lo) & (confs <= hi if b == n_bins - 1 else confs < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(accs[in_bin].mean()) - float(confs[in_bin].mean()))
    return float(ece)


def compute_ece_binary(logits: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    if len(labels) == 0:
        return 0.0
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        in_bin = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(labels[in_bin].mean()) - float(probs[in_bin].mean()))
    return float(ece)


def fit_temperature_scaling(
    model: nn.Module,
    val_sgs: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Fit scalar T_role and T_own on v2_val minimizing NLL and record ECE before/after."""
    raw = evaluate_models_v2([model], val_sgs, device, force_no_sch=False, return_raw=True)
    r_logits = torch.from_numpy(raw["raw_role_logits"])
    r_true = torch.from_numpy(raw["raw_role_true"])

    own_l_list, own_y_list = [], []
    for sg, sc in zip(val_sgs, raw["raw_own_scores"]):
        v = sg["own_valid"]
        if v.any():
            own_l_list.append(sc[v])
            own_y_list.append(sg["own_labels"][v])
    o_logits = torch.from_numpy(np.concatenate(own_l_list, axis=0))
    o_true = torch.from_numpy(np.concatenate(own_y_list, axis=0))

    ece_role_before = compute_ece_multiclass(r_logits.numpy(), r_true.numpy())
    ece_own_before = compute_ece_binary(o_logits.numpy(), o_true.numpy())

    log_tr = nn.Parameter(torch.zeros(1))
    opt_r = torch.optim.LBFGS([log_tr], lr=0.08, max_iter=60)

    def _closure_r():
        opt_r.zero_grad()
        loss = F.cross_entropy(r_logits / log_tr.exp().clamp(0.2, 5.0), r_true)
        loss.backward()
        return loss

    opt_r.step(_closure_r)
    t_role = float(log_tr.exp().clamp(0.2, 5.0).item())

    log_to = nn.Parameter(torch.zeros(1))
    opt_o = torch.optim.LBFGS([log_to], lr=0.08, max_iter=60)

    def _closure_o():
        opt_o.zero_grad()
        loss = F.binary_cross_entropy_with_logits(o_logits / log_to.exp().clamp(0.2, 5.0), o_true)
        loss.backward()
        return loss

    opt_o.step(_closure_o)
    t_own = float(log_to.exp().clamp(0.2, 5.0).item())

    ece_role_after = compute_ece_multiclass((r_logits / t_role).numpy(), r_true.numpy())
    ece_own_after = compute_ece_binary((o_logits / t_own).numpy(), o_true.numpy())

    return {
        "T_role": round(t_role, 4),
        "T_own": round(t_own, 4),
        "ece_role_before": round(ece_role_before, 5),
        "ece_role_after": round(ece_role_after, 5),
        "ece_own_before": round(ece_own_before, 5),
        "ece_own_after": round(ece_own_after, 5),
    }


def train_single_experiment(
    exp_name: str,
    model: nn.Module,
    train_sgs: List[Dict[str, Any]],
    val_sgs: List[Dict[str, Any]],
    class_weights: torch.Tensor,
    device: torch.device,
    ckpt_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    use_bf16: bool = False,
    teachers: Optional[List[nn.Module]] = None,
    sch_dropout_p: float = 0.50,
) -> Dict[str, Any]:
    set_seed(seed)
    model = model.to(device)
    ema = ModelEMA(model, decay=0.995)
    no_decay_p: List[nn.Parameter] = []
    head_decay_p: List[nn.Parameter] = []
    body_decay_p: List[nn.Parameter] = []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "bias" in pname or "norm" in pname or "edge_bias" in pname:
            no_decay_p.append(param)
        elif pname.startswith("own_fc") or pname.startswith("prior_fc"):
            head_decay_p.append(param)
        else:
            body_decay_p.append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": no_decay_p, "weight_decay": 0.0},
            {"params": head_decay_p, "weight_decay": 1.2e-2},
            {"params": body_decay_p, "weight_decay": 4.0e-3},
        ],
        lr=lr,
    )
    warmup_epochs = min(3, max(1, epochs // 10))

    def _lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        prog = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    best_score = -1.0
    best_epoch = 0
    best_val_pure: Dict[str, Any] = {}
    best_val_sch: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    no_improve = 0

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_sgs)
        loss_sums = {"role": 0.0, "own": 0.0, "emb": 0.0, "prior": 0.0, "tot": 0.0}
        steps = 0

        for start in range(0, len(train_sgs), batch_size):
            batch_list = train_sgs[start : start + batch_size]
            batch = collate_block_diagonal_v2(
                batch_list, device, sch_dropout_p=sch_dropout_p, edge_drop_p=0.12
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                r_l, o_l, g_e, p_l = model.forward_batch(
                    batch["node_feats"],
                    batch["adj"],
                    batch["pair_indices"],
                    batch["pair_feats"],
                    batch["attn_mask"],
                    batch["graph_slices"],
                )
                loss_gt, parts = compute_gt_multitask_loss(
                    r_l.float(), o_l.float(), g_e.float(), p_l.float(), batch, class_weights
                )

                if teachers is not None:
                    with torch.no_grad():
                        tr_s = to_s = tg_s = tp_s = None
                        for tm in teachers:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                tr, to, tg, tp = tm.forward_batch(
                                    batch["node_feats"],
                                    batch["adj"],
                                    batch["pair_indices"],
                                    batch["pair_feats"],
                                    batch["attn_mask"],
                                    batch["graph_slices"],
                                )
                            tr_f, to_f, tg_f, tp_f = tr.float(), to.float(), tg.float(), tp.float()
                            tr_s = tr_f if tr_s is None else tr_s + tr_f
                            to_s = to_f if to_s is None else to_s + to_f
                            tg_s = tg_f if tg_s is None else tg_s + tg_f
                            tp_s = tp_f if tp_s is None else tp_s + tp_f
                        inv_t = 1.0 / float(len(teachers))
                        loss_kd = compute_distill_loss(
                            r_l.float(), o_l.float(), g_e.float(), p_l.float(),
                            tr_s * inv_t, to_s * inv_t, F.normalize(tg_s * inv_t, dim=-1), tp_s * inv_t,
                            batch, temp=2.0,
                        )
                    loss = 0.70 * loss_gt + 0.30 * loss_kd
                else:
                    loss = loss_gt

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ema.update(model)

            for k in ("role", "own", "emb", "prior"):
                loss_sums[k] += parts[k]
            loss_sums["tot"] += float(loss.item())
            steps += 1

        scheduler.step()

        if epoch == 1 or epoch % 3 == 0 or epoch == epochs:
            val_pure = evaluate_models_v2(
                [ema.shadow], val_sgs, device, force_no_sch=True, batch_size=batch_size, use_bf16=use_bf16
            )
            val_sch = evaluate_models_v2(
                [ema.shadow], val_sgs, device, force_no_sch=False, batch_size=batch_size, use_bf16=use_bf16
            )
            sch_m_own = val_sch.get("sch_matched_ownership", val_sch["ownership"])
            # Selection score prioritizes Pure-PCB Macro-F1 + Pure/Sch shared-rail Top-1 + Head 4 MAE
            comb = 0.65 * val_pure["composite"] + 0.35 * val_sch["composite"]
            row = {
                "epoch": epoch,
                "loss": round(loss_sums["tot"] / max(1, steps), 4),
                "pure_macro_f1": val_pure["macro_f1"],
                "pure_sh_pin_top1": val_pure["ownership"]["shared_pwr_pin_top1"],
                "pure_auc": val_pure["ownership"]["pair_roc_auc"],
                "sch_sh_pin_top1": val_sch["ownership"]["shared_pwr_pin_top1"],
                "sch_matched_sh_pin_top1": sch_m_own["shared_pwr_pin_top1"],
                "dist_mae": val_pure["placement_prior"]["dist_mae_mm"],
                "orient_acc": val_pure["placement_prior"]["orient_acc"],
                "same_layer_acc": val_pure["placement_prior"]["same_layer_acc"],
                "comb": round(comb, 4),
            }
            history.append(row)

            mark = ""
            if comb > best_score:
                best_score = comb
                best_epoch = epoch
                best_val_pure = val_pure
                best_val_sch = val_sch
                no_improve = 0
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_c = ckpt_path.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "state_dict": ema.shadow.state_dict(),
                        "model_class": model.__class__.__name__,
                        "hidden_dim": getattr(model, "hidden_dim", 128),
                        "num_layers": getattr(model, "num_layers", 6),
                        "num_heads": getattr(model, "num_heads", 4),
                        "epoch": epoch,
                        "seed": seed,
                        "comb": comb,
                        "val_pure": val_pure,
                        "val_sch": val_sch,
                    },
                    tmp_c,
                )
                os.replace(tmp_c, ckpt_path)
                mark = " *BEST*"
            else:
                no_improve += 1

            print(
                f"[{exp_name} ep {epoch:02d}/{epochs}] loss={row['loss']:.3f} | "
                f"pure(F1={row['pure_macro_f1']:.4f}, shPin={row['pure_sh_pin_top1']:.3f}, AUC={row['pure_auc']:.3f}) | "
                f"schM(shPin={row['sch_matched_sh_pin_top1']:.3f}) | MAE={row['dist_mae']:.2f}mm Or={row['orient_acc']:.3f} Lay={row['same_layer_acc']:.3f}{mark}",
                flush=True,
            )
            update_status_v2(
                stage="P3_train",
                current_exp=f"{exp_name}_ep{epoch}",
                metrics_snapshot=row,
            )
            if epoch >= 18 and no_improve >= 5:
                print(f"[{exp_name}] Early stopping at epoch {epoch} (best epoch {best_epoch}).", flush=True)
                break

    elapsed = round(time.time() - t0, 1)
    return {
        "exp_name": exp_name,
        "params": count_parameters(model),
        "best_epoch": best_epoch,
        "best_comb": round(best_score, 4),
        "elapsed_sec": elapsed,
        "best_val_pure": best_val_pure,
        "best_val_sch": best_val_sch,
        "history": history,
        "ckpt_path": str(ckpt_path),
    }


def finetune_heads_decoupled_v2(
    ckpt_path: Path,
    train_sgs: List[Dict[str, Any]],
    val_sgs: List[Dict[str, Any]],
    device: torch.device,
    teachers: Optional[List[nn.Module]] = None,
    epochs_own: int = 10,
    epochs_prior: int = 10,
    batch_size: int = 48,
    lr: float = 4.0e-4,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Stage 2: Freeze encoder + Head 1 (Role) + Head 3 (Emb); independently optimize Head 2 & Head 4.

    Guarantees zero degradation to peak Role Macro-F1 while recovering peak Ownership & Placement Prior
    without multi-task early-stopping conflict.
    """
    set_seed(seed)
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = load_model_from_ckpt(ckpt_path, device)
    t0 = time.time()

    base_pure = evaluate_models_v2([model], val_sgs, device, force_no_sch=True, batch_size=batch_size, use_bf16=True)
    base_sch = evaluate_models_v2([model], val_sgs, device, force_no_sch=False, batch_size=batch_size, use_bf16=True)
    base_sch_m = base_sch.get("sch_matched_ownership", base_sch["ownership"])

    def _own_score(vp: Dict[str, Any], vs: Dict[str, Any]) -> float:
        sm = vs.get("sch_matched_ownership", vs["ownership"])
        return (
            0.35 * vp["ownership"]["shared_pwr_pin_top1"]
            + 0.45 * sm["shared_pwr_pin_top1"]
            + 0.20 * vp["ownership"]["pair_roc_auc"]
        )

    def _prior_score(vp: Dict[str, Any]) -> float:
        pp = vp["placement_prior"]
        return (
            1.0 * max(0.0, 1.0 - pp["dist_mae_mm"] / 5.0)
            + 0.55 * pp["orient_acc"]
            + 0.45 * pp["same_layer_acc"]
        )

    # --- Stage 2A: Independent Head 2 (Ownership) Fine-Tuning ---
    best_own_sc = _own_score(base_pure, base_sch)
    best_own_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(
        f"[Stage2A Own init] pure(shPin={base_pure['ownership']['shared_pwr_pin_top1']:.4f}, "
        f"AUC={base_pure['ownership']['pair_roc_auc']:.4f}) | schM(shPin={base_sch_m['shared_pwr_pin_top1']:.4f}) "
        f"| score={best_own_sc:.4f}",
        flush=True,
    )

    for pname, param in model.named_parameters():
        param.requires_grad_(pname.startswith("own_"))
    own_no_dec = [p for n, p in model.named_parameters() if p.requires_grad and (p.ndim < 2 or "bias" in n or "norm" in n)]
    own_dec = [p for n, p in model.named_parameters() if p.requires_grad and not (p.ndim < 2 or "bias" in n or "norm" in n)]
    opt_own = torch.optim.AdamW(
        [{"params": own_no_dec, "weight_decay": 0.0}, {"params": own_dec, "weight_decay": 1.5e-2}],
        lr=lr,
    )
    sched_own = torch.optim.lr_scheduler.CosineAnnealingLR(opt_own, T_max=max(1, epochs_own), eta_min=lr * 0.05)

    own_improved_ep = 0
    for ep in range(1, epochs_own + 1):
        model.eval()  # Keep frozen encoder dropout deterministic; enable dropout only on own_drop
        model.own_drop.train()
        random.shuffle(train_sgs)
        for start in range(0, len(train_sgs), batch_size):
            batch = collate_block_diagonal_v2(train_sgs[start : start + batch_size], device, sch_dropout_p=0.50)
            opt_own.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    h_enc = model.encode(batch["node_feats"], batch["adj"], attn_mask=batch["attn_mask"])
                h_p = torch.index_select(h_enc, 0, batch["pair_indices"][:, 0])
                h_ic = torch.index_select(h_enc, 0, batch["pair_indices"][:, 1])
                h_net = torch.index_select(h_enc, 0, batch["pair_indices"][:, 2])
                own_in = torch.cat([h_p, h_ic, h_net, h_p * h_ic, h_p * h_net, batch["pair_feats"]], dim=-1)
                o_lin1 = model.own_norm(model.own_fc1(own_in))
                o_h = model.own_drop(o_lin1 * torch.sigmoid(o_lin1))
                o_lin2 = model.own_fc2(o_h)
                o_h2 = o_lin2 * torch.sigmoid(o_lin2)
                o_l = model.own_fc3(o_h2).squeeze(-1).float()

                ov = batch["own_valid"]
                loss_o = o_l.new_tensor(0.0)
                if ov.any():
                    o_logits = o_l[ov]
                    o_lbl = batch["own_labels"][ov]
                    o_sh_w = torch.where(batch["own_shared"][ov], 2.0, 1.0)
                    bce_raw = F.binary_cross_entropy_with_logits(o_logits, o_lbl, reduction="none")
                    pos_m = o_lbl > 0.5
                    neg_m = ~pos_m
                    l_pos = (bce_raw[pos_m] * o_sh_w[pos_m]).sum() / o_sh_w[pos_m].sum().clamp_min(1.0) if pos_m.any() else o_l.new_tensor(0.0)
                    l_neg = (bce_raw[neg_m] * o_sh_w[neg_m]).sum() / o_sh_w[neg_m].sum().clamp_min(1.0) if neg_m.any() else o_l.new_tensor(0.0)
                    loss_bce = 0.5 * l_pos + 0.5 * l_neg
                    if pos_m.any() and neg_m.any():
                        ps = o_logits[pos_m]
                        ns = o_logits[neg_m]
                        if ps.numel() > 256:
                            ps = ps[torch.randperm(ps.numel(), device=device)[:256]]
                        if ns.numel() > 512:
                            ns = ns[torch.randperm(ns.numel(), device=device)[:512]]
                        loss_auc = F.softplus(ns.unsqueeze(0) - ps.unsqueeze(1)).mean()
                    else:
                        loss_auc = o_l.new_tensor(0.0)
                    loss_o = loss_o + 0.85 * loss_bce + 0.90 * loss_auc
                if batch["pin_pack"] is not None:
                    p_idx, p_mask, p_tgt, p_w = batch["pin_pack"]
                    loss_o = loss_o + 0.85 * _masked_smoothed_ce(o_l[p_idx].masked_fill(~p_mask, -1e4), p_mask, p_tgt, p_w, eps=0.04)
                if batch["ic_pack"] is not None:
                    ic_idx, ic_pmask, ic_cmask, ic_tgt, ic_w = batch["ic_pack"]
                    ic_ps = o_l[ic_idx].masked_fill(~ic_pmask, -1e4)
                    ic_sc = (torch.logsumexp(ic_ps * 2.0, dim=-1) * 0.5).masked_fill(~ic_cmask, -1e4)
                    loss_o = loss_o + 1.25 * _masked_smoothed_ce(ic_sc, ic_cmask, ic_tgt, ic_w, eps=0.04)

                if teachers is not None and ov.any():
                    with torch.no_grad():
                        to_s = None
                        for tm in teachers:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                _, to, _, _ = tm.forward_batch(
                                    batch["node_feats"], batch["adj"], batch["pair_indices"],
                                    batch["pair_feats"], batch["attn_mask"], batch["graph_slices"],
                                )
                            to_f = to.float()
                            to_s = to_f if to_s is None else to_s + to_f
                        to_m = to_s / float(len(teachers))
                    loss_kd_o = F.mse_loss(o_l[ov], to_m[ov])
                    loss_o = 0.75 * loss_o + 0.25 * loss_kd_o

            loss_o.backward()
            torch.nn.utils.clip_grad_norm_(own_no_dec + own_dec, 1.5)
            opt_own.step()
        sched_own.step()

        vp = evaluate_models_v2([model], val_sgs, device, force_no_sch=True, batch_size=batch_size, use_bf16=True)
        vs = evaluate_models_v2([model], val_sgs, device, force_no_sch=False, batch_size=batch_size, use_bf16=True)
        sc = _own_score(vp, vs)
        sm = vs.get("sch_matched_ownership", vs["ownership"])
        mark = ""
        if sc > best_own_sc:
            best_own_sc = sc
            own_improved_ep = ep
            best_own_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " *BEST*"
        print(
            f"[Stage2A Own ep {ep:02d}/{epochs_own}] pure(shPin={vp['ownership']['shared_pwr_pin_top1']:.4f}, "
            f"AUC={vp['ownership']['pair_roc_auc']:.4f}) | schM(shPin={sm['shared_pwr_pin_top1']:.4f}) | sc={sc:.4f}{mark}",
            flush=True,
        )

    model.load_state_dict({k: v.to(device) for k, v in best_own_sd.items()})

    # --- Stage 2B: Independent Head 4 (Placement Prior) Fine-Tuning ---
    cur_pure = evaluate_models_v2([model], val_sgs, device, force_no_sch=True, batch_size=batch_size, use_bf16=True)
    best_pr_sc = _prior_score(cur_pure)
    best_pr_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(
        f"[Stage2B Prior init] MAE={cur_pure['placement_prior']['dist_mae_mm']:.3f}mm "
        f"Or={cur_pure['placement_prior']['orient_acc']:.4f} Lay={cur_pure['placement_prior']['same_layer_acc']:.4f} "
        f"| sc={best_pr_sc:.4f}",
        flush=True,
    )

    for pname, param in model.named_parameters():
        param.requires_grad_(pname.startswith("prior_"))
    pr_no_dec = [p for n, p in model.named_parameters() if p.requires_grad and (p.ndim < 2 or "bias" in n or "norm" in n)]
    pr_dec = [p for n, p in model.named_parameters() if p.requires_grad and not (p.ndim < 2 or "bias" in n or "norm" in n)]
    opt_pr = torch.optim.AdamW(
        [{"params": pr_no_dec, "weight_decay": 0.0}, {"params": pr_dec, "weight_decay": 1.8e-2}],
        lr=lr,
    )
    sched_pr = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pr, T_max=max(1, epochs_prior), eta_min=lr * 0.05)

    pr_improved_ep = 0
    for ep in range(1, epochs_prior + 1):
        model.eval()
        model.prior_drop.train()
        random.shuffle(train_sgs)
        for start in range(0, len(train_sgs), batch_size):
            batch = collate_block_diagonal_v2(train_sgs[start : start + batch_size], device, sch_dropout_p=0.50)
            opt_pr.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    h_enc = model.encode(batch["node_feats"], batch["adj"], attn_mask=batch["attn_mask"])
                r_in = torch.cat([h_enc, batch["node_feats"]], dim=-1)
                p_lin = model.prior_norm(model.prior_fc1(r_in))
                p_h = model.prior_drop(p_lin * torch.sigmoid(p_lin))
                p_out = model.prior_fc2(p_h).float()

                pv = batch["prior_valid"]
                if not pv.any():
                    continue
                tgt_d = batch["prior_dist_mm"][pv]
                pred_d = torch.expm1(p_out[pv, 0].clamp(-1.0, 4.0))
                # Direct L1 mm loss + log1p Huber loss for sharper median/MAE convergence
                loss_d = F.l1_loss(pred_d, tgt_d) * 0.35 + F.smooth_l1_loss(p_out[pv, 0], torch.log1p(tgt_d), beta=0.12)
                loss_lay = F.binary_cross_entropy_with_logits(p_out[pv, 5], batch["prior_same_layer"][pv])
                ov_m = pv & (batch["prior_orient"] >= 0)
                loss_or = (
                    F.cross_entropy(p_out[ov_m, 1:4], batch["prior_orient"][ov_m], label_smoothing=0.06)
                    if ov_m.any()
                    else p_out.new_tensor(0.0)
                )
                cv_m = pv & (batch["prior_chain_rank"] >= 0.0)
                loss_ch = (
                    F.binary_cross_entropy_with_logits(p_out[cv_m, 4], batch["prior_chain_rank"][cv_m])
                    if cv_m.any()
                    else p_out.new_tensor(0.0)
                )
                loss_p = 1.15 * loss_d + 0.85 * loss_or + 0.45 * loss_ch + 0.55 * loss_lay

            loss_p.backward()
            torch.nn.utils.clip_grad_norm_(pr_no_dec + pr_dec, 1.5)
            opt_pr.step()
        sched_pr.step()

        vp = evaluate_models_v2([model], val_sgs, device, force_no_sch=True, batch_size=batch_size, use_bf16=True)
        sc = _prior_score(vp)
        mark = ""
        if sc > best_pr_sc:
            best_pr_sc = sc
            pr_improved_ep = ep
            best_pr_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " *BEST*"
        print(
            f"[Stage2B Prior ep {ep:02d}/{epochs_prior}] MAE={vp['placement_prior']['dist_mae_mm']:.3f}mm "
            f"Or={vp['placement_prior']['orient_acc']:.4f} Lay={vp['placement_prior']['same_layer_acc']:.4f} | sc={sc:.4f}{mark}",
            flush=True,
        )

    model.load_state_dict({k: v.to(device) for k, v in best_pr_sd.items()})
    for param in model.parameters():
        param.requires_grad_(True)

    final_pure = evaluate_models_v2([model], val_sgs, device, force_no_sch=True, batch_size=batch_size, use_bf16=True)
    final_sch = evaluate_models_v2([model], val_sgs, device, force_no_sch=False, batch_size=batch_size, use_bf16=True)
    final_comb = 0.65 * final_pure["composite"] + 0.35 * final_sch["composite"]

    ck["state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ck["stage2_own_ep"] = own_improved_ep
    ck["stage2_prior_ep"] = pr_improved_ep
    ck["comb"] = final_comb
    ck["val_pure"] = final_pure
    ck["val_sch"] = final_sch
    tmp_c = ckpt_path.with_suffix(".pt.tmp")
    torch.save(ck, tmp_c)
    os.replace(tmp_c, ckpt_path)

    return {
        "own_improved_ep": own_improved_ep,
        "prior_improved_ep": pr_improved_ep,
        "elapsed_sec": round(time.time() - t0, 1),
        "val_pure": final_pure,
        "val_sch": final_sch,
        "final_comb": round(final_comb, 4),
    }


def export_and_verify_onnx_v2(
    model: SubcircuitGPSv2,
    sample_sgs: List[Dict[str, Any]],
    onnx_path: Path,
) -> Dict[str, Any]:
    """Export SubcircuitGPSv2 to ONNX opset 17 & verify pure-Rust contract, parity, and latency."""
    model_cpu = model.to("cpu").eval()
    sg0 = next(sg for sg in sample_sgs if sg["pair_feats"].shape[0] > 0)
    dummy_nf = torch.from_numpy(sg0["node_feats"])
    dummy_adj = torch.from_numpy(sg0["adj"])
    dummy_pi = torch.from_numpy(sg0["pair_indices"])
    dummy_pf = torch.from_numpy(sg0["pair_feats"])

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_onnx = onnx_path.with_suffix(".onnx.tmp")
    torch.onnx.export(
        model_cpu,
        (dummy_nf, dummy_adj, dummy_pi, dummy_pf),
        str(tmp_onnx),
        dynamo=False,
        opset_version=17,
        do_constant_folding=True,
        input_names=["node_feats", "adj", "pair_indices", "pair_feats"],
        output_names=["role_logits", "ownership_logits", "graph_embedding", "placement_prior"],
        dynamic_axes={
            "node_feats": {0: "num_nodes"},
            "adj": {1: "num_nodes", 2: "num_nodes"},
            "pair_indices": {0: "num_pairs"},
            "pair_feats": {0: "num_pairs"},
            "role_logits": {0: "num_nodes"},
            "ownership_logits": {0: "num_pairs"},
            "placement_prior": {0: "num_nodes"},
        },
    )
    os.replace(tmp_onnx, onnx_path)

    om = onnx.load(str(onnx_path))
    onnx.checker.check_model(om)
    op_types = sorted({n.op_type for n in om.graph.node})
    non_safe = sorted(set(op_types) - PURE_RUST_SAFE_OPS)
    size_bytes = onnx_path.stat().st_size
    size_mb = size_bytes / (1024.0 * 1024.0)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    eval_subset = [sg for sg in sample_sgs if sg["pair_feats"].shape[0] > 0][:30]
    max_diffs = [0.0, 0.0, 0.0, 0.0]
    with torch.no_grad():
        for sg in eval_subset:
            pt_outs = model_cpu(
                torch.from_numpy(sg["node_feats"]),
                torch.from_numpy(sg["adj"]),
                torch.from_numpy(sg["pair_indices"]),
                torch.from_numpy(sg["pair_feats"]),
            )
            ort_outs = sess.run(
                None,
                {
                    "node_feats": sg["node_feats"],
                    "adj": sg["adj"],
                    "pair_indices": sg["pair_indices"],
                    "pair_feats": sg["pair_feats"],
                },
            )
            for idx in range(4):
                max_diffs[idx] = max(max_diffs[idx], float(np.max(np.abs(pt_outs[idx].numpy() - ort_outs[idx]))))

    # Latency benchmark on ~57-node subgraph
    for sg in eval_subset[:5]:
        sess.run(None, {"node_feats": sg["node_feats"], "adj": sg["adj"], "pair_indices": sg["pair_indices"], "pair_feats": sg["pair_feats"]})

    rng = np.random.default_rng(42)
    syn_feed = {
        "node_feats": rng.standard_normal((57, 32), dtype=np.float32),
        "adj": np.clip(rng.standard_normal((4, 57, 57), dtype=np.float32), 0.0, 1.0),
        "pair_indices": rng.integers(0, 57, size=(48, 3), dtype=np.int64),
        "pair_feats": rng.standard_normal((48, 20), dtype=np.float32),
    }
    for _ in range(5):
        sess.run(None, syn_feed)
    lat_syn = []
    for _ in range(100):
        t0 = time.perf_counter()
        sess.run(None, syn_feed)
        lat_syn.append((time.perf_counter() - t0) * 1000.0)
    lat_syn.sort()

    return {
        "onnx_path": str(onnx_path),
        "size_bytes": size_bytes,
        "size_mb": round(size_mb, 3),
        "op_types": op_types,
        "non_safe_ops": non_safe,
        "max_abs_diff_role": max_diffs[0],
        "max_abs_diff_own": max_diffs[1],
        "max_abs_diff_emb": max_diffs[2],
        "max_abs_diff_prior": max_diffs[3],
        "max_abs_diff_all": max(max_diffs),
        "cpu_p50_ms_ak5552_scale": round(float(np.median(lat_syn)), 3),
        "cpu_mean_ms_ak5552_scale": round(float(np.mean(lat_syn)), 3),
    }


def load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> nn.Module:
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    cls_name = ck["model_class"]
    if cls_name == "SubcircuitMPNNv2Base":
        m = SubcircuitMPNNv2Base(hidden_dim=ck["hidden_dim"], num_layers=ck["num_layers"])
    else:
        m = SubcircuitGPSv2(
            hidden_dim=ck["hidden_dim"],
            num_layers=ck["num_layers"],
            num_heads=ck["num_heads"],
        )
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="P3: Run Exp A/B/C/D ablation + distillation + export.")
    parser.add_argument("--exp", choices=["all", "A", "B", "B_pure", "C", "D", "finetune", "export"], default="all")
    parser.add_argument("--epochs-deploy", type=int, default=30)
    parser.add_argument("--epochs-teacher", type=int, default=27)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr-deploy", type=float, default=9.0e-4)
    parser.add_argument("--lr-teacher", type=float, default=6.5e-4)
    parser.add_argument("--teacher-mode", choices=["3seed", "5seed_het"], default="5seed_het")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required for v2 training.")
    print(f"[env] PyTorch {torch.__version__} | Device: {torch.cuda.get_device_name(0)}", flush=True)

    proc_dir = LAB_ROOT / "data" / "processed_v2"
    ckpt_dir = LAB_ROOT / "checkpoints_v2"
    art_dir = LAB_ROOT / "artifacts" / "v2"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    with (proc_dir / "train_subgraphs_v2.pkl").open("rb") as f:
        train_sgs = [sg for sg in pickle.load(f) if sg["pair_feats"].shape[0] > 0 and sg["node_mask"].any()]
    with (proc_dir / "val_subgraphs_v2.pkl").open("rb") as f:
        val_sgs = [sg for sg in pickle.load(f) if sg["pair_feats"].shape[0] > 0 and sg["node_mask"].any()]

    precompute_subgraph_collate_meta(train_sgs)
    precompute_subgraph_collate_meta(val_sgs)
    class_weights = compute_class_weights_v2(train_sgs, device)
    print(f"[data] train={len(train_sgs)} | val={len(val_sgs)} subgraphs", flush=True)

    summary_path = art_dir / "p3_experiments_summary_v2.json"
    exp_summary: Dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    def _save_summary() -> None:
        summary_path.write_text(json.dumps(exp_summary, indent=2), encoding="utf-8")

    # Exp A: v1 MPNN (H=112, L=4) on v2 data
    if args.exp in ("all", "A"):
        m_a = SubcircuitMPNNv2Base(hidden_dim=112, num_layers=4, dropout=0.18)
        res_a = train_single_experiment(
            "ExpA_MPNN",
            m_a,
            train_sgs,
            val_sgs,
            class_weights,
            device,
            ckpt_dir / "exp_a_mpnn_best.pt",
            epochs=args.epochs_deploy,
            batch_size=args.batch_size,
            lr=1.1e-3,
            seed=42,
            use_bf16=True,
        )
        exp_summary["ExpA"] = res_a
        _save_summary()

    # Exp B: Direct GPS-Deploy (H=128, L=6, heads=4)
    if args.exp in ("all", "B"):
        m_b = SubcircuitGPSv2(hidden_dim=128, num_layers=6, num_heads=4, dropout=0.22)
        res_b = train_single_experiment(
            "ExpB_GPS_Deploy",
            m_b,
            train_sgs,
            val_sgs,
            class_weights,
            device,
            ckpt_dir / "exp_b_gps_deploy_best.pt",
            epochs=args.epochs_deploy,
            batch_size=args.batch_size,
            lr=args.lr_deploy,
            seed=42,
            use_bf16=True,
        )
        exp_summary["ExpB"] = res_b
        _save_summary()

    # Exp B-PureOnly Ablation (100% sch dropout = Pure-PCB-only training, verifies <=0.5% drop in Gate G4)
    if args.exp in ("all", "B_pure"):
        m_bp = SubcircuitGPSv2(hidden_dim=128, num_layers=6, num_heads=4, dropout=0.22)
        res_bp = train_single_experiment(
            "ExpB_PureOnly",
            m_bp,
            train_sgs,
            val_sgs,
            class_weights,
            device,
            ckpt_dir / "exp_b_pure_only_best.pt",
            epochs=args.epochs_deploy,
            batch_size=args.batch_size,
            lr=args.lr_deploy,
            seed=42,
            use_bf16=True,
            sch_dropout_p=1.0,
        )
        exp_summary["ExpB_PureOnly"] = res_bp
        _save_summary()

    # Exp C: 5-Seed Heterogeneous Large Teacher Ensemble (3x H=256 L=8 + 2x H=320 L=6, bf16)
    teacher_specs = [
        ("s42", 256, 8, 8, 42, 0.24, "exp_c_teacher_s42_best.pt"),
        ("s1024", 256, 8, 8, 1024, 0.24, "exp_c_teacher_s1024_best.pt"),
        ("s2026", 256, 8, 8, 2026, 0.24, "exp_c_teacher_s2026_best.pt"),
    ]
    if args.teacher_mode == "5seed_het":
        teacher_specs.extend([
            ("s777_w320", 320, 6, 8, 777, 0.25, "exp_c_teacher_s777_w320_best.pt"),
            ("s2027_w320", 320, 6, 8, 2027, 0.25, "exp_c_teacher_s2027_w320_best.pt"),
        ])

    if args.exp in ("all", "C"):
        t_runs = []
        for tag, hdim, nlay, nhead, s, drop, fname in teacher_specs:
            m_c = SubcircuitGPSv2(hidden_dim=hdim, num_layers=nlay, num_heads=nhead, dropout=drop)
            res_c = train_single_experiment(
                f"ExpC_Teacher_{tag}",
                m_c,
                train_sgs,
                val_sgs,
                class_weights,
                device,
                ckpt_dir / fname,
                epochs=args.epochs_teacher,
                batch_size=min(args.batch_size, 40),
                lr=args.lr_teacher,
                seed=s,
                use_bf16=True,
            )
            t_runs.append(res_c)
        teachers = [load_model_from_ckpt(ckpt_dir / fname, device) for _, _, _, _, _, _, fname in teacher_specs]
        ens_val_pure = evaluate_models_v2(teachers, val_sgs, device, force_no_sch=True, batch_size=40, use_bf16=True)
        ens_val_sch = evaluate_models_v2(teachers, val_sgs, device, force_no_sch=False, batch_size=40, use_bf16=True)
        exp_summary["ExpC"] = {
            "mode": args.teacher_mode,
            "specs": [t[0] for t in teacher_specs],
            "runs": t_runs,
            "ensemble_val_pure": ens_val_pure,
            "ensemble_val_sch": ens_val_sch,
        }
        _save_summary()
        sch_m_ens = ens_val_sch.get("sch_matched_ownership", ens_val_sch["ownership"])
        print(
            f"[ExpC {len(teachers)}-Teacher Ensemble val] pure F1={ens_val_pure['macro_f1']:.4f} "
            f"shPin={ens_val_pure['ownership']['shared_pwr_pin_top1']:.3f} | "
            f"schM shPin={sch_m_ens['shared_pwr_pin_top1']:.3f}",
            flush=True,
        )

    # Exp D: Distilled GPS-Deploy (H=128, L=6, heads=4) + Stage 2 Frozen-Backbone Decoupled Head Calibration
    if args.exp in ("all", "D"):
        avail_ckpts = [ckpt_dir / fname for _, _, _, _, _, _, fname in teacher_specs if (ckpt_dir / fname).exists()]
        teachers = [load_model_from_ckpt(p, device) for p in avail_ckpts]
        print(f"[ExpD] Distilling from {len(teachers)} heterogeneous teachers: {[p.name for p in avail_ckpts]}", flush=True)
        m_d = SubcircuitGPSv2(hidden_dim=128, num_layers=6, num_heads=4, dropout=0.22)
        res_d = train_single_experiment(
            "ExpD_GPS_Distilled",
            m_d,
            train_sgs,
            val_sgs,
            class_weights,
            device,
            ckpt_dir / "exp_d_gps_distilled_best.pt",
            epochs=args.epochs_deploy,
            batch_size=min(args.batch_size, 40),
            lr=args.lr_deploy,
            seed=777,
            use_bf16=True,
            teachers=teachers,
        )
        res_s2 = finetune_heads_decoupled_v2(
            ckpt_dir / "exp_d_gps_distilled_best.pt",
            train_sgs,
            val_sgs,
            device,
            teachers=teachers,
            epochs_own=10,
            epochs_prior=10,
            batch_size=40,
            lr=4.0e-4,
            seed=2026,
        )
        res_d["stage2_decoupled"] = res_s2
        exp_summary["ExpD"] = res_d
        _save_summary()

    if args.exp == "finetune":
        avail_ckpts = [ckpt_dir / fname for _, _, _, _, _, _, fname in teacher_specs if (ckpt_dir / fname).exists()]
        teachers = [load_model_from_ckpt(p, device) for p in avail_ckpts] if avail_ckpts else None
        res_s2 = finetune_heads_decoupled_v2(
            ckpt_dir / "exp_d_gps_distilled_best.pt",
            train_sgs,
            val_sgs,
            device,
            teachers=teachers,
            epochs_own=10,
            epochs_prior=10,
            batch_size=40,
            lr=4.0e-4,
            seed=2026,
        )
        exp_summary["ExpD_stage2"] = res_s2
        _save_summary()

    # Winner Selection (Exp B vs Exp D) + Calibration + ONNX Export
    if args.exp in ("all", "export"):
        ck_b = ckpt_dir / "exp_b_gps_deploy_best.pt"
        ck_d = ckpt_dir / "exp_d_gps_distilled_best.pt"
        m_b = load_model_from_ckpt(ck_b, device)
        m_d = load_model_from_ckpt(ck_d, device)

        vb_pure = evaluate_models_v2([m_b], val_sgs, device, force_no_sch=True)
        vb_sch = evaluate_models_v2([m_b], val_sgs, device, force_no_sch=False)
        vd_pure = evaluate_models_v2([m_d], val_sgs, device, force_no_sch=True)
        vd_sch = evaluate_models_v2([m_d], val_sgs, device, force_no_sch=False)

        score_b = 0.65 * vb_pure["composite"] + 0.35 * vb_sch["composite"]
        score_d = 0.65 * vd_pure["composite"] + 0.35 * vd_sch["composite"]
        winner_name = "ExpD" if score_d >= score_b else "ExpB"
        winner_model = m_d if winner_name == "ExpD" else m_b
        winner_ckpt = ck_d if winner_name == "ExpD" else ck_b

        print(f"[winner] ExpB={score_b:.4f} vs ExpD={score_d:.4f} -> Selected {winner_name}", flush=True)

        calib = fit_temperature_scaling(winner_model, val_sgs, device)
        calib["winner_exp"] = winner_name
        calib["winner_ckpt"] = str(winner_ckpt)
        calib["score_exp_b"] = round(score_b, 4)
        calib["score_exp_d"] = round(score_d, 4)
        (art_dir / "calibration_v2.json").write_text(json.dumps(calib, indent=2), encoding="utf-8")

        onnx_info = export_and_verify_onnx_v2(
            winner_model, val_sgs, art_dir / "subcircuit_gps_v2.onnx"
        )
        exp_summary["winner"] = {
            "name": winner_name,
            "ckpt": str(winner_ckpt),
            "calibration": calib,
            "onnx": onnx_info,
        }
        _save_summary()
        update_status_v2(
            stage="P3_complete",
            current_exp=f"winner_{winner_name}_exported",
            metrics_snapshot={
                "winner": winner_name,
                "onnx_mb": onnx_info["size_mb"],
                "cpu_p50_ms": onnx_info["cpu_p50_ms_ak5552_scale"],
                "max_diff": onnx_info["max_abs_diff_all"],
                "T_role": calib["T_role"],
                "T_own": calib["T_own"],
            },
        )
        print(json.dumps(exp_summary["winner"], indent=2), flush=True)


if __name__ == "__main__":
    main()
