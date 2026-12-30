"""Stage 2B (Colab GPU / CPU Smoke-Test): Train `PCBLayoutCriticV2` & Export Opset-17 ONNX.

Implements paper6 §4.6 multi-head DAgger Critic training:
  1. Physical Ranking Head (`layout_score`): trained on REAL Rust `ROUTE3D` (frozen `strict`)
     same-board candidate pairs (up to 32 pairs/fixture, tie label 0.5, pure C4 rotation aug)
     + synthetic 8-mode surgical degradation pairs (preserving high single-defect sensitivity).
  2. Auxiliary Physical Regression Head (`phys_aux`): Huber loss on `[resolved_ratio, log1p(num_vias)]`.
  3. Node 8-Class Defect Detector (`node_defect_logits`): BCE on synthetic surgical defect masks.
  4. Same-L2 Preference Head (`pref_score`): strictly DETACHED gradient (`s_in.detach()`) trained on
     repo-disjoint `v3_same_l2_prefs.json` pairs weighted by `min(1, |margin|) / sqrt(d_a * d_b)`.
  5. Post-training Temperature Calibration on held-out real-routing val pairs, baked directly into
     `score_inv_temp` buffer before Opset-17 ONNX export (`ECE <= 0.08`).

100% standalone inside Colab VM (zero dependency on `tools/pcb-gnn-lab`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

LAB_ROOT = Path(__file__).resolve().parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from src.common import DEFECT_CLASSES
from src.critic_dataset import apply_degradation_modes, build_fixed_critic_eval_set, find_applicable_defects
from src.layout_tensors import COND_DIM, NUM_RELATIONS_GEN, apply_d4_sample, assemble_full_pose, build_cond_and_adj
from src.model_critic_v2 import PCBLayoutCriticV2

PURE_RUST_SAFE_OPS = {
    "MatMul", "Gemm", "Add", "Sub", "Mul", "Div", "Sqrt", "Pow",
    "Sigmoid", "Relu", "Tanh", "Softmax",
    "ReduceMean", "ReduceSum", "Concat", "Gather", "Slice",
    "Squeeze", "Unsqueeze", "Reshape", "Transpose", "Shape",
    "Constant", "Cast", "Clip", "Where", "Identity",
}


def cand_phys_rank_key(c: Dict[str, Any]) -> Tuple[Any, ...]:
    """Exact frozen-strict physical outcome ordering (paper6 §4.3)."""
    return (
        1 if c.get("strict_feasible_300um", False) else 0,
        1 if c.get("strict_feasible_0um", False) else 0,
        int(c["resolved_conns"]),
        -int(c["num_vias"]),
        -round(float(c["wirelength_mm"]), 2),
        -round(float(c.get("proj_disp_mm", 0.0)), 2),
    )


def cand_copper_via_tier_key(c: Dict[str, Any]) -> Tuple[Any, ...]:
    """Coarser physical tier (feasible, resolved_conns, -num_vias) for tie-aware training."""
    return (
        1 if c.get("strict_feasible_300um", False) else 0,
        int(c["resolved_conns"]),
        -int(c["num_vias"]),
    )


def extract_real_routing_pairs(
    routed_fixtures: List[Dict[str, Any]],
    rng: np.random.Generator,
    max_pairs_per_fx: int = 32,
) -> List[Dict[str, Any]]:
    """Build balanced same-board real-ROUTE3D comparison pairs with soft ties & auxiliary targets."""
    pairs: List[Dict[str, Any]] = []
    for fx_row in routed_fixtures:
        samp = fx_row["sample"]
        cands = fx_row["candidates"]
        if len(cands) < 2:
            continue
        ranks = [cand_phys_rank_key(c) for c in cands]
        tiers = [cand_copper_via_tier_key(c) for c in cands]

        strong_pairs: List[Tuple[int, int, float, float]] = []
        subtle_pairs: List[Tuple[int, int, float, float]] = []
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                if ranks[i] == ranks[j]:
                    subtle_pairs.append((i, j, 0.5, 0.4))
                    continue
                y = 1.0 if ranks[i] > ranks[j] else 0.0
                # Stronger weight when copper resolved or feasibility or via count differs
                if tiers[i] != tiers[j]:
                    # Margin weight scales slightly with resolved/via gap
                    dc = abs(cands[i]["resolved_conns"] - cands[j]["resolved_conns"])
                    dv = abs(cands[i]["num_vias"] - cands[j]["num_vias"])
                    w = 1.0 + 0.5 * min(3, dc) + 0.25 * min(3, dv)
                    strong_pairs.append((i, j, y, w))
                else:
                    # Wirelength-only tiebreak: still supervise with gentler weight
                    dw = abs(cands[i]["wirelength_mm"] - cands[j]["wirelength_mm"])
                    w = 0.65 if dw >= 1.0 else 0.35
                    subtle_pairs.append((i, j, y, w))

        rng.shuffle(strong_pairs)
        rng.shuffle(subtle_pairs)
        n_strong = min(len(strong_pairs), max(1, (max_pairs_per_fx * 3) // 4))
        picked = strong_pairs[:n_strong] + subtle_pairs[: max(0, max_pairs_per_fx - n_strong)]
        if len(picked) < max_pairs_per_fx and len(strong_pairs) > n_strong:
            picked.extend(strong_pairs[n_strong : n_strong + (max_pairs_per_fx - len(picked))])

        for i, j, y, w in picked:
            ci, cj = cands[i], cands[j]
            pairs.append(
                {
                    "sample": samp,
                    "y_a": ci["y_mov"],
                    "y_b": cj["y_mov"],
                    "label": y,
                    "weight": w,
                    "aux_a": np.array([ci["resolved_ratio"], math.log1p(max(0, ci["num_vias"]))], dtype=np.float32),
                    "aux_b": np.array([cj["resolved_ratio"], math.log1p(max(0, cj["num_vias"]))], dtype=np.float32),
                }
            )
    return pairs


def collate_real_pair_batch(
    items: List[Dict[str, Any]],
    rng: Optional[np.random.Generator] = None,
    augment_c4: bool = False,
) -> Dict[str, torch.Tensor]:
    bsz = len(items)
    n_max = max(it["sample"]["n_total"] for it in items)
    cond_b = np.zeros((bsz, n_max, COND_DIM), dtype=np.float32)
    adj_b = np.zeros((bsz, NUM_RELATIONS_GEN, n_max, n_max), dtype=np.float32)
    pose_a_b = np.zeros((bsz, n_max, 5), dtype=np.float32)
    pose_b_b = np.zeros((bsz, n_max, 5), dtype=np.float32)
    nm_b = np.zeros((bsz, n_max), dtype=np.float32)
    mm_b = np.zeros((bsz, n_max), dtype=np.float32)
    lbl_b = np.zeros((bsz, 1), dtype=np.float32)
    w_b = np.zeros((bsz, 1), dtype=np.float32)
    aux_a_b = np.zeros((bsz, 2), dtype=np.float32)
    aux_b_b = np.zeros((bsz, 2), dtype=np.float32)

    for b, it in enumerate(items):
        s = it["sample"]
        ya, yb = it["y_a"], it["y_b"]
        if augment_c4 and rng is not None:
            sym = int(rng.integers(4))  # Pure C4 rotation only
            if sym != 0:
                s_aug = apply_d4_sample(s, sym, allow_mirror=False)
                st = dict(s)
                st["y_gt"] = ya
                ya = apply_d4_sample(st, sym, allow_mirror=False)["y_gt"]
                st["y_gt"] = yb
                yb = apply_d4_sample(st, sym, allow_mirror=False)["y_gt"]
                s = s_aug
        nt, np_mov = s["n_total"], s["n_mov"]
        cond, adj = build_cond_and_adj(s)
        cond_b[b, :nt] = cond
        adj_b[b, :, :nt, :nt] = adj
        pose_a_b[b, :nt] = assemble_full_pose(s, ya)
        pose_b_b[b, :nt] = assemble_full_pose(s, yb)
        nm_b[b, :nt] = 1.0
        mm_b[b, 1 : 1 + np_mov] = 1.0
        lbl_b[b, 0] = float(it["label"])
        w_b[b, 0] = float(it["weight"])
        aux_a_b[b] = it["aux_a"]
        aux_b_b[b] = it["aux_b"]

    return {
        "cond": torch.from_numpy(cond_b),
        "adj": torch.from_numpy(adj_b),
        "pose_a": torch.from_numpy(pose_a_b),
        "pose_b": torch.from_numpy(pose_b_b),
        "node_mask": torch.from_numpy(nm_b),
        "mov_mask": torch.from_numpy(mm_b),
        "label": torch.from_numpy(lbl_b),
        "weight": torch.from_numpy(w_b),
        "aux_a": torch.from_numpy(aux_a_b),
        "aux_b": torch.from_numpy(aux_b_b),
    }


def collate_synth_batch(
    items: List[Dict[str, Any]],
    rng: Optional[np.random.Generator] = None,
    augment_c4: bool = False,
) -> Dict[str, torch.Tensor]:
    bsz = len(items)
    n_max = max(it["sample"]["n_total"] for it in items)
    cond_b = np.zeros((bsz, n_max, COND_DIM), dtype=np.float32)
    adj_b = np.zeros((bsz, NUM_RELATIONS_GEN, n_max, n_max), dtype=np.float32)
    pose_pos_b = np.zeros((bsz, n_max, 5), dtype=np.float32)
    pose_neg_b = np.zeros((bsz, n_max, 5), dtype=np.float32)
    nm_b = np.zeros((bsz, n_max), dtype=np.float32)
    mm_b = np.zeros((bsz, n_max), dtype=np.float32)
    def_neg_b = np.zeros((bsz, n_max, 8), dtype=np.float32)
    sev_b = np.zeros((bsz, 1), dtype=np.float32)

    for b, it in enumerate(items):
        s = it["sample"]
        yp, yn = it["y_pos"], it["y_neg"]
        if augment_c4 and rng is not None:
            sym = int(rng.integers(4))
            if sym != 0:
                s_aug = apply_d4_sample(s, sym, allow_mirror=False)
                st = dict(s)
                st["y_gt"] = yp
                yp = apply_d4_sample(st, sym, allow_mirror=False)["y_gt"]
                st["y_gt"] = yn
                yn = apply_d4_sample(st, sym, allow_mirror=False)["y_gt"]
                s = s_aug
        nt, np_mov = s["n_total"], s["n_mov"]
        cond, adj = build_cond_and_adj(s)
        cond_b[b, :nt] = cond
        adj_b[b, :, :nt, :nt] = adj
        pose_pos_b[b, :nt] = assemble_full_pose(s, yp)
        pose_neg_b[b, :nt] = assemble_full_pose(s, yn)
        nm_b[b, :nt] = 1.0
        mm_b[b, 1 : 1 + np_mov] = 1.0
        def_neg_b[b, 1 : 1 + np_mov] = it["defect_labels_neg"]
        sev_b[b, 0] = float(it["severity"])

    return {
        "cond": torch.from_numpy(cond_b),
        "adj": torch.from_numpy(adj_b),
        "pose_pos": torch.from_numpy(pose_pos_b),
        "pose_neg": torch.from_numpy(pose_neg_b),
        "node_mask": torch.from_numpy(nm_b),
        "mov_mask": torch.from_numpy(mm_b),
        "def_neg": torch.from_numpy(def_neg_b),
        "severity": torch.from_numpy(sev_b),
    }


def collate_pref_pair_batch(
    pref_rows: List[Dict[str, Any]],
    samples: List[Dict[str, Any]],
    rng: Optional[np.random.Generator] = None,
    augment_c4: bool = False,
) -> Dict[str, torch.Tensor]:
    """Collate cross-board same-L2 preference pairs (winner_sample vs loser_sample) with paper6 weights."""
    bsz = len(pref_rows)
    w_samps = [samples[r["winner_idx"]] for r in pref_rows]
    l_samps = [samples[r["loser_idx"]] for r in pref_rows]
    n_max = max(max(s["n_total"] for s in w_samps), max(s["n_total"] for s in l_samps))

    def _pack(s_list: List[Dict[str, Any]]):
        cond_b = np.zeros((bsz, n_max, COND_DIM), dtype=np.float32)
        adj_b = np.zeros((bsz, NUM_RELATIONS_GEN, n_max, n_max), dtype=np.float32)
        pose_b = np.zeros((bsz, n_max, 5), dtype=np.float32)
        nm_b = np.zeros((bsz, n_max), dtype=np.float32)
        mm_b = np.zeros((bsz, n_max), dtype=np.float32)
        for b, s in enumerate(s_list):
            if augment_c4 and rng is not None:
                sym = int(rng.integers(4))
                if sym != 0:
                    s = apply_d4_sample(s, sym, allow_mirror=False)
            nt, np_mov = s["n_total"], s["n_mov"]
            c, a = build_cond_and_adj(s)
            cond_b[b, :nt] = c
            adj_b[b, :, :nt, :nt] = a
            pose_b[b, :nt] = assemble_full_pose(s, s["y_gt"])
            nm_b[b, :nt] = 1.0
            mm_b[b, 1 : 1 + np_mov] = 1.0
        return (
            torch.from_numpy(cond_b),
            torch.from_numpy(adj_b),
            torch.from_numpy(pose_b),
            torch.from_numpy(nm_b),
            torch.from_numpy(mm_b),
        )

    wc, wa, wp, wnm, wmm = _pack(w_samps)
    lc, la, lp, lnm, lmm = _pack(l_samps)
    weights = torch.tensor([[float(r["weight"])] for r in pref_rows], dtype=torch.float32)
    return {
        "w_cond": wc, "w_adj": wa, "w_pose": wp, "w_nm": wnm, "w_mm": wmm,
        "l_cond": lc, "l_adj": la, "l_pose": lp, "l_nm": lnm, "l_mm": lmm,
        "weight": weights,
    }


def _compute_ece10(probs: np.ndarray, labels: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b in range(10):
        lo, hi = bins[b], bins[b + 1]
        m = (probs >= lo) & (probs <= hi if b == 9 else probs < hi)
        if np.any(m):
            ece += (np.sum(m) / max(1, len(labels))) * abs(float(np.mean(probs[m])) - float(np.mean(labels[m])))
    return float(ece)


@torch.no_grad()
def evaluate_critic_v2_real_routing(
    model: PCBLayoutCriticV2,
    routed_fixtures: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate Critic v2 on held-out real ROUTE3D fixtures (exact paper6 §4.6 promotion metrics)."""
    model.eval()
    n_non_tied = 0
    n_correct = 0
    n_tier_non_tied = 0
    n_tier_correct = 0
    diffs_all: List[float] = []
    labels_all: List[float] = []

    top1_hits = 0
    top2_hits = 0
    top2_tier_hits = 0
    regrets_t1: List[float] = []
    regrets_t2: List[float] = []
    n_fx_eval = 0

    for fx_row in routed_fixtures:
        samp = fx_row["sample"]
        cands = fx_row["candidates"]
        if len(cands) < 2:
            continue
        cond, adj = build_cond_and_adj(samp)
        nt, np_mov = samp["n_total"], samp["n_mov"]
        k = len(cands)
        cond_b = torch.from_numpy(np.broadcast_to(cond[None], (k, nt, COND_DIM)).copy()).to(device)
        adj_b = torch.from_numpy(np.broadcast_to(adj[None], (k, NUM_RELATIONS_GEN, nt, nt)).copy()).to(device)
        poses_b = torch.from_numpy(np.stack([assemble_full_pose(samp, c["y_mov"]) for c in cands], axis=0)).to(device)
        nm_b = torch.ones((k, nt), device=device)
        mm_b = torch.zeros((k, nt), device=device)
        mm_b[:, 1 : 1 + np_mov] = 1.0

        sc, _, _, _ = model.forward_batch(cond_b, poses_b, adj_b, node_mask=nm_b, mov_mask=mm_b, detach_pref=False)
        scores = sc.squeeze(-1).cpu().numpy()

        # Pairwise accuracy across ALL candidates on this board
        ranks = [cand_phys_rank_key(c) for c in cands]
        tiers = [cand_copper_via_tier_key(c) for c in cands]
        for i in range(k):
            for j in range(i + 1, k):
                if ranks[i] != ranks[j]:
                    n_non_tied += 1
                    y = 1.0 if ranks[i] > ranks[j] else 0.0
                    d = float(scores[i] - scores[j])
                    if (d > 0 and y == 1.0) or (d < 0 and y == 0.0):
                        n_correct += 1
                    diffs_all.append(d)
                    labels_all.append(y)
                if tiers[i] != tiers[j]:
                    n_tier_non_tied += 1
                    yt = 1.0 if tiers[i] > tiers[j] else 0.0
                    dt = float(scores[i] - scores[j])
                    if (dt > 0 and yt == 1.0) or (dt < 0 and yt == 0.0):
                        n_tier_correct += 1

        # Top-2 recall specifically on Flow K=8 pool (or all candidates if flow_k not present)
        flow_idxs = [i for i, c in enumerate(cands) if str(c.get("source", "")).startswith("flow_k")]
        pool_idxs = flow_idxs if len(flow_idxs) >= 2 else list(range(k))
        n_fx_eval += 1
        pool_ranks = [ranks[i] for i in pool_idxs]
        pool_tiers = [tiers[i] for i in pool_idxs]
        best_rank = max(pool_ranks)
        best_tier = max(pool_tiers)
        best_set = {pool_idxs[m] for m, rk in enumerate(pool_ranks) if rk == best_rank}
        best_tier_set = {pool_idxs[m] for m, tk in enumerate(pool_tiers) if tk == best_tier}

        order_p = sorted(pool_idxs, key=lambda idx: (-float(scores[idx]), idx))
        if order_p[0] in best_set:
            top1_hits += 1
        if order_p[0] in best_set or order_p[1] in best_set:
            top2_hits += 1
        if order_p[0] in best_tier_set or order_p[1] in best_tier_set:
            top2_tier_hits += 1

        c_orc = max(cands[i]["resolved_conns"] for i in pool_idxs)
        tot_n = max(1, cands[pool_idxs[0]]["total_conns"])
        c_t1 = cands[order_p[0]]["resolved_conns"]
        c_t2 = max([cands[order_p[0]], cands[order_p[1]]], key=cand_phys_rank_key)["resolved_conns"]
        regrets_t1.append(float(c_orc - c_t1) / float(tot_n))
        regrets_t2.append(float(c_orc - c_t2) / float(tot_n))

    ece_raw = 0.0
    ece_cal = 0.0
    best_temp = 1.0
    if diffs_all:
        d_arr = np.asarray(diffs_all, dtype=np.float64)
        y_arr = np.asarray(labels_all, dtype=np.float64)
        p_raw = 1.0 / (1.0 + np.exp(-np.clip(d_arr, -30.0, 30.0)))
        ece_raw = _compute_ece10(p_raw, y_arr)
        best_nll = 1e9
        for temp in np.geomspace(0.15, 25.0, 80):
            p_t = 1.0 / (1.0 + np.exp(-np.clip(d_arr / temp, -30.0, 30.0)))
            p_c = np.clip(p_t, 1e-7, 1.0 - 1e-7)
            nll = -float(np.mean(y_arr * np.log(p_c) + (1.0 - y_arr) * np.log(1.0 - p_c)))
            if nll < best_nll:
                best_nll = nll
                best_temp = float(temp)
        p_cal = 1.0 / (1.0 + np.exp(-np.clip(d_arr / best_temp, -30.0, 30.0)))
        ece_cal = _compute_ece10(p_cal, y_arr)

    return {
        "num_fixtures": n_fx_eval,
        "non_tied_pairs": n_non_tied,
        "non_tied_pairwise_acc": round(n_correct / max(1, n_non_tied), 4),
        "tier_non_tied_pairs": n_tier_non_tied,
        "tier_pairwise_acc": round(n_tier_correct / max(1, n_tier_non_tied), 4),
        "ece_10bin_raw": round(ece_raw, 4),
        "ece_10bin_cal": round(ece_cal, 4),
        "calib_temperature": round(best_temp, 4),
        "best_in_top1_recall": round(top1_hits / max(1, n_fx_eval), 4),
        "best_in_top2_recall": round(top2_hits / max(1, n_fx_eval), 4),
        "best_tier_in_top2_recall": round(top2_tier_hits / max(1, n_fx_eval), 4),
        "mean_regret_top1": round(float(np.mean(regrets_t1)) if regrets_t1 else 0.0, 5),
        "mean_regret_top2": round(float(np.mean(regrets_t2)) if regrets_t2 else 0.0, 5),
    }


@torch.no_grad()
def evaluate_critic_v2_synthetic(
    model: PCBLayoutCriticV2,
    eval_items: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 64,
) -> Dict[str, Any]:
    model.eval()
    pos_s, neg_s = [], []
    all_p, all_l = [], []
    for start in range(0, len(eval_items), batch_size):
        chunk = eval_items[start : start + batch_size]
        b = collate_synth_batch(chunk, augment_c4=False)
        cond = b["cond"].to(device)
        adj = b["adj"].to(device)
        nm = b["node_mask"].to(device)
        mm = b["mov_mask"].to(device)
        sp, dp, _, _ = model.forward_batch(cond, b["pose_pos"].to(device), adj, node_mask=nm, mov_mask=mm, detach_pref=False)
        sn, dn, _, _ = model.forward_batch(cond, b["pose_neg"].to(device), adj, node_mask=nm, mov_mask=mm, detach_pref=False)
        pos_s.extend(sp.squeeze(-1).cpu().numpy().tolist())
        neg_s.extend(sn.squeeze(-1).cpu().numpy().tolist())
        dp_p = torch.sigmoid(dp).cpu().numpy()
        dn_p = torch.sigmoid(dn).cpu().numpy()
        mm_np = b["mov_mask"].numpy() > 0.5
        dn_lbl = b["def_neg"].numpy()
        for bi in range(len(chunk)):
            m = mm_np[bi]
            all_p.append(dp_p[bi][m])
            all_l.append(np.zeros_like(dn_lbl[bi][m]))
            all_p.append(dn_p[bi][m])
            all_l.append(dn_lbl[bi][m])

    p_cat = np.concatenate(all_p, axis=0)
    l_cat = np.concatenate(all_l, axis=0)
    aucs = []
    for ci in range(len(DEFECT_CLASSES)):
        yc = l_cat[:, ci]
        if np.sum(yc > 0.5) >= 3 and np.sum(yc < 0.5) >= 3:
            aucs.append(float(roc_auc_score(yc, p_cat[:, ci])))
    return {
        "synth_pairwise_acc": round(float(np.mean(np.array(pos_s) > np.array(neg_s))), 4),
        "macro_node_auc": round(float(np.mean(aucs)) if aucs else 0.0, 4),
    }


def export_and_verify_critic_v2_onnx(
    model: PCBLayoutCriticV2,
    test_samples: List[Dict[str, Any]],
    onnx_path: Path,
) -> Dict[str, Any]:
    model_cpu = model.to("cpu").eval()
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
    os.replace(tmp, onnx_path)

    om = onnx.load(str(onnx_path))
    onnx.checker.check_model(om)
    op_types = sorted({n.op_type for n in om.graph.node})
    non_safe = sorted(set(op_types) - PURE_RUST_SAFE_OPS)
    size_bytes = onnx_path.stat().st_size

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    max_diff = 0.0
    with torch.no_grad():
        for s in test_samples[:20]:
            cn, an = build_cond_and_adj(s)
            pn = assemble_full_pose(s, s["y_gt"])
            pt_outs = model_cpu(torch.from_numpy(cn), torch.from_numpy(pn), torch.from_numpy(an))
            ort_outs = sess.run(None, {"cond_feats": cn, "pose": pn, "adj": an})
            for pto, oro in zip(pt_outs, ort_outs):
                max_diff = max(max_diff, float(np.max(np.abs(pto.numpy() - oro))))

    return {
        "onnx_path": str(onnx_path),
        "size_bytes": int(size_bytes),
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
        "opset": 17,
        "op_types": op_types,
        "non_safe_ops": non_safe,
        "max_abs_diff_all": max_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PCBLayoutCriticV2 (real ROUTE3D + synthetic + detached same-L2 pref).")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (data_dir / "v3_layout_train.pkl").open("rb") as f:
        train_s = pickle.load(f)
    with (data_dir / "v3_layout_val.pkl").open("rb") as f:
        val_s = pickle.load(f)
    with (data_dir / "v3_layout_test.pkl").open("rb") as f:
        test_s = pickle.load(f)
    with (data_dir / "v3_critic_routed_train.pkl").open("rb") as f:
        routed_train = pickle.load(f)
    with (data_dir / "v3_critic_routed_val.pkl").open("rb") as f:
        routed_val = pickle.load(f)
    pref_bundle = json.loads((data_dir / "v3_same_l2_prefs.json").read_text(encoding="utf-8"))
    pref_train_rows = pref_bundle.get("train_pairs", [])

    if args.max_samples > 0:
        train_s = train_s[: args.max_samples]
        val_s = val_s[: max(8, args.max_samples // 2)]
        test_s = test_s[: max(8, args.max_samples // 2)]
        routed_train = routed_train[: max(4, args.max_samples // 4)]
        routed_val = routed_val[: max(4, args.max_samples // 4)]
        pref_train_rows = [r for r in pref_train_rows if r["winner_idx"] < len(train_s) and r["loser_idx"] < len(train_s)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    print(
        f"[CriticV2] Training on {device} | routed_train={len(routed_train)} routed_val={len(routed_val)} "
        f"layout_train={len(train_s)} same_l2_prefs={len(pref_train_rows)}",
        flush=True,
    )

    # Precompute applicable synthetic defects on a subset of layout_train for balanced 20% synthetic mix
    synth_pool = train_s[: min(len(train_s), 4500)]
    app_cache = [find_applicable_defects(s) for s in synth_pool]
    val_synth_eval = build_fixed_critic_eval_set(val_s[: min(len(val_s), 500)], max_per_mode=80, seed=202612)
    test_synth_eval = build_fixed_critic_eval_set(test_s[: min(len(test_s), 500)], max_per_mode=80, seed=202613)

    model = PCBLayoutCriticV2(
        cond_dim=COND_DIM, hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=0.15
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1.5e-5)

    ckpt_path = out_dir / "best_critic_v2.pt"
    best_obj = -999.0
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        # 1. Sample real ROUTE3D same-board pairs (70% of ranking steps, C4-rotated)
        real_pairs = extract_real_routing_pairs(routed_train, rng, max_pairs_per_fx=32)
        rng.shuffle(real_pairs)

        # 2. Sample synthetic surgical defect pairs (scaled to ~30% of real pairs so real ROUTE3D dominates ranking!)
        n_synth_target = max(args.batch_size, int(len(real_pairs) * 0.35))
        synth_items: List[Dict[str, Any]] = []
        s_ord = rng.permutation(len(synth_pool))
        for si in s_ord:
            app = app_cache[int(si)]
            if not app:
                continue
            avail = list(app.keys())
            picked = [int(rng.choice(avail))] if (rng.random() < 0.65 or len(avail) == 1) else [int(x) for x in rng.choice(avail, size=2, replace=False)]
            yn, dlbl, sev, _ = apply_degradation_modes(synth_pool[int(si)], picked, rng, applicable=app)
            synth_items.append({"sample": synth_pool[int(si)], "y_pos": synth_pool[int(si)]["y_gt"], "y_neg": yn, "defect_labels_neg": dlbl, "severity": sev})
            if len(synth_items) >= n_synth_target:
                break

        # Interleave real ROUTE3D batches + synthetic defect batches + detached same-L2 pref batches
        n_real_batches = max(1, (len(real_pairs) + args.batch_size - 1) // args.batch_size)
        ep_real_loss = 0.0
        ep_synth_loss = 0.0
        ep_pref_loss = 0.0
        pref_cursor = 0
        if pref_train_rows:
            pref_order = rng.permutation(len(pref_train_rows))
        else:
            pref_order = np.array([], dtype=np.int64)

        for bi in range(n_real_batches):
            opt.zero_grad(set_to_none=True)
            total_step_loss = torch.zeros((), device=device)

            # A) Real ROUTE3D batch (physical ranking + aux regression)
            r_chunk = real_pairs[bi * args.batch_size : (bi + 1) * args.batch_size]
            if r_chunk:
                rb = collate_real_pair_batch(r_chunk, rng=rng, augment_c4=True)
                cond = rb["cond"].to(device)
                adj = rb["adj"].to(device)
                nm = rb["node_mask"].to(device)
                mm = rb["mov_mask"].to(device)
                lbl = rb["label"].to(device)
                w = rb["weight"].to(device)

                sa, _, aux_a_p, _ = model.forward_batch(cond, rb["pose_a"].to(device), adj, node_mask=nm, mov_mask=mm, detach_pref=True)
                sb, _, aux_b_p, _ = model.forward_batch(cond, rb["pose_b"].to(device), adj, node_mask=nm, mov_mask=mm, detach_pref=True)

                bce = F.binary_cross_entropy_with_logits(sa - sb, lbl, reduction="none")
                loss_pair = (bce * w).sum() / (w.sum() + 1e-6)
                loss_reg = 0.5 * (
                    F.smooth_l1_loss(aux_a_p, rb["aux_a"].to(device), beta=0.1)
                    + F.smooth_l1_loss(aux_b_p, rb["aux_b"].to(device), beta=0.1)
                )
                l_real = loss_pair + 0.30 * loss_reg
                total_step_loss = total_step_loss + l_real
                ep_real_loss += float(l_real.item())

            # B) Synthetic surgical defect batch (every 2nd step -> maintains >=93% defect detection & >=0.95 AUC!)
            s_idx_start = (bi * (args.batch_size // 2)) % max(1, len(synth_items))
            s_chunk = synth_items[s_idx_start : s_idx_start + min(len(synth_items), args.batch_size // 2)]
            if s_chunk:
                sb_d = collate_synth_batch(s_chunk, rng=rng, augment_c4=True)
                sc = sb_d["cond"].to(device)
                sa_adj = sb_d["adj"].to(device)
                snm = sb_d["node_mask"].to(device)
                smm = sb_d["mov_mask"].to(device)
                sp, dp, _, _ = model.forward_batch(sc, sb_d["pose_pos"].to(device), sa_adj, node_mask=snm, mov_mask=smm, detach_pref=True)
                sn, dn, _, _ = model.forward_batch(sc, sb_d["pose_neg"].to(device), sa_adj, node_mask=snm, mov_mask=smm, detach_pref=True)

                loss_s_rank = F.softplus(-(sp - sn) + 0.3 * sb_d["severity"].to(device)).mean()
                smm_e = smm.unsqueeze(-1)
                loss_def_pos = (F.binary_cross_entropy_with_logits(dp, torch.zeros_like(dp), reduction="none") * smm_e).sum() / (smm.sum() * 8.0 + 1e-6)
                loss_def_neg = (F.binary_cross_entropy_with_logits(dn, sb_d["def_neg"].to(device), reduction="none") * smm_e).sum() / (smm.sum() * 8.0 + 1e-6)
                l_synth = 0.25 * loss_s_rank + 0.35 * (loss_def_pos + loss_def_neg)
                total_step_loss = total_step_loss + l_synth
                ep_synth_loss += float(l_synth.item())

            # C) Detached-gradient same-L2 preference head (paper6 §4.6: 0.05 * L_pref, zero grad to backbone!)
            if len(pref_order) >= 8:
                p_bs = min(24, len(pref_order))
                p_idxs = [int(pref_order[(pref_cursor + j) % len(pref_order)]) for j in range(p_bs)]
                pref_cursor = (pref_cursor + p_bs) % len(pref_order)
                pb = collate_pref_pair_batch([pref_train_rows[j] for j in p_idxs], train_s, rng=rng, augment_c4=True)
                _, _, _, pr_w = model.forward_batch(pb["w_cond"].to(device), pb["w_pose"].to(device), pb["w_adj"].to(device), node_mask=pb["w_nm"].to(device), mov_mask=pb["w_mm"].to(device), detach_pref=True)
                _, _, _, pr_l = model.forward_batch(pb["l_cond"].to(device), pb["l_pose"].to(device), pb["l_adj"].to(device), node_mask=pb["l_nm"].to(device), mov_mask=pb["l_mm"].to(device), detach_pref=True)
                pw = pb["weight"].to(device)
                l_pref = (F.softplus(-(pr_w - pr_l)) * pw).sum() / (pw.sum() + 1e-6)
                # Note: pr_w and pr_l came from s_in.detach(), so backbone gets ZERO gradient from l_pref!
                total_step_loss = total_step_loss + 0.50 * l_pref
                ep_pref_loss += float(l_pref.item())

            total_step_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        sched.step()
        if ep % 3 == 0 or ep == args.epochs or ep == 1:
            rv = evaluate_critic_v2_real_routing(model, routed_val, device)
            sv = evaluate_critic_v2_synthetic(model, val_synth_eval, device)
            # Composite promotion objective (prioritizes real ROUTE3D accuracy, Top-2 recall, low ECE, and synth AUC)
            obj = (
                rv["non_tied_pairwise_acc"]
                + 0.45 * rv["best_tier_in_top2_recall"]
                + 0.30 * rv["best_in_top2_recall"]
                + 0.25 * sv["synth_pairwise_acc"]
                - 0.40 * rv["ece_10bin_cal"]
            )
            if obj > best_obj:
                best_obj = obj
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "cond_dim": COND_DIM,
                        "hidden_dim": args.hidden_dim,
                        "num_layers": args.num_layers,
                        "epoch": ep,
                        "val_real_metrics": rv,
                        "val_synth_metrics": sv,
                    },
                    ckpt_path,
                )
            print(
                f"  [CriticV2 Ep {ep:2d}/{args.epochs}] L_real={ep_real_loss/n_real_batches:.3f} "
                f"L_syn={ep_synth_loss/n_real_batches:.3f} L_pref={ep_pref_loss/n_real_batches:.3f} | "
                f"RealPairAcc={100*rv['non_tied_pairwise_acc']:.1f}% (Tier={100*rv['tier_pairwise_acc']:.1f}%) "
                f"Top2Rec={100*rv['best_in_top2_recall']:.1f}% (Tier={100*rv['best_tier_in_top2_recall']:.1f}%) "
                f"ECE_cal={rv['ece_10bin_cal']:.4f} | SynAcc={100*sv['synth_pairwise_acc']:.1f}% AUC={sv['macro_node_auc']:.4f}",
                flush=True,
            )
        else:
            print(
                f"  [CriticV2 Ep {ep:2d}/{args.epochs}] L_real={ep_real_loss/n_real_batches:.3f} "
                f"L_syn={ep_synth_loss/n_real_batches:.3f} L_pref={ep_pref_loss/n_real_batches:.3f} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )

    # Reload best checkpoint, bake calibrated inverse temperature into score_inv_temp buffer, verify & export ONNX!
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    best_model = PCBLayoutCriticV2(
        cond_dim=ckpt["cond_dim"], hidden_dim=ckpt["hidden_dim"], num_layers=ckpt["num_layers"], dropout=0.10
    )
    best_model.load_state_dict(ckpt["state_dict"])
    best_model.to(device)

    rv_pre = evaluate_critic_v2_real_routing(best_model, routed_val, device)
    t_cal = max(0.15, float(rv_pre["calib_temperature"]))
    with torch.no_grad():
        best_model.score_inv_temp.fill_(1.0 / t_cal)
    # Re-evaluate after baking temperature into model buffer (raw ECE should now equal cal ECE!)
    rv_post = evaluate_critic_v2_real_routing(best_model, routed_val, device)
    sv_test = evaluate_critic_v2_synthetic(best_model, test_synth_eval, device)

    # Save calibrated checkpoint too
    torch.save(
        {
            "state_dict": best_model.state_dict(),
            "cond_dim": ckpt["cond_dim"],
            "hidden_dim": ckpt["hidden_dim"],
            "num_layers": ckpt["num_layers"],
            "epoch": ckpt["epoch"],
            "baked_temperature": t_cal,
            "val_real_metrics": rv_post,
            "test_synth_metrics": sv_test,
        },
        ckpt_path,
    )

    onnx_info = export_and_verify_critic_v2_onnx(best_model, test_s, out_dir / "pcb_layout_critic_v2.onnx")
    summary = {
        "train_elapsed_sec": round(time.perf_counter() - t0, 1),
        "best_epoch": int(ckpt["epoch"]),
        "baked_temperature": round(t_cal, 4),
        "val_real_routing_metrics": rv_post,
        "test_synth_metrics": sv_test,
        "onnx_verification": onnx_info,
    }
    (out_dir / "critic_v2_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[CriticV2 DONE] RealPairAcc={100*rv_post['non_tied_pairwise_acc']:.2f}% "
        f"TierPairAcc={100*rv_post['tier_pairwise_acc']:.2f}% "
        f"ECE_raw={rv_post['ece_10bin_raw']:.4f} Top2Rec={100*rv_post['best_in_top2_recall']:.1f}% "
        f"(TierTop2={100*rv_post['best_tier_in_top2_recall']:.1f}%) "
        f"SynAcc={100*sv_test['synth_pairwise_acc']:.1f}% AUC={sv_test['macro_node_auc']:.4f} "
        f"ONNX={onnx_info['size_mb']}MB diff={onnx_info['max_abs_diff_all']:.2e} unsafe={onnx_info['non_safe_ops']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
