# -*- coding: utf-8 -*-
r"""Next6 Micro-Judge Trainer (`VeriHGN v3.2` + BandRank + BTT/MMPO/PoP + CARD-HSIC + InfoRM VIB + WARM).

Imports battle-tested 3-CAD data loaders, evaluators, and strict ONNX exporter from
`src/pipelines/micro_judge/train_micro_judge_v28_3cad.py` while cleanly implementing all verified Next6 upgrades:
  1. `PCBLayoutCriticV32` (VeriHGN P2-1 `d_bar`, P2-2 split `r0/r1/r2` net degrees, P2-3 training-only `grid_aux_head`,
     InfoRM training-only `score_logvar`, strict `~5.124 MB <= 6.0 MB` & `0` unsafe ONNX ops).
  2. Strict Zero-WD partitioning (`WD=0.0` on norms/biases/`g2c_gate`) + optional `HybridNorMuonAdamW`.
  3. `BandRank` (arXiv:2612.36574) 4-tier PCB softplus interval anchoring + tie-aware ListMLE.
  4. Cross-pollinated `BTT` (2410.05328) + `MMPO` (2410.03145) + `PoP` Eq. 7 (2509.22851) + `CARD HSIC` (2510.23751)
     + `InfoRM VIB` (2402.09345).
  5. CAD-balanced joint temperature calibration (fixing JLC `ECE=0.111` & AD `ECE=0.070`).
  6. Built-in Baklava `WARM` (arXiv:2401.12187) weight-space averaging across LMC-connected diverse Stage-2 branches.
  7. Complete per-epoch history logging (`raw vs EMA`) and optional `DAgger-R6` ingestion.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
V4_ROOT = HERE.parent
PIPELINES_ROOT = V4_ROOT.parent
for _p in (str(HERE), str(V4_ROOT), str(PIPELINES_ROOT / "micro_judge")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.losses_ranking_v4 import (  # noqa: E402
    bandrank_anchor_loss,
    btt_tie_loss,
    inform_vib_kl_loss,
    mmpo_soft_pairwise_loss,
    pop_second_order_margin_loss,
    tie_aware_listmle_loss,
    unbiased_card_hsic_loss,
    warm_average_state_dicts,
)
from common.optimizers_v4 import HybridNorMuonAdamW, build_clean_param_groups_v4  # noqa: E402
import train_micro_judge_v28_3cad as V28  # noqa: E402

CAD_TO_IDX = {"kicad": 0, "ad26": 1, "jlc": 2}


def _prepare_dagger_rx_groups(d_dir: Path, split: str, T_v3: Any, prefix: str = "dagger_r6", max_samples_per_file: int = 0) -> List[Dict[str, Any]]:
    """R1 FIXED: Prefix-aware DAgger pool loader (fixes V28._prepare_r5_groups hardcoded `dagger_r5_*` glob!)."""
    import pickle
    out: List[Dict[str, Any]] = []
    files = sorted(d_dir.glob(f"{prefix}_*_{split}.pkl"))
    if not files:
        files = sorted(d_dir.rglob(f"{prefix}_*_{split}.pkl"))
    for p in files:
        rows = pickle.loads(p.read_bytes())
        if max_samples_per_file > 0:
            rows = rows[:max_samples_per_file]
        gs = T_v3.prepare_board_groups(rows, f"{prefix}_{p.stem}")
        raw_by_fx = {str(e.get("fixture_id", "")): V28._infer_cad_source(e) for e in rows}
        for g in gs:
            g["cad_source"] = raw_by_fx.get(g["fixture_id"], V28._infer_cad_source(g))
        out.extend(gs)
    return out


def _compute_pcb_bandrank_grades(batch: Dict[str, Any], device: torch.device) -> torch.Tensor:
    """Assign exact 4-tier physical PCB BandRank grades g in {0, 1, 2, 3} per candidate."""
    b_fx = int(batch["b_fx"])
    k_g = int(batch["k_group"])
    grades = np.zeros((b_fx, k_g), dtype=np.int64)
    feas_np = batch["feas"]
    vias_np = batch["vias"]
    cu_r_np = batch["aux_tgt"][..., 0].numpy()

    for bi in range(b_fx):
        rks = batch["rank_keys"][bi]
        kv = len(rks)
        if kv == 0:
            continue
        wls = [max(1.0, float(-rk[4])) for rk in rks]
        full_cu_idxs = [ki for ki in range(kv) if feas_np[bi, ki] >= 0.5 and cu_r_np[bi, ki] >= 0.9999]
        min_vias = min(int(vias_np[bi, ki]) for ki in full_cu_idxs) if full_cu_idxs else 999
        best_via_idxs = [ki for ki in full_cu_idxs if int(vias_np[bi, ki]) == min_vias]
        min_wl_best = min(wls[ki] for ki in best_via_idxs) if best_via_idxs else 1e9

        for ki in range(kv):
            feas = feas_np[bi, ki] >= 0.5
            cu_r = float(cu_r_np[bi, ki])
            if (not feas) or (cu_r < 0.75):
                grades[bi, ki] = 0
            elif cu_r < 0.9999:
                grades[bi, ki] = 1
            elif int(vias_np[bi, ki]) == min_vias and wls[ki] <= 1.05 * min_wl_best:
                grades[bi, ki] = 3
            else:
                grades[bi, ki] = 2
    return torch.from_numpy(grades).to(device)


def compute_next6_v32_loss(
    scores_flat: torch.Tensor,
    aux_flat: torch.Tensor,
    train_aux: Dict[str, torch.Tensor],
    batch: Dict[str, Any],
    cad_ids_board: Sequence[int],
    ema_scores_flat: Optional[torch.Tensor],
    device: torch.device,
    objective: str,
    lambda_anchor: float = 0.75,
    beta_anchor: float = 1.0,
    beta_ib: float = 0.005,
    w_pop: float = 0.15,
    w_hsic: float = 0.03,
    w_grid_aux: float = 0.15,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Next6 Micro-Judge composite objective: BandRank + BTT/MMPO + PoP + CARD-HSIC + InfoRM VIB + VeriHGN P2-3."""
    b_fx = int(batch["b_fx"])
    k_g = int(batch["k_group"])
    s_mat = scores_flat.reshape(b_fx, k_g)
    aux_mat = aux_flat.reshape(b_fx, k_g, 2)
    cm = batch["cand_mask"].to(device)
    u_mat = batch["util"].to(device)
    aux_tgt = batch["aux_tgt"].to(device)

    # 1. R2 FIXED BandRank: Strictly masked Tie-Aware ListMLE (padded dummy slots NEVER enter logsumexp!)
    l_listmle = tie_aware_listmle_loss(s_mat, u_mat, mask=(cm > 0.5), tie_eps=0.03, top_k=min(4, k_g - 1))
    grades = _compute_pcb_bandrank_grades(batch, device)
    l_anchor = bandrank_anchor_loss(s_mat, grades, beta=beta_anchor, weights=cm)

    # 2. Pairwise BTT Ties + MMPO Soft-Target + PoP Eq. 7 + Target-Adaptive Variance Floor
    feas_np = batch["feas"]
    cu_np = batch["cu"]
    via_np = batch["vias"]
    u_np = batch["util"].numpy()
    s_det_np = s_mat.detach().cpu().numpy()
    ema_mat = ema_scores_flat.detach().reshape(b_fx, k_g) if ema_scores_flat is not None else None
    is_bal = (objective == "balanced")

    tie_dr_list: List[torch.Tensor] = []
    strict_dr_list: List[torch.Tensor] = []
    strict_du_list: List[torch.Tensor] = []
    strict_w_list: List[float] = []
    pop_strong_dr: List[torch.Tensor] = []
    pop_weak_ema_dr: List[torch.Tensor] = []
    cal_std_terms: List[torch.Tensor] = []

    for bi in range(b_fx):
        rks = batch["rank_keys"][bi]
        kv = len(rks)
        if kv < 2:
            continue
        sb = s_mat[bi, :kv]
        ub = u_mat[bi, :kv]
        u_std = float(ub.std(unbiased=False).item())
        tgt_std = min(0.60, max(0.05, 2.0 * u_std))
        cal_std_terms.append(torch.relu(tgt_std - sb.std(unbiased=False)).pow(2))

        ord_pred = sorted(range(kv), key=lambda idx: float(s_det_np[bi, idx]), reverse=True)
        rank_of = {idx: r for r, idx in enumerate(ord_pred)}

        for a in range(kv):
            for b in range(a + 1, kv):
                ua, ub_v = float(u_np[bi, a]), float(u_np[bi, b])
                same_phys = (
                    feas_np[bi, a] == feas_np[bi, b]
                    and cu_np[bi, a] == cu_np[bi, b]
                    and via_np[bi, a] == via_np[bi, b]
                )
                if same_phys and abs(ua - ub_v) <= 0.03:
                    tie_dr_list.append(sb[a] - sb[b])
                    continue

                if is_bal:
                    if abs(ua - ub_v) <= 0.015:
                        if rks[a] == rks[b]:
                            tie_dr_list.append(sb[a] - sb[b])
                            continue
                        w_idx, l_idx = (a, b) if rks[a] > rks[b] else (b, a)
                    else:
                        w_idx, l_idx = (a, b) if ua > ub_v else (b, a)
                else:
                    if rks[a] == rks[b]:
                        tie_dr_list.append(sb[a] - sb[b])
                        continue
                    w_idx, l_idx = (a, b) if rks[a] > rks[b] else (b, a)

                du = max(0.04, abs(float(u_np[bi, w_idx]) - float(u_np[bi, l_idx])))
                feas_diff = feas_np[bi, w_idx] > feas_np[bi, l_idx]
                cu_diff = (not feas_diff) and (cu_np[bi, w_idx] > cu_np[bi, l_idx])
                via_diff = (not feas_diff) and (not cu_diff) and (via_np[bi, w_idx] < via_np[bi, l_idx])
                if is_bal:
                    tier_w = 2.6 if feas_diff else (2.4 if cu_diff else (1.5 if via_diff else 0.7))
                else:
                    tier_w = 3.2 if feas_diff else (3.0 if cu_diff else (0.95 if via_diff else 0.4))

                inv_dcg = abs(1.0 / math.log2(rank_of[w_idx] + 2.0) - 1.0 / math.log2(rank_of[l_idx] + 2.0))
                dr = sb[w_idx] - sb[l_idx]
                strict_dr_list.append(dr)
                strict_du_list.append(s_mat.new_tensor(du))
                strict_w_list.append(tier_w * (0.4 + 2.0 * inv_dcg))

                if ema_mat is not None:
                    if feas_diff or cu_diff:
                        pop_strong_dr.append(dr)
                    elif via_diff:
                        pop_weak_ema_dr.append(ema_mat[bi, w_idx] - ema_mat[bi, l_idx])

    if strict_dr_list:
        dr_t = torch.stack(strict_dr_list)
        du_t = torch.stack(strict_du_list)
        w_t = torch.tensor(strict_w_list, dtype=torch.float32, device=device)
        l_mmpo = (mmpo_soft_pairwise_loss(dr_t, du_t, gamma=1.8) * w_t).sum() / w_t.sum().clamp_min(1e-6)
    else:
        l_mmpo = s_mat.new_zeros(())

    l_btt = btt_tie_loss(torch.stack(tie_dr_list), theta=1.35).mean() if tie_dr_list else s_mat.new_zeros(())
    l_pop = (
        pop_second_order_margin_loss(torch.stack(pop_strong_dr), torch.stack(pop_weak_ema_dr), extra_gap=0.0, max_weak_clip=1.50, all_pairs=True)
        if (w_pop > 0.0 and pop_strong_dr and pop_weak_ema_dr)
        else s_mat.new_zeros(())
    )
    l_var = torch.stack(cal_std_terms).mean() if cal_std_terms else s_mat.new_zeros(())

    # 3. Failure-Weighted Physical Aux (VeriHGN hotspot-style failure weighting)
    cu_fail_w = 1.0 + 4.0 * (1.0 - aux_tgt[..., 0]).clamp(0.0, 1.0)
    l_aux_cu = (F.mse_loss(torch.sigmoid(aux_mat[..., 0]), aux_tgt[..., 0], reduction="none") * cu_fail_w * cm).sum() / (cm.sum() + 1e-6)
    l_aux_via = (F.mse_loss(aux_mat[..., 1], aux_tgt[..., 1], reduction="none") * cm).sum() / (cm.sum() + 1e-6)
    l_aux = (2.0 * l_aux_cu + 1.2 * l_aux_via) if is_bal else (3.5 * l_aux_cu + 0.45 * l_aux_via)

    # 4. R3+R7 FIXED: Deduplicated per-board Song et al. Unbiased CARD-HSIC / CKA against cad_onehot!
    mu_ib = train_aux["mu_ib"]
    logvar_ib = train_aux["logvar_ib"]
    valid_flat = (cm.reshape(-1) > 0.5)
    mu_3d = mu_ib.reshape(b_fx, k_g, -1)
    cm_3d = cm.unsqueeze(-1)
    mu_board = (mu_3d * cm_3d).sum(dim=1) / cm_3d.sum(dim=1).clamp_min(1.0)
    if w_hsic > 0.0 and b_fx >= 6:
        cad_oh_b = F.one_hot(torch.tensor(cad_ids_board, dtype=torch.long, device=device).clamp(0, 2), num_classes=3).float()
        l_hsic = unbiased_card_hsic_loss(mu_board, cat_onehot=cad_oh_b, normalize_cka=True)
    else:
        l_hsic = s_mat.new_zeros(())

    # 5. InfoRM VIB KL (arXiv:2402.09345)
    l_ib = inform_vib_kl_loss(mu_ib[valid_flat], logvar_ib[valid_flat], per_dim=True) if (beta_ib > 0.0 and valid_flat.any()) else s_mat.new_zeros(())

    # 6. VeriHGN P2-3 Per-Tile Congestion Self-Supervision (hotspot-weighted Eq. 15)
    g_pred = train_aux["grid_aux_pred"]  # [B*K, 16]
    g_tgt = train_aux["grid_aux_tgt"]    # [B*K, 16]
    if w_grid_aux > 0.0 and valid_flat.any():
        gp = g_pred[valid_flat]
        gt = g_tgt[valid_flat]
        g_w = torch.where(gt > 0.25, torch.full_like(gt, 4.0), torch.ones_like(gt))
        l_grid = (F.smooth_l1_loss(gp, gt, beta=0.2, reduction="none") * g_w).mean()
    else:
        l_grid = s_mat.new_zeros(())

    loss = (
        1.00 * l_listmle
        + float(lambda_anchor) * l_anchor
        + 0.50 * l_mmpo
        + 0.15 * l_btt
        + float(w_pop) * l_pop
        + 0.45 * l_aux
        + 0.04 * l_var
        + float(w_hsic) * l_hsic
        + float(beta_ib) * l_ib
        + float(w_grid_aux) * l_grid
    )
    stats = {
        "listmle": float(l_listmle.item()),
        "anchor": float(l_anchor.item()),
        "mmpo": float(l_mmpo.item()),
        "btt": float(l_btt.item()),
        "pop": float(l_pop.item()),
        "aux": float(l_aux.item()),
        "hsic": float(l_hsic.item()),
        "ib": float(l_ib.item()),
        "grid": float(l_grid.item()),
    }
    return loss, stats


def _compute_binary_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Standard 10-bin Expected Calibration Error (identical to symmetric pairwise ECE)."""
    if len(probs) == 0:
        return 0.0
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(p))
    for i in range(n_bins):
        m = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
    return float(ece)


def _calibrate_cad_balanced_temp(
    groups_k296: List[Dict[str, Any]],
    groups_r5: List[Dict[str, Any]],
    model: nn.Module,
    device: torch.device,
    objective: str,
    T_mod: Any,
    LT_mod: Any,
) -> Tuple[float, float, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """CAD-balanced temperature calibration preventing 85.8% KiCad dominance over AD26/JLC."""
    vk, dk, yk = V28.evaluate_groups_detailed(model, groups_k296, device, objective, T_mod, LT_mod)
    if groups_r5:
        vr, dr, yr = V28.evaluate_groups_detailed(model, groups_r5, device, objective, T_mod, LT_mod)
    else:
        vr, dr, yr = vk, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    # Gather per-CAD pair diffs for balanced temperature optimization
    cad_buckets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    by_cad_metrics: Dict[str, Any] = {}
    if groups_r5:
        for cad in ("kicad", "ad26", "jlc"):
            sub = [g for g in groups_r5 if g.get("cad_source") == cad]
            if sub:
                mc, dc, yc = V28.evaluate_groups_detailed(model, sub, device, objective, T_mod, LT_mod)
                by_cad_metrics[cad] = mc
                if len(dc) > 0:
                    cad_buckets[cad] = (dc, yc)
    if len(dk) > 0:
        cad_buckets["k296"] = (dk, yk)

    # Grid search t in [0.35, 3.0] minimizing equal-CAD weighted (NLL + 2.5*ECE)
    best_t, best_obj = 1.0, 1e9
    for t_cand in np.linspace(0.35, 3.0, 107):
        objs = []
        for _, (dd, yy) in cad_buckets.items():
            p = 1.0 / (1.0 + np.exp(-np.clip(dd / float(t_cand), -20.0, 20.0)))
            nll = -float(np.mean(yy * np.log(np.clip(p, 1e-7, 1.0 - 1e-7)) + (1.0 - yy) * np.log(np.clip(1.0 - p, 1e-7, 1.0 - 1e-7))))
            ece = _compute_binary_ece(p, yy)
            objs.append(nll + 2.5 * ece)
        cur = float(np.mean(objs)) if objs else 1e9
        if cur < best_obj:
            best_obj = cur
            best_t = float(t_cand)

    # Report balanced mean ECE at best_t across all present CAD buckets
    eces = []
    for _, (dd, yy) in cad_buckets.items():
        p = 1.0 / (1.0 + np.exp(-np.clip(dd / best_t, -20.0, 20.0)))
        eces.append(_compute_binary_ece(p, yy))
    ece_bal = float(np.mean(eces)) if eces else 0.0
    return best_t, ece_bal, vk, vr, by_cad_metrics


def _train_one_phase(
    model: nn.Module,
    ema_model: nn.Module,
    cu_var_pool: List[Dict[str, Any]],
    via_ref_pool: List[Dict[str, Any]],
    synth_pool: List[Dict[str, Any]],
    app_cache: List[Any],
    valid_synth_idxs: List[int],
    pref_rows: List[Dict[str, Any]],
    train_k: List[Dict[str, Any]],
    val_kicad_296: List[Dict[str, Any]],
    val_r5_3cad: List[Dict[str, Any]],
    val_synth_eval: List[Dict[str, Any]],
    args: argparse.Namespace,
    device: torch.device,
    T_v3: Any,
    LT: Any,
    apply_degradation_modes: Any,
    collate_synth_batch: Any,
    collate_pref_pair_batch: Any,
    evaluate_v25_synthetic: Any,
    epochs: int,
    lr: float,
    weight_decay: float,
    use_normuon: bool,
    lambda_anchor: float,
    seed: int,
    tag_prefix: str,
    baklava_epochs: Sequence[int] = (),
) -> Tuple[Dict[str, torch.Tensor], float, int, bool, List[Dict[str, Any]], Dict[int, Dict[str, torch.Tensor]]]:
    """Run one clean training phase returning best state_dict, score, epoch, gate, epoch_history, and optional Baklava snapshots."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    pref_params = [p for n, p in model.named_parameters() if n.startswith("pref_") and p.requires_grad]
    bb_params = [p for n, p in model.named_parameters() if not n.startswith("pref_") and p.requires_grad]
    is_scr_phase = bool(args.track == "scratch" and ":W" not in tag_prefix)
    pgs = build_clean_param_groups_v4(
        model.named_parameters(),
        lr=lr,
        weight_decay=weight_decay,
        is_scratch=is_scr_phase,
        use_normuon=(use_normuon and is_scr_phase),
        allow_fc1=False,
        head_lr_overrides={"pref_": lr * 0.8},
    )
    opt = HybridNorMuonAdamW(pgs, lr=lr, betas_adam=(0.9, 0.95), betas_muon=(0.95, 0.95))

    warmup_ep = 1 if epochs <= 12 else 2

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(warmup_ep + 1)
        prog = float(ep_idx - warmup_ep) / float(max(1, epochs - warmup_ep))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    b_cu = max(1, args.boards_per_batch // 2)
    b_via = max(1, args.boards_per_batch - b_cu)
    pref_order = rng.permutation(len(pref_rows)) if pref_rows else np.array([], dtype=np.int64)
    pref_cursor = 0
    ema_warmup_ep = 1 if epochs <= 10 else 3

    best_sd: Dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
    best_key = (-1, -1e9)
    best_ep = 0
    best_gate = False
    history: List[Dict[str, Any]] = []
    baklava_snaps: Dict[int, Dict[str, torch.Tensor]] = {}
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        ema_model.eval()
        cur_ema = args.ema_decay if ep >= ema_warmup_ep else 0.0
        cur_beta_ib = args.beta_ib * min(1.0, float(ep) / 3.0)
        cur_w_pop = args.w_pop if ep > ema_warmup_ep else 0.0
        ep_loss_sum = 0.0
        ep_def_sum = 0.0

        for _ in range(args.steps_per_epoch):
            opt.zero_grad(set_to_none=True)
            picked = (
                [cu_var_pool[int(i)] for i in rng.integers(0, len(cu_var_pool), size=b_cu)]
                + [via_ref_pool[int(i)] for i in rng.integers(0, len(via_ref_pool), size=b_via)]
            )
            cad_ids = [CAD_TO_IDX.get(str(g.get("cad_source", "kicad")).lower(), 0) for g in picked]
            gb = V28._collate_board_group_batch_obj(
                picked,
                k_group=args.k_group,
                rng=rng,
                objective=args.objective,
                T_mod=T_v3,
                augment_c4=True,
                pose_jitter=0.004 if args.max_samples == 0 else 0.0,
            )
            cond_t = gb["cond"].to(device)
            pose_t = gb["pose"].to(device)
            adj_t = gb["adj"].to(device)
            nm_t = gb["node_mask"].to(device)
            mm_t = gb["mov_mask"].to(device)

            scores_f, _, aux_f, _, train_aux = model.forward_batch(
                cond_t, pose_t, adj_t, node_mask=nm_t, mov_mask=mm_t, detach_pref=True, return_train_aux=True
            )
            ema_scores_f = None
            if cur_w_pop > 0.0:
                with torch.no_grad():
                    ema_scores_f, _, _, _ = ema_model.forward_batch(
                        cond_t, pose_t, adj_t, node_mask=nm_t, mov_mask=mm_t, detach_pref=True, return_train_aux=False
                    )

            l_list, _ = compute_next6_v32_loss(
                scores_f, aux_f, train_aux, gb, cad_ids, ema_scores_f, device,
                objective=args.objective,
                lambda_anchor=lambda_anchor,
                beta_anchor=args.beta_anchor,
                beta_ib=cur_beta_ib,
                w_pop=cur_w_pop,
                w_hsic=args.w_hsic,
                w_grid_aux=args.w_grid_aux,
            )
            step_loss = l_list

            # 3-CAD 8-mode synthetic defect localization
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

            # Detached preference head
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

        # Evaluate BOTH EMA and raw (after EMA warmup) and pick strictly better candidate
        cands_eval = [("ema", ema_model)] if ep >= ema_warmup_ep else [("raw", model)]
        if ep >= ema_warmup_ep and (ep == epochs or ep % 2 == 0):
            cands_eval.append(("raw", model))

        ep_best_tuple = None
        for src_name, ev_m in cands_eval:
            t_b, ece_bal, vk, vr, by_cad = _calibrate_cad_balanced_temp(
                val_kicad_296, val_r5_3cad, ev_m, device, args.objective, T_v3, LT
            )
            sv = evaluate_v25_synthetic(ev_m, val_synth_eval, device)
            auc_v = float(sv["macro_node_auc"])
            s_comb = 0.50 * vk["s_val"] + 0.50 * vr["s_val"] if val_r5_3cad else vk["s_val"]
            # Penalize raw cross-CAD ECE drift slightly in selection
            ece_raw_mean = float(np.mean([m["ece_raw"] for m in by_cad.values()])) if by_cad else float(vk["ece_raw"])
            s_sel = float(s_comb) - 0.50 * max(0.0, ece_raw_mean - 0.030)
            gate_ok = 1 if (ece_bal <= 0.040 and auc_v >= 0.86) else 0
            cand_key = (gate_ok, s_sel)
            if ep_best_tuple is None or cand_key > ep_best_tuple[0]:
                ep_best_tuple = (cand_key, src_name, ev_m, s_comb, s_sel, ece_bal, ece_raw_mean, auc_v, vk, vr, t_b)

        assert ep_best_tuple is not None
        cand_key, src_name, win_m, s_comb, s_sel, ece_bal, ece_raw_mean, auc_v, vk, vr, t_b = ep_best_tuple
        tag = ""
        if cand_key > best_key:
            best_key = cand_key
            best_ep = ep
            best_gate = bool(cand_key[0])
            best_sd = {k: v.detach().cpu().clone() for k, v in win_m.state_dict().items()}
            tag = f" *BEST({src_name})*"

        if ep in baklava_epochs:
            baklava_snaps[ep] = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

        history.append({
            "epoch": ep,
            "src": src_name,
            "train_loss": round(ep_loss_sum / max(1, args.steps_per_epoch), 4),
            "train_def": round(ep_def_sum / max(1, args.steps_per_epoch), 4),
            "s_comb": round(s_comb, 4),
            "s_sel": round(s_sel, 4),
            "k296_acc": round(float(vk["pair_acc"]), 4),
            "r5_acc": round(float(vr["pair_acc"]), 4),
            "r5_sp": round(float(vr["spearman"]), 4),
            "r5_cu_r2": round(float(vr["top2_cu_regret"]), 5),
            "r5_via_r2": round(float(vr["top2_via_regret"]), 3),
            "ece_bal": round(ece_bal, 4),
            "ece_raw_cad_mean": round(ece_raw_mean, 4),
            "val_auc": round(auc_v, 4),
            "t_bal": round(t_b, 3),
            "gate": bool(cand_key[0]),
        })
        print(
            f"  [{tag_prefix} Ep {ep:2d}/{epochs}] ({time.perf_counter()-t0:.0f}s) "
            f"L={ep_loss_sum/args.steps_per_epoch:.3f} | S={s_comb:+.4f} sel={s_sel:+.4f} ({src_name}) g={cand_key[0]} | "
            f"R5(Acc={100*vr['pair_acc']:.1f}%,Sp={vr['spearman']:.3f},CuR2={vr['top2_cu_regret']:.4f},ViaR2={vr['top2_via_regret']:+.2f}) "
            f"ECE_bal={ece_bal:.4f} ECE_raw={ece_raw_mean:.4f} AUC={auc_v:.4f}{tag}",
            flush=True,
        )

    final_ema_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
    return best_sd, float(best_key[1]), best_ep, best_gate, history, baklava_snaps, final_ema_sd


def main() -> None:
    parser = argparse.ArgumentParser(description="Next6 Micro-Judge Trainer (VeriHGN v3.2 + BandRank + InfoRM + WARM).")
    parser.add_argument("--layout-lab-dir", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--dagger-hist-dir", type=str, required=True)
    parser.add_argument("--dagger5-dir", type=str, default="")
    parser.add_argument("--dagger6-dir", type=str, default="", help="Optional fresh Micro v4.1 DAgger-R6 directory")
    parser.add_argument("--objective", type=str, choices=("copper", "balanced"), default="balanced")
    parser.add_argument("--track", type=str, choices=("ft", "scratch"), default="scratch")
    parser.add_argument("--init-ckpt", type=str, default="")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--out-prefix", type=str, required=True)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=20, help="Stage-1 epochs")
    parser.add_argument("--steps-per-epoch", type=int, default=110)
    parser.add_argument("--boards-per-batch", type=int, default=8)
    parser.add_argument("--k-group", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3.2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Applied strictly to 2D weights only (0 on norms/biases/g2c_gate)")
    parser.add_argument("--use-normuon", action="store_true", help="Enable Hybrid NorMuon on hidden 2D matrices")
    parser.add_argument("--ema-decay", type=float, default=0.985)
    parser.add_argument("--synth-def-weight", type=float, default=1.15)
    parser.add_argument("--defect-pos-weight", type=float, default=6.0)
    parser.add_argument("--lambda-anchor", type=float, default=0.75)
    parser.add_argument("--beta-anchor", type=float, default=1.0)
    parser.add_argument("--beta-ib", type=float, default=0.005)
    parser.add_argument("--w-pop", type=float, default=0.15)
    parser.add_argument("--w-hsic", type=float, default=0.10)
    parser.add_argument("--w-grid-aux", type=float, default=0.15)
    parser.add_argument("--warm-branches", type=int, default=3, help="Number of Baklava Stage-2 WARM branches (0 disables WARM)")
    parser.add_argument("--warm-epochs", type=int, default=8)
    parser.add_argument("--jlc-upsample", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=202660)
    args = parser.parse_args()

    V28._setup_layout_lab_import(Path(args.layout_lab_dir))
    from src import layout_tensors as LT
    from src import train_critic_v3_verihgn as T_v3
    from src.critic_dataset import apply_degradation_modes, build_fixed_critic_eval_set, find_applicable_defects
    from src.train_critic_v2 import collate_pref_pair_batch, collate_synth_batch
    from src.train_critic_v25_dagger import evaluate_v25_synthetic
    from model_critic_v32_verihgn import PCBLayoutCriticV32

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    data_dir = Path(args.data_dir)
    dh_dir = Path(args.dagger_hist_dir)
    d5_dir = Path(args.dagger5_dir) if args.dagger5_dir else Path("")
    d6_dir = Path(args.dagger6_dir) if args.dagger6_dir else Path("")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # Load 3-CAD datasets using exact verified v28 protocol
    train_k = V28._load_pkl_if_exists(data_dir / "v3_layout_train.pkl")
    val_k = V28._load_pkl_if_exists(data_dir / "v3_layout_val.pkl")
    test_k = V28._load_pkl_if_exists(data_dir / "v3_layout_test.pkl")
    ad_tr = V28._load_pkl_if_exists(data_dir / "ad_micro_train_v22_5gate.pkl")
    jlc_tr = V28._load_pkl_if_exists(data_dir / "jlc_micro_train_v2.pkl")
    jlc_va = V28._load_pkl_if_exists(data_dir / "jlc_micro_val_v2.pkl")
    r1_tr = V28._load_pkl_if_exists(data_dir / "v3_critic_routed_train.pkl")
    r2_tr = V28._load_pkl_if_exists(dh_dir / "v3_phase3_dagger_train.pkl")
    r2_va = V28._load_pkl_if_exists(dh_dir / "v3_phase3_dagger_val.pkl")
    r3_tr = V28._load_pkl_if_exists(dh_dir / "dagger_r3_grpo_train.pkl")
    r3_va = V28._load_pkl_if_exists(dh_dir / "dagger_r3_grpo_val.pkl")
    r4_tr = V28._load_pkl_if_exists(dh_dir / "dagger_r4_v36_train.pkl")
    r4_va = V28._load_pkl_if_exists(dh_dir / "dagger_r4_v36_val.pkl")
    pref_path = data_dir / "v3_same_l2_prefs.json"
    pref_rows = json.loads(pref_path.read_text(encoding="utf-8")).get("train_pairs", []) if pref_path.is_file() else []

    if args.max_samples > 0:
        ms = args.max_samples
        train_k, val_k, test_k = train_k[:ms], val_k[: max(8, ms // 2)], test_k[: max(8, ms // 2)]
        ad_tr, jlc_tr, jlc_va = ad_tr[:ms], jlc_tr[:ms], jlc_va[: max(6, ms // 2)]
        r1_tr, r2_tr, r2_va = r1_tr[: max(4, ms // 4)], r2_tr[: max(4, ms // 4)], r2_va[: max(4, ms // 4)]
        r3_tr, r3_va, r4_tr, r4_va = r3_tr[: max(4, ms // 4)], r3_va[: max(4, ms // 4)], r4_tr[: max(4, ms // 4)], r4_va[: max(4, ms // 4)]
        pref_rows = [r for r in pref_rows if r["winner_idx"] < len(train_k) and r["loser_idx"] < len(train_k)]

    val_kicad_296 = (
        T_v3.prepare_board_groups(r3_va, "r3_val")
        + T_v3.prepare_board_groups(r2_va, "r2_ctmc", pool_prefix="v3_ctmc")
        + T_v3.prepare_board_groups(r2_va, "r2_5d", pool_prefix="v3_5d")
        + T_v3.prepare_board_groups(r4_va, "r4_val")
    )
    for g in val_kicad_296:
        g["cad_source"] = "kicad"

    ms_r5 = max(6, args.max_samples // 3) if args.max_samples > 0 else 0
    val_r5_3cad = V28._prepare_r5_groups(d5_dir, "val", T_v3, max_samples_per_file=ms_r5)
    if d6_dir and d6_dir.is_dir():
        val_r6 = _prepare_dagger_rx_groups(d6_dir, "val", T_v3, prefix="dagger_r6", max_samples_per_file=ms_r5)
        # Keep val_r5_3cad apples-to-apples for reporting, while adding R6 val keys to leak guard!
    else:
        val_r6 = []

    heldout_keys = set()
    heldout_fxs = set()
    for g in val_kicad_296 + val_r5_3cad + val_r6:
        heldout_keys.add(V28._sample_key(g["sample"]))
        if g.get("fixture_id"):
            heldout_fxs.add(str(g["fixture_id"]))
    for s in val_k + test_k + jlc_va:
        heldout_keys.add(V28._sample_key(s))

    hist_tr_groups = (
        T_v3.prepare_board_groups(r1_tr, "r1")
        + T_v3.prepare_board_groups(r2_tr, "r2")
        + T_v3.prepare_board_groups(r3_tr, "r3", max_step_filter=60)
        + T_v3.prepare_board_groups(r4_tr, "r4")
    )
    for g in hist_tr_groups:
        g["cad_source"] = "kicad"

    ms_r5_tr = max(8, args.max_samples // 2) if args.max_samples > 0 else 0
    r5_tr_groups = V28._prepare_r5_groups(d5_dir, "train", T_v3, max_samples_per_file=ms_r5_tr)
    r6_tr_groups = _prepare_dagger_rx_groups(d6_dir, "train", T_v3, prefix="dagger_r6", max_samples_per_file=ms_r5_tr) if (d6_dir and d6_dir.is_dir()) else []
    if d6_dir and d6_dir.is_dir():
        assert len(r6_tr_groups) > 0, f"R1 Guard: --dagger6-dir={d6_dir} yielded 0 dagger_r6_*_train.pkl groups!"

    tr_groups_clean = []
    n_leak_dropped = 0
    for g in hist_tr_groups + r5_tr_groups + r6_tr_groups:
        sk = V28._sample_key(g["sample"])
        if sk in heldout_keys or (g.get("fixture_id") and str(g["fixture_id"]) in heldout_fxs):
            n_leak_dropped += 1
            continue
        tr_groups_clean.append(g)

    tr_groups = []
    for g in tr_groups_clean:
        tr_groups.append(g)
        if g.get("cad_source") == "jlc":
            for _ in range(max(0, args.jlc_upsample - 1)):
                tr_groups.append(g)
        elif g.get("cad_source") == "ad26":
            tr_groups.append(g)

    cad_tr_counts = Counter(g.get("cad_source", "kicad") for g in tr_groups)
    cad_r5_val_counts = Counter(g.get("cad_source", "kicad") for g in val_r5_3cad)
    cu_var_pool = [g for g in tr_groups if g["has_cu_var"]] or tr_groups
    via_ref_pool = [g for g in tr_groups if not g["has_cu_var"]] or tr_groups

    synth_pool = []
    for s in train_k[: min(len(train_k), 4500)]:
        if V28._sample_key(s) not in heldout_keys:
            synth_pool.append(s)
    for s in ad_tr[: min(len(ad_tr), 2500)]:
        if V28._sample_key(s) not in heldout_keys:
            synth_pool.append(s)
    for s in jlc_tr:
        if V28._sample_key(s) not in heldout_keys:
            for _ in range(max(1, args.jlc_upsample)):
                synth_pool.append(s)
    app_cache = [V28._safe_find_applicable(s, find_applicable_defects) for s in synth_pool]
    valid_synth_idxs = [i for i, a in enumerate(app_cache) if a]

    mpm = 12 if args.max_samples > 0 else 70
    val_synth_eval = build_fixed_critic_eval_set(val_k[: min(len(val_k), 450)], max_per_mode=mpm, seed=202636)
    test_synth_eval = build_fixed_critic_eval_set(test_k[: min(len(test_k), 450)], max_per_mode=mpm, seed=202637)
    jlc_val_synth_eval = build_fixed_critic_eval_set(jlc_va[: min(len(jlc_va), 250)], max_per_mode=min(mpm, 40), seed=202638) if jlc_va else []

    # Instantiate VeriHGN v3.2
    model = PCBLayoutCriticV32(cond_dim=LT.COND_DIM, hidden_dim=128, grid_dim=64, num_layers=args.num_layers, dropout=0.25, use_vib=True).to(device)
    if args.init_ckpt and Path(args.init_ckpt).is_file():
        ck0 = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck0["state_dict"], strict=False)
        with torch.no_grad():
            model.score_inv_temp.fill_(1.0)
        print(f"[{args.out_prefix}] Loaded init ckpt {args.init_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[{args.out_prefix}] VeriHGN-v3.2 L={args.num_layers} obj={args.objective} normuon={args.use_normuon} "
        f"params={n_params:,} tr={len(tr_groups)} (r6={len(r6_tr_groups)}, leak={n_leak_dropped}, cad={dict(cad_tr_counts)}) | "
        f"val_k296={len(val_kicad_296)} val_r5={len(val_r5_3cad)} (cad={dict(cad_r5_val_counts)}) | "
        f"ep={args.epochs} warm={args.warm_branches}x{args.warm_epochs}",
        flush=True,
    )

    # Stage 1: Shared base training (saving Baklava checkpoints for WARM)
    baklava_eps = sorted({max(1, int(args.epochs * 0.70)), max(1, int(args.epochs * 0.85)), int(args.epochs)}) if args.warm_branches > 0 else []
    s1_sd, s1_score, s1_ep, s1_gate, s1_hist, baklava_snaps, s1_final_ema = _train_one_phase(
        model, ema_model, cu_var_pool, via_ref_pool, synth_pool, app_cache, valid_synth_idxs,
        pref_rows, train_k, val_kicad_296, val_r5_3cad, val_synth_eval,
        args, device, T_v3, LT, apply_degradation_modes, collate_synth_batch, collate_pref_pair_batch, evaluate_v25_synthetic,
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
        use_normuon=args.use_normuon, lambda_anchor=args.lambda_anchor, seed=args.seed,
        tag_prefix=f"{args.out_prefix}:S1", baklava_epochs=baklava_eps,
    )

    # Stage 2: Baklava WARM (ICML 2024 arXiv:2401.12187)
    warm_records: List[Dict[str, Any]] = []
    candidate_sds: List[Tuple[str, float, Dict[str, torch.Tensor]]] = [("stage1_best", s1_score, s1_sd)]

    if args.warm_branches > 0 and args.warm_epochs > 0:
        snap_keys = sorted(baklava_snaps.keys())
        lr_mults = (0.45, 0.35, 0.55, 0.30, 0.65)
        dropouts = (0.20, 0.25, 0.30, 0.22, 0.28)
        # R9 FIXED (2401.12187 App. B.3 & Remark 2): IDENTICAL lambda_anchor & wd across branches, average FINAL EMA endpoints!
        branch_final_emas: List[Dict[str, torch.Tensor]] = []

        for bi in range(args.warm_branches):
            init_ep = snap_keys[bi % len(snap_keys)] if snap_keys else s1_ep
            init_sd = baklava_snaps.get(init_ep, s1_sd)
            bm = PCBLayoutCriticV32(cond_dim=LT.COND_DIM, hidden_dim=128, grid_dim=64, num_layers=args.num_layers, dropout=dropouts[bi % len(dropouts)], use_vib=True).to(device)
            bm.load_state_dict(init_sd)
            with torch.no_grad():
                bm.score_inv_temp.fill_(1.0)
            be = copy.deepcopy(bm).to(device)
            for p in be.parameters():
                p.requires_grad_(False)
            b_lr = args.lr * lr_mults[bi % len(lr_mults)]
            b_la = args.lambda_anchor
            bsd, bsc, bep, bgate, _, _, b_final_ema = _train_one_phase(
                bm, be, cu_var_pool, via_ref_pool, synth_pool, app_cache, valid_synth_idxs,
                pref_rows, train_k, val_kicad_296, val_r5_3cad, val_synth_eval,
                args, device, T_v3, LT, apply_degradation_modes, collate_synth_batch, collate_pref_pair_batch, evaluate_v25_synthetic,
                epochs=args.warm_epochs, lr=b_lr, weight_decay=args.weight_decay,
                use_normuon=False, lambda_anchor=b_la, seed=args.seed + 100 * (bi + 1),
                tag_prefix=f"{args.out_prefix}:W{bi+1}(from_ep{init_ep})",
            )
            branch_final_emas.append(b_final_ema)
            candidate_sds.append((f"warm_branch_{bi+1}", bsc, bsd))
            warm_records.append({"branch": bi + 1, "baklava_ep": init_ep, "lr": b_lr, "dropout": dropouts[bi % len(dropouts)], "lambda_anchor": b_la, "best_ep": bep, "s_sel": round(bsc, 4), "gate": bgate})

        for name_w, sd_list in [
            ("warm_avg_final_ema", branch_final_emas),
            ("warm_avg_with_s1", [s1_sd] + branch_final_emas),
        ]:
            avg_sd = warm_average_state_dicts(sd_list, reset_temp_keys=("score_inv_temp",))
            wm = PCBLayoutCriticV32(cond_dim=LT.COND_DIM, hidden_dim=128, grid_dim=64, num_layers=args.num_layers, dropout=0.25, use_vib=True).to(device)
            wm.load_state_dict(avg_sd)
            _, ece_b, vk_w, vr_w, bc_w = _calibrate_cad_balanced_temp(val_kicad_296, val_r5_3cad, wm, device, args.objective, T_v3, LT)
            sv_w = evaluate_v25_synthetic(wm, val_synth_eval, device)
            s_comb_w = 0.50 * vk_w["s_val"] + 0.50 * vr_w["s_val"] if val_r5_3cad else vk_w["s_val"]
            ece_raw_w = float(np.mean([m["ece_raw"] for m in bc_w.values()])) if bc_w else float(vk_w["ece_raw"])
            s_sel_w = float(s_comb_w) - 0.50 * max(0.0, ece_raw_w - 0.030)
            print(
                f"  [{args.out_prefix} {name_w}] S={s_comb_w:+.4f} sel={s_sel_w:+.4f} "
                f"R5(Acc={100*vr_w['pair_acc']:.1f}%,Sp={vr_w['spearman']:.3f},CuR2={vr_w['top2_cu_regret']:.4f}) "
                f"ECE_bal={ece_b:.4f} ECE_raw={ece_raw_w:.4f} AUC={sv_w['macro_node_auc']:.4f}",
                flush=True,
            )
            candidate_sds.append((name_w, s_sel_w, avg_sd))

    # Select strict winner across Stage-1 best, individual WARM branches, and WARM averages!
    candidate_sds.sort(key=lambda x: x[1], reverse=True)
    win_name, win_score, win_sd = candidate_sds[0]
    best_model = PCBLayoutCriticV32(cond_dim=LT.COND_DIM, hidden_dim=128, grid_dim=64, num_layers=args.num_layers, dropout=0.25, use_vib=True).to(device)
    best_model.load_state_dict(win_sd)
    with torch.no_grad():
        best_model.score_inv_temp.fill_(1.0)

    # Final CAD-balanced temperature calibration & bake
    t_star, _, _, _, _ = _calibrate_cad_balanced_temp(val_kicad_296, val_r5_3cad, best_model, device, args.objective, T_v3, LT)
    with torch.no_grad():
        best_model.score_inv_temp.fill_(1.0 / max(0.25, t_star))

    _, ece_bal_post, vk_post, vr_post, val_r5_by_cad = _calibrate_cad_balanced_temp(val_kicad_296, val_r5_3cad, best_model, device, args.objective, T_v3, LT)
    sv_val = evaluate_v25_synthetic(best_model, val_synth_eval, device)
    sv_test = evaluate_v25_synthetic(best_model, test_synth_eval, device)
    sv_jlc = evaluate_v25_synthetic(best_model, jlc_val_synth_eval, device) if jlc_val_synth_eval else {}

    ckpt_path = out_dir / f"best_{args.out_prefix}.pt"
    torch.save(
        {
            "state_dict": best_model.state_dict(),
            "arch": "v32_verihgn",
            "objective": args.objective,
            "track": args.track,
            "num_layers": args.num_layers,
            "winner_source": win_name,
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
        "arch": "v32_verihgn",
        "objective": args.objective,
        "track": args.track,
        "winner_source": win_name,
        "candidates_ranked": [{"name": n, "s_sel": round(s, 4)} for n, s, _ in candidate_sds],
        "num_params": int(n_params),
        "train_elapsed_sec": round(time.perf_counter() - t_start, 1),
        "stage1_best_epoch": int(s1_ep),
        "baked_temperature": round(float(t_star), 4),
        "ece_bal_post": round(float(ece_bal_post), 4),
        "train_cad_groups": dict(cad_tr_counts),
        "val_r5_cad_groups": dict(cad_r5_val_counts),
        "r6_train_groups": len(r6_tr_groups),
        "leak_dropped": int(n_leak_dropped),
        "val_kicad_296": vk_post,
        "val_r5_3cad": vr_post,
        "val_r5_by_cad": val_r5_by_cad,
        "val_synth_kicad": sv_val,
        "test_synth_kicad": sv_test,
        "val_synth_jlc": sv_jlc,
        "warm_branches": warm_records,
        "stage1_history": s1_hist,
        "onnx_verification": onnx_info,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[{args.out_prefix} DONE in {summary['train_elapsed_sec']}s] winner={win_name} T={t_star:.3f} | "
        f"K296(S={vk_post['s_val']:+.4f},Acc={100*vk_post['pair_acc']:.1f}%,CuR2={vk_post['top2_cu_regret']:.4f}) | "
        f"R5(S={vr_post['s_val']:+.4f},Acc={100*vr_post['pair_acc']:.1f}%,Sp={vr_post['spearman']:.3f},CuR2={vr_post['top2_cu_regret']:.4f}) | "
        f"TestAUC={sv_test['macro_node_auc']:.4f} | ONNX={onnx_info['size_mb']}MB diff={onnx_info['max_abs_diff_all']:.2e} unsafe={onnx_info['non_safe_ops']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
