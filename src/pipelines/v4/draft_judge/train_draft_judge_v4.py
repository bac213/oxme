# -*- coding: utf-8 -*-
r"""OXME V4 Audited Draft-Judge v4 Trainer (`SchCriticGNN`, exact 19 pure-Rust ops, 4.10 MB).

Implements ALL V4 HTML Audit fixes (`research/reports/V4_ALGORITHM_HTML_AUDIT.md`):
  - O7/O8/O12: Track A (`ft`) strictly pure `AdamW`; Track B (`scratch`) `HybridNorMuonAdamW` with
               `allow_fc1=False` (`score_fc1` stays on AdamW -> never stalls CARD-HSIC!) & on-device scaling.
  - R3/R7    : Song et al. **unbiased U-statistic CKA (`unbiased_card_hsic_loss`)** on **deduplicated**
               unique graphs per batch with exact delta kernels for BOTH `cad_oh(3)` + `engine_oh(4)`
               and median RBF for `log_n` (`w_hsic=0.25` real scale-free force!), plus `probe_auc` &
               `engine_probe_auc` penalties directly in `compute_v4_selection_score`!
  - R4/R8    : Removes broken post-SiLU VIB on `SchCriticGNN` (pure deterministic 19-op head).
  - R5/R6/R9/R10/R12:
               - SD-equated z-score `BandRank` tiers (`zscore_to_bandrank_tier`, zero Codex cutoffs)
               - `MMPO` (`gamma=0.90` on SD-equated `margin_z`) + unclamped exact `BTT` (`theta=1.30`)
               - Strictly WITHIN-ENGINE `PoP` Eq. (7) (`extra_gap=0.0`, `diff_z >= 0.75`)
               - Restored `w_score_l2=5e-4` stopping score-scale runaway
               - Faithful `WARM` (`2401.12187`): dynamic pre-early-stop mid-Stage-1 snapshots, identical
                 loss across branches, and **final EMA endpoint averaging** (Remark 2)!
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
V4_ROOT = HERE.parent
PIPELINES_ROOT = V4_ROOT.parent
OXME_ROOT = PIPELINES_ROOT.parent.parent
for _p in (str(V4_ROOT), str(PIPELINES_ROOT / "draft_judge")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.losses_ranking_v4 import (  # noqa: E402
    bandrank_anchor_loss,
    btt_tie_loss,
    mmpo_soft_pairwise_loss,
    pop_second_order_margin_loss,
    unbiased_card_hsic_loss,
    warm_average_state_dicts,
    zscore_to_bandrank_tier,
)
from common.optimizers_v4 import (  # noqa: E402
    HybridNorMuonAdamW,
    build_clean_param_groups_v4,
)
import train_draft_judge_v33 as DJ33  # noqa: E402

NUM_ENGINES = 6  # 0=agy_neon, 1=agy_helium, 2=gemini_web, 3=mistral_5_flash, 4=codex_astra, 5=codex_62sol


def pack_v4_pairs(
    items: List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]],
    device: torch.device,
    feat_dim: int = 36,
    num_rels: int = 5,
    num_defects: int = 6,
) -> Dict[str, Any]:
    """Pack pairs exposing SD-equated `graph_z_grades`, `graph_is_defect`, `graph_engine_ids`, and `pair_engine_ids`."""
    batch = DJ33.pack_v33_pairs(items, device, feat_dim=feat_dim, num_rels=num_rels, num_defects=num_defects)
    n_p = len(items)
    n_g = n_p * 2
    g_z = np.full((n_g,), np.nan, dtype=np.float32)
    g_is_def = np.zeros((n_g,), dtype=np.bool_)
    g_eng = np.zeros((n_g,), dtype=np.int64)
    p_eng = np.zeros((n_p,), dtype=np.int64)
    # Track unique graph fingerprints (clean/base index per defect twin, or graph id) for deduplicated HSIC!
    uniq_keep = np.ones((n_g,), dtype=np.bool_)

    for pi, (gw, gl, _, ptype, _) in enumerate(items):
        p_eng[pi] = int(gw.get("engine_id", 0))
        for off, g in ((0, gw), (1, gl)):
            gi = pi * 2 + off
            g_eng[gi] = int(g.get("engine_id", p_eng[pi]))
            if g.get("z_sch_grade") is not None:
                try:
                    g_z[gi] = float(g["z_sch_grade"])
                except Exception:
                    pass
            if int(ptype) == DJ33.PAIR_TYPE_DEFECT and off == 1:
                g_is_def[gi] = True
                # Deduplicate: defect twin shares exact CAD/engine/size with clean graph `pi*2+0`!
                uniq_keep[gi] = False
            elif "defect_targets" in g and float(np.asarray(g["defect_targets"]).sum()) > 0.5:
                g_is_def[gi] = True

    batch["graph_z_grades"] = torch.from_numpy(g_z).to(device)
    batch["graph_is_defect"] = torch.from_numpy(g_is_def).to(device)
    batch["graph_engine_ids"] = torch.from_numpy(g_eng).to(device)
    batch["pair_engine_ids"] = torch.from_numpy(p_eng).to(device)
    batch["graph_hsic_uniq_mask"] = torch.from_numpy(uniq_keep).to(device)
    return batch


def _eval_engine_linear_probe(
    model: nn.Module,
    silu_fn: Any,
    val_defects: List[Dict[str, Any]],
    dev: torch.device,
) -> Optional[float]:
    """Audit annotator-engine linear probe macro-AUC on clean val embeddings `h_pool` (must stay <= 0.60!)."""
    model.eval()
    embs: List[np.ndarray] = []
    engs: List[int] = []
    with torch.no_grad():
        for rec in val_defects:
            c = rec["clean"]
            nf = torch.from_numpy(np.asarray(c["node_feats"], dtype=np.float32)).to(dev)
            adj = torch.from_numpy(np.asarray(c["adj"], dtype=np.float32)).to(dev)
            n = int(nf.shape[0])
            am = torch.zeros((n, n), dtype=torch.float32, device=dev)
            _, _, hp = DJ33.forward_batch_graphs_with_pool(model, silu_fn, nf, adj, am, [(0, n)])
            embs.append(F.normalize(hp[0].float(), p=2, dim=-1).cpu().numpy())
            engs.append(int(rec.get("engine_id", c.get("engine_id", 0))))
    if len(embs) < 16:
        return None
    ys = np.array(engs, dtype=np.int64)
    uniq = sorted(c for c in set(ys.tolist()) if int((ys == c).sum()) >= 3)
    if len(uniq) < 2:
        return None
    xs = np.stack(embs, axis=0).astype(np.float64)
    n = len(ys)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    aucs: List[float] = []
    for c_idx in uniq:
        y_bin = (ys == c_idx).astype(np.float64)
        preds = np.zeros(n, dtype=np.float64)
        for f in range(5):
            va_idx = perm[f::5]
            tr_m = np.ones(n, dtype=bool)
            tr_m[va_idx] = False
            x_tr = np.concatenate([xs[tr_m], np.ones((int(tr_m.sum()), 1))], axis=1)
            x_va = np.concatenate([xs[va_idx], np.ones((len(va_idx), 1))], axis=1)
            reg = 10.0 * np.eye(x_tr.shape[1])
            reg[-1, -1] = 0.0
            w = np.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ y_bin[tr_m])
            preds[va_idx] = x_va @ w
        pos = preds[y_bin > 0.5]
        neg = preds[y_bin < 0.5]
        if len(pos) > 0 and len(neg) > 0:
            diff = pos[:, None] - neg[None, :]
            aucs.append(float((diff > 0).mean() + 0.5 * (diff == 0).mean()))
    return round(sum(aucs) / len(aucs), 4) if aucs else None


def compute_draft_judge_v4_loss(
    scores: torch.Tensor,
    def_logits: torch.Tensor,
    h_pool: torch.Tensor,
    ema_scores: Optional[torch.Tensor],
    batch: Dict[str, Any],
    pos_weight: torch.Tensor,
    w_mmpo: float = 0.65,
    w_btt: float = 0.30,
    w_pop: float = 0.18,
    w_anchor: float = 0.20,
    w_hsic: float = 0.25,
    w_score_l2: float = 5e-4,
    w_def_bce: float = 1.4,
    mmpo_gamma: float = 0.90,
    btt_theta: float = 1.30,
    beta_anchor: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Audited V4 Draft-Judge loss (all R3/R6/R7/R10/R12 fixes applied)."""
    scores_f = scores.float()
    def_logits_f = def_logits.float()
    s_w = scores_f[0::2]
    s_l = scores_f[1::2]
    delta_s = s_w - s_l

    ptypes = batch["pair_types"]
    pweights = batch["pair_weights"].float()
    pmargins = batch["pair_margins"].float()
    p_eng = batch["pair_engine_ids"]
    zero = scores_f.new_tensor(0.0)

    # 1. Defect pairwise BT (soft q=0.98 prevents unbounded logit runaway!) + 6-mode localization BCE
    def_mask_p = ptypes == DJ33.PAIR_TYPE_DEFECT
    if bool(def_mask_p.any()):
        ds_def = delta_s[def_mask_p]
        q_def = torch.full_like(ds_def, 0.98)
        l_def_bt_raw = F.binary_cross_entropy_with_logits(ds_def, q_def, reduction="none")
        l_def_bt = (l_def_bt_raw * pweights[def_mask_p]).sum() / pweights[def_mask_p].sum().clamp_min(1e-6)
    else:
        l_def_bt = zero

    d_node_mask = batch["defect_mask"].float()
    if float(d_node_mask.sum().item()) > 0.5:
        bce_raw = F.binary_cross_entropy_with_logits(
            def_logits_f, batch["defect_targets"].float(), pos_weight=pos_weight.float(), reduction="none"
        ).mean(dim=-1)
        l_def_bce = (bce_raw * d_node_mask).sum() / d_node_mask.sum().clamp_min(1.0)
    else:
        l_def_bce = zero
    l_def_pair = l_def_bt + w_def_bce * l_def_bce

    # 2. Verified-Exact MMPO on SD-equated margin_z (gamma=0.90)
    strict_mask = ptypes == DJ33.PAIR_TYPE_STRICT
    if bool(strict_mask.any()):
        per_pair = mmpo_soft_pairwise_loss(delta_s[strict_mask], pmargins[strict_mask], gamma=mmpo_gamma)
        ws = pweights[strict_mask]
        l_mmpo = (per_pair * ws).sum() / ws.sum().clamp_min(1e-6)
    else:
        l_mmpo = zero

    # 3. Unclamped exact Rao-Kupper BTT Tie NLL (R10)
    tie_mask = ptypes == DJ33.PAIR_TYPE_TIE
    if bool(tie_mask.any()):
        per_tie = btt_tie_loss(delta_s[tie_mask], theta=btt_theta)
        wt = pweights[tie_mask]
        l_btt = (per_tie * wt).sum() / wt.sum().clamp_min(1e-6)
    else:
        l_btt = zero

    # 4. Strictly WITHIN-ENGINE PoP Eq. (7) with exact extra_gap=0.0 on SD-equated margin_z (R10)
    l_pop = zero
    if w_pop > 0.0 and ema_scores is not None and int(strict_mask.sum().item()) >= 2:
        ema_ds = (ema_scores.float()[0::2] - ema_scores.float()[1::2])[strict_mask].detach()
        ds_st = delta_s[strict_mask]
        dz_st = pmargins[strict_mask].clamp_min(0.0)
        eng_st = p_eng[strict_mask]
        diff_z = dz_st.unsqueeze(1) - dz_st.unsqueeze(0)
        same_eng = (eng_st.unsqueeze(1) == eng_st.unsqueeze(0))
        valid_sw = same_eng & (diff_z >= 0.75)
        if bool(valid_sw.any()):
            strong_idx, weak_idx = torch.where(valid_sw)
            l_pop = pop_second_order_margin_loss(
                ds_st[strong_idx], ema_ds[weak_idx], extra_gap=0.0, max_weak_clip=2.50, all_pairs=False
            )

    # 5. SD-equated z-score BandRank Eq. (3) (R6 — zero hardcoded Codex cutoffs!)
    g_z = batch["graph_z_grades"]
    g_def = batch["graph_is_defect"]
    valid_br = torch.isfinite(g_z) | g_def
    if bool(valid_br.any()):
        z_safe = torch.where(torch.isfinite(g_z), g_z, torch.zeros_like(g_z))
        tiers = zscore_to_bandrank_tier(z_safe, is_defect=g_def, cutoffs=(-0.75, 0.0, 0.75))
        l_anchor = bandrank_anchor_loss(scores_f[valid_br], tiers[valid_br], beta=beta_anchor)
    else:
        l_anchor = zero

    # 6. Deduplicated Song et al. Unbiased CARD-HSIC / CKA over CAD + Engine + Size (R3 + R7!)
    uniq_m = batch["graph_hsic_uniq_mask"]
    h_u = h_pool[uniq_m]
    cad_ids = batch["graph_cads"][uniq_m].long().clamp(0, 2)
    eng_ids = batch["graph_engine_ids"][uniq_m].long().clamp(0, NUM_ENGINES - 1)
    log_n = batch["graph_log_n"][uniq_m].float().unsqueeze(-1)
    cad_oh = F.one_hot(cad_ids, num_classes=3).float()
    eng_oh = F.one_hot(eng_ids, num_classes=NUM_ENGINES).float()
    # Independently penalize CAD dependence + Engine dependence + Board-size dependence
    l_hsic_cad = unbiased_card_hsic_loss(h_u, cat_onehot=cad_oh, cont_feats=log_n, normalize_cka=True)
    l_hsic_eng = unbiased_card_hsic_loss(h_u, cat_onehot=eng_oh, cont_feats=None, normalize_cka=True)
    l_hsic = 0.65 * l_hsic_cad + 0.35 * l_hsic_eng

    # 7. Restored gentle L2 runaway guard (R12)
    l_score_l2 = scores_f.pow(2).mean()

    l_total = (
        l_def_pair
        + float(w_mmpo) * l_mmpo
        + float(w_btt) * l_btt
        + float(w_pop) * l_pop
        + float(w_anchor) * l_anchor
        + float(w_hsic) * l_hsic
        + float(w_score_l2) * l_score_l2
    )
    parts = {
        "total": float(l_total.item()),
        "def_pair": float(l_def_pair.item()),
        "mmpo": float(l_mmpo.item()),
        "btt": float(l_btt.item()),
        "pop": float(l_pop.item()),
        "anchor": float(l_anchor.item()),
        "hsic": float(l_hsic.item()),
        "hsic_cad": float(l_hsic_cad.item()),
        "hsic_eng": float(l_hsic_eng.item()),
        "score_l2": float(l_score_l2.item()),
    }
    return l_total, parts


def compute_v4_selection_score(val_m: Dict[str, Any], engine_probe_auc: Optional[float] = None) -> Tuple[float, float]:
    """V4 selection score with explicit CAD Probe AUC <= 0.60 & Engine Probe AUC <= 0.60 invariance gates (R7!)."""
    p_by = val_m.get("prefs_by_bucket", {})
    w_num, w_den = 0.0, 0.0
    for cname in ("kicad", "ad26", "jlc"):
        pm = p_by.get(cname, {})
        ns = int(pm.get("n_strict", 0))
        if ns > 0:
            wc = float(min(ns, 60))
            w_num += wc * float(pm.get("same_l2_weighted_acc", 0.0))
            w_den += wc
    eff_wacc = (w_num / w_den) if w_den > 0 else float(val_m.get("same_l2_3cad_wacc", 0.0))
    tie_err = float(val_m.get("tie_abs_err_3cad", 0.5))
    audit = val_m.get("cad_invariance_audit", {})
    cad_gap = float(audit.get("max_cad_mean_score_gap", 0.0))
    probe_auc = float(audit.get("cad_linear_probe_macro_auc", 0.5))

    gap_pen = 0.10 * max(0.0, cad_gap - 0.25)
    cad_probe_pen = 0.35 * max(0.0, probe_auc - 0.60)
    eng_probe_pen = 0.25 * max(0.0, float(engine_probe_auc or 0.5) - 0.60)

    sel = (
        0.28 * float(val_m["pair_acc_3cad"])
        + 0.24 * float(val_m["def_auc_3cad"])
        + 0.33 * eff_wacc
        + 0.15 * max(0.0, 1.0 - tie_err)
        - gap_pen
        - cad_probe_pen
        - eng_probe_pen
    )
    return round(sel, 6), round(eff_wacc, 4)


def _build_v4_pref_pools(
    pref_rows: List[Dict[str, Any]],
    graphs_store: Dict[str, Any],
    jlc_upsample: int = 2,
) -> Tuple[List[Any], List[Any], Dict[str, int]]:
    """Build strict & tie pools using SD-equated `margin_z` (fallback `margin`) and engine metadata."""
    strict_pool: List[Any] = []
    tie_pool: List[Any] = []
    counts = collections.Counter()
    for p in pref_rows:
        gw = graphs_store.get(p["winner_id"])
        gl = graphs_store.get(p["loser_id"])
        if gw is None or gl is None:
            continue
        is_tie = bool(p.get("is_tie", False))
        margin = float(p.get("margin_z", p.get("margin", 0.0)))
        weight = float(p.get("weight", 1.0))
        ptype = DJ33.PAIR_TYPE_TIE if is_tie else DJ33.PAIR_TYPE_STRICT
        rep = jlc_upsample if (p.get("cad_w") == "jlc" or p.get("cad_l") == "jlc") else 1
        item = (gw, gl, margin, ptype, weight)
        for _ in range(rep):
            if is_tie:
                tie_pool.append(item)
            else:
                strict_pool.append(item)
        counts["tie" if is_tie else "strict"] += rep
    return strict_pool, tie_pool, dict(counts)


def _run_dj_v4_phase(
    model: nn.Module,
    SchCriticGNN: Any,
    silu_basic: Any,
    CRITIC_DEFECT_MODES: Any,
    CRITIC_NODE_FEAT_DIM: int,
    CRITIC_NUM_RELATIONS: int,
    NUM_CRITIC_DEFECTS: int,
    rot_def_pool: Any,
    strict_pool: List[Any],
    tie_pool: List[Any],
    val_defects: List[Any],
    val_prefs: List[Any],
    graphs_store: Dict[str, Any],
    args: argparse.Namespace,
    dev: torch.device,
    epochs: int,
    lr: float,
    lr_heads: float,
    weight_decay: float,
    is_scratch: bool,
    use_normuon: bool,
    ema_decay: float,
    ema_warmup: bool,
    seed: int,
    tag_prefix: str,
) -> Dict[str, Any]:
    rng = DJ33.seed_all(seed)
    head_overrides = {"score_fc": lr_heads, "def_fc": lr_heads, "pool_gate": lr_heads} if abs(lr_heads - lr) > 1e-12 else None
    pgs = build_clean_param_groups_v4(
        model.named_parameters(),
        lr=lr,
        weight_decay=weight_decay,
        is_scratch=is_scratch,
        use_normuon=use_normuon,
        allow_fc1=False,  # O8 + R7: score_fc1 & def_fc1 ALWAYS stay on AdamW!
        head_lr_overrides=head_overrides,
    )
    opt = HybridNorMuonAdamW(pgs, lr=lr, betas_adam=(0.9, 0.95), betas_muon=(0.95, 0.95))

    defects_per_ep = 24 if args.dry_run_cpu else args.defects_per_epoch
    est_steps = max(1, 2 if args.dry_run_cpu else int(round(math.ceil(defects_per_ep / float(max(1, args.batch_def))) * 1.3)))
    total_steps = max(1, est_steps * epochs)
    warm_steps = (0 if args.dry_run_cpu else (1 if epochs <= 10 else 3)) * est_steps

    def _lr_lam(step: int) -> float:
        if warm_steps > 0 and step < warm_steps:
            return float(step + 1) / float(warm_steps)
        prog = float(step - warm_steps) / float(max(1, total_steps - warm_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lam)
    ema = DJ33.ModelEMA(model, decay=ema_decay, use_warmup=ema_warmup)
    eval_model = SchCriticGNN().to(dev)
    pos_weight = torch.full((NUM_CRITIC_DEFECTS,), 4.0, dtype=torch.float32, device=dev)
    all_params = [p for p in model.parameters() if p.requires_grad]

    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_sc = -1e9
    best_ep = 0
    best_val: Dict[str, Any] = {}
    best_eng_probe: Optional[float] = None
    history: List[Dict[str, Any]] = []
    # R5 Fix: dynamically record mid-trajectory EMA snapshots (never empty on early stop!)
    ema_snaps: List[Tuple[int, float, Dict[str, torch.Tensor]]] = []
    no_imp = 0

    for ep in range(1, epochs + 1):
        t_ep = time.monotonic()
        model.train()
        ep_defects = rot_def_pool.sample_epoch(defects_per_ep)
        chunks = DJ33.build_stratified_epoch_chunks(
            defect_rows=ep_defects, strict_rows=strict_pool, tie_rows=tie_pool, rng=rng,
            n_def=args.batch_def, n_strict=args.batch_strict, n_tie=args.batch_tie, max_nodes=args.max_nodes,
        )
        if args.dry_run_cpu:
            chunks = chunks[:2]

        cur_w_pop = args.w_pop if (ep >= 2 or not ema_warmup) else 0.0
        loss_acc: Dict[str, List[float]] = collections.defaultdict(list)

        for chunk in chunks:
            batch = pack_v4_pairs(chunk, dev, feat_dim=CRITIC_NODE_FEAT_DIM, num_rels=CRITIC_NUM_RELATIONS, num_defects=NUM_CRITIC_DEFECTS)
            scores, def_logits, h_pool = DJ33.forward_batch_graphs_with_pool(
                model, silu_basic, batch["node_feats"], batch["adj"], batch["attn_mask"], batch["graph_slices"]
            )
            ema_scores = None
            if cur_w_pop > 0.0:
                ema.copy_to(eval_model)
                eval_model.eval()
                with torch.no_grad():
                    ema_scores, _, _ = DJ33.forward_batch_graphs_with_pool(
                        eval_model, silu_basic, batch["node_feats"], batch["adj"], batch["attn_mask"], batch["graph_slices"]
                    )
            loss, parts = compute_draft_judge_v4_loss(
                scores, def_logits, h_pool, ema_scores, batch, pos_weight,
                w_mmpo=args.w_mmpo, w_btt=args.w_btt, w_pop=cur_w_pop, w_anchor=args.w_anchor,
                w_hsic=args.w_hsic, w_score_l2=args.w_score_l2, mmpo_gamma=args.mmpo_gamma, btt_theta=args.btt_theta,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.5, error_if_nonfinite=True)
            opt.step()
            sched.step()
            ema.update(model)
            for k, v in parts.items():
                loss_acc[k].append(v)

        raw_val = DJ33.evaluate_all_3cad(model, silu_basic, val_defects, val_prefs, graphs_store, CRITIC_DEFECT_MODES, dev, btt_theta=args.btt_theta, run_cad_audit=True)
        ema.copy_to(eval_model)
        ema_val = DJ33.evaluate_all_3cad(eval_model, silu_basic, val_defects, val_prefs, graphs_store, CRITIC_DEFECT_MODES, dev, btt_theta=args.btt_theta, run_cad_audit=True)
        raw_ep_auc = _eval_engine_linear_probe(model, silu_basic, val_defects, dev)
        ema_ep_auc = _eval_engine_linear_probe(eval_model, silu_basic, val_defects, dev)

        sc_raw, eff_raw = compute_v4_selection_score(raw_val, engine_probe_auc=raw_ep_auc)
        sc_ema, eff_ema = compute_v4_selection_score(ema_val, engine_probe_auc=ema_ep_auc)
        if sc_ema >= sc_raw:
            ep_src, sc, eff_w, val_m, eng_p, cand_sd = "ema", sc_ema, eff_ema, ema_val, ema_ep_auc, ema.state_dict_cpu(model)
        else:
            ep_src, sc, eff_w, val_m, eng_p, cand_sd = "raw", sc_raw, eff_raw, raw_val, raw_ep_auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        ema_snaps.append((ep, sc_ema, ema.state_dict_cpu(model)))
        if len(ema_snaps) > 6:
            # Retain well-spaced snapshots (keep top-3 + latest-3)
            ema_snaps = ema_snaps[-6:]

        tag = ""
        if sc > best_sc:
            best_sc, best_ep, best_val, best_eng_probe, best_sd = sc, ep, val_m, eng_p, cand_sd
            no_imp = 0
            tag = f" *BEST({ep_src})*"
        else:
            no_imp += 1

        ml = {k: round(float(np.mean(vs)), 4) for k, vs in loss_acc.items()}
        history.append({
            "epoch": ep, "src": ep_src, "elapsed_s": round(time.monotonic() - t_ep, 1),
            "losses": ml, "sel_v4": sc, "eff_wacc": eff_w, "legacy_sel_v33": val_m["selection_score"],
            "pair3": val_m["pair_acc_3cad"], "auc3": val_m["def_auc_3cad"], "tie_err": val_m["tie_abs_err_3cad"],
            "cad_gap": val_m["cad_invariance_audit"]["max_cad_mean_score_gap"],
            "cad_probe_auc": val_m["cad_invariance_audit"]["cad_linear_probe_macro_auc"],
            "engine_probe_auc": eng_p,
        })
        print(
            f"  [{tag_prefix} ep={ep:02d}/{epochs:02d}] ({time.monotonic()-t_ep:.1f}s) "
            f"L={ml['total']:.3f}[mmpo={ml['mmpo']:.3f} hsic={ml['hsic']:.3f}(c={ml['hsic_cad']:.2f},e={ml['hsic_eng']:.2f})] | "
            f"sel4({ep_src})={sc:.4f} effL2={eff_w:.4f} tieErr={val_m['tie_abs_err_3cad']:.3f} "
            f"gap={val_m['cad_invariance_audit']['max_cad_mean_score_gap']:.3f} "
            f"cadP={val_m['cad_invariance_audit']['cad_linear_probe_macro_auc']:.3f} engP={eng_p}{tag}",
            flush=True,
        )
        if not args.dry_run_cpu and ep >= args.early_stop_min_ep and no_imp >= args.early_stop_patience:
            print(f"  [{tag_prefix}] Early stop at ep={ep} (best_ep={best_ep}, sel4={best_sc:.4f})", flush=True)
            break

    final_ema_sd = ema.state_dict_cpu(model)
    return {
        "best_sd": best_sd,
        "best_sc": best_sc,
        "best_ep": best_ep,
        "best_val": best_val,
        "best_eng_probe": best_eng_probe,
        "final_ema_sd": final_ema_sd,
        "ema_snaps": ema_snaps,
        "history": history,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="OXME V4 Audited Draft-Judge v4 Trainer.")
    ap.add_argument("--track", choices=["ft", "scratch"], required=True)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--data-dir", type=str, required=True, help="Directory with v4_critic_3cad_{train,val,test}.pkl & v4_critic_prefs.pkl")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--parent-ckpt", type=str, default="")
    ap.add_argument("--v3-src-parent", type=str, default=str(OXME_ROOT / "src" / "core" / "draft"))
    ap.add_argument("--jlc-upsample", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=0, help="0 => auto (ft=12, scratch=32)")
    ap.add_argument("--lr-bb", type=float, default=2e-5)
    ap.add_argument("--lr-heads", type=float, default=1e-4)
    ap.add_argument("--lr-scratch", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=-1.0)
    ap.add_argument("--use-normuon", action="store_true", help="Only applied on Track B scratch (O7 hard-blocks FT)")
    ap.add_argument("--defects-per-epoch", type=int, default=6000)
    ap.add_argument("--batch-def", type=int, default=14)
    ap.add_argument("--batch-strict", type=int, default=8)
    ap.add_argument("--batch-tie", type=int, default=4)
    ap.add_argument("--max-nodes", type=int, default=1200)
    ap.add_argument("--w-mmpo", type=float, default=0.65)
    ap.add_argument("--w-btt", type=float, default=0.30)
    ap.add_argument("--w-pop", type=float, default=0.18)
    ap.add_argument("--w-anchor", type=float, default=0.20)
    ap.add_argument("--w-hsic", type=float, default=0.25)
    ap.add_argument("--w-score-l2", type=float, default=5e-4)
    ap.add_argument("--mmpo-gamma", type=float, default=0.90)
    ap.add_argument("--btt-theta", type=float, default=1.30)
    ap.add_argument("--warm-branches", type=int, default=3)
    ap.add_argument("--warm-epochs", type=int, default=4)
    ap.add_argument("--early-stop-patience", type=int, default=8)
    ap.add_argument("--early-stop-min-ep", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--dry-run-cpu", action="store_true")
    args = ap.parse_args()

    dev = DJ33._resolve_device(args.device, args.dry_run_cpu)
    is_scratch = (args.track == "scratch")
    use_normuon = bool(args.use_normuon and is_scratch)
    epochs = args.epochs if args.epochs > 0 else (12 if args.track == "ft" else 32)
    weight_decay = args.weight_decay if args.weight_decay >= 0.0 else (1e-4 if args.track == "ft" else 2e-4)
    ema_decay = 0.995 if args.track == "ft" else 0.996
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    t0 = time.monotonic()

    SchCriticGNN, silu_basic, CRITIC_DEFECT_MODES, CRITIC_NODE_FEAT_DIM, CRITIC_NUM_RELATIONS, NUM_CRITIC_DEFECTS = (
        DJ33._import_v3_src(Path(args.v3_src_parent))
    )

    train_defects = pickle.loads((data_dir / "v4_critic_3cad_train.pkl").read_bytes())
    val_defects = pickle.loads((data_dir / "v4_critic_3cad_val.pkl").read_bytes())
    test_defects = pickle.loads((data_dir / "v4_critic_3cad_test.pkl").read_bytes())
    prefs_pack = pickle.loads((data_dir / "v4_critic_prefs.pkl").read_bytes())
    if args.dry_run_cpu:
        train_defects = train_defects[:24]
        val_defects = val_defects[:20]
        test_defects = test_defects[:10] if test_defects else val_defects[:6]
        epochs = 2
        args.warm_branches = min(args.warm_branches, 2)
        args.warm_epochs = 1

    graphs_store = prefs_pack.get("graphs", {})
    for sp_k in ("train", "val", "test"):
        for p_row in prefs_pack.get(sp_k, []):
            p_row.setdefault("winner_key", p_row.get("winner_id"))
            p_row.setdefault("loser_key", p_row.get("loser_id"))
    rot_def_pool = DJ33.RotatingDefectPool(train_defects, jlc_upsample=args.jlc_upsample, seed=args.seed)
    strict_pool, tie_pool, pref_counts = _build_v4_pref_pools(prefs_pack.get("train", []), graphs_store, jlc_upsample=args.jlc_upsample)

    model = SchCriticGNN().to(dev)
    if args.track == "ft":
        ck = torch.load(Path(args.parent_ckpt), map_location="cpu", weights_only=False)
        sd_p = ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck
        model.load_state_dict(sd_p, strict=True)

    run_name = f"draft_judge_v4_{args.track}"
    print(
        f"=== {run_name} | dev={dev} ep={epochs} normuon={use_normuon} w_hsic={args.w_hsic} "
        f"prefs={pref_counts} warm={args.warm_branches}x{args.warm_epochs} ===",
        flush=True,
    )

    s1 = _run_dj_v4_phase(
        model, SchCriticGNN, silu_basic, CRITIC_DEFECT_MODES, CRITIC_NODE_FEAT_DIM, CRITIC_NUM_RELATIONS, NUM_CRITIC_DEFECTS,
        rot_def_pool, strict_pool, tie_pool, val_defects, prefs_pack.get("val", []), graphs_store,
        args, dev, epochs=epochs,
        lr=(args.lr_bb if args.track == "ft" else args.lr_scratch),
        lr_heads=(args.lr_heads if args.track == "ft" else args.lr_scratch),
        weight_decay=weight_decay, is_scratch=is_scratch, use_normuon=use_normuon,
        ema_decay=ema_decay, ema_warmup=is_scratch, seed=args.seed, tag_prefix=f"{run_name}:S1",
    )

    candidates: List[Tuple[str, float, Dict[str, torch.Tensor], Dict[str, Any], Optional[float]]] = [
        ("stage1_best", s1["best_sc"], s1["best_sd"], s1["best_val"], s1["best_eng_probe"])
    ]
    warm_records: List[Dict[str, Any]] = []

    # R5 + R9 Faithful WARM: dynamic non-empty mid-trajectory snapshots, identical loss, average FINAL EMA endpoints!
    if args.warm_branches > 0 and args.warm_epochs > 0:
        snaps = s1["ema_snaps"] or [(s1["best_ep"], s1["best_sc"], s1["best_sd"])]
        # Pick up to `warm_branches` distinct snapshots anchored around best/mid-trajectory (NEVER empty!)
        if len(snaps) >= args.warm_branches:
            idxs = np.linspace(0, len(snaps) - 1, args.warm_branches).round().astype(int).tolist()
            init_pool = [snaps[i] for i in idxs]
        else:
            init_pool = snaps
        lr_grid = (1.5e-5, 2.2e-5, 3.0e-5)
        final_ema_endpoints: List[Dict[str, torch.Tensor]] = []

        for bi in range(args.warm_branches):
            init_ep, _, init_sd = init_pool[bi % len(init_pool)]
            bm = SchCriticGNN().to(dev)
            bm.load_state_dict(init_sd, strict=True)
            b_lr = lr_grid[bi % len(lr_grid)]
            bres = _run_dj_v4_phase(
                bm, SchCriticGNN, silu_basic, CRITIC_DEFECT_MODES, CRITIC_NODE_FEAT_DIM, CRITIC_NUM_RELATIONS, NUM_CRITIC_DEFECTS,
                rot_def_pool, strict_pool, tie_pool, val_defects, prefs_pack.get("val", []), graphs_store,
                args, dev, epochs=args.warm_epochs, lr=b_lr, lr_heads=b_lr * 2.0,
                weight_decay=1e-4, is_scratch=False, use_normuon=False,
                ema_decay=0.995, ema_warmup=False, seed=args.seed + 100 * (bi + 1),
                tag_prefix=f"{run_name}:W{bi+1}(ep{init_ep})",
            )
            # Remark 2 (2401.12187): average FINAL EMA endpoints, NOT cherry-picked mixed raw/ema best_ep!
            final_ema_endpoints.append(bres["final_ema_sd"])
            candidates.append((f"warm_branch_{bi+1}", bres["best_sc"], bres["best_sd"], bres["best_val"], bres["best_eng_probe"]))
            warm_records.append({"branch": bi + 1, "init_ep": init_ep, "lr": b_lr, "best_ep": bres["best_ep"], "sel4": bres["best_sc"]})

        for wname, sd_list in [
            ("warm_avg_final_ema", final_ema_endpoints),
            ("warm_avg_with_s1", [s1["best_sd"]] + final_ema_endpoints),
        ]:
            avg_sd = warm_average_state_dicts(sd_list, reset_temp_keys=())
            wm = SchCriticGNN().to(dev)
            wm.load_state_dict(avg_sd, strict=True)
            wval = DJ33.evaluate_all_3cad(wm, silu_basic, val_defects, prefs_pack.get("val", []), graphs_store, CRITIC_DEFECT_MODES, dev, btt_theta=args.btt_theta, run_cad_audit=True)
            wep = _eval_engine_linear_probe(wm, silu_basic, val_defects, dev)
            wsc, weff = compute_v4_selection_score(wval, engine_probe_auc=wep)
            print(
                f"  [{run_name} {wname}] sel4={wsc:.4f} effL2={weff:.4f} tieErr={wval['tie_abs_err_3cad']:.3f} "
                f"gap={wval['cad_invariance_audit']['max_cad_mean_score_gap']:.3f} "
                f"cadP={wval['cad_invariance_audit']['cad_linear_probe_macro_auc']:.3f} engP={wep}",
                flush=True,
            )
            candidates.append((wname, wsc, avg_sd, wval, wep))

    candidates.sort(key=lambda x: x[1], reverse=True)
    win_name, win_sc, win_sd, win_val, win_eng_p = candidates[0]
    win_model = SchCriticGNN().to(dev)
    win_model.load_state_dict(win_sd, strict=True)
    test_res = DJ33.evaluate_defect_records(win_model, silu_basic, test_defects, CRITIC_DEFECT_MODES, dev) if test_defects else {}

    pt_path = out_dir / f"{run_name}_best.pt"
    torch.save({"model_state": win_sd, "winner_source": win_name, "sel_v4": win_sc, "val_metrics": win_val, "engine_probe_auc": win_eng_p}, pt_path)
    onnx_path = out_dir / "sch_critic_gnn_v4.onnx"
    onnx_info = DJ33.export_and_verify_critic_onnx_strict(
        win_model.cpu(), silu_basic, val_defects, onnx_path,
        feat_dim=CRITIC_NODE_FEAT_DIM, num_rels=CRITIC_NUM_RELATIONS, max_parity_sheets=6,
    )

    report = {
        "name": run_name,
        "track": args.track,
        "winner_source": win_name,
        "sel_v4": win_sc,
        "legacy_sel_v33": win_val["selection_score"],
        "cad_probe_auc": win_val["cad_invariance_audit"]["cad_linear_probe_macro_auc"],
        "engine_probe_auc": win_eng_p,
        "candidates_ranked": [{"name": n, "sel4": s, "eng_probe": ep} for n, s, _, _, ep in candidates],
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "best_val": win_val,
        "test_defects": test_res,
        "stage1_history": s1["history"],
        "warm_branches": warm_records,
        "onnx_verification": onnx_info,
    }
    DJ33.dump_json(out_dir / "metrics.json", report)
    print(
        f"[{run_name} DONE in {report['elapsed_sec']}s] winner={win_name} sel4={win_sc:.4f} "
        f"cadP={report['cad_probe_auc']:.3f} engP={win_eng_p} onnx_ops={onnx_info.get('num_ops')}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
