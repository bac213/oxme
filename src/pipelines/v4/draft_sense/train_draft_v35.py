# -*- coding: utf-8 -*-
r"""OXME V4 Audited Draft v3.5 Trainer (`SchLayoutGPS`, `node_feat_dim=52`, 12-grid symmetric spacing, 22 pure-Rust ops).

Implements ALL V4 HTML Audit fixes (`research/reports/V4_ALGORITHM_HTML_AUDIT.md`):
  - O1      : Track A (`ft`) loads Next6 `draft_v34` (44d, 8-grid) via `expand_draft_v34_to_v35_ckpt()`
              shifting `pin_side_feats` (`44:56->52:64`), zero-initializing the 8 new label/flag occupancy
              columns across ALL 6 matrices (`input_proj` + all 5 head `*_fc1`), and scaling `slot_fc2[6:8]`
              by `8.0/12.0` (asserting step-0 `max_abs_diff < 1e-5`!).
  - O7/O8/O12: Track A (`ft`) strictly enforces **pure `AdamW` & FAMO OFF**; Track B (`scratch`) uses
              `HybridNorMuonAdamW` (`allow_fc1=False`, on-device scaling).
  - O2/O3/O10: On Track B (`scratch`), `PriorSafeFAMO` evaluates BOTH pre-step (`record_probe_pre`) and
              post-step (`update`) probe losses in deterministic `eval()` mode with `edge_drop=0.0` on the
              EXACT same batch (100% eliminating the 100x `edge_drop`/Dropout bias bug!), with masked-inactive
              Jacobian (`O3`), theoretical smoothed-CE entropy floors (`min_losses`), and `min_weight_ratio=0.45`!
  - R3/R7   : Replaces legacy biased `card_rbf_hsic_loss` with Song et al. `unbiased_card_hsic_loss(normalize_cka=True)`.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
V4_ROOT = HERE.parent
PIPELINES_ROOT = V4_ROOT.parent
OXME_ROOT = PIPELINES_ROOT.parent.parent
for _p in (
    str(V4_ROOT),
    str(PIPELINES_ROOT / "draft_sense"),
    str(OXME_ROOT / "src" / "core" / "draft"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.draft_ckpt_expand import expand_draft_v34_to_v35_ckpt  # noqa: E402
from common.losses_ranking_v4 import unbiased_card_hsic_loss  # noqa: E402
from common.optimizers_v4 import (  # noqa: E402
    HybridNorMuonAdamW,
    PeakWindowSWA,
    PriorSafeFAMO,
    build_clean_param_groups_v4,
)
import train_draft_v33 as D33  # noqa: E402


def composite_score_v35(m: Dict[str, float]) -> float:
    pol = float(m.get("polarity_acc", m.get("pin_axis_2pin_acc", 0.0)))
    return float(
        0.28 * float(m["pin_axis_2pin_acc"])
        + 0.10 * pol
        + 0.18 * float(m["net_policy_macro_f1"])
        + 0.26 * float(m["block_pair_auc"])
        + 0.18 * max(0.0, float(m["flow_spearman_rho"]))
    )


def compute_5head_losses_v35(
    model: nn.Module,
    batch: Dict[str, Any],
    cad_ids: List[int],
    axis_weights: torch.Tensor,
    net_weights: torch.Tensor,
    device: torch.device,
    lambda_dir: float = 0.35,
    label_smoothing: float = 0.04,
    edge_drop: float = 0.12,
    w_acyclic: float = 0.15,
    w_net_margin: float = 0.15,
    w_hsic: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """5-head Draft v3.5 losses + unbiased CKA CARD-HSIC."""
    adj_in = batch["adj"]
    if edge_drop > 0.0 and model.training:
        adj_in = adj_in * (torch.rand_like(adj_in) > edge_drop).float()

    bp_logits, flow_pred, pin_logits, net_logits, slot_pred = model(
        batch["node_feats"], adj_in, batch["pin_side_feats"], attn_mask=batch["attn_mask"]
    )
    zero = flow_pred.new_tensor(0.0)

    # Head 1: Block pair BCE + Compiler Block-Acyclicity Guard
    has_blk = batch["blk_u"] is not None and batch["blk_norm_w"] is not None and batch["blk_sheet_w_sum"] > 0.0
    if has_blk:
        bu, bv = batch["blk_u"], batch["blk_v"]
        by = batch["blk_y"].float()
        sub_bp = bp_logits[bu, bv].float()
        bce_pair = F.binary_cross_entropy_with_logits(sub_bp, by, reduction="none")
        loss_blk = (bce_pair * batch["blk_norm_w"].float()).sum() / float(batch["blk_sheet_w_sum"])
        if w_acyclic > 0.0:
            gt_x = batch["flow_target"].float()[:, 0]
            strong_neg = (by < 0.5) & ((gt_x[bu] - gt_x[bv]).abs() > 0.35)
            if bool(strong_neg.any()):
                loss_blk = loss_blk + float(w_acyclic) * F.relu(sub_bp[strong_neg] + 1.0).mean()
    else:
        loss_blk = zero

    # Head 2: Flow (Huber + SoftSpearman + DAG margin)
    gt_fl = batch["flow_target"].float()
    fl_pr = flow_pred.float()
    cidx = batch["comp_idx"]
    nidx = batch["net_idx"]
    loss_comp_huber = F.smooth_l1_loss(fl_pr[cidx], gt_fl[cidx], beta=0.04)
    loss_net_huber = F.smooth_l1_loss(fl_pr[nidx], gt_fl[nidx], beta=0.04) if nidx.numel() > 0 else zero

    soft_rho_loss = zero
    n_rho = 0
    dir_margin_loss = zero
    n_dir = 0
    dag_px_list = batch.get("dag_pairs_x") or []
    dag_py_list = batch.get("dag_pairs_y") or []

    for gi, (s, nc, _) in enumerate(batch["slices"]):
        if nc < 4:
            continue
        gt_fc = gt_fl[s : s + nc]
        pr_fc = fl_pr[s : s + nc]
        sr_x = D33._soft_spearman_axis_loss(pr_fc[:, 0], gt_fc[:, 0], tau=0.05)
        sr_y = D33._soft_spearman_axis_loss(pr_fc[:, 1], gt_fc[:, 1], tau=0.08)
        soft_rho_loss = soft_rho_loss + 0.55 * sr_x + 0.45 * sr_y
        n_rho += 1

        g_dir = zero
        g_cnt = 0
        if gi < len(dag_px_list) and dag_px_list[gi].numel() > 0:
            ix, jx = dag_px_list[gi].unbind(1)
            g_dir = g_dir + F.relu(0.06 - (fl_pr[jx, 0] - fl_pr[ix, 0])).mean()
            g_cnt += 1
        if gi < len(dag_py_list) and dag_py_list[gi].numel() > 0:
            iy, jy = dag_py_list[gi].unbind(1)
            g_dir = g_dir + F.relu(0.06 - (fl_pr[jy, 1] - fl_pr[iy, 1])).mean()
            g_cnt += 1
        if g_cnt > 0:
            dir_margin_loss = dir_margin_loss + (g_dir / float(g_cnt))
            n_dir += 1

    loss_flow = loss_comp_huber + 0.1 * loss_net_huber
    if n_rho > 0:
        loss_flow = loss_flow + 0.6 * (soft_rho_loss / float(n_rho))
    if n_dir > 0 and lambda_dir > 0.0:
        loss_flow = loss_flow + float(lambda_dir) * (dir_margin_loss / float(n_dir))

    # Head 3: Pin-Axis + Polarity + Mirror
    pr_pin = pin_logits[cidx].float()
    m2p = batch["is_2pin_mask"].float()
    l_ax = (F.cross_entropy(pr_pin[:, :5], batch["axis_target"], weight=axis_weights.float(), reduction="none", label_smoothing=label_smoothing) * (0.45 + 0.55 * m2p)).mean()
    l_pol = (F.cross_entropy(pr_pin[:, 5:7], batch["pol_target"], reduction="none", label_smoothing=label_smoothing) * (0.2 + 0.8 * m2p)).mean()
    l_mir = (F.binary_cross_entropy_with_logits(pr_pin[:, 7], batch["mir_target"].float(), reduction="none") * (1.0 - m2p + 0.1)).mean()
    loss_pin = l_ax + 0.75 * l_pol + 0.30 * l_mir

    # Head 4: Net Policy + Hysteresis Net-Cut Margin
    has_net = nidx.numel() > 0
    if has_net:
        nl = net_logits[nidx].float()
        nt = batch["net_policy_target"]
        loss_net = F.cross_entropy(nl, nt, weight=net_weights.float(), label_smoothing=label_smoothing)
        if w_net_margin > 0.0:
            m01 = (nt == 0) | (nt == 1)
            if bool(m01.any()):
                sign = torch.where(nt[m01] == 1, torch.ones_like(nl[m01, 0]), -torch.ones_like(nl[m01, 0]))
                diff_01 = nl[m01, 1] - nl[m01, 0]
                loss_net = loss_net + float(w_net_margin) * F.relu(1.5 - sign * diff_01).mean()
    else:
        loss_net = zero

    # Head 5: Slot Prior (including 12-grid symmetric spacing targets on cols 6:8!)
    pr_slot = slot_pred[cidx].float()
    l_slot_side = F.cross_entropy(pr_slot[:, :4], batch["attach_side_target"], label_smoothing=label_smoothing)
    l_slot_off = F.smooth_l1_loss(pr_slot[:, 4:6], batch["slot_target"][:, 4:6].float(), beta=0.1)
    l_slot_sp = F.smooth_l1_loss(pr_slot[:, 6:8], batch["slot_target"][:, 6:8].float(), beta=0.06)
    loss_slot = 0.6 * l_slot_side + 0.45 * l_slot_off + 0.75 * l_slot_sp

    # Unbiased CKA CARD-HSIC over sheet summaries vs CAD one-hot (R3 + R7!)
    l_hsic = zero
    if w_hsic > 0.0 and len(batch["slices"]) >= 8:
        sheet_vecs = []
        for s, nc, _ in batch["slices"]:
            v = torch.cat([
                fl_pr[s : s + nc].mean(dim=0) if nc > 0 else zero.expand(2),
                pin_logits[s : s + nc].float().mean(dim=0) if nc > 0 else zero.expand(8),
                slot_pred[s : s + nc].float().mean(dim=0) if nc > 0 else zero.expand(8),
            ], dim=0)
            sheet_vecs.append(v)
        h_sheet = torch.stack(sheet_vecs, dim=0)
        cad_oh = F.one_hot(torch.tensor(cad_ids, dtype=torch.long, device=device).clamp(0, 2), num_classes=3).float()
        l_hsic = unbiased_card_hsic_loss(h_sheet, cat_onehot=cad_oh, normalize_cka=True)

    l_vec = torch.stack([loss_blk, loss_flow, loss_pin, loss_net, loss_slot])
    v_mask = torch.tensor([has_blk, True, True, has_net, True], dtype=torch.bool, device=device)
    stats = {
        "blk": float(loss_blk.item()), "flow": float(loss_flow.item()),
        "pin": float(loss_pin.item()), "net": float(loss_net.item()),
        "slot": float(loss_slot.item()), "slot_sp": float(l_slot_sp.item()),
        "hsic": float(l_hsic.item()),
    }
    return l_vec, v_mask, float(w_hsic) * l_hsic, stats


def _load_v4_draft_splits(data_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for cad in ("kicad", "ad26", "jlc"):
        for sp in ("train", "val", "test"):
            fp = data_dir / f"v4_draft_{cad}_{sp}.pkl"
            out[f"{cad}_{sp}"] = pickle.loads(fp.read_bytes()) if fp.is_file() else []
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="OXME V4 Audited Draft v3.5 Trainer (52-dim + 12-grid symmetric spacing).")
    ap.add_argument("--track", choices=["ft", "scratch"], required=True)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--data-dir", type=str, required=True, help="Directory with v4_draft_{kicad,ad26,jlc}_{train,val,test}.pkl")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--init-ckpt", type=str, default="", help="Next6 draft_v34 best.pt (auto-expanded 44->52 + 8/12 scale!)")
    ap.add_argument("--v3-src-parent", type=str, default=str(OXME_ROOT / "src" / "core" / "draft"))
    ap.add_argument("--epochs", type=int, default=0, help="0 => auto (ft=18, scratch=45)")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--max-batch-nodes", type=int, default=1250)
    ap.add_argument("--lr-backbone", type=float, default=-1.0)
    ap.add_argument("--lr-heads", type=float, default=-1.0)
    ap.add_argument("--lr", type=float, default=-1.0)
    ap.add_argument("--weight-decay", type=float, default=-1.0)
    ap.add_argument("--use-normuon", action="store_true", help="Scratch ONLY (O7 blocks NorMuon on FT)")
    ap.add_argument("--use-famo", action="store_true", help="Scratch ONLY with deterministic matched pre/post eval probe (O2)")
    ap.add_argument("--famo-every", type=int, default=4)
    ap.add_argument("--edge-drop", type=float, default=-1.0)
    ap.add_argument("--label-smoothing", type=float, default=0.04)
    ap.add_argument("--w-acyclic", type=float, default=0.15)
    ap.add_argument("--w-net-margin", type=float, default=0.15)
    ap.add_argument("--w-hsic", type=float, default=0.08)
    ap.add_argument("--jlc-upsample", type=int, default=2)
    ap.add_argument("--gold-bonus", type=int, default=1)
    ap.add_argument("--early-stop-patience", type=int, default=10)
    ap.add_argument("--early-stop-min-ep", type=int, default=14)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--dry-run-cpu", action="store_true")
    args = ap.parse_args()

    is_scratch = (args.track == "scratch")
    # O2 + O7: Strictly forbid NorMuon and FAMO on Track A Fine-Tuning!
    use_normuon = bool(args.use_normuon and is_scratch)
    use_famo = bool(args.use_famo and is_scratch)

    epochs = args.epochs if args.epochs > 0 else (45 if is_scratch else 18)
    warmup_epochs = 4 if is_scratch else 2
    if args.lr > 0:
        lr_bb = lr_hd = args.lr
    else:
        lr_bb = args.lr_backbone if args.lr_backbone > 0 else (1.4e-3 if is_scratch else 3.0e-5)
        lr_hd = args.lr_heads if args.lr_heads > 0 else (1.4e-3 if is_scratch else 1.5e-4)
    weight_decay = args.weight_decay if args.weight_decay >= 0 else (2.0e-3 if is_scratch else 1.0e-4)
    edge_drop = args.edge_drop if args.edge_drop >= 0 else (0.12 if is_scratch else 0.06)
    ema_decay = 0.997 if is_scratch else 0.996

    t0 = time.monotonic()
    dev = D33._resolve_device(args.device, args.dry_run_cpu)
    rng = D33.seed_all(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"draft_v35_{args.track}"

    if args.v3_src_parent and str(args.v3_src_parent) not in sys.path:
        sys.path.insert(0, str(args.v3_src_parent))

    from v3_src.sch_models import SchLayoutGPS
    import v3_src.train_sch_layout as TSL
    TSL.SCH_NODE_FEAT_DIM = 52
    D33.EXPECTED_INPUTS = [
        ("node_feats", ["N", 52], 1),
        ("adj", [8, "N", "N"], 1),
        ("pin_side_feats", ["N", 12], 1),
    ]
    _compute_class_weights = TSL._compute_class_weights
    evaluate_layout = TSL.evaluate_layout
    pack_layout_batch = TSL.pack_layout_batch

    splits = _load_v4_draft_splits(Path(args.data_dir))
    k_tr, k_va, k_te = splits["kicad_train"], splits["kicad_val"], splits["kicad_test"]
    ad_tr, ad_va = splits["ad26_train"], splits["ad26_val"]
    jlc_tr, jlc_va = splits["jlc_train"], splits["jlc_val"]

    for it in k_tr:
        it["_cad_id"] = 0
    for it in ad_tr:
        it["_cad_id"] = 1
    for it in jlc_tr:
        it["_cad_id"] = 2

    train_pool: List[Dict[str, Any]] = []
    for it in k_tr + ad_tr:
        train_pool.append(it)
        if args.gold_bonus > 0 and bool(it.get("codex_sch_gold")):
            train_pool.append(it)
    for it in jlc_tr:
        for _ in range(max(1, args.jlc_upsample)):
            train_pool.append(it)
        if args.gold_bonus > 0 and bool(it.get("codex_sch_gold")):
            train_pool.append(it)

    assert len(train_pool) > 0, f"Empty Draft v3.5 train pool in {args.data_dir}"
    node_feat_dim = int(train_pool[0]["node_feats"].shape[1])
    assert node_feat_dim == 52, f"Expected V4 Draft v3.5 52-dim node_feats, got {node_feat_dim}"

    if args.dry_run_cpu:
        train_pool = train_pool[:32]
        k_va = (k_va or k_tr)[:8]
        k_te = (k_te or k_va)[:8]
        ad_va = (ad_va or ad_tr)[:8]
        jlc_va = (jlc_va or jlc_tr)[:8]
        epochs = 2
        warmup_epochs = 0

    model = SchLayoutGPS(node_feat_dim=52, pin_side_dim=12).to(dev)
    if not is_scratch:
        ck_p = Path(args.init_ckpt)
        assert ck_p.is_file(), f"Missing --init-ckpt for Track A FT: {ck_p}"
        raw_ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        sd_raw = raw_ck["model_state"] if isinstance(raw_ck, dict) and "model_state" in raw_ck else raw_ck
        if int(sd_raw["input_proj.weight"].shape[1]) == 56:
            sd_exp = expand_draft_v34_to_v35_ckpt(sd_raw, old_node_dim=44, new_node_dim=52, old_max_grids=8.0, new_max_grids=12.0)
            model.load_state_dict(sd_exp, strict=True)
            print(f"[INIT-FT] Expanded 44d->52d (+8/12 slot scale) from {ck_p.name} across all 6 matrices!", flush=True)
        else:
            model.load_state_dict(sd_raw, strict=True)
            print(f"[INIT-FT] Loaded native 52d ckpt {ck_p.name}", flush=True)

    axis_w, net_w = _compute_class_weights(train_pool, dev)
    ema = D33.ModelEMA(model, decay=ema_decay, warmup=is_scratch)
    peak_swa = PeakWindowSWA(max_k=5)

    # Track A FT gives higher LR to input_proj & heads so zero-init cols 44:52 & slot_fc* adapt smoothly
    head_lr_map = (
        {"input_proj": lr_hd, "block_": lr_hd, "flow_": lr_hd, "pin_": lr_hd, "net_": lr_hd, "slot_": lr_hd}
        if not is_scratch
        else None
    )
    pgs = build_clean_param_groups_v4(
        model.named_parameters(),
        lr=lr_bb,
        weight_decay=weight_decay,
        is_scratch=is_scratch,
        use_normuon=use_normuon,
        allow_fc1=False,  # O8: keep all raw-input-skip head *_fc1 on AdamW!
        head_lr_overrides=head_lr_map,
    )
    for pg in pgs:
        pg["base_lr"] = pg["lr"]
    opt = HybridNorMuonAdamW(pgs, lr=lr_bb, betas_adam=(0.9, 0.95), betas_muon=(0.95, 0.95))

    # O10: Theoretical smoothed-CE entropy floors + min_weight_ratio=0.45 (Scratch ONLY!)
    famo = (
        PriorSafeFAMO(
            prior_weights=[1.8, 2.1, 1.8, 1.6, 1.1],
            device=dev,
            xi_lr=0.025,
            gamma=0.01,
            min_losses=[0.0, 0.0, 0.24, 0.14, 0.12],
            min_weight_ratio=0.45,
        )
        if use_famo
        else None
    )
    w_fix = torch.tensor([1.8, 2.1, 1.8, 1.6, 1.1], dtype=torch.float32, device=dev)

    def _eval_split(m: nn.Module, items: List[Dict[str, Any]]) -> Dict[str, float]:
        if not items:
            return {"score_legacy": 0.0, "score_v35": 0.0, "pin_axis_2pin_acc": 0.0, "net_policy_macro_f1": 0.0, "block_pair_auc": 0.0, "flow_spearman_rho": 0.0}
        res = evaluate_layout(m, items, dev, batch_size=args.batch_size)
        res["score_legacy"] = D33.composite_score(res)
        res["score_v35"] = composite_score_v35(res)
        return res

    def _sel_3cad(kv: Dict[str, float], av: Dict[str, float], jv: Dict[str, float]) -> Tuple[float, float]:
        ws = [(0.50, kv, len(k_va)), (0.30, av, len(ad_va)), (0.20, jv, len(jlc_va))]
        tot_w = sum(w for w, _, n in ws if n > 0) or 1.0
        s35 = sum(w * d["score_v35"] for w, d, n in ws if n > 0) / tot_w
        s33 = sum(w * d["score_legacy"] for w, d, n in ws if n > 0) / tot_w
        return s35, s33

    print(
        f"=== {run_name} | dev={dev} pool={len(train_pool)} ep={epochs} normuon={use_normuon} famo={use_famo} "
        f"val=(K:{len(k_va)},AD:{len(ad_va)},JLC:{len(jlc_va)}) ===",
        flush=True,
    )

    best_sel = -1e9
    best_ep = 0
    best_src = "init"
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_snap: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    no_imp = 0

    def _lr_mult(frac: float) -> float:
        warm = float(warmup_epochs) / float(max(1, epochs))
        if warm > 0 and frac < warm:
            return 0.05 + 0.95 * (frac / warm)
        prog = min(1.0, max(0.0, (frac - warm) / max(1e-6, 1.0 - warm)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    for ep in range(1, epochs + 1):
        t_ep = time.monotonic()
        model.train()
        chunks = D33.iter_node_budget_chunks(train_pool, max_items=args.batch_size, max_nodes=args.max_batch_nodes, rng=rng)
        if args.dry_run_cpu:
            chunks = chunks[:2]
        ep_losses = []
        ep_parts: Dict[str, List[float]] = {k: [] for k in ("blk", "flow", "pin", "net", "slot", "slot_sp", "hsic")}

        for ch_i, chunk in enumerate(chunks):
            frac = ((ep - 1) + (ch_i / float(max(1, len(chunks))))) / float(max(1, epochs))
            mult = _lr_mult(frac)
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * mult

            cad_ids = [int(it.get("_cad_id", 0)) for it in chunk]
            batch = D33.pack_layout_batch_v33(chunk, dev, pack_layout_batch, include_targets=True)
            do_famo_probe = bool(famo is not None and ((ch_i + 1) % max(1, args.famo_every) == 0))

            # O2 FIX: Deterministic matched pre-step FAMO probe (`eval()` + `edge_drop=0.0`)!
            if do_famo_probe:
                model.eval()
                with torch.no_grad():
                    lv_pre, vm_pre, _, _ = compute_5head_losses_v35(
                        model, batch, cad_ids, axis_w, net_w, dev,
                        label_smoothing=args.label_smoothing, edge_drop=0.0,
                        w_acyclic=args.w_acyclic, w_net_margin=args.w_net_margin, w_hsic=0.0,
                    )
                    famo.record_probe_pre(lv_pre, vm_pre)
                model.train()

            opt.zero_grad(set_to_none=True)
            l_vec, v_mask, l_hsic, parts = compute_5head_losses_v35(
                model, batch, cad_ids, axis_w, net_w, dev,
                label_smoothing=args.label_smoothing, edge_drop=edge_drop,
                w_acyclic=args.w_acyclic, w_net_margin=args.w_net_margin, w_hsic=args.w_hsic,
            )
            if famo is not None:
                loss = 8.4 * famo.combine_losses(l_vec, v_mask, record_for_update=False) + l_hsic
            else:
                loss = (w_fix * l_vec).sum() + l_hsic

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            ema.update(model)

            # O2 FIX: Matched deterministic post-step FAMO probe (`eval()` + `edge_drop=0.0`)!
            if do_famo_probe:
                model.eval()
                with torch.no_grad():
                    lv_post, vm_post, _, _ = compute_5head_losses_v35(
                        model, batch, cad_ids, axis_w, net_w, dev,
                        label_smoothing=args.label_smoothing, edge_drop=0.0,
                        w_acyclic=args.w_acyclic, w_net_margin=args.w_net_margin, w_hsic=0.0,
                    )
                    famo.update(lv_post, vm_post)
                model.train()

            ep_losses.append(float(loss.item()))
            for k in ep_parts:
                ep_parts[k].append(parts[k])

        kv_r, av_r, jv_r = _eval_split(model, k_va), _eval_split(model, ad_va), _eval_split(model, jlc_va)
        kv_e, av_e, jv_e = _eval_split(ema.shadow, k_va), _eval_split(ema.shadow, ad_va), _eval_split(ema.shadow, jlc_va)
        s35_r, s33_r = _sel_3cad(kv_r, av_r, jv_r)
        s35_e, s33_e = _sel_3cad(kv_e, av_e, jv_e)

        if s35_e >= s35_r:
            ep_src, ep_s35, ep_s33, ep_snap, ep_sd = "ema", s35_e, s33_e, {"kicad_val": kv_e, "ad_val": av_e, "jlc_val": jv_e}, ema.cpu_state_dict()
        else:
            ep_src, ep_s35, ep_s33, ep_snap, ep_sd = "raw", s35_r, s33_r, {"kicad_val": kv_r, "ad_val": av_r, "jlc_val": jv_r}, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        peak_swa.maybe_add(ep_s35, ep, ep_sd)

        tag = ""
        if ep_s35 > best_sel:
            best_sel, best_ep, best_src, best_sd, best_snap = ep_s35, ep, ep_src, ep_sd, ep_snap
            no_imp = 0
            tag = f" *BEST({ep_src})*"
        else:
            no_imp += 1

        fw = [round(x, 3) for x in famo.current_weights()] if famo is not None else []
        history.append({
            "epoch": ep, "src": ep_src, "elapsed_s": round(time.monotonic() - t_ep, 1),
            "loss": round(float(np.mean(ep_losses)), 4),
            "parts": {k: round(float(np.mean(v)), 4) for k, v in ep_parts.items()},
            "famo_w": fw, "sel_v35": round(ep_s35, 6), "sel_legacy": round(ep_s33, 6),
        })
        print(
            f"  [{run_name} ep={ep:02d}/{epochs:02d}] ({time.monotonic()-t_ep:.1f}s) L={np.mean(ep_losses):.3f} sp={np.mean(ep_parts['slot_sp']):.3f} fw={fw} | "
            f"sel35({ep_src})={ep_s35:.4f} leg33={ep_s33:.4f} (K={ep_snap['kicad_val']['score_legacy']:.4f}, AD={ep_snap['ad_val']['score_legacy']:.4f}, JLC={ep_snap['jlc_val']['score_legacy']:.4f}){tag}",
            flush=True,
        )
        if not args.dry_run_cpu and ep >= args.early_stop_min_ep and no_imp >= args.early_stop_patience:
            print(f"  [{run_name}] Early stop at ep={ep} (best_ep={best_ep}, sel35={best_sel:.4f})", flush=True)
            break

    swa_evals: Dict[str, Any] = {}
    for k_swa in (3, 5):
        if len(peak_swa.entries) >= k_swa:
            avg_sd = peak_swa.average_state_dict(top_k=k_swa)
            if avg_sd is not None:
                sm = SchLayoutGPS(node_feat_dim=52, pin_side_dim=12).to(dev)
                sm.load_state_dict(avg_sd, strict=True)
                kv_s, av_s, jv_s = _eval_split(sm, k_va), _eval_split(sm, ad_va), _eval_split(sm, jlc_va)
                s35_s, s33_s = _sel_3cad(kv_s, av_s, jv_s)
                swa_evals[f"peak_swa_top{k_swa}"] = {"sel_v35": round(s35_s, 6), "sel_legacy": round(s33_s, 6)}
                if s35_s > best_sel:
                    best_sel, best_src, best_sd = s35_s, f"peak_swa_top{k_swa}", avg_sd
                    best_snap = {"kicad_val": kv_s, "ad_val": av_s, "jlc_val": jv_s}

    win_m = SchLayoutGPS(node_feat_dim=52, pin_side_dim=12).to(dev)
    win_m.load_state_dict(best_sd, strict=True)
    test_k = _eval_split(win_m, k_te)
    best_snap["kicad_test"] = test_k

    D33._atomic_torch_save(
        {
            "model_state": best_sd,
            "node_feat_dim": 52,
            "slot_max_grids": 12.0,
            "winner_source": best_src,
            "best_epoch": best_ep,
            "sel_v35": best_sel,
            "val_metrics": best_snap,
        },
        out_dir / "best.pt",
    )
    onnx_path = out_dir / "sch_layout_gps_v35.onnx"
    parity_samples = (k_va[:2] + k_te[:2] + ad_va[:2] + jlc_va[:2]) or train_pool[:4]
    ex = D33.export_and_verify_onnx(win_m.cpu(), parity_samples, onnx_path, n_parity=min(6, len(parity_samples)), run_bench=False, max_diff_tol=2e-3)

    report = {
        "name": run_name,
        "track": args.track,
        "node_feat_dim": 52,
        "slot_max_grids": 12.0,
        "winner_source": best_src,
        "best_epoch": best_ep,
        "sel_v35": round(best_sel, 6),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "peak_swa_entries": peak_swa.summary(),
        "peak_swa_evals": swa_evals,
        "final_splits": best_snap,
        "history": history,
        "export": ex,
    }
    D33.dump_json(out_dir / "metrics.json", report)
    print(
        f"[{run_name} DONE in {report['elapsed_sec']}s] winner={best_src} k_test={test_k['score_legacy']:.4f} "
        f"ad={best_snap['ad_val']['score_legacy']:.4f} jlc={best_snap['jlc_val']['score_legacy']:.4f} "
        f"ONNX={ex['size_mb']}MB ops={ex['num_ops']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
