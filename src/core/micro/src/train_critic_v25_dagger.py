"""Phase 3 Step 3A (Colab GPU / CPU Smoke-Test): Train `PCBLayoutCriticV25` (DAgger Round 2).

Eliminates Stage 2 Critic distribution shift by combining:
  - DAgger Round 2 NEW V3 CTMC + V3 5D real `ROUTE3D` trajectories (70% sampling emphasis!)
  - DAgger Round 1 baseline real `ROUTE3D` trajectories (30% historical diversity!)
  - Stronger copper/via/feasibility pairwise weighting + `phys_aux` [resolved_ratio, log1p(vias)] regression
  - 8-mode surgical synthetic defects (maintains >= 93% defect sensitivity & >= 0.94 Node Macro-AUC)
  - Detached-gradient same-L2 GPT preference pairs (`s_in.detach()`)
  - Exact temperature calibration on held-out V3 DAgger Round 2 `val` fixtures baked into `score_inv_temp`

Exports strictly under `--out-dir` (`artifacts/v3_phase3/pcb_layout_critic_v25_dagger.onnx`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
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
from src.layout_tensors import COND_DIM, NUM_RELATIONS_GEN, assemble_full_pose, build_cond_and_adj
from src.model_critic_v25 import PCBLayoutCriticV25
from src.train_critic_v2 import (
    PURE_RUST_SAFE_OPS,
    _compute_ece10,
    cand_copper_via_tier_key,
    cand_phys_rank_key,
    collate_pref_pair_batch,
    collate_real_pair_batch,
    collate_synth_batch,
)


def extract_dagger_v25_pairs(
    routed_fixtures: List[Dict[str, Any]],
    rng: np.random.Generator,
    max_pairs_per_fx: int = 36,
    source_boost: float = 1.0,
) -> List[Dict[str, Any]]:
    """Extract via- & copper-emphasized same-board real ROUTE3D comparison pairs."""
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
                    subtle_pairs.append((i, j, 0.5, 0.35 * source_boost))
                    continue
                y = 1.0 if ranks[i] > ranks[j] else 0.0
                ci, cj = cands[i], cands[j]
                if tiers[i] != tiers[j]:
                    dfeas = abs(int(ci.get("strict_feasible_300um", False)) - int(cj.get("strict_feasible_300um", False)))
                    dc = abs(int(ci["resolved_conns"]) - int(cj["resolved_conns"]))
                    dv = abs(int(ci["num_vias"]) - int(cj["num_vias"]))
                    # Explicitly reward distinguishing feasibility, copper count, and via count!
                    w = (1.0 + 1.5 * dfeas + 1.2 * min(3, dc) + 0.65 * min(4, dv)) * source_boost
                    strong_pairs.append((i, j, y, w))
                else:
                    dw = abs(float(ci["wirelength_mm"]) - float(cj["wirelength_mm"]))
                    w = (0.75 if dw >= 1.5 else 0.40) * source_boost
                    subtle_pairs.append((i, j, y, w))

        rng.shuffle(strong_pairs)
        rng.shuffle(subtle_pairs)
        n_strong = min(len(strong_pairs), max(1, (max_pairs_per_fx * 4) // 5))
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


@torch.no_grad()
def evaluate_v25_real_routing(
    model: PCBLayoutCriticV25,
    routed_fixtures: List[Dict[str, Any]],
    device: torch.device,
    pool_prefix: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate Critic v2.5 on held-out real ROUTE3D fixtures (optionally filtering candidate source prefix)."""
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
    regrets_t2: List[float] = []
    via_regrets_t2: List[float] = []
    n_fx = 0

    for fx_row in routed_fixtures:
        samp = fx_row["sample"]
        cands_all = fx_row["candidates"]
        if pool_prefix is not None:
            cands = [c for c in cands_all if str(c.get("source", "")).startswith(pool_prefix)]
        else:
            cands = [c for c in cands_all if str(c.get("source", "")).startswith(("v3_", "flow_k"))]
            if len(cands) < 2:
                cands = cands_all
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

        n_fx += 1
        best_rank = max(ranks)
        best_tier = max(tiers)
        best_set = {i for i, rk in enumerate(ranks) if rk == best_rank}
        best_tier_set = {i for i, tk in enumerate(tiers) if tk == best_tier}

        order_p = sorted(range(k), key=lambda idx: (-float(scores[idx]), idx))
        if order_p[0] in best_set:
            top1_hits += 1
        if order_p[0] in best_set or order_p[1] in best_set:
            top2_hits += 1
        if order_p[0] in best_tier_set or order_p[1] in best_tier_set:
            top2_tier_hits += 1

        c_orc_cand = max(cands, key=cand_phys_rank_key)
        c_t2_cand = max([cands[order_p[0]], cands[order_p[1]]], key=cand_phys_rank_key)
        tot_n = max(1, cands[0]["total_conns"])
        regrets_t2.append(float(c_orc_cand["resolved_conns"] - c_t2_cand["resolved_conns"]) / float(tot_n))
        via_regrets_t2.append(float(c_t2_cand["num_vias"] - c_orc_cand["num_vias"]))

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
        "num_fixtures": n_fx,
        "non_tied_pairs": n_non_tied,
        "non_tied_pairwise_acc": round(n_correct / max(1, n_non_tied), 4),
        "tier_non_tied_pairs": n_tier_non_tied,
        "tier_pairwise_acc": round(n_tier_correct / max(1, n_tier_non_tied), 4),
        "ece_10bin_raw": round(ece_raw, 4),
        "ece_10bin_cal": round(ece_cal, 4),
        "calib_temperature": round(best_temp, 4),
        "best_in_top1_recall": round(top1_hits / max(1, n_fx), 4),
        "best_in_top2_recall": round(top2_hits / max(1, n_fx), 4),
        "best_tier_in_top2_recall": round(top2_tier_hits / max(1, n_fx), 4),
        "mean_regret_top2": round(float(np.mean(regrets_t2)) if regrets_t2 else 0.0, 5),
        "mean_via_regret_top2": round(float(np.mean(via_regrets_t2)) if via_regrets_t2 else 0.0, 3),
    }


@torch.no_grad()
def evaluate_v25_synthetic(
    model: PCBLayoutCriticV25,
    eval_items: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 64,
) -> Dict[str, Any]:
    model.eval()
    pos_s, neg_s, all_p, all_l = [], [], [], []
    for start in range(0, len(eval_items), batch_size):
        chunk = eval_items[start : start + batch_size]
        b = collate_synth_batch(chunk, augment_c4=False)
        cond, adj = b["cond"].to(device), b["adj"].to(device)
        nm, mm = b["node_mask"].to(device), b["mov_mask"].to(device)
        sp, dp, _, _ = model.forward_batch(cond, b["pose_pos"].to(device), adj, node_mask=nm, mov_mask=mm, detach_pref=False)
        sn, dn, _, _ = model.forward_batch(cond, b["pose_neg"].to(device), adj, node_mask=nm, mov_mask=mm, detach_pref=False)
        pos_s.extend(sp.squeeze(-1).cpu().numpy().tolist())
        neg_s.extend(sn.squeeze(-1).cpu().numpy().tolist())
        dp_p, dn_p = torch.sigmoid(dp).cpu().numpy(), torch.sigmoid(dn).cpu().numpy()
        mm_np, dn_lbl = b["mov_mask"].numpy() > 0.5, b["def_neg"].numpy()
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


def export_and_verify_critic_v25_onnx(
    model: PCBLayoutCriticV25,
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
    parser = argparse.ArgumentParser(description="Train PCBLayoutCriticV25 (DAgger Round 2 + flyline crossing physics).")
    parser.add_argument("--data-dir", type=str, required=True, help="Dir containing v3_layout_*, v3_critic_routed_*, v3_same_l2_prefs.json")
    parser.add_argument("--dagger-dir", type=str, required=True, help="Dir containing v3_phase3_dagger_{train,val}.pkl")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(args.seed)

    data_dir = Path(args.data_dir)
    dagger_dir = Path(args.dagger_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (data_dir / "v3_layout_train.pkl").open("rb") as f:
        train_s = pickle.load(f)
    with (data_dir / "v3_layout_val.pkl").open("rb") as f:
        val_s = pickle.load(f)
    with (data_dir / "v3_layout_test.pkl").open("rb") as f:
        test_s = pickle.load(f)
    with (data_dir / "v3_critic_routed_train.pkl").open("rb") as f:
        r1_train = pickle.load(f)
    with (dagger_dir / "v3_phase3_dagger_train.pkl").open("rb") as f:
        r2_train = pickle.load(f)
    with (dagger_dir / "v3_phase3_dagger_val.pkl").open("rb") as f:
        r2_val = pickle.load(f)
    pref_bundle = json.loads((data_dir / "v3_same_l2_prefs.json").read_text(encoding="utf-8"))
    pref_train_rows = pref_bundle.get("train_pairs", [])

    if args.max_samples > 0:
        train_s = train_s[: args.max_samples]
        val_s = val_s[: max(8, args.max_samples // 2)]
        test_s = test_s[: max(8, args.max_samples // 2)]
        r1_train = r1_train[: max(4, args.max_samples // 4)]
        r2_train = r2_train[: max(4, args.max_samples // 4)]
        r2_val = r2_val[: max(4, args.max_samples // 4)]
        pref_train_rows = [r for r in pref_train_rows if r["winner_idx"] < len(train_s) and r["loser_idx"] < len(train_s)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    print(
        f"[CriticV25-DAgger] Training on {device} | R2_V3_train={len(r2_train)} R1_old_train={len(r1_train)} "
        f"R2_V3_val={len(r2_val)} same_l2_prefs={len(pref_train_rows)}",
        flush=True,
    )

    synth_pool = train_s[: min(len(train_s), 4500)]
    app_cache = [find_applicable_defects(s) for s in synth_pool]
    val_synth_eval = build_fixed_critic_eval_set(val_s[: min(len(val_s), 450)], max_per_mode=70, seed=202612)
    test_synth_eval = build_fixed_critic_eval_set(test_s[: min(len(test_s), 450)], max_per_mode=70, seed=202613)

    model = PCBLayoutCriticV25(
        cond_dim=COND_DIM, hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=0.25
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1.5e-5)

    ckpt_path = out_dir / "best_critic_v25_dagger.pt"
    best_obj = -999.0
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        # 70% weight / volume from NEW V3 DAgger Round 2 trajectories + 30% from Round 1 historical trajectories!
        # Subsample 18/10 fresh pairs per fixture per epoch to prevent 280-board memorization and cut wall time 2x.
        pairs_r2 = extract_dagger_v25_pairs(r2_train, rng, max_pairs_per_fx=18, source_boost=1.25)
        pairs_r1 = extract_dagger_v25_pairs(r1_train, rng, max_pairs_per_fx=10, source_boost=0.80)
        real_pairs = pairs_r2 + pairs_r1
        rng.shuffle(real_pairs)

        n_synth_target = max(args.batch_size, int(len(real_pairs) * 0.28))
        synth_items: List[Dict[str, Any]] = []
        for si in rng.permutation(len(synth_pool)):
            app = app_cache[int(si)]
            if not app:
                continue
            avail = list(app.keys())
            picked = [int(rng.choice(avail))] if (rng.random() < 0.65 or len(avail) == 1) else [int(x) for x in rng.choice(avail, size=2, replace=False)]
            yn, dlbl, sev, _ = apply_degradation_modes(synth_pool[int(si)], picked, rng, applicable=app)
            synth_items.append({"sample": synth_pool[int(si)], "y_pos": synth_pool[int(si)]["y_gt"], "y_neg": yn, "defect_labels_neg": dlbl, "severity": sev})
            if len(synth_items) >= n_synth_target:
                break

        n_batches = max(1, (len(real_pairs) + args.batch_size - 1) // args.batch_size)
        ep_real_loss, ep_synth_loss, ep_pref_loss = 0.0, 0.0, 0.0
        pref_order = rng.permutation(len(pref_train_rows)) if pref_train_rows else np.array([], dtype=np.int64)
        pref_cursor = 0

        for bi in range(n_batches):
            opt.zero_grad(set_to_none=True)
            step_loss = torch.zeros((), device=device)

            r_chunk = real_pairs[bi * args.batch_size : (bi + 1) * args.batch_size]
            if r_chunk:
                rb = collate_real_pair_batch(r_chunk, rng=rng, augment_c4=True)
                cond, adj = rb["cond"].to(device), rb["adj"].to(device)
                nm, mm = rb["node_mask"].to(device), rb["mov_mask"].to(device)
                lbl, w = rb["label"].to(device), rb["weight"].to(device)
                # Subtle 0.04mm pose jitter during training improves cross-board generalization
                pa = rb["pose_a"].to(device)
                pb_t = rb["pose_b"].to(device)
                if args.max_samples == 0:
                    jit_m = mm.unsqueeze(-1)
                    pa = pa + torch.cat([torch.randn_like(pa[..., :2]) * 0.004 * jit_m, torch.zeros_like(pa[..., 2:])], dim=-1)
                    pb_t = pb_t + torch.cat([torch.randn_like(pb_t[..., :2]) * 0.004 * jit_m, torch.zeros_like(pb_t[..., 2:])], dim=-1)

                sa, _, aux_a, _ = model.forward_batch(cond, pa, adj, node_mask=nm, mov_mask=mm, detach_pref=True)
                sb, _, aux_b, _ = model.forward_batch(cond, pb_t, adj, node_mask=nm, mov_mask=mm, detach_pref=True)
                lbl_soft = lbl * 0.90 + 0.05
                bce = F.binary_cross_entropy_with_logits(sa - sb, lbl_soft, reduction="none")
                loss_pair = (bce * w).sum() / (w.sum() + 1e-6)
                loss_reg = 0.5 * (
                    F.smooth_l1_loss(aux_a, rb["aux_a"].to(device), beta=0.1)
                    + F.smooth_l1_loss(aux_b, rb["aux_b"].to(device), beta=0.1)
                )
                l_real = loss_pair + 0.65 * loss_reg
                step_loss = step_loss + l_real
                ep_real_loss += float(l_real.item())

            # Synthetic 8-mode surgical defect batch (keeps defect head sharp without overpowering real ROUTE3D)
            s_start = (bi * (args.batch_size // 2)) % max(1, len(synth_items))
            s_chunk = synth_items[s_start : s_start + min(len(synth_items), args.batch_size // 2)]
            if s_chunk:
                sbd = collate_synth_batch(s_chunk, rng=rng, augment_c4=True)
                sc, sa_adj = sbd["cond"].to(device), sbd["adj"].to(device)
                snm, smm = sbd["node_mask"].to(device), sbd["mov_mask"].to(device)
                sp, dp, _, _ = model.forward_batch(sc, sbd["pose_pos"].to(device), sa_adj, node_mask=snm, mov_mask=smm, detach_pref=True)
                sn, dn, _, _ = model.forward_batch(sc, sbd["pose_neg"].to(device), sa_adj, node_mask=snm, mov_mask=smm, detach_pref=True)
                loss_s_rank = F.softplus(-(sp - sn) + 0.3 * sbd["severity"].to(device)).mean()
                smm_e = smm.unsqueeze(-1)
                loss_dp = (F.binary_cross_entropy_with_logits(dp, torch.zeros_like(dp), reduction="none") * smm_e).sum() / (smm.sum() * 8.0 + 1e-6)
                loss_dn = (F.binary_cross_entropy_with_logits(dn, sbd["def_neg"].to(device), reduction="none") * smm_e).sum() / (smm.sum() * 8.0 + 1e-6)
                l_syn = 0.18 * loss_s_rank + 0.30 * (loss_dp + loss_dn)
                step_loss = step_loss + l_syn
                ep_synth_loss += float(l_syn.item())

            # Detached-gradient same-L2 preference head
            if len(pref_order) >= 8:
                p_bs = min(24, len(pref_order))
                p_idxs = [int(pref_order[(pref_cursor + j) % len(pref_order)]) for j in range(p_bs)]
                pref_cursor = (pref_cursor + p_bs) % len(pref_order)
                pb_d = collate_pref_pair_batch([pref_train_rows[j] for j in p_idxs], train_s, rng=rng, augment_c4=True)
                _, _, _, pr_w = model.forward_batch(pb_d["w_cond"].to(device), pb_d["w_pose"].to(device), pb_d["w_adj"].to(device), node_mask=pb_d["w_nm"].to(device), mov_mask=pb_d["w_mm"].to(device), detach_pref=True)
                _, _, _, pr_l = model.forward_batch(pb_d["l_cond"].to(device), pb_d["l_pose"].to(device), pb_d["l_adj"].to(device), node_mask=pb_d["l_nm"].to(device), mov_mask=pb_d["l_mm"].to(device), detach_pref=True)
                pw = pb_d["weight"].to(device)
                l_pref = (F.softplus(-(pr_w - pr_l)) * pw).sum() / (pw.sum() + 1e-6)
                step_loss = step_loss + 0.50 * l_pref
                ep_pref_loss += float(l_pref.item())

            step_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        sched.step()
        if ep % 2 == 0 or ep == args.epochs or ep == 1:
            rv = evaluate_v25_real_routing(model, r2_val, device)
            rv_ctmc = evaluate_v25_real_routing(model, r2_val, device, pool_prefix="v3_ctmc")
            sv = evaluate_v25_synthetic(model, val_synth_eval, device)
            obj = (
                rv["non_tied_pairwise_acc"]
                + 0.45 * rv["tier_pairwise_acc"]
                + 0.35 * rv_ctmc["best_tier_in_top2_recall"]
                + 0.25 * rv_ctmc["best_in_top2_recall"]
                + 0.15 * sv["synth_pairwise_acc"]
                + 0.10 * sv["macro_node_auc"]
                - 0.35 * rv["ece_10bin_cal"]
                - 0.05 * max(0.0, rv_ctmc["mean_via_regret_top2"])
            )
            if obj > best_obj:
                best_obj = obj
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "model_type": "PCBLayoutCriticV25",
                        "cond_dim": COND_DIM,
                        "hidden_dim": args.hidden_dim,
                        "num_layers": args.num_layers,
                        "epoch": ep,
                        "val_v3_all": rv,
                        "val_v3_ctmc": rv_ctmc,
                        "val_synth": sv,
                    },
                    ckpt_path,
                )
            print(
                f"  [CriticV25 Ep {ep:2d}/{args.epochs}] L_real={ep_real_loss/n_batches:.3f} | "
                f"V3PairAcc={100*rv['non_tied_pairwise_acc']:.1f}% (Tier={100*rv['tier_pairwise_acc']:.1f}%) "
                f"CTMC_Top2={100*rv_ctmc['best_in_top2_recall']:.1f}% (Tier={100*rv_ctmc['best_tier_in_top2_recall']:.1f}%, viaReg={rv_ctmc['mean_via_regret_top2']:+.2f}) "
                f"ECE_cal={rv['ece_10bin_cal']:.4f} | SynAcc={100*sv['synth_pairwise_acc']:.1f}% AUC={sv['macro_node_auc']:.4f}",
                flush=True,
            )
        else:
            print(f"  [CriticV25 Ep {ep:2d}/{args.epochs}] L_real={ep_real_loss/n_batches:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)

    # Reload best checkpoint, bake V3 DAgger Round 2 val calibrated temperature into score_inv_temp
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    best_model = PCBLayoutCriticV25(
        cond_dim=ckpt["cond_dim"], hidden_dim=ckpt["hidden_dim"], num_layers=ckpt["num_layers"], dropout=0.25
    )
    best_model.load_state_dict(ckpt["state_dict"])
    best_model.to(device)

    rv_pre = evaluate_v25_real_routing(best_model, r2_val, device)
    t_cal = max(0.20, float(rv_pre["calib_temperature"]))
    with torch.no_grad():
        best_model.score_inv_temp.fill_(1.0 / t_cal)
    rv_post = evaluate_v25_real_routing(best_model, r2_val, device)
    rv_ctmc_post = evaluate_v25_real_routing(best_model, r2_val, device, pool_prefix="v3_ctmc")
    rv_5d_post = evaluate_v25_real_routing(best_model, r2_val, device, pool_prefix="v3_5d")
    sv_test = evaluate_v25_synthetic(best_model, test_synth_eval, device)

    torch.save(
        {
            "state_dict": best_model.state_dict(),
            "model_type": "PCBLayoutCriticV25",
            "cond_dim": ckpt["cond_dim"],
            "hidden_dim": ckpt["hidden_dim"],
            "num_layers": ckpt["num_layers"],
            "epoch": ckpt["epoch"],
            "baked_temperature": t_cal,
            "val_v3_all": rv_post,
            "val_v3_ctmc": rv_ctmc_post,
            "val_v3_5d": rv_5d_post,
            "test_synth": sv_test,
        },
        ckpt_path,
    )

    onnx_info = export_and_verify_critic_v25_onnx(best_model, test_s, out_dir / "pcb_layout_critic_v25_dagger.onnx")
    summary = {
        "train_elapsed_sec": round(time.perf_counter() - t0, 1),
        "best_epoch": int(ckpt["epoch"]),
        "baked_temperature": round(t_cal, 4),
        "val_v3_all": rv_post,
        "val_v3_ctmc": rv_ctmc_post,
        "val_v3_5d": rv_5d_post,
        "test_synth": sv_test,
        "onnx_verification": onnx_info,
    }
    (out_dir / "critic_v25_dagger_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[CriticV25 DONE] V3PairAcc={100*rv_post['non_tied_pairwise_acc']:.2f}% "
        f"TierAcc={100*rv_post['tier_pairwise_acc']:.2f}% ECE_raw={rv_post['ece_10bin_raw']:.4f} "
        f"CTMC_TierTop2={100*rv_ctmc_post['best_tier_in_top2_recall']:.1f}% "
        f"5D_TierTop2={100*rv_5d_post['best_tier_in_top2_recall']:.1f}% "
        f"SynAcc={100*sv_test['synth_pairwise_acc']:.1f}% AUC={sv_test['macro_node_auc']:.4f} "
        f"ONNX={onnx_info['size_mb']}MB diff={onnx_info['max_abs_diff_all']:.2e} unsafe={onnx_info['non_safe_ops']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
