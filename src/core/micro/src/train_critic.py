"""Stage C-Train (GPU): Train `PCBLayoutCritic` and export `artifacts/pcb_layout_critic.onnx`.

Enforces the GPU Courtesy Rule before allocating CUDA memory:
1. Checks `nvidia-smi --query-gpu=memory.used` < 3000 MiB
2. Checks no active `python` process running `train_and_export_v2` / `v2_1`
3. Optionally refreshes GNN priors if `subcircuit_gps_v2_1.onnx` appeared.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import subprocess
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
from sklearn.metrics import roc_auc_score

from .common import (
    ARTIFACTS_DIR,
    CHECKPOINTS_DIR,
    DATA_DIR,
    DEFECT_CLASSES,
    load_gnn_lab_module,
    resolve_v2_onnx_path,
    update_status,
)
from .critic_dataset import (
    apply_degradation_modes,
    build_fixed_critic_eval_set,
    find_applicable_defects,
)
from .layout_tensors import (
    COND_DIM,
    NUM_RELATIONS_GEN,
    apply_d4_sample,
    assemble_full_pose,
    build_cond_and_adj,
    compute_gnn_priors_for_samples,
)
from .model_critic import PCBLayoutCritic


def check_gpu_available_for_training(poll_sec: int = 30) -> torch.device:
    """Block politely until RTX 5060 Ti VRAM < 3000 MiB and Sister Kitty #1 is not training."""
    if not torch.cuda.is_available():
        return torch.device("cpu")

    clear_streak = 0
    while True:
        vram_used = 99999
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip()
            vram_used = int(out.splitlines()[0].strip())
        except Exception:
            vram_used = 0

        busy_v2 = False
        try:
            ps_out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Select-Object -ExpandProperty CommandLine",
                ],
                text=True,
                timeout=8,
            )
            for raw_line in ps_out.splitlines():
                low = raw_line.lower()
                if "train_flow" in low or "train_critic" in low:
                    continue
                if (
                    "train_and_export_v2" in low
                    or "train_sch_layout" in low
                    or ("v2_1" in low and "collect_targeted" not in low)
                ):
                    busy_v2 = True
                    break
        except Exception:
            busy_v2 = False

        if vram_used < 3000 and not busy_v2:
            clear_streak += 1
            if clear_streak >= 2:
                print(f"[GPU Guard OK] VRAM used={vram_used} MiB (<3000), no competing v2/v2.1 training process.", flush=True)
                return torch.device("cuda")
            print(f"[GPU Guard VERIFY] VRAM={vram_used} MiB clear (streak {clear_streak}/2); waiting 15s...", flush=True)
            time.sleep(15)
            continue

        clear_streak = 0
        print(f"[GPU Guard WAIT] VRAM={vram_used} MiB, busy_v2={busy_v2}; sleeping {poll_sec}s...", flush=True)
        update_status("Waiting_GPU_courtesy", extra={"gpu_wait_vram_mib": vram_used, "gpu_wait_busy_v2": busy_v2})
        time.sleep(poll_sec)


def maybe_refresh_priors(samples_by_split: Dict[str, List[Dict[str, Any]]]) -> Optional[str]:
    """If subcircuit_gps_v2_1.onnx became available after Stage B, refresh gnn_priors in ~20s."""
    onnx_path = resolve_v2_onnx_path()
    stats_p = DATA_DIR / "layout_dataset_stats.json"
    if onnx_path is None or not stats_p.exists():
        return str(onnx_path) if onnx_path else None
    stats = json.loads(stats_p.read_text(encoding="utf-8"))
    prev = stats.get("onnx_prior_source")
    cur_mtime = float(onnx_path.stat().st_mtime)
    ref_mtime = float(stats.get("onnx_prior_mtime", stats_p.stat().st_mtime))
    if prev and Path(prev).name == onnx_path.name and cur_mtime <= ref_mtime + 2.0:
        return str(onnx_path)

    print(f"[Prior Refresh] Detected upgraded ONNX {onnx_path.name} (was {prev}); refreshing cached priors...", flush=True)
    for sp_name, samps in samples_by_split.items():
        gps_p = DATA_DIR / f"layout_gps_inputs_{sp_name}.pkl"
        if not gps_p.exists():
            continue
        with gps_p.open("rb") as f:
            gps_rows = pickle.load(f)
        for row, s in zip(gps_rows, samps):
            s["gps_cache"] = row["gps_cache"]
        compute_gnn_priors_for_samples(samps, onnx_path)
        for s in samps:
            s.pop("gps_cache", None)
        with (DATA_DIR / f"layout_{sp_name}.pkl").open("wb") as f:
            pickle.dump(samps, f, protocol=pickle.HIGHEST_PROTOCOL)
    stats["onnx_prior_source"] = str(onnx_path)
    stats["onnx_prior_mtime"] = round(cur_mtime, 1)
    stats_p.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(onnx_path)


def collate_critic_pair_batch(
    items: List[Dict[str, Any]],
    rng: Optional[np.random.Generator] = None,
    augment_d4: bool = False,
    allow_mirror: bool = False,
) -> Dict[str, torch.Tensor]:
    """Collate list of (sample, y_pos, y_neg, defect_labels_neg, severity) into padded GPU tensors."""
    bsz = len(items)
    n_max = max(it["sample"]["n_total"] for it in items)

    cond_b = np.zeros((bsz, n_max, COND_DIM), dtype=np.float32)
    adj_b = np.zeros((bsz, NUM_RELATIONS_GEN, n_max, n_max), dtype=np.float32)
    pose_pos_b = np.zeros((bsz, n_max, 5), dtype=np.float32)
    pose_neg_b = np.zeros((bsz, n_max, 5), dtype=np.float32)
    node_mask_b = np.zeros((bsz, n_max), dtype=np.float32)
    mov_mask_b = np.zeros((bsz, n_max), dtype=np.float32)
    def_neg_b = np.zeros((bsz, n_max, 8), dtype=np.float32)
    sev_b = np.zeros((bsz, 1), dtype=np.float32)

    for b, it in enumerate(items):
        s = it["sample"]
        y_pos = it["y_pos"]
        y_neg = it["y_neg"]
        if augment_d4 and rng is not None:
            sym = int(rng.integers(8 if allow_mirror else 4))
            if sym != 0:
                s_aug = apply_d4_sample(s, sym, allow_mirror=allow_mirror)
                # Transform y_pos and y_neg consistently via apply_d4_sample
                s_tmp = dict(s)
                s_tmp["y_gt"] = y_pos
                y_pos = apply_d4_sample(s_tmp, sym, allow_mirror=allow_mirror)["y_gt"]
                s_tmp["y_gt"] = y_neg
                y_neg = apply_d4_sample(s_tmp, sym, allow_mirror=allow_mirror)["y_gt"]
                s = s_aug

        nt = s["n_total"]
        np_mov = s["n_mov"]
        cond, adj = build_cond_and_adj(s)
        cond_b[b, :nt] = cond
        adj_b[b, :, :nt, :nt] = adj
        pose_pos_b[b, :nt] = assemble_full_pose(s, y_pos)
        pose_neg_b[b, :nt] = assemble_full_pose(s, y_neg)
        node_mask_b[b, :nt] = 1.0
        mov_mask_b[b, 1 : 1 + np_mov] = 1.0
        def_neg_b[b, 1 : 1 + np_mov] = it["defect_labels_neg"]
        sev_b[b, 0] = float(it["severity"])

    return {
        "cond": torch.from_numpy(cond_b),
        "adj": torch.from_numpy(adj_b),
        "pose_pos": torch.from_numpy(pose_pos_b),
        "pose_neg": torch.from_numpy(pose_neg_b),
        "node_mask": torch.from_numpy(node_mask_b),
        "mov_mask": torch.from_numpy(mov_mask_b),
        "def_neg": torch.from_numpy(def_neg_b),
        "severity": torch.from_numpy(sev_b),
    }


def sample_training_pairs(
    train_samples: List[Dict[str, Any]],
    applicable_cache: List[Dict[int, List[Any]]],
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    """Sample balanced single-defect & multi-defect hard negatives for one epoch."""
    # Inverse-frequency weights so rare defect classes (diff_symmetry_broken, rc_t_stub) get balanced training
    mode_freq = np.zeros(8, dtype=np.float64)
    for app in applicable_cache:
        for m in app:
            mode_freq[m] += 1.0
    mode_inv_w = 1.0 / np.sqrt(np.maximum(mode_freq, 1.0))

    items: List[Dict[str, Any]] = []
    order = rng.permutation(len(train_samples))
    for idx in order:
        s = train_samples[int(idx)]
        app = applicable_cache[int(idx)]
        if not app:
            continue
        avail = list(app.keys())
        probs = np.array([mode_inv_w[m] for m in avail], dtype=np.float64)
        probs /= probs.sum()

        # 62% single surgical defect, 38% multi-defect (2..3 combined)
        if rng.random() < 0.62 or len(avail) == 1:
            picked = [int(rng.choice(avail, p=probs))]
        else:
            k = int(rng.integers(2, min(3, len(avail)) + 1))
            picked = [int(x) for x in rng.choice(avail, size=k, replace=False, p=probs)]

        y_neg, d_lbl, sev, _ = apply_degradation_modes(s, picked, rng, applicable=app)
        items.append(
            {
                "sample": s,
                "y_pos": s["y_gt"],
                "y_neg": y_neg,
                "defect_labels_neg": d_lbl,
                "severity": sev,
            }
        )
    return items


@torch.no_grad()
def evaluate_critic(
    model: PCBLayoutCritic,
    eval_items: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 64,
) -> Dict[str, Any]:
    model.eval()
    pos_scores: List[float] = []
    neg_scores: List[float] = []
    mode_correct: Dict[str, int] = defaultdict(int)
    mode_total: Dict[str, int] = defaultdict(int)

    all_node_probs: List[np.ndarray] = []
    all_node_labels: List[np.ndarray] = []

    for start in range(0, len(eval_items), batch_size):
        chunk = eval_items[start : start + batch_size]
        batch = collate_critic_pair_batch(chunk, augment_d4=False)
        cond = batch["cond"].to(device)
        adj = batch["adj"].to(device)
        nm = batch["node_mask"].to(device)
        mm = batch["mov_mask"].to(device)

        sp, dp = model.forward_batch(cond, batch["pose_pos"].to(device), adj, node_mask=nm, mov_mask=mm)
        sn, dn = model.forward_batch(cond, batch["pose_neg"].to(device), adj, node_mask=nm, mov_mask=mm)

        sp_np = sp.squeeze(-1).cpu().numpy()
        sn_np = sn.squeeze(-1).cpu().numpy()
        dp_prob = torch.sigmoid(dp).cpu().numpy()
        dn_prob = torch.sigmoid(dn).cpu().numpy()
        mm_np = batch["mov_mask"].numpy() > 0.5
        def_neg_np = batch["def_neg"].numpy()

        for b_i, it in enumerate(chunk):
            pos_scores.append(float(sp_np[b_i]))
            neg_scores.append(float(sn_np[b_i]))
            ok = sp_np[b_i] > sn_np[b_i]
            mname = it["eval_mode"]
            mode_total[mname] += 1
            if ok:
                mode_correct[mname] += 1

            m_idx = mm_np[b_i]
            all_node_probs.append(dp_prob[b_i][m_idx])
            all_node_labels.append(np.zeros_like(def_neg_np[b_i][m_idx]))
            all_node_probs.append(dn_prob[b_i][m_idx])
            all_node_labels.append(def_neg_np[b_i][m_idx])

    probs_cat = np.concatenate(all_node_probs, axis=0)
    labels_cat = np.concatenate(all_node_labels, axis=0)

    per_class_auc: Dict[str, float] = {}
    aucs: List[float] = []
    for c_idx, cname in enumerate(DEFECT_CLASSES):
        y_c = labels_cat[:, c_idx]
        if np.sum(y_c > 0.5) >= 5 and np.sum(y_c < 0.5) >= 5:
            auc = float(roc_auc_score(y_c, probs_cat[:, c_idx]))
            per_class_auc[cname] = round(auc, 4)
            aucs.append(auc)
        else:
            per_class_auc[cname] = 0.0

    macro_auc = float(np.mean(aucs)) if aucs else 0.0
    pairwise_acc = float(np.mean(np.array(pos_scores) > np.array(neg_scores)))
    per_mode_acc = {
        k: round(mode_correct[k] / max(1, mode_total[k]), 4) for k in sorted(mode_total.keys())
    }
    return {
        "pairwise_acc": round(pairwise_acc, 4),
        "macro_node_auc": round(macro_auc, 4),
        "per_mode_pairwise_acc": per_mode_acc,
        "per_class_node_auc": per_class_auc,
        "mean_pos_score": round(float(np.mean(pos_scores)), 3),
        "mean_neg_score": round(float(np.mean(neg_scores)), 3),
    }


def export_and_verify_critic_onnx(
    model: PCBLayoutCritic,
    test_samples: List[Dict[str, Any]],
    onnx_path: Path,
) -> Dict[str, Any]:
    vc = load_gnn_lab_module("v2_contract_check")
    safe_ops = vc.PURE_RUST_SAFE_OPS

    model_cpu = model.to("cpu").eval()
    s0 = test_samples[0]
    cond0, adj0 = build_cond_and_adj(s0)
    pose0 = assemble_full_pose(s0, s0["y_gt"])

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = onnx_path.with_suffix(".onnx.tmp")
    torch.onnx.export(
        model_cpu,
        (torch.from_numpy(cond0), torch.from_numpy(pose0), torch.from_numpy(adj0)),
        str(tmp),
        dynamo=False,
        opset_version=17,
        do_constant_folding=True,
        input_names=["cond_feats", "pose", "adj"],
        output_names=["layout_score", "node_defect_logits"],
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
    non_safe = sorted(set(op_types) - safe_ops)
    size_bytes = onnx_path.stat().st_size
    size_mb = size_bytes / (1024.0 * 1024.0)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    max_diff_score = 0.0
    max_diff_def = 0.0
    lat_ms: List[float] = []
    subset = test_samples[:30]
    with torch.no_grad():
        for s in subset:
            c_np, a_np = build_cond_and_adj(s)
            p_np = assemble_full_pose(s, s["y_gt"])
            pt_s, pt_d = model_cpu(torch.from_numpy(c_np), torch.from_numpy(p_np), torch.from_numpy(a_np))
            t0 = time.perf_counter()
            ort_s, ort_d = sess.run(None, {"cond_feats": c_np, "pose": p_np, "adj": a_np})
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            max_diff_score = max(max_diff_score, float(np.max(np.abs(pt_s.numpy() - ort_s))))
            max_diff_def = max(max_diff_def, float(np.max(np.abs(pt_d.numpy() - ort_d))))

    # Extra 100-iter timing on typical 25-node subgraph
    s_bench = next((s for s in test_samples if s["n_total"] >= 22), test_samples[0])
    cb, ab = build_cond_and_adj(s_bench)
    pb = assemble_full_pose(s_bench, s_bench["y_gt"])
    for _ in range(10):
        sess.run(None, {"cond_feats": cb, "pose": pb, "adj": ab})
    bench_ms = []
    for _ in range(100):
        t0 = time.perf_counter()
        sess.run(None, {"cond_feats": cb, "pose": pb, "adj": ab})
        bench_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "onnx_path": str(onnx_path),
        "size_bytes": int(size_bytes),
        "size_mb": round(size_mb, 3),
        "opset": 17,
        "op_types": op_types,
        "non_safe_ops": non_safe,
        "max_abs_diff_score": max_diff_score,
        "max_abs_diff_defect": max_diff_def,
        "max_abs_diff_all": max(max_diff_score, max_diff_def),
        "cpu_p50_ms": round(float(np.median(bench_ms)), 3),
        "cpu_mean_ms": round(float(np.mean(bench_ms)), 3),
        "bench_nodes": int(s_bench["n_total"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C: Train PCBLayoutCritic and export ONNX.")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    with (DATA_DIR / "layout_train.pkl").open("rb") as f:
        train_s = pickle.load(f)
    with (DATA_DIR / "layout_val.pkl").open("rb") as f:
        val_s = pickle.load(f)
    with (DATA_DIR / "layout_test.pkl").open("rb") as f:
        test_s = pickle.load(f)

    maybe_refresh_priors({"train": train_s, "val": val_s, "test": test_s})

    device = check_gpu_available_for_training()
    update_status("StageC_critic_training", extra={"device": str(device)})

    print(f"[Stage C] Loaded train={len(train_s)}, val={len(val_s)}, test={len(test_s)} on {device}", flush=True)
    app_train = [find_applicable_defects(s) for s in train_s]
    val_eval = build_fixed_critic_eval_set(val_s, max_per_mode=220, seed=101)
    test_eval = build_fixed_critic_eval_set(test_s, max_per_mode=250, seed=202)
    print(f"[Stage C] Eval sets: val={len(val_eval)}, test={len(test_eval)}", flush=True)

    model = PCBLayoutCritic(hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=0.10).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-5)

    pos_w = torch.tensor([5.0, 5.0, 4.0, 6.0, 4.0, 4.0, 4.0, 3.0], device=device)
    rng = np.random.default_rng(args.seed)

    best_score = -1.0
    best_metrics: Dict[str, Any] = {}
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINTS_DIR / "best_critic.pt"

    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_items = sample_training_pairs(train_s, app_train, rng)
        ep_loss = 0.0
        n_batches = 0

        for start in range(0, len(ep_items), args.batch_size):
            chunk = ep_items[start : start + args.batch_size]
            batch = collate_critic_pair_batch(chunk, rng=rng, augment_d4=True)
            cond = batch["cond"].to(device)
            adj = batch["adj"].to(device)
            nm = batch["node_mask"].to(device)
            mm = batch["mov_mask"].to(device)
            def_neg_lbl = batch["def_neg"].to(device)
            sev = batch["severity"].to(device)

            opt.zero_grad(set_to_none=True)
            s_pos, d_pos = model.forward_batch(cond, batch["pose_pos"].to(device), adj, node_mask=nm, mov_mask=mm)
            s_neg, d_neg = model.forward_batch(cond, batch["pose_neg"].to(device), adj, node_mask=nm, mov_mask=mm)

            diff = s_pos - s_neg
            loss_rank = F.softplus(-diff).mean() + 0.35 * F.relu(1.5 * sev - diff).mean()
            loss_reg = 1e-3 * (s_pos.pow(2).mean() + s_neg.pow(2).mean())

            # Focal weighted BCE over movable nodes
            mm_e = mm.unsqueeze(-1)
            bce_neg = F.binary_cross_entropy_with_logits(d_neg, def_neg_lbl, pos_weight=pos_w, reduction="none")
            p_neg = torch.sigmoid(d_neg)
            pt_neg = def_neg_lbl * p_neg + (1.0 - def_neg_lbl) * (1.0 - p_neg)
            focal_neg = ((1.0 - pt_neg) ** 1.5) * bce_neg * mm_e
            loss_def_neg = focal_neg.sum() / (mm.sum() * 8.0 + 1e-6)

            bce_pos = F.binary_cross_entropy_with_logits(d_pos, torch.zeros_like(d_pos), reduction="none") * mm_e
            loss_def_pos = bce_pos.sum() / (mm.sum() * 8.0 + 1e-6)

            loss = loss_rank + 2.2 * (loss_def_neg + 0.6 * loss_def_pos) + loss_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            ep_loss += float(loss.item())
            n_batches += 1

        sched.step()
        if ep % 3 == 0 or ep == args.epochs or ep == 1:
            vm = evaluate_critic(model, val_eval, device)
            comb = 0.55 * vm["pairwise_acc"] + 0.45 * vm["macro_node_auc"]
            if comb > best_score:
                best_score = comb
                best_metrics = vm
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "hidden_dim": args.hidden_dim,
                        "num_layers": args.num_layers,
                        "epoch": ep,
                        "val_metrics": vm,
                    },
                    ckpt_path,
                )
            print(
                f"  [Critic Ep {ep:2d}/{args.epochs}] loss={ep_loss/max(1,n_batches):.4f} "
                f"val_acc={100*vm['pairwise_acc']:.2f}% val_auc={vm['macro_node_auc']:.4f} "
                f"(pol={100*vm['per_mode_pairwise_acc'].get('pad_polarity_flipped',0):.1f}% "
                f"dec={100*vm['per_mode_pairwise_acc'].get('decoupling_order_inverted',0):.1f}% "
                f"rc={100*vm['per_mode_pairwise_acc'].get('rc_t_stub',0):.1f}%)",
                flush=True,
            )

    # Load best checkpoint, evaluate on unseen v2_test, export ONNX
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model_best = PCBLayoutCritic(hidden_dim=ckpt["hidden_dim"], num_layers=ckpt["num_layers"], dropout=0.10)
    model_best.load_state_dict(ckpt["state_dict"])
    model_best.to(device)
    test_metrics = evaluate_critic(model_best, test_eval, device)
    print(f"[Stage C TEST] {json.dumps(test_metrics, indent=2)}", flush=True)

    onnx_info = export_and_verify_critic_onnx(model_best, test_s, ARTIFACTS_DIR / "pcb_layout_critic.onnx")
    print(f"[Stage C ONNX] {json.dumps(onnx_info, indent=2)}", flush=True)

    out_summary = {
        "train_elapsed_sec": round(time.perf_counter() - t0, 1),
        "best_epoch": int(ckpt["epoch"]),
        "val_metrics": best_metrics,
        "test_metrics": test_metrics,
        "onnx_verification": onnx_info,
    }
    (ARTIFACTS_DIR / "critic_eval_metrics.json").write_text(
        json.dumps(out_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    update_status(
        "StageC_critic_done",
        critic_val_auc={
            "val_pairwise_acc": best_metrics.get("pairwise_acc"),
            "val_macro_auc": best_metrics.get("macro_node_auc"),
            "test_pairwise_acc": test_metrics["pairwise_acc"],
            "test_macro_auc": test_metrics["macro_node_auc"],
        },
        extra={"critic_onnx": onnx_info},
    )


if __name__ == "__main__":
    main()
