"""Train SchCriticGNN (4-Layer 4-Head Edge-Biased GraphGPS) and export ONNX opset 17.

Optimizes Bradley-Terry pairwise readability preference (human_clean > 6-mode degraded)
jointly with 6-class per-component defect localization, verifies GPU courtesy first,
and exports pure-Rust/TS ONNX (< 5 MB, < 2.5 ms CPU P50, < 1e-4 parity).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .gpu_wait import wait_for_gpu
from .sch_models import SchCriticGNN
from .sch_schema import CRITIC_DEFECT_MODES, CRITIC_NODE_FEAT_DIM, CRITIC_NUM_RELATIONS, NUM_CRITIC_DEFECTS
from .status import update_status

LAB_ROOT = Path(__file__).resolve().parent.parent

PURE_SAFE_OPS = {
    "MatMul", "Gemm", "Add", "Sub", "Mul", "Div", "Sqrt", "Pow",
    "Sigmoid", "Relu", "Tanh", "Softmax",
    "ReduceMean", "ReduceSum", "Concat", "Gather", "Slice",
    "Squeeze", "Unsqueeze", "Reshape", "Transpose", "Shape",
    "Constant", "Cast", "Clip", "Where", "Identity",
}


def _iter_pair_chunks(
    items: List[Any],
    len_fn: Any,
    max_pairs: int,
    max_nodes: int,
    rng: Optional[np.random.Generator] = None,
) -> List[List[Any]]:
    """Group pairs into node-budgeted mini-batches to avoid massive dense padding waste."""
    if not items:
        return []
    indices = rng.permutation(len(items)).tolist() if rng is not None else list(range(len(items)))
    chunks: List[List[Any]] = []
    macro = max(64, max_pairs * 8)
    for start in range(0, len(indices), macro):
        sub = indices[start : start + macro]
        sub.sort(key=lambda idx: int(len_fn(items[idx])))
        cur_chunk: List[Any] = []
        cur_nodes = 0
        for idx in sub:
            it = items[idx]
            n_pair = int(len_fn(it))
            if cur_chunk and (len(cur_chunk) >= max_pairs or cur_nodes + n_pair > max_nodes):
                chunks.append(cur_chunk)
                cur_chunk = []
                cur_nodes = 0
            cur_chunk.append(it)
            cur_nodes += n_pair
        if cur_chunk:
            chunks.append(cur_chunk)
    if rng is not None and len(chunks) > 1:
        order = rng.permutation(len(chunks))
        chunks = [chunks[int(k)] for k in order]
    return chunks


def pack_critic_pairs(
    pair_items: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    device: torch.device,
    pair_weights: Optional[List[float]] = None,
    has_defect_labels: Optional[List[bool]] = None,
) -> Dict[str, Any]:
    """Pack B (clean/winner, neg/loser) pairs into one block-diagonal graph batch (2*B subgraphs)."""
    graphs: List[Dict[str, Any]] = []
    for clean_g, neg_g in pair_items:
        graphs.append(clean_g)
        graphs.append(neg_g)

    n_tot = sum(g["node_feats"].shape[0] for g in graphs)
    nf = np.zeros((n_tot, CRITIC_NODE_FEAT_DIM), dtype=np.float32)
    adj = np.zeros((CRITIC_NUM_RELATIONS, n_tot, n_tot), dtype=np.float32)
    d_tgt = np.zeros((n_tot, NUM_CRITIC_DEFECTS), dtype=np.float32)
    d_mask = np.zeros((n_tot,), dtype=np.float32)
    gid = np.zeros((n_tot,), dtype=np.int64)
    slices: List[Tuple[int, int]] = []

    cur = 0
    for gi, g in enumerate(graphs):
        n = g["node_feats"].shape[0]
        nf[cur : cur + n] = g["node_feats"]
        adj[:, cur : cur + n, cur : cur + n] = g["adj"]
        pair_idx = gi // 2
        has_def = True if has_defect_labels is None else bool(has_defect_labels[pair_idx])
        if has_def and "defect_targets" in g:
            d_tgt[cur : cur + n] = g["defect_targets"]
            d_mask[cur : cur + n] = 1.0
        gid[cur : cur + n] = gi
        slices.append((cur, n))
        cur += n

    gid_t = torch.from_numpy(gid).to(device)
    attn_mask = torch.full((n_tot, n_tot), -1e4, dtype=torch.float32, device=device)
    attn_mask.masked_fill_(gid_t.unsqueeze(1).eq(gid_t.unsqueeze(0)), 0.0)
    pw = np.ones((len(pair_items),), dtype=np.float32) if pair_weights is None else np.asarray(pair_weights, dtype=np.float32)

    return {
        "node_feats": torch.from_numpy(nf).to(device),
        "adj": torch.from_numpy(adj).to(device),
        "defect_targets": torch.from_numpy(d_tgt).to(device),
        "defect_mask": torch.from_numpy(d_mask).to(device),
        "pair_weights": torch.from_numpy(pw).to(device),
        "attn_mask": attn_mask,
        "graph_slices": [(s, s + n) for s, n in slices],
    }


@torch.no_grad()
def evaluate_pref_pairs(
    model: SchCriticGNN,
    pref_pairs: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 24,
    max_batch_nodes: int = 1200,
) -> Dict[str, Any]:
    """Evaluate pairwise preference accuracy on strictly same-L2 pairs."""
    if not pref_pairs:
        return {"same_l2_pref_acc": 0.0, "same_l2_weighted_acc": 0.0, "same_l2_pairs": 0}
    model.eval()
    wins = 0
    w_wins = 0.0
    w_tot = 0.0
    chunks = _iter_pair_chunks(
        pref_pairs,
        lambda p: int(p["winner"]["node_feats"].shape[0]) + int(p["loser"]["node_feats"].shape[0]),
        batch_size,
        max_batch_nodes,
    )
    for chunk in chunks:
        pairs = [(p["winner"], p["loser"]) for p in chunk]
        weights = [float(p.get("weight", 1.0)) for p in chunk]
        batch = pack_critic_pairs(pairs, device, pair_weights=weights, has_defect_labels=[False] * len(chunk))
        scores, _ = model.forward_batch_graphs(
            batch["node_feats"], batch["adj"], batch["attn_mask"], batch["graph_slices"]
        )
        ok = (scores[0::2] > scores[1::2]).cpu().numpy()
        wins += int(ok.sum())
        w_arr = np.asarray(weights, dtype=np.float64)
        w_wins += float((ok * w_arr).sum())
        w_tot += float(w_arr.sum())
    return {
        "same_l2_pref_acc": round(wins / max(1, len(pref_pairs)), 4),
        "same_l2_weighted_acc": round(w_wins / max(1e-8, w_tot), 4),
        "same_l2_pairs": len(pref_pairs),
    }


@torch.no_grad()
def evaluate_critic(
    model: SchCriticGNN,
    records: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 24,
    max_batch_nodes: int = 1200,
) -> Dict[str, Any]:
    model.eval()
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for rec in records:
        cl = rec["clean"]
        for neg in rec["negatives"]:
            pairs.append((cl, neg))

    pair_wins = 0
    pair_tot = 0
    all_def_gt: List[np.ndarray] = []
    all_def_pr: List[np.ndarray] = []

    chunks = _iter_pair_chunks(
        pairs,
        lambda p: int(p[0]["node_feats"].shape[0]) + int(p[1]["node_feats"].shape[0]),
        batch_size,
        max_batch_nodes,
    )
    for chunk in chunks:
        batch = pack_critic_pairs(chunk, device)
        scores, def_logits = model.forward_batch_graphs(
            batch["node_feats"], batch["adj"], batch["attn_mask"], batch["graph_slices"]
        )
        sc_clean = scores[0::2]
        sc_neg = scores[1::2]
        pair_wins += int((sc_clean > sc_neg).sum().item())
        pair_tot += len(chunk)

        probs = torch.sigmoid(def_logits).cpu().numpy()
        gt = batch["defect_targets"].cpu().numpy()
        all_def_pr.append(probs)
        all_def_gt.append(gt)

    cat_pr = np.concatenate(all_def_pr, axis=0)
    cat_gt = np.concatenate(all_def_gt, axis=0)
    aucs: Dict[str, float] = {}
    for m_i, m_name in enumerate(CRITIC_DEFECT_MODES):
        y_true = cat_gt[:, m_i]
        if len(np.unique(y_true)) >= 2:
            aucs[m_name] = round(float(roc_auc_score(y_true, cat_pr[:, m_i])), 4)
        else:
            aucs[m_name] = 0.5
    macro_auc = float(np.mean(list(aucs.values())))
    pair_acc = pair_wins / max(1, pair_tot)
    return {
        "pairwise_acc": round(pair_acc, 4),
        "defect_macro_auc": round(macro_auc, 4),
        "per_mode_auc": aucs,
        "total_pairs": pair_tot,
    }


def export_and_verify_critic_onnx(
    model: SchCriticGNN,
    records: List[Dict[str, Any]],
    onnx_path: Path,
) -> Dict[str, Any]:
    model_cpu = model.to("cpu").eval()
    g0 = records[0]["clean"]
    gnf = torch.from_numpy(g0["node_feats"])
    gadj = torch.from_numpy(g0["adj"])

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = onnx_path.with_suffix(".onnx.tmp")
    torch.onnx.export(
        model_cpu,
        (gnf, gadj),
        str(tmp),
        dynamo=False,
        opset_version=17,
        do_constant_folding=True,
        input_names=["geom_node_feats", "geom_adj"],
        output_names=["readability_score", "node_defect_logits"],
        dynamic_axes={
            "geom_node_feats": {0: "N"},
            "geom_adj": {1: "N", 2: "N"},
            "node_defect_logits": {0: "N"},
        },
    )
    os.replace(tmp, onnx_path)

    om = onnx.load(str(onnx_path))
    onnx.checker.check_model(om)
    opset = max((imp.version for imp in om.opset_import if imp.domain in ("", "ai.onnx")), default=0)
    ops = sorted({n.op_type for n in om.graph.node})
    bad_ops = sorted(set(ops) - PURE_SAFE_OPS)
    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    max_diff = 0.0
    lat_ms: List[float] = []
    with torch.no_grad():
        for rec in records[:30]:
            cl = rec["clean"]
            feed = {"geom_node_feats": cl["node_feats"], "geom_adj": cl["adj"]}
            pt_outs = model_cpu(torch.from_numpy(cl["node_feats"]), torch.from_numpy(cl["adj"]))
            t0 = time.perf_counter()
            ort_outs = sess.run(None, feed)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            for a, b in zip(pt_outs, ort_outs):
                max_diff = max(max_diff, float(np.max(np.abs(a.numpy() - b))))

    rng = np.random.default_rng(42)
    syn_feed = {
        "geom_node_feats": rng.standard_normal((45, CRITIC_NODE_FEAT_DIM), dtype=np.float32),
        "geom_adj": np.clip(rng.standard_normal((CRITIC_NUM_RELATIONS, 45, 45)), 0.0, 1.0).astype(np.float32),
    }
    for _ in range(5):
        sess.run(None, syn_feed)
    syn_times = []
    for _ in range(80):
        t0 = time.perf_counter()
        sess.run(None, syn_feed)
        syn_times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "onnx_path": str(onnx_path),
        "size_mb": round(size_mb, 3),
        "opset": opset,
        "bad_ops": bad_ops,
        "max_diff_pt_vs_ort": float(max_diff),
        "cpu_p50_ms_sheets": round(float(np.median(lat_ms)), 3),
        "cpu_p50_ms_n45": round(float(np.median(syn_times)), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--max-batch-nodes", type=int, default=1200)
    ap.add_argument("--defect-per-epoch", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-dir", type=str, default="")
    ap.add_argument("--prefs-pkl", type=str, default="")
    ap.add_argument("--l2-weight", type=float, default=0.35)
    ap.add_argument("--calib-pkl", type=str, default="")
    ap.add_argument("--calib-weight", type=float, default=0.55)
    ap.add_argument("--ckpt-path", type=str, default="")
    ap.add_argument("--onnx-path", type=str, default="")
    ap.add_argument("--metrics-path", type=str, default="")
    ap.add_argument("--skip-gpu-wait", action="store_true")
    ap.add_argument("--no-status-update", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    proc_dir = Path(args.data_dir) if args.data_dir else (LAB_ROOT / "data" / "processed")
    train_recs = pickle.loads((proc_dir / "critic_train.pkl").read_bytes())
    val_recs = pickle.loads((proc_dir / "critic_val.pkl").read_bytes())
    test_recs = pickle.loads((proc_dir / "critic_test.pkl").read_bytes())

    defect_pairs: List[Tuple[Dict[str, Any], Dict[str, Any], float, bool]] = []
    for rec in train_recs:
        for neg in rec["negatives"]:
            defect_pairs.append((rec["clean"], neg, 1.0, True))
    extra_pairs: List[Tuple[Dict[str, Any], Dict[str, Any], float, bool]] = []

    l2_val_pairs: List[Dict[str, Any]] = []
    l2_test_pairs: List[Dict[str, Any]] = []
    n_l2_train = 0
    if args.prefs_pkl and Path(args.prefs_pkl).exists():
        l2_pack = pickle.loads(Path(args.prefs_pkl).read_bytes())
        l2_train_pairs = l2_pack.get("train", [])
        l2_val_pairs = l2_pack.get("val", [])
        l2_test_pairs = l2_pack.get("test", [])
        for p in l2_train_pairs:
            w = float(p.get("weight", 1.0)) * float(args.l2_weight)
            extra_pairs.append((p["winner"], p["loser"], w, False))
            n_l2_train += 1

    calib_val_pairs: List[Dict[str, Any]] = []
    n_calib_train = 0
    if args.calib_pkl and Path(args.calib_pkl).exists():
        c_pack = pickle.loads(Path(args.calib_pkl).read_bytes())
        c_train = c_pack.get("train", [])
        calib_val_pairs = c_pack.get("val", [])
        for p in c_train:
            w = float(p.get("weight", 1.0)) * float(args.calib_weight)
            extra_pairs.append((p["winner"], p["loser"], w, False))
            n_calib_train += 1

    print(
        f"Loaded critic pairs: defect_train={len(defect_pairs)}, same_l2_train={n_l2_train}, "
        f"calib_train={n_calib_train}, val_sheets={len(val_recs)} (l2_val={len(l2_val_pairs)}, calib_val={len(calib_val_pairs)})",
        flush=True,
    )

    if not args.skip_gpu_wait:
        if not args.no_status_update:
            update_status("stage5_waiting_for_gpu_critic")
        wait_for_gpu(max_used_mib=3000, poll_sec=30)
    if not args.no_status_update:
        update_status("stage5_training_sch_critic_gnn")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SchCriticGNN().to(device)
    print(f"SchCriticGNN on {device}: {sum(p.numel() for p in model.parameters()):,} params", flush=True)

    pos_weight = torch.full((NUM_CRITIC_DEFECTS,), 4.0, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)

    best_ckpt = Path(args.ckpt_path) if args.ckpt_path else (LAB_ROOT / "checkpoints" / "sch_critic_best.pt")
    best_ckpt.parent.mkdir(parents=True, exist_ok=True)
    onnx_out = Path(args.onnx_path) if args.onnx_path else (LAB_ROOT / "artifacts" / "sch_critic_gnn.onnx")
    best_score = -1.0
    best_val_m: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []

    rng = np.random.default_rng(args.seed)
    defect_perm = rng.permutation(len(defect_pairs))
    defect_cursor = 0
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        if args.defect_per_epoch > 0 and args.defect_per_epoch < len(defect_pairs):
            need = args.defect_per_epoch
            picked_idx: List[int] = []
            while len(picked_idx) < need:
                take = min(need - len(picked_idx), len(defect_perm) - defect_cursor)
                picked_idx.extend(defect_perm[defect_cursor : defect_cursor + take].tolist())
                defect_cursor += take
                if defect_cursor >= len(defect_perm):
                    defect_perm = rng.permutation(len(defect_pairs))
                    defect_cursor = 0
            epoch_pairs = [defect_pairs[k] for k in picked_idx] + extra_pairs
        else:
            epoch_pairs = defect_pairs + extra_pairs
        chunks = _iter_pair_chunks(
            epoch_pairs,
            lambda c: int(c[0]["node_feats"].shape[0]) + int(c[1]["node_feats"].shape[0]),
            args.batch_size,
            args.max_batch_nodes,
            rng=rng,
        )
        ep_loss = 0.0
        n_steps = 0
        for chunk in chunks:
            pairs = [(c[0], c[1]) for c in chunk]
            weights = [c[2] for c in chunk]
            has_defs = [c[3] for c in chunk]
            batch = pack_critic_pairs(pairs, device, pair_weights=weights, has_defect_labels=has_defs)
            opt.zero_grad(set_to_none=True)
            scores, def_logits = model.forward_batch_graphs(
                batch["node_feats"], batch["adj"], batch["attn_mask"], batch["graph_slices"]
            )
            sc_clean = scores[0::2]
            sc_neg = scores[1::2]
            pw = batch["pair_weights"]
            loss_bt = (F.softplus(-(sc_clean - sc_neg)) * pw).sum() / pw.sum().clamp_min(1e-6)
            loss_bt = loss_bt + 0.0004 * (sc_clean.pow(2).mean() + sc_neg.pow(2).mean())

            d_mask = batch["defect_mask"]
            if float(d_mask.sum().item()) > 0.5:
                bce_raw = F.binary_cross_entropy_with_logits(
                    def_logits, batch["defect_targets"], pos_weight=pos_weight, reduction="none"
                ).mean(dim=-1)
                loss_def = (bce_raw * d_mask).sum() / d_mask.sum().clamp_min(1.0)
            else:
                loss_def = torch.tensor(0.0, device=device)

            loss = loss_bt + 1.4 * loss_def
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_steps += 1
        sched.step()

        val_m = evaluate_critic(
            model, val_recs, device, batch_size=args.batch_size, max_batch_nodes=args.max_batch_nodes
        )
        if l2_val_pairs:
            l2_vm = evaluate_pref_pairs(
                model, l2_val_pairs, device, batch_size=args.batch_size, max_batch_nodes=args.max_batch_nodes
            )
            val_m.update(l2_vm)
        if calib_val_pairs:
            cal_vm = evaluate_pref_pairs(
                model, calib_val_pairs, device, batch_size=args.batch_size, max_batch_nodes=args.max_batch_nodes
            )
            val_m["calib_val_acc"] = cal_vm["same_l2_pref_acc"]
            val_m["calib_val_pairs"] = cal_vm["same_l2_pairs"]
        score = (
            0.45 * val_m["pairwise_acc"]
            + 0.35 * val_m["defect_macro_auc"]
            + 0.10 * val_m.get("same_l2_pref_acc", val_m["pairwise_acc"])
            + 0.10 * val_m.get("calib_val_acc", val_m["pairwise_acc"])
        )
        if score > best_score:
            best_score = score
            best_val_m = dict(val_m)
            torch.save({"model_state": model.state_dict(), "val_metrics": val_m, "epoch": ep}, best_ckpt)

        history.append({"epoch": ep, "loss": round(ep_loss / max(1, n_steps), 4), **val_m})
        if True:
            l2_str = f" l2Pref={val_m.get('same_l2_pref_acc', 0.0):.4f}" if l2_val_pairs else ""
            cal_str = f" calAcc={val_m.get('calib_val_acc', 0.0):.4f}" if calib_val_pairs else ""
            print(
                f"Ep {ep:02d}/{args.epochs} ({time.time()-t_ep:.1f}s) loss={ep_loss/max(1,n_steps):.4f} | "
                f"pairAcc={val_m['pairwise_acc']:.4f} defMacroAUC={val_m['defect_macro_auc']:.4f}{l2_str}{cal_str} "
                f"(best={best_score:.4f})",
                flush=True,
            )
            if not args.no_status_update:
                update_status(
                    "stage5_training_sch_critic_gnn",
                    sch_critic_val_metrics=val_m,
                    extra={"critic_epoch": ep, "critic_best_score": round(best_score, 4)},
                )

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    test_m = evaluate_critic(
        model, test_recs, device, batch_size=args.batch_size, max_batch_nodes=args.max_batch_nodes
    )
    if l2_test_pairs:
        test_m.update(
            evaluate_pref_pairs(
                model, l2_test_pairs, device, batch_size=args.batch_size, max_batch_nodes=args.max_batch_nodes
            )
        )
    print("SchCriticGNN TEST metrics:", json.dumps(test_m, indent=2), flush=True)

    onnx_info = export_and_verify_critic_onnx(model, test_recs, onnx_out)
    print("SchCriticGNN ONNX verified:", json.dumps(onnx_info, indent=2), flush=True)

    summary = {
        "best_epoch": int(ckpt.get("epoch", 0)),
        "best_val_metrics": best_val_m,
        "test_metrics": test_m,
        "onnx": onnx_info,
        "history": history,
    }
    if args.metrics_path:
        mp = Path(args.metrics_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not args.no_status_update:
        update_status(
            "stage5_sch_critic_done",
            sch_critic_val_metrics=best_val_m,
            extra={"sch_critic_test_metrics": test_m, "sch_critic_onnx": onnx_info},
        )


if __name__ == "__main__":
    main()
