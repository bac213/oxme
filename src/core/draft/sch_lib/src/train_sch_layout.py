"""Train SchLayoutGPS (6-Layer 4-Head Edge-Biased GraphGPS) and export ONNX opset 17.

Enforces strict GPU courtesy wait before touching CUDA, uses single-transfer
block-diagonal batched training with exact attn_mask, computes all G2 validation
metrics every epoch, and verifies pure-Rust/TS ONNX opset 17 contract.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, roc_auc_score

from .gpu_wait import wait_for_gpu
from .sch_models import SchLayoutGPS
from .sch_schema import (
    NUM_NET_POLICIES,
    NUM_PIN_AXIS,
    SCH_NODE_FEAT_DIM,
    SCH_NUM_RELATIONS,
    SCH_PIN_SIDE_DIM,
    iter_node_budget_chunks,
)
from .status import update_status

LAB_ROOT = Path(__file__).resolve().parent.parent

PURE_SAFE_OPS = {
    "MatMul", "Gemm", "Add", "Sub", "Mul", "Div", "Sqrt", "Pow",
    "Sigmoid", "Relu", "Tanh", "Softmax",
    "ReduceMean", "ReduceSum", "Concat", "Gather", "Slice",
    "Squeeze", "Unsqueeze", "Reshape", "Transpose", "Shape",
    "Constant", "Cast", "Clip", "Where", "Identity",
}


def pack_layout_batch(items: List[Dict[str, Any]], device: torch.device, include_targets: bool = True) -> Dict[str, Any]:
    """Pack variable-size schematic graphs into exact block-diagonal tensors + single H2D transfer."""
    n_tot = sum(it["node_feats"].shape[0] for it in items)
    nc_tot = sum(int(it["n_comps"]) for it in items)
    nn_tot = sum(int(it["n_nets"]) for it in items)

    nf = np.zeros((n_tot, SCH_NODE_FEAT_DIM), dtype=np.float32)
    psf = np.zeros((n_tot, SCH_PIN_SIDE_DIM), dtype=np.float32)
    adj = np.zeros((SCH_NUM_RELATIONS, n_tot, n_tot), dtype=np.float32)
    gid = np.zeros((n_tot,), dtype=np.int64)

    slices: List[Tuple[int, int, int]] = []
    cur = 0
    for gi, it in enumerate(items):
        n = it["node_feats"].shape[0]
        nc = int(it["n_comps"])
        nn_cnt = int(it["n_nets"])
        nf[cur : cur + n] = it["node_feats"]
        psf[cur : cur + n] = it["pin_side_feats"]
        adj[:, cur : cur + n, cur : cur + n] = it["adj"]
        gid[cur : cur + n] = gi
        slices.append((cur, nc, nn_cnt))
        cur += n

    gid_t = torch.from_numpy(gid).to(device)
    attn_mask = torch.full((n_tot, n_tot), -1e4, dtype=torch.float32, device=device)
    attn_mask.masked_fill_(gid_t.unsqueeze(1).eq(gid_t.unsqueeze(0)), 0.0)

    out: Dict[str, Any] = {
        "node_feats": torch.from_numpy(nf).to(device),
        "pin_side_feats": torch.from_numpy(psf).to(device),
        "adj": torch.from_numpy(adj).to(device),
        "attn_mask": attn_mask,
        "slices": slices,
        "items": items,
    }
    if not include_targets:
        return out

    # Pre-concatenate targets in CPU RAM -> single H2D copy!
    flow_all = np.zeros((n_tot, 2), dtype=np.float32)
    ax_all = np.zeros((nc_tot,), dtype=np.int64)
    pol_all = np.zeros((nc_tot,), dtype=np.int64)
    mir_all = np.zeros((nc_tot,), dtype=np.float32)
    m2p_all = np.zeros((nc_tot,), dtype=np.float32)
    aside_all = np.zeros((nc_tot,), dtype=np.int64)
    slot_all = np.zeros((nc_tot, 8), dtype=np.float32)
    net_pol_all = np.zeros((max(1, nn_tot),), dtype=np.int64)
    comp_indices_in_batch = np.zeros((nc_tot,), dtype=np.int64)
    net_indices_in_batch = np.zeros((max(1, nn_tot),), dtype=np.int64)

    c_cur = 0
    n_cur = 0
    for (s, nc, nn_cnt), it in zip(slices, items):
        n = nc + nn_cnt
        flow_all[s : s + n] = it["flow_target"]
        ax_all[c_cur : c_cur + nc] = it["axis_target"]
        pol_all[c_cur : c_cur + nc] = it["pol_target"]
        mir_all[c_cur : c_cur + nc] = it["mir_target"]
        m2p_all[c_cur : c_cur + nc] = it["is_2pin_mask"]
        aside_all[c_cur : c_cur + nc] = it["attach_side_target"]
        slot_all[c_cur : c_cur + nc] = it["slot_target"]
        comp_indices_in_batch[c_cur : c_cur + nc] = np.arange(s, s + nc, dtype=np.int64)
        c_cur += nc
        if nn_cnt > 0:
            net_pol_all[n_cur : n_cur + nn_cnt] = it["net_policy_target"]
            net_indices_in_batch[n_cur : n_cur + nn_cnt] = np.arange(s + nc, s + n, dtype=np.int64)
            n_cur += nn_cnt

    # Precompute block pair ground truth across components in same graph
    blk_u: List[np.ndarray] = []
    blk_v: List[np.ndarray] = []
    blk_y: List[np.ndarray] = []
    blk_w: List[np.ndarray] = []
    for (s, nc, _), it in zip(slices, items):
        if nc < 2:
            continue
        gb = it["gt_blocks"]
        iu, ju = np.triu_indices(nc, k=1)
        blk_u.append(iu + s)
        blk_v.append(ju + s)
        blk_y.append((gb[iu] == gb[ju]).astype(np.float32))
        w_r = 1.0
        blk_w.append(np.full((len(iu),), w_r, dtype=np.float32))

    # Precompute directed DAG ordered pairs per graph (unidentifiable / isomorphic pairs masked out!)
    dag_px_list: List[torch.Tensor] = []
    dag_py_list: List[torch.Tensor] = []
    for (s, nc, _), it in zip(slices, items):
        px = it.get("dag_pairs_x")
        if px is not None and len(px) > 0:
            dag_px_list.append(torch.from_numpy(np.asarray(px, dtype=np.int64) + s).to(device))
        else:
            dag_px_list.append(torch.empty((0, 2), dtype=torch.long, device=device))
        py = it.get("dag_pairs_y")
        if py is not None and len(py) > 0:
            dag_py_list.append(torch.from_numpy(np.asarray(py, dtype=np.int64) + s).to(device))
        else:
            dag_py_list.append(torch.empty((0, 2), dtype=torch.long, device=device))

    out.update({
        "flow_target": torch.from_numpy(flow_all).to(device),
        "dag_pairs_x": dag_px_list,
        "dag_pairs_y": dag_py_list,
        "axis_target": torch.from_numpy(ax_all).to(device),
        "pol_target": torch.from_numpy(pol_all).to(device),
        "mir_target": torch.from_numpy(mir_all).to(device),
        "is_2pin_mask": torch.from_numpy(m2p_all).to(device),
        "attach_side_target": torch.from_numpy(aside_all).to(device),
        "slot_target": torch.from_numpy(slot_all).to(device),
        "net_policy_target": torch.from_numpy(net_pol_all[:n_cur]).to(device) if n_cur > 0 else torch.empty(0, dtype=torch.long, device=device),
        "comp_idx": torch.from_numpy(comp_indices_in_batch).to(device),
        "net_idx": torch.from_numpy(net_indices_in_batch[:n_cur]).to(device) if n_cur > 0 else torch.empty(0, dtype=torch.long, device=device),
        "blk_u": torch.from_numpy(np.concatenate(blk_u)).to(device) if blk_u else None,
        "blk_v": torch.from_numpy(np.concatenate(blk_v)).to(device) if blk_v else None,
        "blk_y": torch.from_numpy(np.concatenate(blk_y)).to(device) if blk_y else None,
        "blk_w": torch.from_numpy(np.concatenate(blk_w)).to(device) if blk_w else None,
    })
    return out


def _compute_class_weights(train_items: List[Dict[str, Any]], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    axis_cnt = np.ones(NUM_PIN_AXIS, dtype=np.float64)
    net_cnt = np.ones(NUM_NET_POLICIES, dtype=np.float64)
    for it in train_items:
        for v in it["axis_target"]:
            axis_cnt[int(v)] += 1.0
        for v in it["net_policy_target"]:
            net_cnt[int(v)] += 1.0
    aw = np.ones(NUM_PIN_AXIS, dtype=np.float64)
    nw = np.clip(np.sqrt(net_cnt.mean() / net_cnt), 0.80, 1.60)
    return (
        torch.tensor(aw, dtype=torch.float32, device=device),
        torch.tensor(nw, dtype=torch.float32, device=device),
    )


def _soft_spearman_axis_loss(pred: torch.Tensor, target: torch.Tensor, tau: float = 0.05) -> torch.Tensor:
    """Differentiable SoftRank Spearman correlation loss with exact midranks for ties."""
    s = pred.float()
    t = target.float()
    d = t[:, None] - t[None, :]
    tgt_rank = (d > 1e-5).float().sum(dim=1) + 0.5 * (d.abs() <= 1e-5).float().sum(dim=1) + 0.5
    b = tgt_rank - tgt_rank.mean()
    b_norm = b.norm()
    if float(b_norm.item()) < 1e-6:
        return s.sum() * 0.0
    pred_rank = 0.5 + torch.sigmoid((s[:, None] - s[None, :]) / tau).sum(dim=1)
    a = pred_rank - pred_rank.mean()
    corr = (a * b).sum() / (a.norm() * b_norm).clamp_min(1e-6)
    return 1.0 - corr


def compute_batch_loss(
    model: SchLayoutGPS,
    batch: Dict[str, Any],
    axis_weights: torch.Tensor,
    net_weights: torch.Tensor,
    device: torch.device,
    lambda_dir: float = 0.3,
    edge_drop: float = 0.12,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    adj_in = batch["adj"]
    if edge_drop > 0.0 and model.training:
        adj_in = adj_in * (torch.rand_like(adj_in) > edge_drop).float()
    bp_logits, flow_pred, pin_logits, net_logits, slot_pred = model(
        batch["node_feats"], adj_in, batch["pin_side_feats"], attn_mask=batch["attn_mask"]
    )

    # Head 1: Pairwise functional block affinity (vectorized across batch!)
    if batch["blk_u"] is not None:
        sub_bp = bp_logits[batch["blk_u"], batch["blk_v"]]
        loss_blk = (F.binary_cross_entropy_with_logits(sub_bp, batch["blk_y"], reduction="none") * batch["blk_w"]).mean()
    else:
        loss_blk = torch.tensor(0.0, device=device)

    # Head 2: V3 DAG-aligned flow loss = Component Huber + SoftRank Spearman + Directed Margin + 0.1*Net Huber
    # Pure training-time supervision (ZERO inference overhead!)
    gt_fl = batch["flow_target"]
    cidx = batch["comp_idx"]
    nidx = batch["net_idx"]
    loss_comp_huber = F.smooth_l1_loss(flow_pred[cidx], gt_fl[cidx], beta=0.04)
    loss_net_huber = (
        F.smooth_l1_loss(flow_pred[nidx], gt_fl[nidx], beta=0.04)
        if nidx.numel() > 0
        else torch.tensor(0.0, device=device)
    )

    soft_rho_loss = torch.tensor(0.0, device=device)
    n_rho = 0
    dir_margin_loss = torch.tensor(0.0, device=device)
    n_dir = 0
    dag_px_list = batch.get("dag_pairs_x") or []
    dag_py_list = batch.get("dag_pairs_y") or []

    for gi, (s, nc, _) in enumerate(batch["slices"]):
        if nc < 4:
            continue
        gt_fc = gt_fl[s : s + nc]
        pr_fc = flow_pred[s : s + nc]
        sr_x = _soft_spearman_axis_loss(pr_fc[:, 0], gt_fc[:, 0], tau=0.05)
        sr_y = _soft_spearman_axis_loss(pr_fc[:, 1], gt_fc[:, 1], tau=0.08)
        soft_rho_loss = soft_rho_loss + 0.5 * (sr_x + sr_y)
        n_rho += 1

        # Directed driver->net->sink margin ranking loss: relu(0.06 - (fx[j] - fx[i]))
        g_dir = torch.tensor(0.0, device=device)
        g_cnt = 0
        if gi < len(dag_px_list) and dag_px_list[gi].numel() > 0:
            ix, jx = dag_px_list[gi].unbind(1)
            g_dir = g_dir + F.relu(0.06 - (flow_pred[jx, 0] - flow_pred[ix, 0])).mean()
            g_cnt += 1
        if gi < len(dag_py_list) and dag_py_list[gi].numel() > 0:
            iy, jy = dag_py_list[gi].unbind(1)
            g_dir = g_dir + F.relu(0.06 - (flow_pred[jy, 1] - flow_pred[iy, 1])).mean()
            g_cnt += 1
        if g_cnt > 0:
            dir_margin_loss = dir_margin_loss + (g_dir / float(g_cnt))
            n_dir += 1

    loss_flow = loss_comp_huber + 0.1 * loss_net_huber
    if n_rho > 0:
        loss_flow = loss_flow + 0.6 * (soft_rho_loss / float(n_rho))
    if n_dir > 0 and lambda_dir > 0.0:
        loss_flow = loss_flow + float(lambda_dir) * (dir_margin_loss / float(n_dir))

    # Head 3: Vectorized Pin-Axis Intent + Polarity + Mirror
    pr_pin = pin_logits[cidx]
    m2p = batch["is_2pin_mask"]
    l_ax = (F.cross_entropy(pr_pin[:, :5], batch["axis_target"], weight=axis_weights, label_smoothing=0.03, reduction="none") * (0.45 + 0.55 * m2p)).mean()
    l_pol = (F.cross_entropy(pr_pin[:, 5:7], batch["pol_target"], label_smoothing=0.02, reduction="none") * (0.2 + 0.8 * m2p)).mean()
    l_mir = (F.binary_cross_entropy_with_logits(pr_pin[:, 7], batch["mir_target"], reduction="none") * (1.0 - m2p + 0.1)).mean()
    loss_pin = l_ax + 0.5 * l_pol + 0.3 * l_mir

    # Head 4: Vectorized Net Policy
    if nidx.numel() > 0:
        loss_net = F.cross_entropy(net_logits[nidx], batch["net_policy_target"], weight=net_weights, label_smoothing=0.03)
    else:
        loss_net = torch.tensor(0.0, device=device)

    # Head 5: Vectorized Slot Prior
    pr_slot = slot_pred[cidx]
    l_side = F.cross_entropy(pr_slot[:, :4], batch["attach_side_target"])
    l_off = F.smooth_l1_loss(pr_slot[:, 4:], batch["slot_target"][:, 4:], beta=0.1)
    loss_slot = 0.6 * l_side + 0.5 * l_off

    total = 1.8 * loss_blk + 2.1 * loss_flow + 2.2 * loss_pin + 1.6 * loss_net + 0.7 * loss_slot
    return total, {
        "blk": float(loss_blk.item()),
        "flow": float(loss_flow.item()),
        "dir_margin": float((dir_margin_loss / max(1, n_dir)).item()),
        "pin": float(loss_pin.item()),
        "net": float(loss_net.item()),
        "slot": float(loss_slot.item()),
    }


@torch.no_grad()
def evaluate_layout(model: SchLayoutGPS, items: List[Dict[str, Any]], device: torch.device, batch_size: int = 24) -> Dict[str, float]:
    model.eval()
    all_ax_gt: List[int] = []
    all_ax_pr: List[int] = []
    all_2p_gt: List[int] = []
    all_2p_pr: List[int] = []
    all_pol_gt: List[int] = []
    all_pol_pr: List[int] = []
    all_net_gt: List[int] = []
    all_net_pr: List[int] = []
    all_blk_gt: List[int] = []
    all_blk_pr: List[float] = []
    rhos_x: List[float] = []
    rhos_y: List[float] = []
    const_x = 0
    const_y = 0
    valid_x_denom = 0
    valid_y_denom = 0
    dag_ok_x = 0
    dag_tot_x = 0
    dag_ok_y = 0
    dag_tot_y = 0

    chunks = iter_node_budget_chunks(
        items, lambda it: int(it["node_feats"].shape[0]), batch_size, max(batch_size * 70, 1400)
    )
    for chunk in chunks:
        batch = pack_layout_batch(chunk, device, include_targets=False)
        bp_logits, flow_pred, pin_logits, net_logits, _ = model(
            batch["node_feats"], batch["adj"], batch["pin_side_feats"], attn_mask=batch["attn_mask"]
        )
        for (s, nc, nn_cnt), it in zip(batch["slices"], chunk):
            n = nc + nn_cnt
            ax_pr = pin_logits[s : s + nc, :5].argmax(dim=-1).cpu().numpy()
            ax_gt = it["axis_target"]
            all_ax_pr.extend(ax_pr.tolist())
            all_ax_gt.extend(ax_gt.tolist())

            m2 = it["is_2pin_mask"] > 0.5
            if np.any(m2):
                all_2p_pr.extend(ax_pr[m2].tolist())
                all_2p_gt.extend(ax_gt[m2].tolist())
                pol_pr = pin_logits[s : s + nc, 5:7].argmax(dim=-1).cpu().numpy()
                all_pol_pr.extend(pol_pr[m2].tolist())
                all_pol_gt.extend(it["pol_target"][m2].tolist())

            if nn_cnt >= 1:
                npr = net_logits[s + nc : s + n].argmax(dim=-1).cpu().numpy()
                all_net_pr.extend(npr.tolist())
                all_net_gt.extend(it["net_policy_target"].tolist())

            if nc >= 2:
                gt_b = it["gt_blocks"]
                same_b = (gt_b[:, None] == gt_b[None, :]).astype(np.int64)
                iu, ju = np.triu_indices(nc, k=1)
                sub_pr = torch.sigmoid(bp_logits[s : s + nc, s : s + nc]).cpu().numpy()[iu, ju]
                all_blk_pr.extend(sub_pr.tolist())
                all_blk_gt.extend(same_b[iu, ju].tolist())

            if nc >= 5:
                fp = flow_pred[s : s + nc].cpu().numpy()
                fg = it["flow_target"][:nc]
                if np.std(fg[:, 0]) > 1e-6:
                    valid_x_denom += 1
                    if np.std(fp[:, 0]) < 1e-7:
                        const_x += 1
                        rhos_x.append(0.0)
                    else:
                        rx = spearmanr(fp[:, 0], fg[:, 0]).statistic
                        rhos_x.append(float(rx) if np.isfinite(rx) else 0.0)
                if np.std(fg[:, 1]) > 1e-6:
                    valid_y_denom += 1
                    if np.std(fp[:, 1]) < 1e-7:
                        const_y += 1
                        rhos_y.append(0.0)
                    else:
                        ry = spearmanr(fp[:, 1], fg[:, 1]).statistic
                        rhos_y.append(float(ry) if np.isfinite(ry) else 0.0)
                px = it.get("dag_pairs_x")
                if px is not None and len(px) > 0:
                    dag_ok_x += int(np.sum(fp[px[:, 1], 0] > fp[px[:, 0], 0]))
                    dag_tot_x += int(len(px))
                py = it.get("dag_pairs_y")
                if py is not None and len(py) > 0:
                    dag_ok_y += int(np.sum(fp[py[:, 1], 1] > fp[py[:, 0], 1]))
                    dag_tot_y += int(len(py))

    pin_all_acc = float(np.mean(np.array(all_ax_pr) == np.array(all_ax_gt))) if all_ax_gt else 0.0
    pin_2p_acc = float(np.mean(np.array(all_2p_pr) == np.array(all_2p_gt))) if all_2p_gt else 0.0
    pol_acc = float(np.mean(np.array(all_pol_pr) == np.array(all_pol_gt))) if all_pol_gt else 0.0
    net_f1 = float(f1_score(all_net_gt, all_net_pr, average="macro")) if all_net_gt else 0.0
    blk_auc = float(roc_auc_score(all_blk_gt, all_blk_pr)) if len(set(all_blk_gt)) >= 2 else 0.5
    rho_x = float(np.mean(rhos_x)) if rhos_x else 0.0
    rho_y = float(np.mean(rhos_y)) if rhos_y else 0.0
    flow_rho = 0.5 * (rho_x + rho_y)

    return {
        "pin_axis_acc": round(pin_2p_acc, 4),
        "pin_axis_all_acc": round(pin_all_acc, 4),
        "pin_axis_2pin_acc": round(pin_2p_acc, 4),
        "polarity_acc": round(pol_acc, 4),
        "net_policy_macro_f1": round(net_f1, 4),
        "block_pair_auc": round(blk_auc, 4),
        "flow_spearman_rho": round(flow_rho, 4),
        "flow_rho_x": round(rho_x, 4),
        "flow_rho_y": round(rho_y, 4),
        "dag_pair_acc_x": round(dag_ok_x / max(1, dag_tot_x), 4),
        "dag_pair_acc_y": round(dag_ok_y / max(1, dag_tot_y), 4),
        "const_pred_rate_x": round(const_x / max(1, valid_x_denom), 4),
        "const_pred_rate_y": round(const_y / max(1, valid_y_denom), 4),
    }


def export_and_verify_layout_onnx(model: SchLayoutGPS, sample_items: List[Dict[str, Any]], onnx_path: Path) -> Dict[str, Any]:
    model_cpu = model.to("cpu").eval()
    sg0 = sample_items[0]
    dnf = torch.from_numpy(sg0["node_feats"])
    dadj = torch.from_numpy(sg0["adj"])
    dpsf = torch.from_numpy(sg0["pin_side_feats"])

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = onnx_path.with_suffix(".onnx.tmp")
    torch.onnx.export(
        model_cpu,
        (dnf, dadj, dpsf),
        str(tmp),
        dynamo=False,
        opset_version=17,
        do_constant_folding=True,
        input_names=["node_feats", "adj", "pin_side_feats"],
        output_names=["block_pair_logits", "flow_coords", "pin_axis_logits", "net_policy_logits", "slot_prior"],
        dynamic_axes={
            "node_feats": {0: "N"},
            "adj": {1: "N", 2: "N"},
            "pin_side_feats": {0: "N"},
            "block_pair_logits": {0: "N", 1: "N"},
            "flow_coords": {0: "N"},
            "pin_axis_logits": {0: "N"},
            "net_policy_logits": {0: "N"},
            "slot_prior": {0: "N"},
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
        for it in sample_items[:30]:
            feed = {"node_feats": it["node_feats"], "adj": it["adj"], "pin_side_feats": it["pin_side_feats"]}
            pt_outs = model_cpu(
                torch.from_numpy(it["node_feats"]),
                torch.from_numpy(it["adj"]),
                torch.from_numpy(it["pin_side_feats"]),
            )
            t0 = time.perf_counter()
            ort_outs = sess.run(None, feed)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            for a, b in zip(pt_outs, ort_outs):
                max_diff = max(max_diff, float(np.max(np.abs(a.numpy() - b))))

    rng = np.random.default_rng(42)
    syn_feed = {
        "node_feats": rng.standard_normal((57, SCH_NODE_FEAT_DIM), dtype=np.float32),
        "adj": np.clip(rng.standard_normal((SCH_NUM_RELATIONS, 57, 57)), 0.0, 1.0).astype(np.float32),
        "pin_side_feats": rng.standard_normal((57, SCH_PIN_SIDE_DIM), dtype=np.float32),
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
        "cpu_p50_ms_n57": round(float(np.median(syn_times)), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--max-batch-nodes", type=int, default=1400)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lambda-dir", type=float, default=0.3)
    ap.add_argument("--data-dir", type=str, default="")
    ap.add_argument("--file-prefix", type=str, default="layout_")
    ap.add_argument("--ckpt-path", type=str, default="")
    ap.add_argument("--onnx-path", type=str, default="")
    ap.add_argument("--metrics-path", type=str, default="")
    ap.add_argument("--skip-gpu-wait", action="store_true")
    ap.add_argument("--no-status-update", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    proc_dir = Path(args.data_dir) if args.data_dir else (LAB_ROOT / "data" / "processed")
    train_items = pickle.loads((proc_dir / f"{args.file_prefix}train.pkl").read_bytes())
    val_items = pickle.loads((proc_dir / f"{args.file_prefix}val.pkl").read_bytes())
    test_items = pickle.loads((proc_dir / f"{args.file_prefix}test.pkl").read_bytes())
    print(f"Loaded layout datasets from {proc_dir}: train={len(train_items)}, val={len(val_items)}, test={len(test_items)}", flush=True)

    if not args.skip_gpu_wait:
        if not args.no_status_update:
            update_status("stage4_waiting_for_gpu_layout")
        wait_for_gpu(max_used_mib=3000, poll_sec=30)
    if not args.no_status_update:
        update_status("stage4_training_sch_layout_gps")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SchLayoutGPS().to(device)
    print(f"SchLayoutGPS on {device}: {sum(p.numel() for p in model.parameters()):,} params | lambda_dir={args.lambda_dir}", flush=True)

    axis_w, net_w = _compute_class_weights(train_items, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)

    best_ckpt = Path(args.ckpt_path) if args.ckpt_path else (LAB_ROOT / "checkpoints" / "sch_layout_best.pt")
    best_ckpt.parent.mkdir(parents=True, exist_ok=True)
    onnx_out = Path(args.onnx_path) if args.onnx_path else (LAB_ROOT / "artifacts" / "sch_layout_gps.onnx")
    best_score = -1.0
    best_val_metrics: Dict[str, float] = {}
    history: List[Dict[str, Any]] = []

    rng = np.random.default_rng(args.seed)
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        chunks = iter_node_budget_chunks(
            train_items, lambda it: int(it["node_feats"].shape[0]), args.batch_size, args.max_batch_nodes, rng=rng
        )
        ep_loss = 0.0
        n_steps = 0
        for chunk in chunks:
            batch = pack_layout_batch(chunk, device, include_targets=True)
            opt.zero_grad(set_to_none=True)
            loss, _ = compute_batch_loss(model, batch, axis_w, net_w, device, lambda_dir=args.lambda_dir)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_steps += 1
        sched.step()

        val_m = evaluate_layout(model, val_items, device, batch_size=args.batch_size)
        score = (
            0.32 * val_m["pin_axis_2pin_acc"]
            + 0.20 * val_m["net_policy_macro_f1"]
            + 0.28 * val_m["block_pair_auc"]
            + 0.20 * max(0.0, val_m["flow_spearman_rho"])
        )
        if score > best_score:
            best_score = score
            best_val_metrics = dict(val_m)
            torch.save({"model_state": model.state_dict(), "val_metrics": val_m, "epoch": ep, "lambda_dir": args.lambda_dir}, best_ckpt)

        history.append({"epoch": ep, "loss": round(ep_loss / max(1, n_steps), 4), **val_m})
        if ep % 2 == 0 or ep == 1 or ep == args.epochs:
            print(
                f"Ep {ep:02d}/{args.epochs} ({time.time()-t_ep:.1f}s) loss={ep_loss/max(1,n_steps):.4f} | "
                f"pin2p={val_m['pin_axis_2pin_acc']:.3f}(all={val_m['pin_axis_all_acc']:.3f}) "
                f"netF1={val_m['net_policy_macro_f1']:.3f} blkAUC={val_m['block_pair_auc']:.3f} "
                f"rho={val_m['flow_spearman_rho']:.3f}(x={val_m['flow_rho_x']:.3f},y={val_m['flow_rho_y']:.3f}) "
                f"dagAcc=({val_m['dag_pair_acc_x']:.3f},{val_m['dag_pair_acc_y']:.3f}) (best={best_score:.4f})",
                flush=True,
            )
            if not args.no_status_update:
                update_status(
                    "stage4_training_sch_layout_gps",
                    sch_layout_val_metrics=val_m,
                    extra={"layout_epoch": ep, "layout_best_score": round(best_score, 4)},
                )

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    test_m = evaluate_layout(model, test_items, device, batch_size=args.batch_size)
    print("SchLayoutGPS TEST metrics:", json.dumps(test_m, indent=2), flush=True)

    onnx_info = export_and_verify_layout_onnx(model, test_items, onnx_out)
    print("SchLayoutGPS ONNX verified:", json.dumps(onnx_info, indent=2), flush=True)

    summary = {
        "best_epoch": int(ckpt.get("epoch", 0)),
        "lambda_dir": args.lambda_dir,
        "best_val_metrics": best_val_metrics,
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
            "stage4_sch_layout_done",
            sch_layout_val_metrics=best_val_metrics,
            extra={"sch_layout_test_metrics": test_m, "sch_layout_onnx": onnx_info},
        )


if __name__ == "__main__":
    main()
