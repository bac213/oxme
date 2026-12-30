"""Stage 2A (Colab GPU / CPU Smoke-Test): Train V3 Flow Models & Export Opset-17 ONNX.

Supports two apples-to-apples modes on the exact same P0-repaired clean dataset:
  - `--mode ctmc`:       SubcircuitFlowPlacerV3 (2D continuous velocity + 8-state C_4 x Z_2
                         dual-clock Mask CTMC, zero half-layers / zero 45-deg ghost boxes)
  - `--mode baseline5d`: P0-repaired 5D SubcircuitFlowPlacer (72-dim cond + full repulsion +
                         per-graph t weighting + pure C4 rotation + polarity mask + multi-metric gate)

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
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

LAB_ROOT = Path(__file__).resolve().parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from src.layout_tensors import (
    FLOW_COND_DIM,
    NUM_RELATIONS_GEN,
    apply_d4_sample,
    build_flow_cond_and_adj,
)
from src.model_critic import abs_relu, clamp01_safe
from src.model_flow import (
    SIGMA_CS,
    SIGMA_LAY,
    SIGMA_XY,
    T_EMBED_DIM,
    SubcircuitFlowPlacer,
    make_time_embedding_np,
    make_time_embedding_torch,
)
from src.model_flow_v3 import (
    MASK_POSE_TOKEN,
    NUM_POSE_TOKENS,
    TS_EMBED_DIM,
    SubcircuitFlowPlacerV3,
    make_flow_v3_x0_mean_torch,
    make_ts_embedding_np,
    make_ts_embedding_torch,
    y5_to_xy_and_zrel_np,
    zrel_to_cs_lay_np,
)
from src.train_flow import (
    collate_flow_batch,
    compute_clean_state_physics_losses,
    compute_flow_ckpt_selection_key,
    evaluate_flow_validation,
    sample_z0_like,
)

PURE_RUST_SAFE_OPS = {
    "MatMul", "Gemm", "Add", "Sub", "Mul", "Div", "Sqrt", "Pow",
    "Sigmoid", "Relu", "Tanh", "Softmax",
    "ReduceMean", "ReduceSum", "Concat", "Gather", "Slice",
    "Squeeze", "Unsqueeze", "Reshape", "Transpose", "Shape",
    "Constant", "Cast", "Clip", "Where", "Identity",
}


def collate_v3_ctmc_batch(
    samples: List[Dict[str, Any]],
    rng: Optional[np.random.Generator] = None,
    augment_c4: bool = False,
) -> Dict[str, torch.Tensor]:
    bsz = len(samples)
    n_max = max(s["n_total"] for s in samples)

    cond_b = np.zeros((bsz, n_max, FLOW_COND_DIM), dtype=np.float32)
    adj_b = np.zeros((bsz, NUM_RELATIONS_GEN, n_max, n_max), dtype=np.float32)
    fixed_b = np.zeros((bsz, n_max, 5), dtype=np.float32)
    xy1_b = np.zeros((bsz, n_max, 2), dtype=np.float32)
    z1_b = np.zeros((bsz, n_max), dtype=np.int64)
    y1_b = np.zeros((bsz, n_max, 5), dtype=np.float32)
    node_mask_b = np.zeros((bsz, n_max), dtype=np.float32)
    mov_mask_b = np.zeros((bsz, n_max), dtype=np.float32)
    pol_mask_b = np.zeros((bsz, n_max), dtype=np.float32)

    pair_edges: List[Tuple[int, int, int]] = []
    chain_links: List[Tuple[int, int, int]] = []

    for b, s in enumerate(samples):
        if augment_c4 and rng is not None:
            sym = int(rng.integers(4))  # Strictly proper C4 rotations (0..3) — zero invalid mirrors!
            if sym != 0:
                s = apply_d4_sample(s, sym, allow_mirror=False)

        nt = s["n_total"]
        np_mov = s["n_mov"]
        cond, adj = build_flow_cond_and_adj(s)
        cond_b[b, :nt] = cond
        adj_b[b, :, :nt, :nt] = adj
        fixed_b[b, :nt] = s["fixed_pose"]

        y_gt = s["y_gt"]
        xy_gt, z_gt = y5_to_xy_and_zrel_np(y_gt)
        xy1_b[b, 1 : 1 + np_mov] = xy_gt
        z1_b[b, 1 : 1 + np_mov] = z_gt
        y1_b[b, 1 : 1 + np_mov] = y_gt
        node_mask_b[b, :nt] = 1.0
        mov_mask_b[b, 1 : 1 + np_mov] = 1.0
        pv = s.get("polarity_valid")
        if pv is not None:
            pol_mask_b[b, 1 : 1 + np_mov] = np.asarray(pv, dtype=np.float32)[:np_mov]
        else:
            pol_mask_b[b, 1 : 1 + np_mov] = 1.0

        for a_i, b_i in s.get("pairs", []):
            pair_edges.append((b, 1 + a_i, 1 + b_i))
        for i in range(np_mov):
            nxt = int(s["chain_next_idx"][i])
            if nxt >= 0:
                di = math.hypot(float(y_gt[i, 0]), float(y_gt[i, 1]))
                dj = math.hypot(float(y_gt[nxt, 0]), float(y_gt[nxt, 1]))
                if di <= dj + 0.02:
                    chain_links.append((b, 1 + i, 1 + nxt))

    return {
        "cond": torch.from_numpy(cond_b),
        "adj": torch.from_numpy(adj_b),
        "fixed_pose": torch.from_numpy(fixed_b),
        "xy1": torch.from_numpy(xy1_b),
        "z1": torch.from_numpy(z1_b),
        "y1": torch.from_numpy(y1_b),
        "node_mask": torch.from_numpy(node_mask_b),
        "mov_mask": torch.from_numpy(mov_mask_b),
        "polarity_mask": torch.from_numpy(pol_mask_b),
        "pair_edges": torch.tensor(pair_edges, dtype=torch.long) if pair_edges else torch.zeros((0, 3), dtype=torch.long),
        "chain_links": torch.tensor(chain_links, dtype=torch.long) if chain_links else torch.zeros((0, 3), dtype=torch.long),
    }


def sample_v3_x0_like(cond: torch.Tensor, temp: float = 1.0, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    mu_0 = make_flow_v3_x0_mean_torch(cond)
    z = torch.randn(mu_0.shape, device=cond.device, generator=generator)
    m_mask = cond[..., 33:34]
    return (mu_0 + float(temp) * SIGMA_XY * z) * m_mask


@torch.no_grad()
def sample_v3_ctmc_batch_torch(
    model: SubcircuitFlowPlacerV3,
    cond: torch.Tensor,
    fixed_pose: torch.Tensor,
    adj: torch.Tensor,
    node_mask: torch.Tensor,
    mov_mask: torch.Tensor,
    steps: int = 16,
    unmask_steps: int = 12,
    temp_xy: float = 0.15,
    seed: int = 1234,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dual-clock Mask CTMC validation sampler in PyTorch (deterministic MAP pose reveal for eval)."""
    model.eval()
    bsz, n_nodes, _ = cond.shape
    gen = torch.Generator(device=cond.device)
    gen.manual_seed(seed)

    xy = sample_v3_x0_like(cond, temp=temp_xy, generator=gen) * mov_mask.unsqueeze(-1)
    z_cur = torch.full((bsz, n_nodes), MASK_POSE_TOKEN, device=cond.device, dtype=torch.long)
    h = 1.0 / float(steps)
    mm_e = mov_mask.unsqueeze(-1)

    for k in range(steps):
        t_k = k / float(steps)
        s_k = min(1.0, k / float(unmask_steps))
        s_next = min(1.0, (k + 1) / float(unmask_steps))

        z_oh = F.one_hot(z_cur, num_classes=9).float() * mm_e
        t_t = torch.full((bsz, 1), t_k, device=cond.device, dtype=cond.dtype)
        s_t = torch.full((bsz, 1), s_k, device=cond.device, dtype=cond.dtype)
        ts_emb = make_ts_embedding_torch(t_t, s_t, T_EMBED_DIM)

        v_xy, z_logits = model.forward_batch(cond, fixed_pose, xy, z_oh, ts_emb, adj, node_mask=node_mask)
        if s_k < 1.0:
            p_rev = 1.0 if s_next >= 1.0 - 1e-9 else (s_next - s_k) / max(1e-6, 1.0 - s_k)
            is_hid = (z_cur == MASK_POSE_TOKEN) & (mov_mask > 0.5)
            u_draw = torch.rand((bsz, n_nodes), device=cond.device, generator=gen)
            rev = is_hid if s_next >= 1.0 - 1e-9 else (is_hid & (u_draw < p_rev))
            z_map = z_logits.argmax(dim=-1)
            z_cur = torch.where(rev, z_map, z_cur)

        xy = (xy + h * v_xy) * mm_e

    return xy, z_cur


@torch.no_grad()
def evaluate_v3_ctmc_validation(
    model: SubcircuitFlowPlacerV3,
    val_samples: List[Dict[str, Any]],
    device: torch.device,
    steps: int = 16,
    temp_xy: float = 0.15,
    batch_size: int = 64,
) -> Dict[str, Any]:
    model.eval()
    centroid_errs_mm: List[float] = []
    dist_errs_mm: List[float] = []
    orient_cos_sims: List[float] = []
    z_exact_matches: List[float] = []
    layer_matches: List[float] = []
    polarity_oks: List[float] = []
    sub_has_col_0mm: List[float] = []
    sub_has_col_300um: List[float] = []

    for start in range(0, len(val_samples), batch_size):
        chunk = val_samples[start : start + batch_size]
        batch = collate_v3_ctmc_batch(chunk, augment_c4=False)
        cond = batch["cond"].to(device)
        fixed_p = batch["fixed_pose"].to(device)
        adj = batch["adj"].to(device)
        nm = batch["node_mask"].to(device)
        mm = batch["mov_mask"].to(device)

        xy_pred, z_pred = sample_v3_ctmc_batch_torch(
            model, cond, fixed_p, adj, nm, mm, steps=steps, unmask_steps=12, temp_xy=temp_xy, seed=1000 + start
        )
        xy_np = xy_pred.cpu().numpy()
        z_np = z_pred.cpu().numpy()
        y1_np = batch["y1"].numpy()
        z1_np = batch["z1"].numpy()
        mm_np = batch["mov_mask"].numpy() > 0.5
        pm_np = batch["polarity_mask"].numpy() > 0.5

        for b_i, s in enumerate(chunk):
            m = mm_np[b_i]
            pol_m = pm_np[b_i, m]
            p_xy = xy_np[b_i, m] * 10.0
            t_xy = y1_np[b_i, m, 0:2] * 10.0
            centroid_errs_mm.extend(np.hypot(p_xy[:, 0] - t_xy[:, 0], p_xy[:, 1] - t_xy[:, 1]).tolist())

            dp = np.hypot(p_xy[:, 0], p_xy[:, 1])
            dt = np.hypot(t_xy[:, 0], t_xy[:, 1])
            dist_errs_mm.extend(np.abs(dp - dt).tolist())

            zp = np.clip(z_np[b_i, m], 0, 7)
            zt = z1_np[b_i, m]
            pc, ps, pl = zrel_to_cs_lay_np(zp)
            tcs = y1_np[b_i, m, 2:4]
            tnorm = np.maximum(np.hypot(tcs[:, 0], tcs[:, 1]), 1e-6)
            cos_sim = pc * (tcs[:, 0] / tnorm) + ps * (tcs[:, 1] / tnorm)

            if np.any(pol_m):
                orient_cos_sims.extend(cos_sim[pol_m].tolist())
                z_exact_matches.extend((zp[pol_m] == zt[pol_m]).astype(np.float32).tolist())
            else:
                orient_cos_sims.extend(cos_sim.tolist())
                z_exact_matches.extend((zp == zt).astype(np.float32).tolist())

            lay_ok = ((pl >= 0.0) == (y1_np[b_i, m, 4] >= 0.0)).astype(np.float32)
            layer_matches.extend(lay_ok.tolist())

            v_norm = np.maximum(dp, 1e-4)
            pol_dot = pc * (-p_xy[:, 0] / v_norm) + ps * (-p_xy[:, 1] / v_norm)
            if np.any(pol_m):
                polarity_oks.extend((pol_dot[pol_m] > 0.0).astype(np.float32).tolist())
            else:
                polarity_oks.extend((pol_dot > 0.0).astype(np.float32).tolist())

            # Pre-legalization exact discrete box collisions
            n_mov = s["n_mov"]
            pin_mm = s["pin_xy"][1 : 1 + n_mov] * 10.0
            w_xy = pin_mm + p_xy
            lw_mm = s["intrinsic_lw"][1 : 1 + n_mov] * 10.0
            ux_abs, uy_abs = np.abs(pc), np.abs(ps)
            hw_mm = 0.5 * (ux_abs * lw_mm[:, 0] + uy_abs * lw_mm[:, 1])
            hh_mm = 0.5 * (uy_abs * lw_mm[:, 0] + ux_abs * lw_mm[:, 1])
            p_same = pl >= 0.0

            anc_cx, anc_cy = float(s["fixed_pose"][0, 0]) * 10.0, float(s["fixed_pose"][0, 1]) * 10.0
            anc_hw, anc_hh = 0.5 * float(s["anchor_hw"][0]) * 10.0, 0.5 * float(s["anchor_hw"][1]) * 10.0
            obs_idx = np.where(s["node_type"] == 3)[0]
            col0 = False
            col300 = False
            for i in range(n_mov):
                if p_same[i]:
                    gx = abs(w_xy[i, 0] - anc_cx) - (hw_mm[i] + anc_hw)
                    gy = abs(w_xy[i, 1] - anc_cy) - (hh_mm[i] + anc_hh)
                    if gx < 0.0 and gy < 0.0:
                        col0 = True
                    if gx < 0.30 and gy < 0.30:
                        col300 = True
                for oi in obs_idx:
                    olay_same = float(s["fixed_pose"][oi, 4]) >= 0.0
                    if olay_same == bool(p_same[i]) or abs(float(s["fixed_pose"][oi, 4])) < 0.1:
                        ocx, ocy = float(s["fixed_pose"][oi, 0]) * 10.0, float(s["fixed_pose"][oi, 1]) * 10.0
                        ohw, ohh = 0.5 * float(s["intrinsic_lw"][oi, 0]) * 10.0, 0.5 * float(s["intrinsic_lw"][oi, 1]) * 10.0
                        gx = abs(w_xy[i, 0] - ocx) - (hw_mm[i] + ohw)
                        gy = abs(w_xy[i, 1] - ocy) - (hh_mm[i] + ohh)
                        if gx < 0.0 and gy < 0.0:
                            col0 = True
                        if gx < 0.30 and gy < 0.30:
                            col300 = True
                for j in range(i + 1, n_mov):
                    if bool(p_same[i]) == bool(p_same[j]):
                        gx = abs(w_xy[i, 0] - w_xy[j, 0]) - (hw_mm[i] + hw_mm[j])
                        gy = abs(w_xy[i, 1] - w_xy[j, 1]) - (hh_mm[i] + hh_mm[j])
                        if gx < 0.0 and gy < 0.0:
                            col0 = True
                        if gx < 0.30 and gy < 0.30:
                            col300 = True
                if col0 and col300:
                    break
            sub_has_col_0mm.append(1.0 if col0 else 0.0)
            sub_has_col_300um.append(1.0 if col300 else 0.0)

    out = {
        "median_centroid_err_mm": round(float(np.median(centroid_errs_mm)), 3),
        "mean_centroid_err_mm": round(float(np.mean(centroid_errs_mm)), 3),
        "dist_mae_mm": round(float(np.mean(dist_errs_mm)), 3),
        "orient_cos_sim": round(float(np.mean(orient_cos_sims)), 4),
        "z_exact_acc": round(float(np.mean(z_exact_matches)), 4),
        "layer_acc": round(float(np.mean(layer_matches)), 4),
        "polarity_facing_rate": round(float(np.mean(polarity_oks)), 4),
        "collision_rate_0mm": round(float(np.mean(sub_has_col_0mm)), 4),
        "collision_rate_300um": round(float(np.mean(sub_has_col_300um)), 4),
    }
    gate_rank, comp_score = compute_flow_ckpt_selection_key(out)
    out["passes_ckpt_gate"] = gate_rank == 0
    out["ckpt_composite_score"] = comp_score
    return out


def export_and_verify_v3_ctmc_onnx(
    model: SubcircuitFlowPlacerV3,
    test_samples: List[Dict[str, Any]],
    onnx_path: Path,
) -> Dict[str, Any]:
    model_cpu = model.to("cpu").eval()
    s0 = test_samples[0]
    c0, a0 = build_flow_cond_and_adj(s0)
    f0 = s0["fixed_pose"]
    xy0 = np.zeros((8, s0["n_total"], 2), dtype=np.float32)
    z0 = np.zeros((8, s0["n_total"], 9), dtype=np.float32)
    z0[:, 1 : 1 + s0["n_mov"], MASK_POSE_TOKEN] = 1.0
    ts0 = make_ts_embedding_np(0.5, 0.5, T_EMBED_DIM)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = onnx_path.with_suffix(".onnx.tmp")
    torch.onnx.export(
        model_cpu,
        (
            torch.from_numpy(c0),
            torch.from_numpy(f0),
            torch.from_numpy(xy0),
            torch.from_numpy(z0),
            torch.from_numpy(ts0),
            torch.from_numpy(a0),
        ),
        str(tmp),
        dynamo=False,
        opset_version=17,
        do_constant_folding=True,
        input_names=["cond_feats", "fixed_pose", "mov_xy_t", "mov_z_oh", "ts_embed", "adj"],
        output_names=["v_xy", "z_logits"],
        dynamic_axes={
            "cond_feats": {0: "num_nodes"},
            "fixed_pose": {0: "num_nodes"},
            "mov_xy_t": {0: "batch_k", 1: "num_nodes"},
            "mov_z_oh": {0: "batch_k", 1: "num_nodes"},
            "adj": {1: "num_nodes", 2: "num_nodes"},
            "v_xy": {0: "batch_k", 1: "num_nodes"},
            "z_logits": {0: "batch_k", 1: "num_nodes"},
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
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    max_diff_v = 0.0
    max_diff_z = 0.0
    rng = np.random.default_rng(7)
    with torch.no_grad():
        for s in test_samples[:16]:
            cs, as_ = build_flow_cond_and_adj(s)
            fs = s["fixed_pose"]
            xys = rng.standard_normal((8, s["n_total"], 2), dtype=np.float32) * 0.25
            xys[:, 0] = 0.0
            zs = np.zeros((8, s["n_total"], 9), dtype=np.float32)
            toks = rng.integers(0, 9, size=(8, s["n_mov"]))
            for ki in range(8):
                zs[ki, 1 + np.arange(s["n_mov"]), toks[ki]] = 1.0
            ts = make_ts_embedding_np(0.35, 0.50, T_EMBED_DIM)
            pt_v, pt_z = model_cpu(
                torch.from_numpy(cs), torch.from_numpy(fs), torch.from_numpy(xys),
                torch.from_numpy(zs), torch.from_numpy(ts), torch.from_numpy(as_),
            )
            ov, oz = sess.run(None, {
                "cond_feats": cs, "fixed_pose": fs, "mov_xy_t": xys,
                "mov_z_oh": zs, "ts_embed": ts, "adj": as_,
            })
            max_diff_v = max(max_diff_v, float(np.max(np.abs(pt_v.numpy() - ov))))
            max_diff_z = max(max_diff_z, float(np.max(np.abs(pt_z.numpy() - oz))))

    return {
        "onnx_path": str(onnx_path),
        "size_bytes": int(size_bytes),
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
        "opset": 17,
        "op_types": op_types,
        "non_safe_ops": non_safe,
        "max_abs_diff_v": max_diff_v,
        "max_abs_diff_z": max_diff_z,
        "max_abs_diff_all": max(max_diff_v, max_diff_z),
    }


def export_and_verify_5d_onnx_standalone(
    model: SubcircuitFlowPlacer,
    test_samples: List[Dict[str, Any]],
    onnx_path: Path,
) -> Dict[str, Any]:
    model_cpu = model.to("cpu").eval()
    s0 = test_samples[0]
    c0, a0 = build_flow_cond_and_adj(s0)
    f0 = s0["fixed_pose"]
    y0 = np.zeros((8, s0["n_total"], 5), dtype=np.float32)
    te0 = make_time_embedding_np(0.5, T_EMBED_DIM)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = onnx_path.with_suffix(".onnx.tmp")
    torch.onnx.export(
        model_cpu,
        (
            torch.from_numpy(c0),
            torch.from_numpy(f0),
            torch.from_numpy(y0),
            torch.from_numpy(te0),
            torch.from_numpy(a0),
        ),
        str(tmp),
        dynamo=False,
        opset_version=17,
        do_constant_folding=True,
        input_names=["cond_feats", "fixed_pose", "mov_y_t", "t_embed", "adj"],
        output_names=["v_pred"],
        dynamic_axes={
            "cond_feats": {0: "num_nodes"},
            "fixed_pose": {0: "num_nodes"},
            "mov_y_t": {0: "batch_k", 1: "num_nodes"},
            "adj": {1: "num_nodes", 2: "num_nodes"},
            "v_pred": {0: "batch_k", 1: "num_nodes"},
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
    rng = np.random.default_rng(7)
    with torch.no_grad():
        for s in test_samples[:16]:
            cs, as_ = build_flow_cond_and_adj(s)
            fs = s["fixed_pose"]
            ys = rng.standard_normal((8, s["n_total"], 5), dtype=np.float32) * 0.25
            ys[:, 0] = 0.0
            te = make_time_embedding_np(0.35, T_EMBED_DIM)
            pt = model_cpu(torch.from_numpy(cs), torch.from_numpy(fs), torch.from_numpy(ys), torch.from_numpy(te), torch.from_numpy(as_))
            ov = sess.run(None, {"cond_feats": cs, "fixed_pose": fs, "mov_y_t": ys, "t_embed": te, "adj": as_})[0]
            max_diff = max(max_diff, float(np.max(np.abs(pt.numpy() - ov))))

    return {
        "onnx_path": str(onnx_path),
        "size_bytes": int(size_bytes),
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
        "opset": 17,
        "op_types": op_types,
        "non_safe_ops": non_safe,
        "max_abs_diff_all": max_diff,
    }


def train_ctmc(args: argparse.Namespace, train_s: List[Dict[str, Any]], val_s: List[Dict[str, Any]], test_s: List[Dict[str, Any]], device: torch.device, out_dir: Path) -> Dict[str, Any]:
    print(f"[FlowV3-CTMC] Training 2D + C4xZ2 Mask CTMC (H={args.hidden_dim}, L={args.num_layers}) on {device} for {args.epochs} epochs", flush=True)
    model = SubcircuitFlowPlacerV3(
        cond_dim=FLOW_COND_DIM, hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=0.08
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1.5e-5)
    rng = np.random.default_rng(args.seed)

    ckpt_path = out_dir / "best_flow_v3_ctmc.pt"
    best_sel_key: Tuple[int, float] = (2, 999.0)
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_s))
        ep_loss = 0.0
        n_b = 0

        for start in range(0, len(order), args.batch_size):
            idxs = order[start : start + args.batch_size]
            chunk = [train_s[int(i)] for i in idxs]
            batch = collate_v3_ctmc_batch(chunk, rng=rng, augment_c4=True)

            cond = batch["cond"].to(device)
            adj = batch["adj"].to(device)
            fixed_p = batch["fixed_pose"].to(device)
            xy1 = batch["xy1"].to(device)
            z1 = batch["z1"].to(device)
            y1 = batch["y1"].to(device)
            nm = batch["node_mask"].to(device)
            mm = batch["mov_mask"].to(device)
            pm = batch["polarity_mask"].to(device)
            pair_edges = batch["pair_edges"].to(device)
            chain_links = batch["chain_links"].to(device)

            bsz, n_nodes, _ = cond.shape
            mm_e = mm.unsqueeze(-1)

            # Independent dual-clock (t, s): 25% t->1 bias; 15% s=0 (all masked) + 15% s=1 (full pose xy-refine) + 70% U(0,1)
            u_t = torch.rand(bsz, 1, device=device)
            t = torch.where(torch.rand(bsz, 1, device=device) < 0.25, 1.0 - u_t * u_t, u_t)
            t_exp = t.unsqueeze(-1)  # [B, 1, 1]

            s_raw = torch.rand(bsz, 1, device=device)
            s_mode = torch.rand(bsz, 1, device=device)
            s = torch.where(s_mode < 0.15, torch.zeros_like(s_raw), torch.where(s_mode < 0.30, torch.ones_like(s_raw), s_raw))

            # Continuous 2D OT-CFM linear interpolation
            x0 = sample_v3_x0_like(cond, temp=1.0) * mm_e
            xt = (1.0 - t_exp) * x0 + t_exp * xy1
            v_star = (xy1 - x0) * mm_e

            # Discrete Mask CTMC state: reveal z1 with prob s, else mask ⊥ (8)
            hidden = (mm > 0.5) & (torch.rand((bsz, n_nodes), device=device) >= s)
            z_in = torch.where(hidden, torch.full_like(z1, MASK_POSE_TOKEN), z1)
            z_oh = F.one_hot(z_in, num_classes=9).float() * mm_e
            ts_emb = make_ts_embedding_torch(t, s, T_EMBED_DIM)

            opt.zero_grad(set_to_none=True)
            v_pred, z_logits = model.forward_batch(cond, fixed_p, xt, z_oh, ts_emb, adj, node_mask=nm)

            # 1. 2D velocity MSE + Huber + clean xy Smooth-L1
            diff_v = (v_pred - v_star) * mm_e
            loss_mse = (diff_v ** 2).sum() / (mm.sum() * 2.0 + 1e-6)
            loss_huber = F.smooth_l1_loss(v_pred * mm_e, v_star * mm_e, beta=0.02, reduction="sum") / (mm.sum() * 2.0 + 1e-6)
            xy_hat_1 = (xt + (1.0 - t_exp) * v_pred) * mm_e
            loss_clean_xy = F.smooth_l1_loss(xy_hat_1 * mm_e, xy1 * mm_e, beta=0.02, reduction="sum") / (mm.sum() * 2.0 + 1e-6)

            # 2. Masked 8-state C4xZ2 CE on polarity-valid nodes + layer-only BCE on fallback nodes!
            hid_f = hidden.float()
            pol_hid = mm * pm * hid_f
            fb_hid = mm * (1.0 - pm) * hid_f
            # Also mild 0.15 auxiliary CE on revealed nodes to keep posterior head crisp across s in [0,1]
            pol_all = mm * pm * (hid_f + 0.15 * (1.0 - hid_f))

            log_p8 = F.log_softmax(z_logits.float(), dim=-1)
            ce_node = -log_p8.gather(-1, z1.clamp(0, 7).unsqueeze(-1)).squeeze(-1)
            loss_z_ce = (ce_node * pol_all).sum() / (pol_all.sum() + 1e-6)

            # Layer-only BCE for fallback nodes (never supervises orientation!)
            if float(fb_hid.sum().item()) > 0.0:
                p8 = torch.softmax(z_logits.float(), dim=-1)
                p_same = p8[..., 0:4].sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)
                y_same = (z1 < 4).float()
                lay_bce = -(y_same * p_same.log() + (1.0 - y_same) * (1.0 - p_same).log())
                loss_fb_lay = (lay_bce * fb_hid).sum() / (fb_hid.sum() + 1e-6)
            else:
                loss_fb_lay = torch.zeros((), device=device)

            # 3. Clean-state full physics repulsion (per-graph t-weighted!) using predicted discrete pose expectation
            p8_soft = torch.softmax(z_logits.float(), dim=-1)
            cs_lay_hat = torch.matmul(p8_soft, model.z_pose_lut[:8])  # [B, N, 3]
            y_hat_5 = torch.cat([xy_hat_1, cs_lay_hat], dim=-1) * mm_e
            loss_rep, loss_sym, loss_chain = compute_clean_state_physics_losses(
                cond, fixed_p, y_hat_5, y1, nm, mm, pair_edges, chain_links, t=t, t_rep_thresh=0.80
            )

            loss = (
                6.0 * loss_mse
                + 1.0 * loss_huber
                + 1.5 * loss_clean_xy
                + 0.45 * loss_z_ce
                + 0.20 * loss_fb_lay
                + 0.25 * loss_rep
                + 0.30 * loss_sym
                + 0.40 * loss_chain
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            ep_loss += float(loss.item())
            n_b += 1

        sched.step()
        if ep % args.eval_every == 0 or ep == args.epochs or ep == 1:
            vm = evaluate_v3_ctmc_validation(model, val_s[: min(500, len(val_s))], device, steps=16, temp_xy=0.15)
            sel_key = compute_flow_ckpt_selection_key(vm)
            if sel_key < best_sel_key:
                best_sel_key = sel_key
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "model_type": "SubcircuitFlowPlacerV3",
                        "cond_dim": FLOW_COND_DIM,
                        "hidden_dim": args.hidden_dim,
                        "num_layers": args.num_layers,
                        "epoch": ep,
                        "val_metrics": vm,
                        "selection_key": list(sel_key),
                    },
                    ckpt_path,
                )
            print(
                f"  [FlowV3-CTMC Ep {ep:2d}/{args.epochs}] loss={ep_loss/max(1,n_b):.4f} "
                f"med={vm['median_centroid_err_mm']:.3f}mm z_acc={100*vm['z_exact_acc']:.1f}% "
                f"cos={vm['orient_cos_sim']:.3f} pol={100*vm['polarity_facing_rate']:.1f}% "
                f"lay={100*vm['layer_acc']:.1f}% col0={100*vm['collision_rate_0mm']:.1f}% "
                f"gate={'PASS' if vm['passes_ckpt_gate'] else 'FAIL'} comp={vm['ckpt_composite_score']:.3f}",
                flush=True,
            )
        else:
            print(f"  [FlowV3-CTMC Ep {ep:2d}/{args.epochs}] loss={ep_loss/max(1,n_b):.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    best_model = SubcircuitFlowPlacerV3(
        cond_dim=ckpt["cond_dim"], hidden_dim=ckpt["hidden_dim"], num_layers=ckpt["num_layers"], dropout=0.08
    )
    best_model.load_state_dict(ckpt["state_dict"])
    best_model.to(device)

    full_val = evaluate_v3_ctmc_validation(best_model, val_s, device, steps=16, temp_xy=0.15)
    full_test = evaluate_v3_ctmc_validation(best_model, test_s, device, steps=16, temp_xy=0.15)
    onnx_info = export_and_verify_v3_ctmc_onnx(best_model, test_s, out_dir / "subcircuit_flow_v3_ctmc.onnx")
    summary = {
        "mode": "ctmc",
        "train_elapsed_sec": round(time.perf_counter() - t0, 1),
        "best_epoch": int(ckpt["epoch"]),
        "val_metrics": full_val,
        "test_metrics": full_test,
        "onnx_verification": onnx_info,
    }
    (out_dir / "flow_v3_ctmc_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[FlowV3-CTMC DONE] test={json.dumps(full_test)} onnx_mb={onnx_info['size_mb']} diff={onnx_info['max_abs_diff_all']:.2e} unsafe={onnx_info['non_safe_ops']}", flush=True)
    return summary


def train_5d_fixed_baseline(args: argparse.Namespace, train_s: List[Dict[str, Any]], val_s: List[Dict[str, Any]], test_s: List[Dict[str, Any]], device: torch.device, out_dir: Path) -> Dict[str, Any]:
    print(f"[FlowV3-5D] Training P0-repaired 5D Baseline (H={args.hidden_dim}, L={args.num_layers}) on {device} for {args.epochs} epochs", flush=True)
    model = SubcircuitFlowPlacer(
        cond_dim=FLOW_COND_DIM, hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=0.08
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1.5e-5)
    vel_w = torch.tensor([6.0, 6.0, 1.5, 1.5, 0.8], device=device)
    rng = np.random.default_rng(args.seed + 100)

    ckpt_path = out_dir / "best_flow_v3_5d_baseline.pt"
    best_sel_key: Tuple[int, float] = (2, 999.0)
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_s))
        ep_loss = 0.0
        n_b = 0

        for start in range(0, len(order), args.batch_size):
            idxs = order[start : start + args.batch_size]
            chunk = [train_s[int(i)] for i in idxs]
            batch = collate_flow_batch(chunk, rng=rng, augment_d4=True, allow_mirror=False)

            cond = batch["cond"].to(device)
            adj = batch["adj"].to(device)
            fixed_p = batch["fixed_pose"].to(device)
            y1 = batch["y1"].to(device)
            nm = batch["node_mask"].to(device)
            mm = batch["mov_mask"].to(device)
            pm = batch["polarity_mask"].to(device)
            pair_edges = batch["pair_edges"].to(device)
            chain_links = batch["chain_links"].to(device)

            bsz = cond.shape[0]
            u_t = torch.rand(bsz, 1, device=device)
            t = torch.where(torch.rand(bsz, 1, device=device) < 0.25, 1.0 - u_t * u_t, u_t)
            t_exp = t.unsqueeze(-1)

            z0 = sample_z0_like(cond, temp=1.0) * mm.unsqueeze(-1)
            yt = (1.0 - t_exp) * z0 + t_exp * y1
            v_star = (y1 - z0) * mm.unsqueeze(-1)
            t_emb = make_time_embedding_torch(t, T_EMBED_DIM)

            opt.zero_grad(set_to_none=True)
            v_pred = model.forward_batch(cond, fixed_p, yt, t_emb, adj, node_mask=nm)

            mm_e = mm.unsqueeze(-1)
            pm_e = (mm * pm).unsqueeze(-1)
            dim_mask = torch.cat([mm_e, mm_e, pm_e, pm_e, mm_e], dim=-1)
            diff_v = (v_pred - v_star) * dim_mask
            loss_mse = ((diff_v ** 2) * vel_w).sum() / (dim_mask.sum() + 1e-6)
            loss_huber = F.smooth_l1_loss(v_pred[..., 0:2] * mm_e, v_star[..., 0:2] * mm_e, beta=0.02, reduction="sum") / (mm.sum() * 2.0 + 1e-6)
            y_hat_1 = (yt + (1.0 - t_exp) * v_pred) * mm_e
            loss_clean_xy = F.smooth_l1_loss(y_hat_1[..., 0:2] * mm_e, y1[..., 0:2] * mm_e, beta=0.02, reduction="sum") / (mm.sum() * 2.0 + 1e-6)

            u_hat = y_hat_1[..., 2:4] / torch.sqrt((y_hat_1[..., 2:4] ** 2).sum(dim=-1, keepdim=True) + 1e-6)
            u_gt = y1[..., 2:4] / torch.sqrt((y1[..., 2:4] ** 2).sum(dim=-1, keepdim=True) + 1e-6)
            pol_active = mm * pm
            cos_err = (1.0 - (u_hat * u_gt).sum(dim=-1)) * pol_active * (0.2 + 0.8 * t)
            loss_orient = cos_err.sum() / (pol_active.sum() + 1e-6)

            loss_rep, loss_sym, loss_chain = compute_clean_state_physics_losses(
                cond, fixed_p, y_hat_1, y1, nm, mm, pair_edges, chain_links, t=t, t_rep_thresh=0.80
            )
            loss = loss_mse + 0.8 * loss_huber + 1.2 * loss_clean_xy + 0.40 * loss_orient + 0.25 * loss_rep + 0.35 * loss_sym + 0.40 * loss_chain
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            ep_loss += float(loss.item())
            n_b += 1

        sched.step()
        if ep % args.eval_every == 0 or ep == args.epochs or ep == 1:
            vm = evaluate_flow_validation(model, val_s[: min(500, len(val_s))], device, steps=16, temp=0.15)
            sel_key = compute_flow_ckpt_selection_key(vm)
            if sel_key < best_sel_key:
                best_sel_key = sel_key
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "model_type": "SubcircuitFlowPlacer5D",
                        "cond_dim": FLOW_COND_DIM,
                        "hidden_dim": args.hidden_dim,
                        "num_layers": args.num_layers,
                        "epoch": ep,
                        "val_metrics": vm,
                        "selection_key": list(sel_key),
                    },
                    ckpt_path,
                )
            print(
                f"  [FlowV3-5D Ep {ep:2d}/{args.epochs}] loss={ep_loss/max(1,n_b):.4f} "
                f"med={vm['median_centroid_err_mm']:.3f}mm cos={vm['orient_cos_sim']:.3f} "
                f"pol={100*vm['polarity_facing_rate']:.1f}% lay={100*vm['layer_acc']:.1f}% "
                f"col0={100*vm['collision_rate_0mm']:.1f}% gate={'PASS' if vm['passes_ckpt_gate'] else 'FAIL'} comp={vm['ckpt_composite_score']:.3f}",
                flush=True,
            )
        else:
            print(f"  [FlowV3-5D Ep {ep:2d}/{args.epochs}] loss={ep_loss/max(1,n_b):.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    best_model = SubcircuitFlowPlacer(
        cond_dim=ckpt["cond_dim"], hidden_dim=ckpt["hidden_dim"], num_layers=ckpt["num_layers"], dropout=0.08
    )
    best_model.load_state_dict(ckpt["state_dict"])
    best_model.to(device)

    full_val = evaluate_flow_validation(best_model, val_s, device, steps=16, temp=0.15)
    full_test = evaluate_flow_validation(best_model, test_s, device, steps=16, temp=0.15)
    onnx_info = export_and_verify_5d_onnx_standalone(best_model, test_s, out_dir / "subcircuit_flow_v3_5d_baseline.onnx")
    summary = {
        "mode": "baseline5d",
        "train_elapsed_sec": round(time.perf_counter() - t0, 1),
        "best_epoch": int(ckpt["epoch"]),
        "val_metrics": full_val,
        "test_metrics": full_test,
        "onnx_verification": onnx_info,
    }
    (out_dir / "flow_v3_5d_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[FlowV3-5D DONE] test={json.dumps(full_test)} onnx_mb={onnx_info['size_mb']} diff={onnx_info['max_abs_diff_all']:.2e} unsafe={onnx_info['non_safe_ops']}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train V3 Flow models (CTMC and/or P0-fixed 5D) and export ONNX.")
    parser.add_argument("--mode", choices=["ctmc", "baseline5d", "both"], default="both")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=7)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--max-samples", type=int, default=0, help="Limit samples for fast CPU smoke test")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (data_dir / "v3_layout_train.pkl").open("rb") as f:
        train_s = pickle.load(f)
    with (data_dir / "v3_layout_val.pkl").open("rb") as f:
        val_s = pickle.load(f)
    with (data_dir / "v3_layout_test.pkl").open("rb") as f:
        test_s = pickle.load(f)

    if args.max_samples > 0:
        train_s = train_s[: args.max_samples]
        val_s = val_s[: max(8, args.max_samples // 2)]
        test_s = test_s[: max(8, args.max_samples // 2)]

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.mode in ("ctmc", "both"):
        train_ctmc(args, train_s, val_s, test_s, device, out_dir)
    if args.mode in ("baseline5d", "both"):
        train_5d_fixed_baseline(args, train_s, val_s, test_s, device, out_dir)


if __name__ == "__main__":
    main()
