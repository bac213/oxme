"""Stage D-Train (GPU): Train Conditional OT-CFM `SubcircuitFlowPlacer` and export ONNX.

Enforces the GPU Courtesy Rule before allocating CUDA memory.
Trains with straight linear OT-CFM trajectories, Huber+MSE velocity loss,
clean-state overlap/anchor-keepout repulsion, symmetric pair consistency,
RC/LC chain monotonicity, and 8x D4 geometric augmentation.
"""

from __future__ import annotations

import argparse
import json
import math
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

from .common import (
    ARTIFACTS_DIR,
    CHECKPOINTS_DIR,
    DATA_DIR,
    load_gnn_lab_module,
    update_status,
)
from .layout_tensors import (
    FLOW_COND_DIM,
    NUM_RELATIONS_GEN,
    apply_c4_rotation,
    apply_d4_sample,
    build_flow_cond_and_adj,
)
from .model_critic import abs_relu, clamp01_safe
from .model_flow import (
    SIGMA_CS,
    SIGMA_LAY,
    SIGMA_XY,
    T_EMBED_DIM,
    SubcircuitFlowPlacer,
    make_flow_z0_mean_torch,
    make_time_embedding_np,
    make_time_embedding_torch,
)
from .train_critic import check_gpu_available_for_training, maybe_refresh_priors


def collate_flow_batch(
    samples: List[Dict[str, Any]],
    rng: Optional[np.random.Generator] = None,
    augment_d4: bool = False,
    allow_mirror: bool = False,
) -> Dict[str, torch.Tensor]:
    bsz = len(samples)
    n_max = max(s["n_total"] for s in samples)

    cond_b = np.zeros((bsz, n_max, FLOW_COND_DIM), dtype=np.float32)
    adj_b = np.zeros((bsz, NUM_RELATIONS_GEN, n_max, n_max), dtype=np.float32)
    fixed_b = np.zeros((bsz, n_max, 5), dtype=np.float32)
    y1_b = np.zeros((bsz, n_max, 5), dtype=np.float32)
    node_mask_b = np.zeros((bsz, n_max), dtype=np.float32)
    mov_mask_b = np.zeros((bsz, n_max), dtype=np.float32)
    pol_mask_b = np.zeros((bsz, n_max), dtype=np.float32)

    # Extra metadata for physics losses: pairs and chain links
    pair_edges: List[Tuple[int, int, int]] = []   # (b, 1+idx_a, 1+idx_b)
    chain_links: List[Tuple[int, int, int]] = []  # (b, 1+inner_idx, 1+outer_idx)

    for b, s in enumerate(samples):
        if augment_d4 and rng is not None:
            sym = int(rng.integers(8 if allow_mirror else 4))
            if sym != 0:
                s = apply_d4_sample(s, sym, allow_mirror=allow_mirror)

        nt = s["n_total"]
        np_mov = s["n_mov"]
        cond, adj = build_flow_cond_and_adj(s)
        cond_b[b, :nt] = cond
        adj_b[b, :, :nt, :nt] = adj
        fixed_b[b, :nt] = s["fixed_pose"]
        y1_b[b, 1 : 1 + np_mov] = s["y_gt"]
        node_mask_b[b, :nt] = 1.0
        mov_mask_b[b, 1 : 1 + np_mov] = 1.0
        pv = s.get("polarity_valid")
        if pv is not None:
            pol_mask_b[b, 1 : 1 + np_mov] = np.asarray(pv, dtype=np.float32)[:np_mov]
        else:
            pol_mask_b[b, 1 : 1 + np_mov] = 1.0

        for a_i, b_i in s.get("pairs", []):
            pair_edges.append((b, 1 + a_i, 1 + b_i))
        # Only supervise chain order when GT itself obeys d_inner <= d_outer + 0.02
        y_gt = s["y_gt"]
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
        "y1": torch.from_numpy(y1_b),
        "node_mask": torch.from_numpy(node_mask_b),
        "mov_mask": torch.from_numpy(mov_mask_b),
        "polarity_mask": torch.from_numpy(pol_mask_b),
        "pair_edges": torch.tensor(pair_edges, dtype=torch.long) if pair_edges else torch.zeros((0, 3), dtype=torch.long),
        "chain_links": torch.tensor(chain_links, dtype=torch.long) if chain_links else torch.zeros((0, 3), dtype=torch.long),
    }


def sample_z0_like(
    cond: torch.Tensor,
    temp: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    mu_0 = make_flow_z0_mean_torch(cond)
    z = torch.randn(mu_0.shape, device=cond.device, generator=generator)
    scale = torch.tensor([SIGMA_XY, SIGMA_XY, SIGMA_CS, SIGMA_CS, SIGMA_LAY], device=cond.device)
    m_mask = cond[..., 33:34]
    return (mu_0 + float(temp) * z * scale) * m_mask


def compute_clean_state_physics_losses(
    cond: torch.Tensor,
    fixed_pose: torch.Tensor,
    y_hat_1: torch.Tensor,
    y1: torch.Tensor,
    node_mask: torch.Tensor,
    mov_mask: torch.Tensor,
    pair_edges: torch.Tensor,
    chain_links: torch.Tensor,
    t: Optional[torch.Tensor] = None,
    t_rep_thresh: float = 0.80,
    usable_margin_10mm: float = 2.2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute differentiable soft overlap repulsion (anchor + movable-movable + fixed obstacles +
    board usable boundary), symmetric pair consistency, and RC/LC chain ordering penalty on y_hat_1.

    Per-graph time weighting: when `t` ([B, 1] or [B]) is supplied, each graph's repulsion is weighted
    strictly by its OWN `t_b > t_rep_thresh`, guaranteeing zero repulsion gradient on low-t noisy graphs.
    """
    bsz, n_nodes, _ = cond.shape
    m_mask = mov_mask.unsqueeze(-1)  # [B, N, 1]
    pin_xy = cond[..., 39:41]
    lw = cond[..., 36:38]
    anchor_hw = cond[..., 48:50]
    obs_mask = cond[..., 35] * node_mask  # [B, N], node_type == 3 (fixed obstacle)

    mov_world_xy = pin_xy + y_hat_1[..., 0:2]
    mov_world_pose = torch.cat([mov_world_xy, y_hat_1[..., 2:5]], dim=-1)
    pose_1 = m_mask * mov_world_pose + (1.0 - m_mask) * fixed_pose

    xy = pose_1[..., 0:2]
    cs = pose_1[..., 2:4]
    lay = pose_1[..., 4:5]
    u = cs / torch.sqrt((cs * cs).sum(dim=-1, keepdim=True) + 1e-6)
    abs_ux = abs_relu(u[..., 0:1])
    abs_uy = abs_relu(u[..., 1:2])
    w_eff = abs_ux * lw[..., 0:1] + abs_uy * lw[..., 1:2]
    h_eff = abs_uy * lw[..., 0:1] + abs_ux * lw[..., 1:2]

    mov_cnt_b = mov_mask.sum(dim=1).clamp_min(1.0)  # [B]

    # 1a. Movable-Anchor keepout repulsion (per-graph [B])
    anc_xy = fixed_pose[:, 0:1, 0:2]  # [B, 1, 2]
    anc_lay = fixed_pose[:, 0:1, 4:5]  # [B, 1, 1] (typically +1.0)
    ov_ax = torch.relu(0.5 * (anchor_hw[..., 0:1] + w_eff) + 0.03 - abs_relu(xy[..., 0:1] - anc_xy[..., 0:1]))
    ov_ay = torch.relu(0.5 * (anchor_hw[..., 1:2] + h_eff) + 0.03 - abs_relu(xy[..., 1:2] - anc_xy[..., 1:2]))
    same_anc = clamp01_safe(0.5 * (1.0 + lay * anc_lay))
    anc_rep_b = (ov_ax * ov_ay * same_anc * m_mask).squeeze(-1).sum(dim=1) / mov_cnt_b

    # 1b. Pairwise overlap matrix [B, N, N] (reused for movable-movable and movable-obstacle)
    dxy_ij = xy.unsqueeze(2) - xy.unsqueeze(1)  # [B, N, N, 2]
    abs_dx = abs_relu(dxy_ij[..., 0])
    abs_dy = abs_relu(dxy_ij[..., 1])
    req_x = 0.5 * (w_eff.squeeze(-1).unsqueeze(2) + w_eff.squeeze(-1).unsqueeze(1)) + 0.03
    req_y = 0.5 * (h_eff.squeeze(-1).unsqueeze(2) + h_eff.squeeze(-1).unsqueeze(1)) + 0.03
    ov_area_ij = torch.relu(req_x - abs_dx) * torch.relu(req_y - abs_dy)  # [B, N, N]

    lay_s = lay.squeeze(-1)  # [B, N]
    # Non-negative same-layer factor; through-hole obstacle with lay_j == 0 receives weight 1.0
    is_all_lay_j = clamp01_safe(1.0 - abs_relu(lay_s.unsqueeze(1)))
    same_lay_ij = clamp01_safe(0.5 * (1.0 + lay_s.unsqueeze(2) * lay_s.unsqueeze(1)) + 0.5 * is_all_lay_j)

    eye = torch.eye(n_nodes, device=cond.device, dtype=cond.dtype).unsqueeze(0)
    mov_mov_mask = mov_mask.unsqueeze(2) * mov_mask.unsqueeze(1) * (1.0 - eye)
    # Divide by 2 to count unordered pairs once, normalize per movable node
    mov_mov_rep_b = 0.5 * (ov_area_ij * same_lay_ij * mov_mov_mask).sum(dim=(1, 2)) / mov_cnt_b

    # 1c. Movable-Fixed Obstacle repulsion (node_type == 3)
    mov_obs_mask = mov_mask.unsqueeze(2) * obs_mask.unsqueeze(1)
    obs_rep_b = (ov_area_ij * same_lay_ij * mov_obs_mask).sum(dim=(1, 2)) / mov_cnt_b

    # 1d. Board / usable boundary soft keep-in penalty (canonical +/- 22 mm around anchor)
    lim_x = 0.5 * anchor_hw[..., 0:1] + float(usable_margin_10mm)
    lim_y = 0.5 * anchor_hw[..., 1:2] + float(usable_margin_10mm)
    ov_bx = torch.relu(abs_relu(xy[..., 0:1] - anc_xy[..., 0:1]) + 0.5 * w_eff - lim_x)
    ov_by = torch.relu(abs_relu(xy[..., 1:2] - anc_xy[..., 1:2]) + 0.5 * h_eff - lim_y)
    bound_rep_b = ((ov_bx * ov_bx + ov_by * ov_by) * m_mask).squeeze(-1).sum(dim=1) / mov_cnt_b

    rep_per_graph = (anc_rep_b + mov_mov_rep_b + obs_rep_b + 0.5 * bound_rep_b) * 10.0  # [B]
    if t is not None:
        t_flat = t.reshape(bsz)
        w_t = (t_flat > float(t_rep_thresh)).to(rep_per_graph.dtype)
        loss_rep = (rep_per_graph * w_t).mean()
    else:
        loss_rep = rep_per_graph.mean()

    # 3. Symmetric pair consistency
    if pair_edges.shape[0] > 0:
        pb, pa, pc = pair_edges[:, 0], pair_edges[:, 1], pair_edges[:, 2]
        pred_diff = y_hat_1[pb, pa, 0:4] - y_hat_1[pb, pc, 0:4]
        gt_diff = y1[pb, pa, 0:4] - y1[pb, pc, 0:4]
        loss_sym = F.smooth_l1_loss(pred_diff, gt_diff, beta=0.05)
    else:
        loss_sym = torch.zeros((), device=cond.device)

    # 4. RC/LC chain radial order loss
    if chain_links.shape[0] > 0:
        cb, ci, cj = chain_links[:, 0], chain_links[:, 1], chain_links[:, 2]
        di = torch.sqrt((y_hat_1[cb, ci, 0:2] ** 2).sum(dim=-1) + 1e-6)
        dj = torch.sqrt((y_hat_1[cb, cj, 0:2] ** 2).sum(dim=-1) + 1e-6)
        loss_chain = F.relu(di - dj + 0.02).mean()
    else:
        loss_chain = torch.zeros((), device=cond.device)

    return loss_rep, loss_sym, loss_chain


@torch.no_grad()
def sample_heun_batch(
    model: SubcircuitFlowPlacer,
    cond: torch.Tensor,
    fixed_pose: torch.Tensor,
    adj: torch.Tensor,
    node_mask: torch.Tensor,
    mov_mask: torch.Tensor,
    steps: int = 16,
    temp: float = 0.15,
    seed: int = 1234,
) -> torch.Tensor:
    """Integrate dx/dt = v_theta(y_t, t) from t=0 to t=1 using Heun (RK2) ODE solver."""
    model.eval()
    gen = torch.Generator(device=cond.device)
    gen.manual_seed(seed)
    y = sample_z0_like(cond, temp=temp, generator=gen) * mov_mask.unsqueeze(-1)
    dt = 1.0 / float(steps)
    bsz = cond.shape[0]

    for k in range(steps):
        t0 = k * dt
        t0_tensor = torch.full((bsz, 1), t0, device=cond.device, dtype=cond.dtype)
        te0 = make_time_embedding_torch(t0_tensor, T_EMBED_DIM)
        v0 = model.forward_batch(cond, fixed_pose, y, te0, adj, node_mask=node_mask)

        if k == steps - 1:
            y = y + dt * v0
        else:
            y_pred = y + dt * v0
            t1_tensor = torch.full((bsz, 1), (k + 1) * dt, device=cond.device, dtype=cond.dtype)
            te1 = make_time_embedding_torch(t1_tensor, T_EMBED_DIM)
            v1 = model.forward_batch(cond, fixed_pose, y_pred, te1, adj, node_mask=node_mask)
            y = y + 0.5 * dt * (v0 + v1)
        y = y * mov_mask.unsqueeze(-1)
    return y


def compute_flow_ckpt_selection_key(vm: Dict[str, Any]) -> Tuple[int, float]:
    """Multi-metric checkpoint selection gate (position + rotation/polarity + layer + collision).

    Returns (gate_rank, composite_score) where lower is strictly better:
    - gate_rank = 0 if all physical sanity gates pass (prevents rotation/polarity/collision collapse)
    - gate_rank = 1 otherwise
    """
    med_err = float(vm.get("median_centroid_err_mm", 99.0))
    orient_cos = float(vm.get("orient_cos_sim", -1.0))
    pol_rate = float(vm.get("polarity_facing_rate", 0.0))
    lay_acc = float(vm.get("layer_acc", 0.0))
    col0 = float(vm.get("collision_rate_0mm", 1.0))
    col300 = float(vm.get("collision_rate_300um", 1.0))

    passes_gate = (
        orient_cos >= 0.45
        and pol_rate >= 0.72
        and lay_acc >= 0.80
        and col0 <= 0.45
    )
    composite = (
        med_err
        + 2.5 * max(0.0, 1.0 - orient_cos)
        + 2.0 * max(0.0, 1.0 - pol_rate)
        + 1.5 * max(0.0, 1.0 - lay_acc)
        + 3.0 * col0
        + 1.5 * col300
    )
    return (0 if passes_gate else 1, round(composite, 6))


@torch.no_grad()
def evaluate_flow_validation(
    model: SubcircuitFlowPlacer,
    val_samples: List[Dict[str, Any]],
    device: torch.device,
    steps: int = 16,
    temp: float = 0.15,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Evaluate single-shot ODE placement geometry accuracy + collision rates vs Human GT on val/test."""
    model.eval()
    centroid_errs_mm: List[float] = []
    dist_errs_mm: List[float] = []
    orient_cos_sims: List[float] = []
    layer_matches: List[float] = []
    polarity_oks: List[float] = []
    sub_has_col_0mm: List[float] = []
    sub_has_col_300um: List[float] = []

    for start in range(0, len(val_samples), batch_size):
        chunk = val_samples[start : start + batch_size]
        batch = collate_flow_batch(chunk, augment_d4=False)
        cond = batch["cond"].to(device)
        fixed_p = batch["fixed_pose"].to(device)
        adj = batch["adj"].to(device)
        nm = batch["node_mask"].to(device)
        mm = batch["mov_mask"].to(device)
        y1 = batch["y1"].to(device)

        y_pred = sample_heun_batch(model, cond, fixed_p, adj, nm, mm, steps=steps, temp=temp, seed=1000 + start)
        yp_np = y_pred.cpu().numpy()
        y1_np = y1.cpu().numpy()
        mm_np = mm.cpu().numpy() > 0.5
        pm_np = batch["polarity_mask"].numpy() > 0.5

        for b_i, s in enumerate(chunk):
            m = mm_np[b_i]
            pol_m = pm_np[b_i, m]
            p_xy = yp_np[b_i, m, 0:2] * 10.0
            t_xy = y1_np[b_i, m, 0:2] * 10.0
            c_err = np.hypot(p_xy[:, 0] - t_xy[:, 0], p_xy[:, 1] - t_xy[:, 1])
            centroid_errs_mm.extend(c_err.tolist())

            dp = np.hypot(p_xy[:, 0], p_xy[:, 1])
            dt = np.hypot(t_xy[:, 0], t_xy[:, 1])
            dist_errs_mm.extend(np.abs(dp - dt).tolist())

            pcs = yp_np[b_i, m, 2:4]
            tcs = y1_np[b_i, m, 2:4]
            pnorm = np.maximum(np.hypot(pcs[:, 0], pcs[:, 1]), 1e-6)
            tnorm = np.maximum(np.hypot(tcs[:, 0], tcs[:, 1]), 1e-6)
            cos_sim = (pcs[:, 0] / pnorm) * (tcs[:, 0] / tnorm) + (pcs[:, 1] / pnorm) * (tcs[:, 1] / tnorm)
            if np.any(pol_m):
                orient_cos_sims.extend(cos_sim[pol_m].tolist())
            else:
                orient_cos_sims.extend(cos_sim.tolist())

            lay_ok = ((yp_np[b_i, m, 4] >= 0.0) == (y1_np[b_i, m, 4] >= 0.0)).astype(np.float32)
            layer_matches.extend(lay_ok.tolist())

            # Check pad facing IC pin (vector from passive to pin = -p_xy) on polarity-valid nodes
            v_norm = np.maximum(dp, 1e-4)
            pol_dot = (pcs[:, 0] / pnorm) * (-p_xy[:, 0] / v_norm) + (pcs[:, 1] / pnorm) * (-p_xy[:, 1] / v_norm)
            if np.any(pol_m):
                polarity_oks.extend((pol_dot[pol_m] > 0.0).astype(np.float32).tolist())
            else:
                polarity_oks.extend((pol_dot > 0.0).astype(np.float32).tolist())

            # Pre-legalization collision rate (anchor + movable-movable + fixed obstacles)
            n_mov = s["n_mov"]
            pin_mm = s["pin_xy"][1 : 1 + n_mov] * 10.0
            w_xy = pin_mm + p_xy
            lw_mm = s["intrinsic_lw"][1 : 1 + n_mov] * 10.0
            ux_abs = np.abs(pcs[:, 0] / pnorm)
            uy_abs = np.abs(pcs[:, 1] / pnorm)
            hw_mm = 0.5 * (ux_abs * lw_mm[:, 0] + uy_abs * lw_mm[:, 1])
            hh_mm = 0.5 * (uy_abs * lw_mm[:, 0] + ux_abs * lw_mm[:, 1])
            p_same = yp_np[b_i, m, 4] >= 0.0

            anc_cx = float(s["fixed_pose"][0, 0]) * 10.0
            anc_cy = float(s["fixed_pose"][0, 1]) * 10.0
            anc_hw = 0.5 * float(s["anchor_hw"][0]) * 10.0
            anc_hh = 0.5 * float(s["anchor_hw"][1]) * 10.0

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
                        ocx = float(s["fixed_pose"][oi, 0]) * 10.0
                        ocy = float(s["fixed_pose"][oi, 1]) * 10.0
                        ohw = 0.5 * float(s["intrinsic_lw"][oi, 0]) * 10.0
                        ohh = 0.5 * float(s["intrinsic_lw"][oi, 1]) * 10.0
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
        "layer_acc": round(float(np.mean(layer_matches)), 4),
        "polarity_facing_rate": round(float(np.mean(polarity_oks)), 4),
        "collision_rate_0mm": round(float(np.mean(sub_has_col_0mm)), 4),
        "collision_rate_300um": round(float(np.mean(sub_has_col_300um)), 4),
    }
    gate_rank, comp_score = compute_flow_ckpt_selection_key(out)
    out["passes_ckpt_gate"] = gate_rank == 0
    out["ckpt_composite_score"] = comp_score
    return out


def export_and_verify_flow_onnx(
    model: SubcircuitFlowPlacer,
    test_samples: List[Dict[str, Any]],
    onnx_path: Path,
) -> Dict[str, Any]:
    vc = load_gnn_lab_module("v2_contract_check")
    safe_ops = vc.PURE_RUST_SAFE_OPS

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
    non_safe = sorted(set(op_types) - safe_ops)
    size_bytes = onnx_path.stat().st_size
    size_mb = size_bytes / (1024.0 * 1024.0)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    max_diff_b1 = 0.0
    max_diff_b8 = 0.0
    rng = np.random.default_rng(7)
    with torch.no_grad():
        for s in test_samples[:20]:
            cs, as_ = build_flow_cond_and_adj(s)
            fs = s["fixed_pose"]
            ys = rng.standard_normal((8, s["n_total"], 5), dtype=np.float32) * 0.3
            ys[:, 0] = 0.0
            te = make_time_embedding_np(0.35, T_EMBED_DIM)

            pt1 = model_cpu(torch.from_numpy(cs), torch.from_numpy(fs), torch.from_numpy(ys[:1]), torch.from_numpy(te), torch.from_numpy(as_))
            pt8 = model_cpu(torch.from_numpy(cs), torch.from_numpy(fs), torch.from_numpy(ys), torch.from_numpy(te), torch.from_numpy(as_))
            o1 = sess.run(None, {"cond_feats": cs, "fixed_pose": fs, "mov_y_t": ys[:1], "t_embed": te, "adj": as_})[0]
            o8 = sess.run(None, {"cond_feats": cs, "fixed_pose": fs, "mov_y_t": ys, "t_embed": te, "adj": as_})[0]
            max_diff_b1 = max(max_diff_b1, float(np.max(np.abs(pt1.numpy() - o1))))
            max_diff_b8 = max(max_diff_b8, float(np.max(np.abs(pt8.numpy() - o8))))

    # Timing 12-step ODE integration on ~25-node subgraph (single-thread CPU)
    sb = next((s for s in test_samples if s["n_total"] >= 22), test_samples[0])
    cb, ab = build_flow_cond_and_adj(sb)
    fb = sb["fixed_pose"]
    yb1 = np.zeros((1, sb["n_total"], 5), dtype=np.float32)
    yb8 = np.zeros((8, sb["n_total"], 5), dtype=np.float32)
    teb = make_time_embedding_np(0.5, T_EMBED_DIM)
    for _ in range(3):
        sess.run(None, {"cond_feats": cb, "fixed_pose": fb, "mov_y_t": yb8, "t_embed": teb, "adj": ab})

    t0 = time.perf_counter()
    for _ in range(12):
        sess.run(None, {"cond_feats": cb, "fixed_pose": fb, "mov_y_t": yb1, "t_embed": teb, "adj": ab})
    dt_12_b1 = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    for _ in range(12):
        sess.run(None, {"cond_feats": cb, "fixed_pose": fb, "mov_y_t": yb8, "t_embed": teb, "adj": ab})
    dt_12_b8 = (time.perf_counter() - t0) * 1000.0

    return {
        "onnx_path": str(onnx_path),
        "size_bytes": int(size_bytes),
        "size_mb": round(size_mb, 3),
        "opset": 17,
        "op_types": op_types,
        "non_safe_ops": non_safe,
        "max_abs_diff_b1": max_diff_b1,
        "max_abs_diff_b8": max_diff_b8,
        "max_abs_diff_all": max(max_diff_b1, max_diff_b8),
        "cpu_12step_b1_ms": round(dt_12_b1, 2),
        "cpu_12step_b8_ms": round(dt_12_b8, 2),
        "bench_nodes": int(sb["n_total"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage D: Train SubcircuitFlowPlacer (OT-CFM) and export ONNX.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-ckpt", type=str, default="", help="Optional checkpoint path to warm-start from")
    parser.add_argument("--l1-focus", action="store_true", help="Median-seeking L1/Huber focus + stronger orient + gentle rep")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    with (DATA_DIR / "layout_train.pkl").open("rb") as f:
        train_s = pickle.load(f)
    with (DATA_DIR / "layout_val.pkl").open("rb") as f:
        val_s = pickle.load(f)
    with (DATA_DIR / "layout_test.pkl").open("rb") as f:
        test_s = pickle.load(f)

    device = check_gpu_available_for_training()
    maybe_refresh_priors({"train": train_s, "val": val_s, "test": test_s})
    update_status("StageD_flow_training", extra={"device": str(device)})

    print(f"[Stage D] Training SubcircuitFlowPlacer (H={args.hidden_dim}, L={args.num_layers}, C={FLOW_COND_DIM}, l1_focus={args.l1_focus}) on {device}", flush=True)
    model = SubcircuitFlowPlacer(
        cond_dim=FLOW_COND_DIM, hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=0.06 if args.l1_focus else 0.08
    ).to(device)
    if args.resume_ckpt:
        r_path = Path(args.resume_ckpt)
        if r_path.exists():
            r_ckpt = torch.load(r_path, map_location="cpu", weights_only=True)
            model.load_state_dict(r_ckpt["state_dict"], strict=True)
            print(f"[Stage D] Warm-started weights from {r_path} (prev ep={r_ckpt.get('epoch')})", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.0e-5)

    vel_w = torch.tensor([2.5, 2.5, 2.5, 2.5, 1.0] if args.l1_focus else [6.0, 6.0, 1.5, 1.5, 0.8], device=device)
    rng = np.random.default_rng(args.seed)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINTS_DIR / "best_flow_placer.pt"
    best_sel_key: Tuple[int, float] = (2, 999.0)
    best_val_m: Dict[str, Any] = {}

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
            # Mix uniform + t->1 biased sampling for sharper fine-grained terminal accuracy
            u_t = torch.rand(bsz, 1, device=device)
            mask_bias = (torch.rand(bsz, 1, device=device) < 0.25).float()
            t = mask_bias * (1.0 - u_t * u_t) + (1.0 - mask_bias) * u_t
            t_exp = t.unsqueeze(-1)  # [B, 1, 1]

            z0 = sample_z0_like(cond, temp=1.0) * mm.unsqueeze(-1)
            yt = (1.0 - t_exp) * z0 + t_exp * y1
            v_star = (y1 - z0) * mm.unsqueeze(-1)
            t_emb = make_time_embedding_torch(t, T_EMBED_DIM)

            opt.zero_grad(set_to_none=True)
            v_pred = model.forward_batch(cond, fixed_p, yt, t_emb, adj, node_mask=nm)

            # 1. Velocity loss on movable nodes (mask orientation dims 2:4 on fallback polarity nodes!)
            mm_e = mm.unsqueeze(-1)
            pm_e = (mm * pm).unsqueeze(-1)
            dim_mask = torch.cat([mm_e, mm_e, pm_e, pm_e, mm_e], dim=-1)  # [B, N, 5]
            diff_v = (v_pred - v_star) * dim_mask
            if args.l1_focus:
                # Tight Huber on xy avoids 15mm outlier dominance; MSE on cs/lay keeps orientation crisp
                loss_mse = (F.smooth_l1_loss(v_pred * dim_mask, v_star * dim_mask, beta=0.02, reduction="none") * vel_w).sum() / (dim_mask.sum() + 1e-6)
                loss_huber = F.smooth_l1_loss(v_pred[..., 0:2] * mm_e, v_star[..., 0:2] * mm_e, beta=0.01, reduction="sum") / (mm.sum() * 2.0 + 1e-6)
            else:
                loss_mse = ((diff_v ** 2) * vel_w).sum() / (dim_mask.sum() + 1e-6)
                loss_huber = F.smooth_l1_loss(v_pred[..., 0:2] * mm_e, v_star[..., 0:2] * mm_e, beta=0.02, reduction="sum") / (mm.sum() * 2.0 + 1e-6)

            # 2. Clean-state prediction y_hat_1 = y_t + (1 - t) * v_pred (pulls ODE mode sharply to human median)
            y_hat_1 = (yt + (1.0 - t_exp) * v_pred) * mm_e
            loss_clean_xy = F.smooth_l1_loss(
                y_hat_1[..., 0:2] * mm_e, y1[..., 0:2] * mm_e, beta=0.01 if args.l1_focus else 0.02, reduction="sum"
            ) / (mm.sum() * 2.0 + 1e-6)

            # Unit-circle orientation loss on clean prediction (only supervised where polarity_valid == 1!)
            u_hat = y_hat_1[..., 2:4] / torch.sqrt((y_hat_1[..., 2:4] ** 2).sum(dim=-1, keepdim=True) + 1e-6)
            u_gt = y1[..., 2:4] / torch.sqrt((y1[..., 2:4] ** 2).sum(dim=-1, keepdim=True) + 1e-6)
            pol_active = mm * pm
            cos_err = (1.0 - (u_hat * u_gt).sum(dim=-1)) * pol_active * (0.2 + 0.8 * t)
            loss_orient = cos_err.sum() / (pol_active.sum() + 1e-6)

            # 3. Per-graph t-weighted full repulsion (anchor + mov-mov + obs + board), symmetry, chain losses
            loss_rep, loss_sym, loss_chain = compute_clean_state_physics_losses(
                cond, fixed_p, y_hat_1, y1, nm, mm, pair_edges, chain_links, t=t, t_rep_thresh=0.80
            )
            if args.l1_focus:
                loss = (
                    loss_mse
                    + 1.5 * loss_huber
                    + 3.0 * loss_clean_xy
                    + 1.20 * loss_orient
                    + 0.06 * loss_rep
                    + 0.40 * loss_sym
                    + 0.45 * loss_chain
                )
            else:
                loss = (
                    loss_mse
                    + 0.8 * loss_huber
                    + 1.2 * loss_clean_xy
                    + 0.40 * loss_orient
                    + 0.25 * loss_rep
                    + 0.35 * loss_sym
                    + 0.40 * loss_chain
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            ep_loss += float(loss.item())
            n_b += 1

        sched.step()
        if ep % 5 == 0 or ep == args.epochs or ep == 1:
            vm = evaluate_flow_validation(model, val_s[:600], device, steps=16, temp=0.15)
            vm_stoch = evaluate_flow_validation(model, val_s[:300], device, steps=16, temp=0.80)
            sel_key = (
                (0, round(vm["median_centroid_err_mm"] + 0.6 * max(0.0, 1.0 - vm["orient_cos_sim"]) + 0.5 * max(0.0, 1.0 - vm["polarity_facing_rate"]), 6))
                if args.l1_focus
                else compute_flow_ckpt_selection_key(vm)
            )
            if sel_key < best_sel_key:
                best_sel_key = sel_key
                best_val_m = vm
                torch.save(
                    {
                        "state_dict": model.state_dict(),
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
                f"  [Flow Ep {ep:2d}/{args.epochs}] loss={ep_loss/max(1,n_b):.4f} "
                f"val_med_t015={vm['median_centroid_err_mm']:.3f}mm t080={vm_stoch['median_centroid_err_mm']:.3f}mm "
                f"cos={vm['orient_cos_sim']:.3f} pol={100*vm['polarity_facing_rate']:.1f}% "
                f"lay={100*vm['layer_acc']:.1f}% col0={100*vm['collision_rate_0mm']:.1f}% "
                f"gate={'PASS' if vm['passes_ckpt_gate'] else 'FAIL'} comp={vm['ckpt_composite_score']:.3f}",
                flush=True,
            )

    # Load best checkpoint, evaluate full val + unseen test, export ONNX
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model_best = SubcircuitFlowPlacer(
        cond_dim=ckpt.get("cond_dim", FLOW_COND_DIM),
        hidden_dim=ckpt["hidden_dim"],
        num_layers=ckpt["num_layers"],
        dropout=0.08,
    )
    model_best.load_state_dict(ckpt["state_dict"])
    model_best.to(device)

    full_val_m = evaluate_flow_validation(model_best, val_s, device, steps=16, temp=0.15)
    test_m = evaluate_flow_validation(model_best, test_s, device, steps=16, temp=0.15)
    test_m_stoch = evaluate_flow_validation(model_best, test_s, device, steps=16, temp=0.80)
    print(f"[Stage D VAL]  {json.dumps(full_val_m)}", flush=True)
    print(f"[Stage D TEST] {json.dumps(test_m)} | stoch(0.80)={json.dumps(test_m_stoch)}", flush=True)

    onnx_info = export_and_verify_flow_onnx(model_best, test_s, ARTIFACTS_DIR / "subcircuit_flow_placer.onnx")
    print(f"[Stage D ONNX] {json.dumps(onnx_info, indent=2)}", flush=True)

    out_summary = {
        "train_elapsed_sec": round(time.perf_counter() - t0, 1),
        "best_epoch": int(ckpt["epoch"]),
        "val_metrics": full_val_m,
        "test_metrics": test_m,
        "onnx_verification": onnx_info,
    }
    (ARTIFACTS_DIR / "flow_eval_metrics.json").write_text(
        json.dumps(out_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    update_status(
        "StageD_flow_trained",
        flow_val_metrics=full_val_m,
        extra={"flow_test_metrics": test_m, "flow_onnx": onnx_info},
    )


if __name__ == "__main__":
    main()
