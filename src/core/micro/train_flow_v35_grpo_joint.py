"""Phase 3.5: S5-Audited Joint-Clip Online Black-Box Rust ROUTE3D LOO Flow-GRPO + Online DAgger R3 Collector.

Implements all Stream-5 (§2.7 & §2.2) mathematical & systems fixes cleanly in isolation under `artifacts/v3_phase35/`:
  1. TRUE JOINT trajectory log-ratio & joint PPO clipping:
       log r_i = sum_{k=0}^{K-1} (l^x_{ik} + l^z_{ik})   (FP64, normalized by fixed M * K)
     Eliminates the 48% discrete pose gradient distortion from separate exp/clip & random active-row denominator H.
  2. Exact masked categorical sampling for `forbid_bottom` (same-layer) slots BEFORE drawing tokens,
     strictly zeroing illegal classes {4..7} without `clamp_min(1e-8)` bias so behavior policy == cached logp to 1e-15.
  3. Full rollback protection: restores BOTH model weights AND AdamW optimizer state, checks finite grads before step().
  4. Strict-v2 phantom-edge cleaning on train/val GRPO reward specs (removes verified anchor-net-mismatch 2-hop edges
     while NEVER touching `bench_100` or `v2_test`).
  5. Collects 1,500–2,400 real Linux ROUTE3D GRPO trajectories on train/val into `dagger_r3_grpo_{train,val}.pkl`
     for immediate DAgger Round 3 `PCBLayoutCriticV26` fine-tuning!
  6. Strict pre-replace ONNX contract gate: checks Opset-17, 0 unsafe ops, finite diff < 2e-5 BEFORE replacing `.onnx`.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

LAB_ROOT = Path(__file__).resolve().parent.parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from src.bench_rust_100 import build_strict_eval_spec, evaluate_placement_on_fixture
from src.train_flow_v3 import PURE_RUST_SAFE_OPS, evaluate_v3_ctmc_validation
from src.flow_v3_math import compute_loo_advantages, sde_kernel_step
from src.layout_tensors import FLOW_COND_DIM, NUM_RELATIONS_GEN, build_flow_cond_and_adj
from src.model_flow_v3 import (
    MASK_POSE_TOKEN,
    NUM_POSE_TOKENS,
    SIGMA_XY,
    SubcircuitFlowPlacerV3,
    T_EMBED_DIM,
    make_flow_v3_x0_mean_torch,
    make_ts_embedding_torch,
    zrel_to_cs_lay_np,
)
from src.train_flow_v3 import evaluate_v3_ctmc_validation
from src.train_flow_v3_grpo import PersistentRustPool, configure_grpo_trainable_params
from src.v3_p0_diagnostics import snap_flow_output_checked


class PersistentRustPoolV35(PersistentRustPool):
    """Subclass of PersistentRustPool that preserves legalized `y_leg` for DAgger R3 collection."""

    def _eval_one(self, task: Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, bool]) -> Dict[str, Any]:
        fx, spec, y5_mov, force_same_layer = task
        poses, y_leg, leg_info = snap_flow_output_checked(
            fx,
            y5_mov,
            legalize=True,
            enforce_polarity=True,
            force_anchor_layer=force_same_layer,
            enforce_chains=True,
        )
        w = self._q.get()
        try:
            ev = evaluate_placement_on_fixture(
                w,
                fx,
                poses,
                mode="strict",
                strict_spec=spec,
                proj_disp_mm=float(leg_info["proj_disp_mm"]),
                legalize_ok=(leg_info["status"] == "ok"),
            )
            ev["legalize_status"] = leg_info["status"]
            ev["y_leg"] = np.asarray(y_leg, dtype=np.float32)
            return ev
        finally:
            self._q.put(w)


def collate_grpo_conditions(samples: List[Dict[str, Any]], device: torch.device) -> Dict[str, torch.Tensor]:
    """Collate arbitrary list of LayoutSamples into padded [M, N_max, ...] tensors."""
    total_m = len(samples)
    n_max = max(int(s["n_total"]) for s in samples)
    cond_b = np.zeros((total_m, n_max, FLOW_COND_DIM), dtype=np.float32)
    adj_b = np.zeros((total_m, NUM_RELATIONS_GEN, n_max, n_max), dtype=np.float32)
    fp_b = np.zeros((total_m, n_max, 5), dtype=np.float32)
    nm_b = np.zeros((total_m, n_max), dtype=np.float32)
    mm_b = np.zeros((total_m, n_max), dtype=np.float32)
    for idx, s in enumerate(samples):
        nt, nm = int(s["n_total"]), int(s["n_mov"])
        c, a = build_flow_cond_and_adj(s)
        cond_b[idx, :nt] = c
        adj_b[idx, :, :nt, :nt] = a
        fp_b[idx, :nt] = s["fixed_pose"]
        nm_b[idx, :nt] = 1.0
        mm_b[idx, 1 : 1 + nm] = 1.0
    return {
        "cond": torch.from_numpy(cond_b).to(device),
        "adj": torch.from_numpy(adj_b).to(device),
        "fixed_pose": torch.from_numpy(fp_b).to(device),
        "node_mask": torch.from_numpy(nm_b).to(device),
        "mov_mask": torch.from_numpy(mm_b).to(device),
    }


def build_strict_v2_clean_spec(fx: Dict[str, Any], base_spec: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], int]:
    """Remove verified non-existent two-hop anchor-mismatch phantom edges (S5 §2.2 P0-A).

    An edge with `from_kind == "anchor"` whose `anchor_pads[from_ap_idx]["net_name"] != cs["net"]`
    was verified on raw KiCad boards to have NO electrical connection to that net on the target part
    (49/1141 on bench_100, 126/2901 on grpo_train, 27/739 on grpo_val).
    """
    sp = copy.deepcopy(base_spec if base_spec is not None else build_strict_eval_spec(fx))
    aps = fx["anchor_pads"]
    clean_conns: List[Dict[str, Any]] = []
    removed = 0
    for cs in sp["connections_spec"]:
        if cs.get("from_kind") == "anchor":
            ap_idx = int(cs["from_ap_idx"])
            ap_net = str(aps[ap_idx].get("net_name", ""))
            if ap_net != str(cs.get("net", "")):
                removed += 1
                continue
        clean_conns.append(cs)
    sp["connections_spec"] = clean_conns
    sp["ref_wirelength_mm"] = max(5.0, float(len(clean_conns)) * 3.5)
    sp["strict_spec_version"] = "strict-v2"
    sp["removed_phantom_edges"] = removed
    return sp, removed


def masked_categorical_probs_and_logp(
    logits: torch.Tensor,
    temp: float,
    forbid_bottom_row: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP64 masked categorical distribution with ZERO mass on illegal bottom classes {4..7}.

    Args:
        logits: [M, N, 8] raw logits
        temp: temperature > 0
        forbid_bottom_row: [M] bool tensor (True => classes 4..7 strictly forbidden)
    Returns:
        (probs_f64 [M, N, 8], logp_full_f64 [M, N, 8], legal_mask [M, 1, 8])
    """
    m = logits.shape[0]
    legal_mask = torch.ones((m, 1, NUM_POSE_TOKENS), device=logits.device, dtype=torch.bool)
    if bool(forbid_bottom_row.any().item()):
        legal_mask[forbid_bottom_row, :, 4:8] = False

    scaled = logits.double() / max(1e-4, float(temp))
    masked = scaled.masked_fill(~legal_mask, float("-inf"))
    logp_full = F.log_softmax(masked, dim=-1)
    # Zero out illegal classes explicitly with NO clamp_min(1e-8) floor!
    probs = torch.where(legal_mask, logp_full.exp(), torch.zeros_like(logp_full))
    probs = probs / probs.sum(dim=-1, keepdim=True)
    return probs, logp_full, legal_mask


def compute_step_xy_logratio_and_kl(
    mu_th: torch.Tensor,
    d_var: torch.Tensor,
    raw_xy: torch.Tensor,
    mu_old: torch.Tensor,
    mu_ref: torch.Tensor,
    move_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """FP64 pre-projection equal-variance Gaussian log-ratio [M] and per-dim KL [M]."""
    mask = move_mask.bool().unsqueeze(-1).expand_as(mu_th)

    def _sum_valid(z: torch.Tensor) -> torch.Tensor:
        return z.masked_fill(~mask, 0.0).sum(dim=(-2, -1))

    delta = mu_th.double() - mu_old.double()
    lr_x = _sum_valid(delta * (raw_xy.double() - mu_old.double() - 0.5 * delta) / d_var.double())
    eff_dims = mask.float().sum(dim=(-2, -1)).clamp_min(1.0)
    kl_tot = _sum_valid((mu_th.double() - mu_ref.double()).square() / (2.0 * d_var.double())).float()
    kl_per_dim = kl_tot / eff_dims
    return lr_x, kl_per_dim


def compute_step_z_logratio_and_kl(
    z_logits_th: torch.Tensor,
    c_drawn: torch.Tensor,
    logp_z_old: torch.Tensor,
    logp_z_ref_full: torch.Tensor,
    rev_mask: torch.Tensor,
    mov_mask: torch.Tensor,
    forbid_bottom_row: torch.Tensor,
    temp_z: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """FP64 exact discrete log-ratio [M] and fixed-denominator KL [M] (never divides by random H!)."""
    _, lp_th_full, legal_mask = masked_categorical_probs_and_logp(z_logits_th, temp_z, forbid_bottom_row)
    rev_b = rev_mask.bool()
    if bool(rev_b.any().item()):
        lp_th = lp_th_full.gather(-1, c_drawn.unsqueeze(-1)).squeeze(-1)
        lr_z = (lp_th - logp_z_old.double()).masked_fill(~rev_b, 0.0).sum(dim=-1)
        # Safe KL(p_ref || p_th) strictly over legal support (0 * inf prevented via torch.where)
        p_ref = torch.where(legal_mask, logp_z_ref_full.double().exp(), torch.zeros_like(logp_z_ref_full, dtype=torch.float64))
        diff_lp = torch.where(legal_mask, logp_z_ref_full.double() - lp_th_full, torch.zeros_like(lp_th_full))
        kl_tok = (p_ref * diff_lp).sum(dim=-1)  # [M, N]
        mov_cnt = mov_mask.float().sum(dim=-1).clamp_min(1.0)
        kl_z_row = kl_tok.masked_fill(~rev_b, 0.0).sum(dim=-1).float() / mov_cnt
    else:
        m = z_logits_th.shape[0]
        lr_z = torch.zeros((m,), device=z_logits_th.device, dtype=torch.float64)
        kl_z_row = torch.zeros((m,), device=z_logits_th.device, dtype=torch.float32)
    return lr_z, kl_z_row


@torch.no_grad()
def collect_joint_grpo_rollout(
    model_old: SubcircuitFlowPlacerV3,
    model_ref: SubcircuitFlowPlacerV3,
    fx_items: List[Dict[str, Any]],
    rust_pool: PersistentRustPool,
    device: torch.device,
    group_size: int = 8,
    k_steps: int = 10,
    unmask_steps: int = 7,
    sde_amp: float = 0.35,
    init_temp_xy: float = 0.65,
    temp_z: float = 0.90,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Collect G pre-projection joint (XY + C4xZ2) trajectories per condition with exact legal masking."""
    assert 1 <= unmask_steps <= k_steps
    model_old.eval()
    model_ref.eval()

    gen = None
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

    b_cond = len(fx_items)
    total_m = b_cond * group_size
    rep_samples = [it["sample"] for it in fx_items for _ in range(group_size)]
    forbid_bottom_list = [bool(it.get("_rollout_force_same_layer", True)) for it in fx_items for _ in range(group_size)]
    forbid_bottom = torch.tensor(forbid_bottom_list, device=device, dtype=torch.bool)

    batch = collate_grpo_conditions(rep_samples, device)
    cond = batch["cond"]
    adj = batch["adj"]
    fixed_p = batch["fixed_pose"]
    nm = batch["node_mask"]
    mm = batch["mov_mask"]
    mm_e = mm.unsqueeze(-1)
    n_max = cond.shape[1]

    mu_0 = make_flow_v3_x0_mean_torch(cond)
    scale_xy = torch.tensor([SIGMA_XY, SIGMA_XY], device=device, dtype=torch.float32)

    eps0 = torch.randn(mu_0.shape, device=device, generator=gen) if gen is not None else torch.randn_like(mu_0)
    xy = (mu_0 + float(init_temp_xy) * SIGMA_XY * eps0) * mm_e
    z_cur = torch.full((total_m, n_max), MASK_POSE_TOKEN, device=device, dtype=torch.long)
    h = 1.0 / float(k_steps)

    step_records: List[Dict[str, Any]] = []
    for k in range(k_steps):
        t_k = k / float(k_steps)
        s_k = min(1.0, k / float(unmask_steps))
        s_next = min(1.0, (k + 1) / float(unmask_steps))

        z_oh = F.one_hot(z_cur, num_classes=9).float() * mm_e
        ts_emb = make_ts_embedding_torch(
            torch.full((total_m, 1), t_k, device=device, dtype=torch.float32),
            torch.full((total_m, 1), s_k, device=device, dtype=torch.float32),
            T_EMBED_DIM,
        )
        v_old, z_logits_old = model_old.forward_batch(cond, fixed_p, xy, z_oh, ts_emb, adj, node_mask=nm)
        v_ref, z_logits_ref = model_ref.forward_batch(cond, fixed_p, xy, z_oh, ts_emb, adj, node_mask=nm)

        mu_old, d_var = sde_kernel_step(xy, v_old, mu_0, scale_xy, s=t_k, h=h, amp=sde_amp)
        mu_ref, _ = sde_kernel_step(xy, v_ref, mu_0, scale_xy, s=t_k, h=h, amp=sde_amp)
        eps_k = torch.randn(mu_old.shape, device=device, generator=gen) if gen is not None else torch.randn_like(mu_old)
        raw_xy = (mu_old + torch.sqrt(d_var) * eps_k) * mm_e

        rev_mask = torch.zeros((total_m, n_max), device=device, dtype=torch.bool)
        c_drawn = torch.zeros((total_m, n_max), device=device, dtype=torch.long)
        logp_z_old = torch.zeros((total_m, n_max), device=device, dtype=torch.float64)
        _, logp_z_ref_full, _ = masked_categorical_probs_and_logp(z_logits_ref, temp_z, forbid_bottom)

        if s_k < 1.0:
            p_rev = 1.0 if s_next >= 1.0 - 1e-9 else (s_next - s_k) / max(1e-6, 1.0 - s_k)
            is_hid = (z_cur == MASK_POSE_TOKEN) & (mm > 0.5)
            u_draw = torch.rand((total_m, n_max), device=device, generator=gen) if gen is not None else torch.rand((total_m, n_max), device=device)
            rev_mask = is_hid if s_next >= 1.0 - 1e-9 else (is_hid & (u_draw < p_rev))
            if bool(rev_mask.any().item()):
                probs_old, lp_old_full, _ = masked_categorical_probs_and_logp(z_logits_old, temp_z, forbid_bottom)
                # Exact FP64 categorical draw matching lp_old_full with ZERO clamp_min(1e-8) bias!
                flat_draw = torch.multinomial(probs_old.reshape(-1, NUM_POSE_TOKENS), 1, generator=gen).reshape(total_m, n_max)
                c_drawn = flat_draw
                logp_z_old = lp_old_full.gather(-1, c_drawn.unsqueeze(-1)).squeeze(-1)
                z_next = torch.where(rev_mask, c_drawn, z_cur)
                # Hard S5 invariant: NEVER draw bottom classes {4..7} when forbid_bottom is True!
                if bool(((z_next >= 4) & (z_next < 8) & forbid_bottom.unsqueeze(-1) & (mm > 0.5)).any().item()):
                    raise AssertionError("S5 invariant violated: illegal bottom token drawn in forbid_bottom slot!")
            else:
                z_next = z_cur
        else:
            z_next = z_cur

        step_records.append(
            {
                "t_k": t_k,
                "s_k": s_k,
                "xy_k": xy.detach().cpu(),
                "z_k": z_cur.detach().cpu(),
                "raw_xy": raw_xy.detach().cpu(),
                "mu_old": mu_old.detach().cpu(),
                "mu_ref": mu_ref.detach().cpu(),
                "d_var": d_var.detach().cpu(),
                "rev_mask": rev_mask.detach().cpu(),
                "c_drawn": c_drawn.detach().cpu(),
                "logp_z_old": logp_z_old.detach().cpu(),
                "logp_z_ref_full": logp_z_ref_full.detach().cpu(),
            }
        )
        xy = raw_xy
        z_cur = z_next

    # Hard S5 invariant: every movable token MUST be fully revealed (no silent clip 8 -> 7!)
    if bool(((z_cur == MASK_POSE_TOKEN) & (mm > 0.5)).any().item()):
        raise AssertionError("S5 invariant violated: unrevealed MASK_POSE_TOKEN remaining after rollout!")

    xy_np = xy.cpu().numpy()
    z_np = z_cur.cpu().numpy()
    tasks: List[Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, bool]] = []
    for bi, it in enumerate(fx_items):
        fx = it["fx"]
        spec = it["strict_spec_v2"]
        n_mov = int(it["sample"]["n_mov"])
        force_same = bool(it.get("_rollout_force_same_layer", True))
        for gi in range(group_size):
            row = bi * group_size + gi
            z_row = z_np[row, 1 : 1 + n_mov]
            assert int(z_row.min()) >= 0 and int(z_row.max()) <= (3 if force_same else 7)
            c_r, s_r, l_r = zrel_to_cs_lay_np(z_row)
            y5 = np.stack([xy_np[row, 1 : 1 + n_mov, 0], xy_np[row, 1 : 1 + n_mov, 1], c_r, s_r, l_r], axis=-1).astype(np.float32)
            # Because forbid_bottom was already enforced during sampling, force_same only enforces anchor layer as safety net
            tasks.append((fx, spec, y5, force_same))

    evals = rust_pool.eval_batch(tasks)
    rewards = torch.tensor([float(e["reward_strict"]) for e in evals], dtype=torch.float32).reshape(b_cond, group_size)
    adv_mat = compute_loo_advantages(rewards)
    row_std = rewards.std(dim=1, unbiased=False, keepdim=True)
    adv_mat = torch.where(row_std < 1e-6, torch.zeros_like(adv_mat), adv_mat)

    return {
        "batch_cpu": {k: v.cpu() for k, v in batch.items()},
        "mu_0_cpu": mu_0.cpu(),
        "forbid_bottom_cpu": forbid_bottom.cpu(),
        "step_records": step_records,
        "rewards": rewards,
        "advantages": adv_mat,
        "evals": evals,
        "tasks": tasks,
    }


def accumulate_joint_clipped_grpo_grads(
    model: SubcircuitFlowPlacerV3,
    roll: Dict[str, Any],
    sl_a: int,
    sl_b: int,
    device: torch.device,
    k_steps: int,
    sde_amp: float,
    temp_z: float,
    beta_xy: float,
    beta_z: float,
    clip_eps: float = 0.10,
) -> Dict[str, float]:
    """Exact O(1)-VRAM 2-pass Joint-Clipped GRPO backward pass (S5 §2.7 P0 fix).

    Pass 1 (no_grad): accumulates exact FP64 joint trajectory log-ratio
      log r_i = sum_{k=0}^{K-1} (lr_x_ik + lr_z_ik)
    checks finiteness & |log r_i| <= 15, and computes detached exact joint PPO weight
      w_i = r_i * A_i * 1[r_i * A_i <= clip(r_i, 1-eps, 1+eps) * A_i].
    Pass 2 (with grad): loops k = 0..K-1 accumulating exact
      -(1 / (M * K)) * sum_{i,k} w_i * (lr_x_ik + lr_z_ik) + beta_xy * kl_xy / K + beta_z * kl_z / K.
    At theta == theta_old and beta=0, matches exact benchmark g = grad sum_{i,k} A_i (lr_x + lr_z)/(M*K) to < 1e-6!
    """
    cond_m = roll["batch_cpu"]["cond"][sl_a:sl_b].to(device)
    adj_m = roll["batch_cpu"]["adj"][sl_a:sl_b].to(device)
    fp_m = roll["batch_cpu"]["fixed_pose"][sl_a:sl_b].to(device)
    nm_m = roll["batch_cpu"]["node_mask"][sl_a:sl_b].to(device)
    mm_m = roll["batch_cpu"]["mov_mask"][sl_a:sl_b].to(device)
    mm_e = mm_m.unsqueeze(-1)
    mu0_m = roll["mu_0_cpu"][sl_a:sl_b].to(device)
    fb_m = roll["forbid_bottom_cpu"][sl_a:sl_b].to(device)
    adv_m = roll["advantages"].reshape(-1)[sl_a:sl_b].to(device).float()
    m_cnt = sl_b - sl_a
    scale_xy = torch.tensor([SIGMA_XY, SIGMA_XY], device=device, dtype=torch.float32)
    h = 1.0 / float(k_steps)

    # Pass 1: exact joint trajectory log-ratio (no_grad -> O(1) memory!)
    log_r_joint = torch.zeros((m_cnt,), device=device, dtype=torch.float64)
    with torch.no_grad():
        for sr in roll["step_records"]:
            t_k, s_k = sr["t_k"], sr["s_k"]
            xy_k = sr["xy_k"][sl_a:sl_b].to(device)
            z_k = sr["z_k"][sl_a:sl_b].to(device)
            raw_xy = sr["raw_xy"][sl_a:sl_b].to(device)
            mu_old = sr["mu_old"][sl_a:sl_b].to(device)
            mu_ref = sr["mu_ref"][sl_a:sl_b].to(device)
            d_var = sr["d_var"].to(device)
            rev_m = sr["rev_mask"][sl_a:sl_b].to(device)
            c_dr = sr["c_drawn"][sl_a:sl_b].to(device)
            lp_old = sr["logp_z_old"][sl_a:sl_b].to(device)
            lp_ref = sr["logp_z_ref_full"][sl_a:sl_b].to(device)

            z_oh = F.one_hot(z_k, num_classes=9).float() * mm_e
            ts_emb = make_ts_embedding_torch(
                torch.full((m_cnt, 1), t_k, device=device),
                torch.full((m_cnt, 1), s_k, device=device),
                T_EMBED_DIM,
            )
            v_th, z_logits_th = model.forward_batch(cond_m, fp_m, xy_k, z_oh, ts_emb, adj_m, node_mask=nm_m)
            mu_th, _ = sde_kernel_step(xy_k, v_th, mu0_m, scale_xy, s=t_k, h=h, amp=sde_amp)
            lr_x, _ = compute_step_xy_logratio_and_kl(mu_th, d_var, raw_xy, mu_old, mu_ref, mm_m > 0.5)
            lr_z, _ = compute_step_z_logratio_and_kl(z_logits_th, c_dr, lp_old, lp_ref, rev_m, mm_m, fb_m, temp_z)
            log_r_joint = log_r_joint + lr_x + lr_z

    max_abs_lr = float(log_r_joint.abs().max().item())
    if not bool(log_r_joint.isfinite().all().item()) or max_abs_lr > 15.0:
        raise RuntimeError(f"Unstable joint log-ratio (max_abs={max_abs_lr:.3f})")

    r_joint = log_r_joint.exp().float()
    u_surr = r_joint * adv_m
    c_surr = r_joint.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_m
    active = (u_surr <= c_surr).float()
    w_joint = (r_joint * adv_m * active).detach()
    clip_frac = float((1.0 - active).mean().item())

    # Pass 2: exact step-wise gradient accumulation with fixed M * K normalization
    kl_xy_sum = 0.0
    kl_z_sum = 0.0
    for sr in roll["step_records"]:
        t_k, s_k = sr["t_k"], sr["s_k"]
        xy_k = sr["xy_k"][sl_a:sl_b].to(device)
        z_k = sr["z_k"][sl_a:sl_b].to(device)
        raw_xy = sr["raw_xy"][sl_a:sl_b].to(device)
        mu_old = sr["mu_old"][sl_a:sl_b].to(device)
        mu_ref = sr["mu_ref"][sl_a:sl_b].to(device)
        d_var = sr["d_var"].to(device)
        rev_m = sr["rev_mask"][sl_a:sl_b].to(device)
        c_dr = sr["c_drawn"][sl_a:sl_b].to(device)
        lp_old = sr["logp_z_old"][sl_a:sl_b].to(device)
        lp_ref = sr["logp_z_ref_full"][sl_a:sl_b].to(device)

        z_oh = F.one_hot(z_k, num_classes=9).float() * mm_e
        ts_emb = make_ts_embedding_torch(
            torch.full((m_cnt, 1), t_k, device=device),
            torch.full((m_cnt, 1), s_k, device=device),
            T_EMBED_DIM,
        )
        v_th, z_logits_th = model.forward_batch(cond_m, fp_m, xy_k, z_oh, ts_emb, adj_m, node_mask=nm_m)
        mu_th, _ = sde_kernel_step(xy_k, v_th, mu0_m, scale_xy, s=t_k, h=h, amp=sde_amp)
        lr_x, kl_xy_row = compute_step_xy_logratio_and_kl(mu_th, d_var, raw_xy, mu_old, mu_ref, mm_m > 0.5)
        lr_z, kl_z_row = compute_step_z_logratio_and_kl(z_logits_th, c_dr, lp_old, lp_ref, rev_m, mm_m, fb_m, temp_z)

        # Exact joint score normalized by fixed M * K (never divided by random H!)
        pg_step = (w_joint.double() * (lr_x + lr_z)).mean().float() / float(k_steps)
        kl_xy_step = kl_xy_row.mean() / float(k_steps)
        kl_z_step = kl_z_row.mean() / float(k_steps)
        step_loss = -pg_step + float(beta_xy) * kl_xy_step + float(beta_z) * kl_z_step
        step_loss.backward()

        kl_xy_sum += float(kl_xy_row.mean().item())
        kl_z_sum += float(kl_z_row.mean().item())

    return {
        "max_abs_log_ratio": max_abs_lr,
        "clip_frac": clip_frac,
        "mean_kl_xy": kl_xy_sum / float(k_steps),
        "mean_kl_z": kl_z_sum / float(k_steps),
    }


@torch.no_grad()
def evaluate_grpo_v35_val_rust(
    model: SubcircuitFlowPlacerV3,
    val_fx_items: List[Dict[str, Any]],
    rust_pool: PersistentRustPool,
    device: torch.device,
    k_eval: int = 4,
    k_steps: int = 16,
    unmask_steps: int = 12,
    seed: int = 999,
    return_dagger_records: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate policy on held-out `val` fixtures via real Rust ROUTE3D with exact masked `forbid_bottom`."""
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    h = 1.0 / float(k_steps)
    same_q = max(1, (k_eval * 3) // 4)
    base_temps = [0.0, 0.25, 0.45, 0.65, 0.80, 0.95, 0.85, 1.10]
    temps = torch.tensor([base_temps[i % len(base_temps)] for i in range(k_eval)], device=device, dtype=torch.float32)
    fb_row = torch.tensor([ki < same_q for ki in range(k_eval)], device=device, dtype=torch.bool)

    tasks: List[Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, bool]] = []
    for it in val_fx_items:
        s = it["sample"]
        nt, n_mov = int(s["n_total"]), int(s["n_mov"])
        c, a = build_flow_cond_and_adj(s)
        cond_b = torch.from_numpy(np.broadcast_to(c[None], (k_eval, nt, FLOW_COND_DIM)).copy()).to(device)
        adj_b = torch.from_numpy(np.broadcast_to(a[None], (k_eval, NUM_RELATIONS_GEN, nt, nt)).copy()).to(device)
        fp_b = torch.from_numpy(np.broadcast_to(s["fixed_pose"][None], (k_eval, nt, 5)).copy()).to(device)
        nm_b = torch.ones((k_eval, nt), device=device)
        mm_b = torch.zeros((k_eval, nt), device=device)
        mm_b[:, 1 : 1 + n_mov] = 1.0
        mm_e = mm_b.unsqueeze(-1)

        mu_0 = make_flow_v3_x0_mean_torch(cond_b)
        eps = torch.randn(mu_0.shape, device=device, generator=gen)
        xy = (mu_0 + temps.view(k_eval, 1, 1) * SIGMA_XY * eps) * mm_e
        z_cur = torch.full((k_eval, nt), MASK_POSE_TOKEN, device=device, dtype=torch.long)

        for step in range(k_steps):
            t_k = step / float(k_steps)
            s_k = min(1.0, step / float(unmask_steps))
            s_next = min(1.0, (step + 1) / float(unmask_steps))
            z_oh = F.one_hot(z_cur, num_classes=9).float() * mm_e
            ts_emb = make_ts_embedding_torch(
                torch.full((k_eval, 1), t_k, device=device),
                torch.full((k_eval, 1), s_k, device=device),
                T_EMBED_DIM,
            )
            v_xy, z_logits = model.forward_batch(cond_b, fp_b, xy, z_oh, ts_emb, adj_b, node_mask=nm_b)
            if s_k < 1.0:
                p_rev = 1.0 if s_next >= 1.0 - 1e-9 else (s_next - s_k) / max(1e-6, 1.0 - s_k)
                is_hid = (z_cur == MASK_POSE_TOKEN) & (mm_b > 0.5)
                u_d = torch.rand((k_eval, nt), device=device, generator=gen)
                rev = is_hid if s_next >= 1.0 - 1e-9 else (is_hid & (u_d < p_rev))
                _, lp_full, _ = masked_categorical_probs_and_logp(z_logits, 1.0, fb_row)
                z_map = lp_full.argmax(dim=-1)
                z_cur = torch.where(rev, z_map, z_cur)
            xy = (xy + h * v_xy) * mm_e

        xy_np = xy.cpu().numpy()
        z_np = z_cur.cpu().numpy()
        for ki in range(k_eval):
            z_row = z_np[ki, 1 : 1 + n_mov]
            assert int(z_row.max()) <= (3 if ki < same_q else 7)
            cr, sr, lr = zrel_to_cs_lay_np(z_row)
            y5 = np.stack([xy_np[ki, 1 : 1 + n_mov, 0], xy_np[ki, 1 : 1 + n_mov, 1], cr, sr, lr], axis=-1).astype(np.float32)
            tasks.append((it["fx"], it["strict_spec_v2"], y5, (ki < same_q)))

    evals = rust_pool.eval_batch(tasks)
    k1_evals = evals[0::k_eval]
    orc_evals = [
        max(evals[i * k_eval : (i + 1) * k_eval], key=lambda e: (e["reward_strict"], e["resolved_conns"], -e["num_vias"]))
        for i in range(len(val_fx_items))
    ]

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, float]:
        tot_c = sum(r["total_conns"] for r in rows)
        res_c = sum(r["resolved_conns"] for r in rows)
        return {
            "copper_micro": round(res_c / max(1, tot_c), 4),
            "mean_vias": round(float(np.mean([r["num_vias"] for r in rows])), 3),
            "mean_wire_mm": round(float(np.mean([r["wirelength_mm"] for r in rows])), 2),
            "mean_reward_strict": round(float(np.mean([r["reward_strict"] for r in rows])), 4),
            "zero_col300_rate": round(float(np.mean([1.0 if r["zero_collision_300um"] else 0.0 for r in rows])), 4),
        }

    dagger_rows: List[Dict[str, Any]] = []
    if return_dagger_records:
        for i_fx, it in enumerate(val_fx_items):
            cands = []
            for ki in range(k_eval):
                ev = evals[i_fx * k_eval + ki]
                cands.append(
                    {
                        "source": f"v35_grpo_k{ki}",
                        "y_mov": np.asarray(ev["y_leg"], dtype=np.float32),
                        "zero_collision_300um": bool(ev["zero_collision_300um"]),
                        "zero_collision_0mm": bool(ev.get("zero_collision_0mm", ev["zero_collision_300um"])),
                        "strict_feasible_300um": bool(ev.get("strict_feasible_300um", ev["zero_collision_300um"])),
                        "resolved_conns": int(ev["resolved_conns"]),
                        "total_conns": int(ev["total_conns"]),
                        "resolved_ratio": float(ev["resolved_conns"]) / max(1, int(ev["total_conns"])),
                        "copper_ratio": float(ev["resolved_conns"]) / max(1, int(ev["total_conns"])),
                        "num_vias": int(ev["num_vias"]),
                        "wirelength_mm": float(ev["wirelength_mm"]),
                        "proj_disp_mm": float(ev.get("proj_disp_mm", 0.0)),
                        "reward_strict": float(ev["reward_strict"]),
                    }
                )
            dagger_rows.append({"fixture_id": it["fx"]["fixture_id"], "sample": it["sample"], "candidates": cands})

    return {"k1": _agg(k1_evals), "mean_all": _agg(evals), "oracle_k": _agg(orc_evals)}, dagger_rows


def export_and_verify_v35_flow_onnx_strict(
    model: SubcircuitFlowPlacerV3,
    test_samples: List[Dict[str, Any]],
    onnx_path: Path,
    max_diff_gate: float = 2e-5,
) -> Dict[str, Any]:
    """Strict S5 §2.5 P1 pre-replace ONNX gate: verify checker, ops, finite diff < 2e-5 BEFORE os.replace!"""
    model_cpu = model.to("cpu").eval()
    s0 = test_samples[0]
    c0, a0 = build_flow_cond_and_adj(s0)
    fp0 = s0["fixed_pose"]
    nt = int(s0["n_total"])
    k0 = 2
    xy0 = np.zeros((k0, nt, 2), dtype=np.float32)
    z0 = np.zeros((k0, nt, 9), dtype=np.float32)
    z0[:, :, MASK_POSE_TOKEN] = 1.0
    ts0 = make_ts_embedding_torch(torch.tensor([[0.5]]), torch.tensor([[0.5]]), T_EMBED_DIM).numpy()

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = onnx_path.with_suffix(".onnx.tmp")
    torch.onnx.export(
        model_cpu,
        (
            torch.from_numpy(c0),
            torch.from_numpy(fp0),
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
        output_names=["vel_xy", "pose_logits"],
        dynamic_axes={
            "cond_feats": {0: "num_nodes"},
            "fixed_pose": {0: "num_nodes"},
            "mov_xy_t": {0: "batch_k", 1: "num_nodes"},
            "mov_z_oh": {0: "batch_k", 1: "num_nodes"},
            "adj": {1: "num_nodes", 2: "num_nodes"},
            "vel_xy": {0: "batch_k", 1: "num_nodes"},
            "pose_logits": {0: "batch_k", 1: "num_nodes"},
        },
    )

    om = onnx.load(str(tmp))
    onnx.checker.check_model(om)
    op_types = sorted({n.op_type for n in om.graph.node})
    non_safe = sorted(set(op_types) - PURE_RUST_SAFE_OPS)
    if non_safe:
        raise RuntimeError(f"ONNX gate rejected unsafe ops: {non_safe}")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(tmp), sess_options=so, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(202612)
    max_dv, max_dz = 0.0, 0.0
    for idx_s, s in enumerate(test_samples[:24]):
        cn, an = build_flow_cond_and_adj(s)
        fpn = s["fixed_pose"]
        nt_s, nm_s = int(s["n_total"]), int(s["n_mov"])
        kb = (1, 4, 8, 16)[idx_s % 4]
        xyn = np.zeros((kb, nt_s, 2), dtype=np.float32)
        xyn[:, 1 : 1 + nm_s, :] = rng.normal(0.0, 0.2, size=(kb, nm_s, 2)).astype(np.float32)
        zn = np.zeros((kb, nt_s, 9), dtype=np.float32)
        toks = rng.integers(0, 9, size=(kb, nm_s))
        for b_i in range(kb):
            zn[b_i, 1 + np.arange(nm_s), toks[b_i]] = 1.0
        t_val = (0.0, 5.0 / 16.0, 11.0 / 16.0, 15.0 / 16.0)[(idx_s // 4) % 4]
        s_val = min(1.0, t_val * 16.0 / 12.0)
        tsn = make_ts_embedding_torch(torch.tensor([[t_val]]), torch.tensor([[s_val]]), T_EMBED_DIM).numpy()
        with torch.no_grad():
            pt_v, pt_z = model_cpu(
                torch.from_numpy(cn), torch.from_numpy(fpn), torch.from_numpy(xyn),
                torch.from_numpy(zn), torch.from_numpy(tsn), torch.from_numpy(an),
            )
        ort_v, ort_z = sess.run(
            None,
            {"cond_feats": cn, "fixed_pose": fpn, "mov_xy_t": xyn, "mov_z_oh": zn, "ts_embed": tsn, "adj": an},
        )
        if not (np.all(np.isfinite(ort_v)) and np.all(np.isfinite(ort_z))):
            raise RuntimeError("ONNX gate rejected non-finite outputs!")
        dv = float(np.max(np.abs(pt_v.numpy() - ort_v)))
        dz = float(np.max(np.abs(pt_z.numpy() - ort_z)))
        max_dv = max(max_dv, dv)
        max_dz = max(max_dz, dz)

    max_all = max(max_dv, max_dz)
    if not np.isfinite(max_all) or max_all >= max_diff_gate:
        raise RuntimeError(f"ONNX gate rejected max_diff={max_all:.2e} >= {max_diff_gate:.2e}")

    os.replace(tmp, onnx_path)
    sz = onnx_path.stat().st_size
    return {
        "onnx_path": str(onnx_path),
        "size_bytes": int(sz),
        "size_mb": round(sz / (1024.0 * 1024.0), 3),
        "opset": 17,
        "op_types": op_types,
        "non_safe_ops": non_safe,
        "max_abs_diff_v": max_dv,
        "max_abs_diff_z": max_dz,
        "max_abs_diff_all": max_all,
    }


def _select_balanced_val(val_fxs: List[Dict[str, Any]], cap: int) -> List[Dict[str, Any]]:
    """Round-robin family balanced val selection (S5 §2.2 P1 fix)."""
    if cap <= 0 or cap >= len(val_fxs):
        return list(val_fxs)
    by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in val_fxs:
        by_fam[str(it["fx"].get("family", "other"))].append(it)
    out: List[Dict[str, Any]] = []
    fams = sorted(by_fam.keys())
    idx = 0
    while len(out) < cap:
        progressed = False
        for f in fams:
            if idx < len(by_fam[f]):
                out.append(by_fam[f][idx])
                progressed = True
                if len(out) >= cap:
                    break
        if not progressed:
            break
        idx += 1
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3.5 S5-Fixed Joint-Clipped Online Black-Box Rust LOO Flow-GRPO.")
    parser.add_argument("--init-ckpt", type=str, required=True)
    parser.add_argument("--grpo-dir", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--eda-cli", type=str, required=True)
    parser.add_argument("--rust-workers", type=int, default=8)
    parser.add_argument("--outer-steps", type=int, default=120)
    parser.add_argument("--conds-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--k-steps", type=int, default=10)
    parser.add_argument("--unmask-steps", type=int, default=7)
    parser.add_argument("--sde-amp", type=float, default=0.35)
    parser.add_argument("--lr", type=float, default=3.5e-5)
    parser.add_argument("--beta-xy", type=float, default=0.015)
    parser.add_argument("--beta-z", type=float, default=0.025)
    parser.add_argument("--clip-eps", type=float, default=0.10)
    parser.add_argument("--eval-every", type=int, default=12)
    parser.add_argument("--val-fx-cap", type=int, default=60)
    parser.add_argument("--max-wall-sec", type=float, default=1200.0)
    parser.add_argument("--dagger-min-step", type=int, default=20)
    parser.add_argument("--dagger-max-per-fx", type=int, default=12)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=202635)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grpo_dir = Path(args.grpo_dir)
    data_dir = Path(args.data_dir)

    with (grpo_dir / "v3_grpo_fixtures_train.pkl").open("rb") as f:
        raw_train_fxs = pickle.load(f)
    with (grpo_dir / "v3_grpo_fixtures_val.pkl").open("rb") as f:
        raw_val_fxs = pickle.load(f)
    with (data_dir / "v3_layout_val.pkl").open("rb") as f:
        val_layout = pickle.load(f)[:300]
    with (data_dir / "v3_layout_test.pkl").open("rb") as f:
        test_layout = pickle.load(f)

    # Clean strict-v2 reward specs on train & val (removes 126/27 verified non-existent 2-hop anchor-mismatch phantom edges!)
    train_fxs: List[Dict[str, Any]] = []
    train_removed = 0
    for it in raw_train_fxs:
        sp2, rem = build_strict_v2_clean_spec(it["fx"], it["strict_spec"])
        train_removed += rem
        if sp2["connections_spec"]:
            it2 = dict(it)
            it2["strict_spec_v2"] = sp2
            train_fxs.append(it2)

    val_fxs_all: List[Dict[str, Any]] = []
    val_removed = 0
    for it in raw_val_fxs:
        sp2, rem = build_strict_v2_clean_spec(it["fx"], it["strict_spec"])
        val_removed += rem
        if sp2["connections_spec"]:
            it2 = dict(it)
            it2["strict_spec_v2"] = sp2
            val_fxs_all.append(it2)
    val_fxs = _select_balanced_val(val_fxs_all, args.val_fx_cap)

    ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    model = SubcircuitFlowPlacerV3(
        cond_dim=ckpt.get("cond_dim", FLOW_COND_DIM),
        hidden_dim=ckpt.get("hidden_dim", 128),
        num_layers=ckpt.get("num_layers", 7),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])

    model_ref = copy.deepcopy(model).to(device)
    model_ref.eval()
    for p in model_ref.parameters():
        p.requires_grad = False

    trainable_params = configure_grpo_trainable_params(model, unfreeze_last_layers=3)
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)

    n_rw = max(1, min(args.rust_workers, (os.cpu_count() or 4)))
    print(
        f"[Flow-GRPO-v3.5 JOINT-CLIP] device={device} rust_workers={n_rw} "
        f"train_fxs={len(train_fxs)} (cleaned -{train_removed} phantom) val_fxs={len(val_fxs)} (cleaned -{val_removed} phantom) "
        f"outer_steps={args.outer_steps} B={args.conds_per_step}xG={args.group_size} trainable={sum(p.numel() for p in trainable_params):,}",
        flush=True,
    )

    rust_pool = PersistentRustPoolV35(Path(args.eda_cli), num_workers=n_rw)
    t0 = time.perf_counter()
    ckpt_path = out_dir / "best_flow_v35_grpo_joint.pt"
    dagger_train_buf: Dict[str, Dict[str, Any]] = {}
    actual_routed = 0

    try:
        val0_rust, _ = evaluate_grpo_v35_val_rust(model, val_fxs, rust_pool, device, k_eval=4)
        val0_geom = evaluate_v3_ctmc_validation(model, val_layout, device, steps=16, temp_xy=0.15)
        ref_med_err = float(val0_geom["median_centroid_err_mm"])
        best_val_score = (
            float(val0_rust["mean_all"]["mean_reward_strict"])
            + 0.5 * float(val0_rust["k1"]["mean_reward_strict"])
            + 0.5 * float(val0_rust["oracle_k"]["mean_reward_strict"])
        )
        torch.save(
            {
                "state_dict": model.state_dict(),
                "model_type": "SubcircuitFlowPlacerV3",
                "cond_dim": ckpt.get("cond_dim", FLOW_COND_DIM),
                "hidden_dim": ckpt.get("hidden_dim", 128),
                "num_layers": ckpt.get("num_layers", 7),
                "grpo_step": 0,
                "val_rust": val0_rust,
                "val_geom": val0_geom,
            },
            ckpt_path,
        )
        print(
            f"  [GRPO-v35 Step   0/{args.outer_steps} REF] "
            f"val_K1: Cu={100*val0_rust['k1']['copper_micro']:.2f}% vias={val0_rust['k1']['mean_vias']:.2f} R={val0_rust['k1']['mean_reward_strict']:+.4f} | "
            f"val_All: Cu={100*val0_rust['mean_all']['copper_micro']:.2f}% vias={val0_rust['mean_all']['mean_vias']:.2f} R={val0_rust['mean_all']['mean_reward_strict']:+.4f} | "
            f"val_Orc: Cu={100*val0_rust['oracle_k']['copper_micro']:.2f}% vias={val0_rust['oracle_k']['mean_vias']:.2f} | "
            f"geom_med={ref_med_err:.3f}mm lay={100*val0_geom['layer_acc']:.1f}%",
            flush=True,
        )

        beta_xy = float(args.beta_xy)
        beta_z = float(args.beta_z)
        low_kl_streak = 0
        rollbacks = 0
        temp_z = 0.90
        history: List[Dict[str, Any]] = []
        completed_steps = 0

        for step in range(1, args.outer_steps + 1):
            if args.max_wall_sec > 0 and (time.perf_counter() - t0) >= args.max_wall_sec:
                print(f"  [GRPO-v35] Reached max_wall_sec={args.max_wall_sec:.0f}s before step {step}; stopping cleanly.", flush=True)
                break
            ts = time.perf_counter()
            chosen_idxs = rng.choice(len(train_fxs), size=min(args.conds_per_step, len(train_fxs)), replace=False)
            chosen_fxs = []
            for ci, idx_i in enumerate(chosen_idxs):
                item_copy = dict(train_fxs[int(idx_i)])
                # 75% same-layer quota (enforced BEFORE sampling via masked softmax!), 25% free-layer
                item_copy["_rollout_force_same_layer"] = bool((step + ci) % 4 != 0)
                chosen_fxs.append(item_copy)

            model_old = copy.deepcopy(model).to(device)
            model_old.eval()
            for p in model_old.parameters():
                p.requires_grad = False

            roll = collect_joint_grpo_rollout(
                model_old=model_old,
                model_ref=model_ref,
                fx_items=chosen_fxs,
                rust_pool=rust_pool,
                device=device,
                group_size=args.group_size,
                k_steps=args.k_steps,
                unmask_steps=args.unmask_steps,
                sde_amp=args.sde_amp,
                init_temp_xy=0.65,
                temp_z=temp_z,
            )
            evals = roll["evals"]
            actual_routed += len(evals)
            completed_steps = step

            # Accumulate real ROUTE3D GRPO trajectories for DAgger Round 3 Critic v2.6 (zero extra routing cost!)
            if step >= args.dagger_min_step:
                for bi, it in enumerate(chosen_fxs):
                    fid = str(it["fx"]["fixture_id"])
                    if fid not in dagger_train_buf:
                        dagger_train_buf[fid] = {"fixture_id": fid, "sample": it["sample"], "candidates": []}
                    buf_c = dagger_train_buf[fid]["candidates"]
                    for gi in range(args.group_size):
                        ev = evals[bi * args.group_size + gi]
                        cand_row = {
                            "source": f"v35_grpo_s{step}_g{gi}",
                            "y_mov": np.asarray(ev["y_leg"], dtype=np.float32),
                            "zero_collision_300um": bool(ev["zero_collision_300um"]),
                            "zero_collision_0mm": bool(ev.get("zero_collision_0mm", ev["zero_collision_300um"])),
                            "strict_feasible_300um": bool(ev.get("strict_feasible_300um", ev["zero_collision_300um"])),
                            "resolved_conns": int(ev["resolved_conns"]),
                            "total_conns": int(ev["total_conns"]),
                            "resolved_ratio": float(ev["resolved_conns"]) / max(1, int(ev["total_conns"])),
                            "copper_ratio": float(ev["resolved_conns"]) / max(1, int(ev["total_conns"])),
                            "num_vias": int(ev["num_vias"]),
                            "wirelength_mm": float(ev["wirelength_mm"]),
                            "proj_disp_mm": float(ev.get("proj_disp_mm", 0.0)),
                            "reward_strict": float(ev["reward_strict"]),
                        }
                        if len(buf_c) < args.dagger_max_per_fx:
                            buf_c.append(cand_row)
                        else:
                            # Replace oldest candidate so buffer biases toward latest GRPO policy!
                            buf_c.pop(0)
                            buf_c.append(cand_row)

            rewards_np = roll["rewards"].numpy()
            adv_all = roll["advantages"].reshape(-1)
            roll_cu = sum(e["resolved_conns"] for e in evals) / max(1, sum(e["total_conns"] for e in evals))
            roll_vias = float(np.mean([e["num_vias"] for e in evals]))
            roll_r = float(rewards_np.mean())
            roll_r_std = float(rewards_np.std(axis=1).mean())

            rolled_back = False
            mean_kl_xy, mean_kl_z, max_lr, mean_clip = 0.0, 0.0, 0.0, 0.0

            if float(adv_all.abs().max().item()) >= 1e-6:
                snap_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                snap_opt = copy.deepcopy(opt.state_dict())

                b_cond = len(chosen_fxs)
                half_c = max(1, b_cond // 2)
                mini_slices = [(0, half_c * args.group_size)]
                if half_c < b_cond:
                    mini_slices.append((half_c * args.group_size, b_cond * args.group_size))

                kl_xy_list, kl_z_list, lr_list, cf_list = [], [], [], []
                model.eval()  # Keep dropout OFF during policy replay
                for sl_a, sl_b in mini_slices:
                    opt.zero_grad(set_to_none=True)
                    try:
                        st = accumulate_joint_clipped_grpo_grads(
                            model=model,
                            roll=roll,
                            sl_a=sl_a,
                            sl_b=sl_b,
                            device=device,
                            k_steps=args.k_steps,
                            sde_amp=args.sde_amp,
                            temp_z=temp_z,
                            beta_xy=beta_xy,
                            beta_z=beta_z,
                            clip_eps=args.clip_eps,
                        )
                        # Check ALL trainable gradients finite BEFORE opt.step() (S5 §2.7 fix!)
                        for p in trainable_params:
                            if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                                raise RuntimeError("Non-finite gradient detected before AdamW step")
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        opt.step()
                        kl_xy_list.append(st["mean_kl_xy"])
                        kl_z_list.append(st["mean_kl_z"])
                        lr_list.append(st["max_abs_log_ratio"])
                        cf_list.append(st["clip_frac"])
                    except RuntimeError as exc:
                        print(f"  [GRPO-v35 Step {step:3d}] FULL ROLLBACK (model+opt): {exc}", flush=True)
                        model.load_state_dict({k: v.to(device) for k, v in snap_model.items()})
                        opt.load_state_dict(snap_opt)
                        rollbacks += 1
                        rolled_back = True
                        beta_xy = min(1.0, beta_xy * 2.0)
                        beta_z = min(1.0, beta_z * 2.0)
                        break

                mean_kl_xy = float(np.mean(kl_xy_list)) if kl_xy_list else 0.0
                mean_kl_z = float(np.mean(kl_z_list)) if kl_z_list else 0.0
                max_lr = float(max(lr_list)) if lr_list else 0.0
                mean_clip = float(np.mean(cf_list)) if cf_list else 0.0

                if not rolled_back:
                    if mean_kl_xy > 0.015:
                        beta_xy = min(1.0, beta_xy * 2.0)
                        low_kl_streak = 0
                    elif mean_kl_xy < 0.004:
                        low_kl_streak += 1
                        if low_kl_streak >= 6:
                            beta_xy = max(0.002, beta_xy * 0.5)
                            low_kl_streak = 0
                    else:
                        low_kl_streak = 0
                    if mean_kl_z > 0.05:
                        beta_z = min(1.0, beta_z * 1.5)
                    elif mean_kl_z < 0.005:
                        beta_z = max(0.005, beta_z * 0.85)

            history.append(
                {
                    "step": step,
                    "roll_cu": round(roll_cu, 4),
                    "roll_vias": round(roll_vias, 3),
                    "roll_r": round(roll_r, 4),
                    "roll_r_std": round(roll_r_std, 4),
                    "kl_xy": round(mean_kl_xy, 5),
                    "kl_z": round(mean_kl_z, 5),
                    "max_abs_lr": round(max_lr, 4),
                    "clip_frac": round(mean_clip, 3),
                    "beta_xy": round(beta_xy, 5),
                    "rolled_back": rolled_back,
                }
            )
            print(
                f"  [GRPO-v35 Step {step:3d}/{args.outer_steps}] ({time.perf_counter()-ts:.1f}s) "
                f"Cu={100*roll_cu:.1f}% vias={roll_vias:.2f} R={roll_r:+.4f} (std={roll_r_std:.4f}) "
                f"kl_xy={mean_kl_xy:.4f} kl_z={mean_kl_z:.4f} clip={100*mean_clip:.0f}% beta={beta_xy:.4f}",
                flush=True,
            )

            # Never skip scheduled validation even on flat-reward steps (S5 §2.7 fix!)
            if step % args.eval_every == 0 or step == args.outer_steps:
                vr, _ = evaluate_grpo_v35_val_rust(model, val_fxs, rust_pool, device, k_eval=4)
                vg = evaluate_v3_ctmc_validation(model, val_layout, device, steps=16, temp_xy=0.15)
                geom_ok = (vg["median_centroid_err_mm"] <= ref_med_err + 0.45) and (vg["layer_acc"] >= 0.85)
                val_score = (
                    float(vr["mean_all"]["mean_reward_strict"])
                    + 0.5 * float(vr["k1"]["mean_reward_strict"])
                    + 0.5 * float(vr["oracle_k"]["mean_reward_strict"])
                )
                saved = ""
                if geom_ok and val_score > best_val_score:
                    best_val_score = val_score
                    saved = " *BEST*"
                    torch.save(
                        {
                            "state_dict": model.state_dict(),
                            "model_type": "SubcircuitFlowPlacerV3",
                            "cond_dim": ckpt.get("cond_dim", FLOW_COND_DIM),
                            "hidden_dim": ckpt.get("hidden_dim", 128),
                            "num_layers": ckpt.get("num_layers", 7),
                            "grpo_step": step,
                            "val_rust": vr,
                            "val_geom": vg,
                        },
                        ckpt_path,
                    )
                print(
                    f"    [GRPO-v35 VAL Step {step:3d}] "
                    f"K1: Cu={100*vr['k1']['copper_micro']:.2f}% vias={vr['k1']['mean_vias']:.2f} R={vr['k1']['mean_reward_strict']:+.4f} | "
                    f"All: Cu={100*vr['mean_all']['copper_micro']:.2f}% vias={vr['mean_all']['mean_vias']:.2f} R={vr['mean_all']['mean_reward_strict']:+.4f} | "
                    f"Orc: Cu={100*vr['oracle_k']['copper_micro']:.2f}% vias={vr['oracle_k']['mean_vias']:.2f} | "
                    f"geom_med={vg['median_centroid_err_mm']:.3f}mm lay={100*vg['layer_acc']:.1f}% ok={geom_ok}{saved}",
                    flush=True,
                )

        # Load best checkpoint, export strict-gated Opset-17 ONNX, and collect final GRPO DAgger R3 val trajectories!
        best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        best_model = SubcircuitFlowPlacerV3(
            cond_dim=best_ckpt["cond_dim"],
            hidden_dim=best_ckpt["hidden_dim"],
            num_layers=best_ckpt["num_layers"],
            dropout=0.0,
        )
        best_model.load_state_dict(best_ckpt["state_dict"])
        best_model.to(device)

        _, dagger_val_rows = evaluate_grpo_v35_val_rust(
            best_model, val_fxs, rust_pool, device, k_eval=8, return_dagger_records=True
        )
        dagger_train_rows = [v for v in dagger_train_buf.values() if len(v["candidates"]) >= 4]
        n_dt_cands = sum(len(r["candidates"]) for r in dagger_train_rows)
        n_dv_cands = sum(len(r["candidates"]) for r in dagger_val_rows)
        with (out_dir / "dagger_r3_grpo_train.pkl").open("wb") as f:
            pickle.dump(dagger_train_rows, f)
        with (out_dir / "dagger_r3_grpo_val.pkl").open("wb") as f:
            pickle.dump(dagger_val_rows, f)

        test_geom = evaluate_v3_ctmc_validation(best_model, test_layout, device, steps=16, temp_xy=0.15)
        ref_test_geom = evaluate_v3_ctmc_validation(model_ref, test_layout, device, steps=16, temp_xy=0.15)
        onnx_info = export_and_verify_v35_flow_onnx_strict(
            best_model, test_layout, out_dir / "subcircuit_flow_v35_grpo_joint.onnx", max_diff_gate=2e-5
        )

        summary = {
            "mode": "s5_fixed_joint_clip_online_rust_route3d_loo_flow_grpo",
            "backbone": "SubcircuitFlowPlacerV3 (2D + C4xZ2 Mask CTMC)",
            "train_elapsed_sec": round(time.perf_counter() - t0, 1),
            "planned_outer_steps": args.outer_steps,
            "completed_outer_steps": completed_steps,
            "actual_online_routed_trajectories": actual_routed,
            "best_grpo_step": int(best_ckpt["grpo_step"]),
            "rollbacks": rollbacks,
            "train_phantom_edges_cleaned": train_removed,
            "val_phantom_edges_cleaned": val_removed,
            "dagger_r3_train_fixtures": len(dagger_train_rows),
            "dagger_r3_train_trajectories": n_dt_cands,
            "dagger_r3_val_fixtures": len(dagger_val_rows),
            "dagger_r3_val_trajectories": n_dv_cands,
            "val_rust_ref": val0_rust,
            "val_rust_best": best_ckpt["val_rust"],
            "test_geom_ref": ref_test_geom,
            "test_geom_grpo": test_geom,
            "onnx_verification": onnx_info,
            "history": history,
        }
        (out_dir / "flow_v35_grpo_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[Flow-GRPO-v35 DONE in {summary['train_elapsed_sec']}s] best_step={summary['best_grpo_step']}/{completed_steps} "
            f"actual_routed={actual_routed} | DAggerR3=({len(dagger_train_rows)}fx/{n_dt_cands}tr, {len(dagger_val_rows)}fx/{n_dv_cands}val) | "
            f"val_R: {val0_rust['mean_all']['mean_reward_strict']:+.4f} -> {best_ckpt['val_rust']['mean_all']['mean_reward_strict']:+.4f} "
            f"val_vias: {val0_rust['mean_all']['mean_vias']:.2f} -> {best_ckpt['val_rust']['mean_all']['mean_vias']:.2f} | "
            f"test_med: {ref_test_geom['median_centroid_err_mm']:.3f} -> {test_geom['median_centroid_err_mm']:.3f}mm | "
            f"ONNX={onnx_info['size_mb']}MB diff={onnx_info['max_abs_diff_all']:.2e} unsafe={onnx_info['non_safe_ops']}",
            flush=True,
        )
    finally:
        rust_pool.close()


if __name__ == "__main__":
    main()
