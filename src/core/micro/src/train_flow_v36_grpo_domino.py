"""V3.6 Ablation A3: `Flow-GRPO v4 x DoMinO` Online Black-Box Linux Rust `ROUTE3D` RL Trainer.

Implements `deep3_critic_verihgn_beat_human_kitty.md` §4.2 ALL 5 RL fixes on top of Stream-5 joint clipping:
  1. EMA-smoothed denominator LOO advantage:
       A_hat_i = clip(A_i^LOO / max(sigma_group, 0.5 * sigma_EMA, 0.015), -3.0, +3.0)
  2. Ratchet-free PID log-proportional KL controller:
       beta_xy <- clip(beta_xy * exp(0.15 * clip((kl_xy - 0.012) / 0.012, -1, 1)), 0.003, 0.035)
  3. DoMinO terminal-TV regularized decoupled discrete C4xZ2 optimization:
       - Independent param groups & grad norm clip(1.0): pose_head lr=7e-5 (2x), vel+top3 GPS lr=3.5e-5
       - Discrete sampling temp_z=1.15, forbid_bottom=62.5% (5/8 same-layer + 3/8 free-layer per group)
       - DoMinO posterior CE (0.015) + jump-rate-weighted gKL (0.010) on legal support (Thm 6.2-6.3)
  4. Cosine-annealed SDE exploration (sde_amp 0.55 -> 0.35), stratified init_temp_xy [0.35, 0.55, 0.70, 0.85],
     and Online Hard-Fixture Curriculum (70% copper-variance hard boards + 30% easy replay, warm-started from R2/R3).
  5. Copper-heavy training reward (1.5*c - 0.28*p_v - 0.08*p_l - 0.05*p_d)/n + 0.025 multi-corridor diversity bonus
     for best-copper layouts separated by >= 2 mm, while validation strictly uses frozen `strict-v2` metrics!
  6. Explicitly logs Step 15/30/45/60/80 snapshots to prove breaking the Step-45 plateau (Gate G7) and harvests
     fresh R4 DAgger trajectories (`dagger_r4_v36_{train,val}.pkl`) for `Critic v3-R4`!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

LAB_ROOT = Path(__file__).resolve().parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))
sys.path.insert(0, str(LAB_ROOT / "artifacts" / "v3_phase35"))

from src.flow_v3_math import compute_loo_advantages, sde_kernel_step
from src.layout_tensors import FLOW_COND_DIM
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
from train_flow_v35_grpo_joint import (
    PersistentRustPoolV35,
    _select_balanced_val,
    build_strict_v2_clean_spec,
    collate_grpo_conditions,
    compute_step_xy_logratio_and_kl,
    compute_step_z_logratio_and_kl,
    evaluate_grpo_v35_val_rust,
    export_and_verify_v35_flow_onnx_strict,
    masked_categorical_probs_and_logp,
)


def compute_v4_copper_diversity_rewards(
    evals: List[Dict[str, Any]],
    b_cond: int,
    group_size: int,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Compute §4.2 #5 copper-heavy + multi-corridor diversity training reward [B_cond, G]."""
    r_mat = np.zeros((b_cond, group_size), dtype=np.float32)
    r_strict_mat = np.zeros((b_cond, group_size), dtype=np.float32)

    for bi in range(b_cond):
        grp = evals[bi * group_size : (bi + 1) * group_size]
        feas = [bool(e.get("strict_feasible_300um", e.get("zero_collision_300um", False))) for e in grp]
        cus = [int(grp[gi]["resolved_conns"]) if feas[gi] else -1 for gi in range(group_size)]
        max_cu = max(cus)
        ys = [np.asarray(e["y_leg"], dtype=np.float32)[:, :2] for e in grp]

        for gi, ev in enumerate(grp):
            r_strict_mat[bi, gi] = float(ev["reward_strict"])
            if not feas[gi]:
                r_mat[bi, gi] = -1.0
                continue
            n = max(1, int(ev["total_conns"]))
            c = float(ev["resolved_conns"])
            vias = float(max(0, int(ev["num_vias"])))
            p_v = vias / (1.0 + vias / 2.0)  # smooth bounded via penalty consistent with strict spec scale
            ref_l = max(5.0, float(n) * 3.5)
            l_mm = float(ev.get("wirelength_mm", 0.0))
            p_l = l_mm / (ref_l + l_mm)
            disp = float(ev.get("proj_disp_mm", 0.0))
            p_d = disp / (2.0 + disp)
            base_r = (1.5 * c - 0.28 * p_v - 0.08 * p_l - 0.05 * p_d) / float(n)

            div_bonus = 0.0
            if cus[gi] == max_cu and max_cu > 0:
                peers = [j for j in range(group_size) if j != gi and cus[j] == max_cu]
                if peers:
                    min_dist = min(float(np.mean(np.linalg.norm(ys[gi] - ys[j], axis=-1))) for j in peers)
                    div_bonus = 0.025 * math.tanh(min_dist / 0.20)
                else:
                    # Unique sole best copper layout in group gets full corridor discovery reward!
                    div_bonus = 0.025
            r_mat[bi, gi] = float(base_r + div_bonus)

    return torch.from_numpy(r_mat), r_strict_mat


def compute_ema_normalized_loo_advantages(
    rewards: torch.Tensor,
    sigma_ema: float,
) -> Tuple[torch.Tensor, float]:
    """Exact §4.2 #1 EMA-smoothed denominator LOO advantage."""
    loo_adv = compute_loo_advantages(rewards)
    row_std = rewards.std(dim=1, unbiased=False, keepdim=True)
    mean_std = float(row_std.mean().item())
    new_sigma_ema = 0.95 * float(sigma_ema) + 0.05 * mean_std
    denom = torch.clamp(row_std, min=max(0.5 * new_sigma_ema, 0.015))
    adv_norm = torch.clamp(loo_adv / denom, -3.0, 3.0)
    adv_norm = torch.where(row_std < 1e-6, torch.zeros_like(adv_norm), adv_norm)
    return adv_norm, new_sigma_ema


def pid_update_beta_xy(beta_xy: float, mean_kl_xy: float, kl_target: float = 0.012) -> float:
    """Exact §4.2 #2 ratchet-free PID log-proportional KL controller."""
    err = max(-1.0, min(1.0, (float(mean_kl_xy) - kl_target) / kl_target))
    new_beta = float(beta_xy) * math.exp(0.15 * err)
    return max(0.003, min(0.035, new_beta))


def configure_v4_decoupled_param_groups(
    model: SubcircuitFlowPlacerV3,
    lr_vel: float = 3.5e-5,
    lr_pose: float = 7.0e-5,
    unfreeze_last_layers: int = 3,
) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter], List[Dict[str, Any]]]:
    """Separate pose_head (2x lr, independent grad clip) from vel_head + last 3 GPS blocks (§4.2 #3)."""
    for p in model.parameters():
        p.requires_grad = False

    pose_params: List[torch.nn.Parameter] = []
    vel_bb_params: List[torch.nn.Parameter] = []

    for name, p in model.named_parameters():
        if name.startswith("pose_"):
            p.requires_grad = True
            pose_params.append(p)
        elif name.startswith("vel_"):
            p.requires_grad = True
            vel_bb_params.append(p)

    n_l = len(model.layers)
    for idx in range(max(0, n_l - unfreeze_last_layers), n_l):
        for p in model.layers[idx].parameters():
            p.requires_grad = True
            vel_bb_params.append(p)
        for p in model.layer_ts_projs[idx].parameters():
            p.requires_grad = True
            vel_bb_params.append(p)

    param_groups = [
        {"params": vel_bb_params, "lr": lr_vel, "weight_decay": 1e-4},
        {"params": pose_params, "lr": lr_pose, "weight_decay": 1e-4},
    ]
    return vel_bb_params, pose_params, param_groups


@torch.no_grad()
def collect_v4_domino_rollout(
    model_old: SubcircuitFlowPlacerV3,
    model_ref: SubcircuitFlowPlacerV3,
    fx_items: List[Dict[str, Any]],
    rust_pool: PersistentRustPoolV35,
    device: torch.device,
    group_size: int = 8,
    k_steps: int = 10,
    unmask_steps: int = 7,
    sde_amp: float = 0.45,
    temp_z: float = 1.15,
    same_layer_per_group: int = 5,
    sigma_ema: float = 0.025,
) -> Dict[str, Any]:
    """Collect G=8 trajectories/board with stratified init_temp_xy, 62.5% forbid_bottom, and temp_z=1.15."""
    assert 1 <= unmask_steps <= k_steps
    model_old.eval()
    model_ref.eval()

    b_cond = len(fx_items)
    total_m = b_cond * group_size
    rep_samples = [it["sample"] for it in fx_items for _ in range(group_size)]

    # 62.5% same-layer quota (5 same-layer + 3 free-layer per 8-trajectory group, §4.2 #3)
    forbid_bottom_list = [(gi < same_layer_per_group) for _ in range(b_cond) for gi in range(group_size)]
    forbid_bottom = torch.tensor(forbid_bottom_list, device=device, dtype=torch.bool)

    # Stratified initial noise temperatures across G=8 (§4.2 #4)
    base_init_temps = [0.35, 0.55, 0.70, 0.85]
    init_temps = torch.tensor(
        [base_init_temps[(gi * len(base_init_temps)) // group_size] for _ in range(b_cond) for gi in range(group_size)],
        device=device,
        dtype=torch.float32,
    ).view(total_m, 1, 1)

    batch = collate_grpo_conditions(rep_samples, device)
    cond, adj, fixed_p = batch["cond"], batch["adj"], batch["fixed_pose"]
    nm, mm = batch["node_mask"], batch["mov_mask"]
    mm_e = mm.unsqueeze(-1)
    n_max = cond.shape[1]

    mu_0 = make_flow_v3_x0_mean_torch(cond)
    scale_xy = torch.tensor([SIGMA_XY, SIGMA_XY], device=device, dtype=torch.float32)

    xy = (mu_0 + init_temps * SIGMA_XY * torch.randn_like(mu_0)) * mm_e
    z_cur = torch.full((total_m, n_max), MASK_POSE_TOKEN, device=device, dtype=torch.long)
    h = 1.0 / float(k_steps)

    step_records: List[Dict[str, Any]] = []
    for k in range(k_steps):
        t_k = k / float(k_steps)
        s_k = min(1.0, k / float(unmask_steps))
        s_next = min(1.0, (k + 1) / float(unmask_steps))
        rho_k = 1.0 if s_next >= 1.0 - 1e-9 else (s_next - s_k) / max(1e-6, 1.0 - s_k)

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
        raw_xy = (mu_old + torch.sqrt(d_var) * torch.randn_like(mu_old)) * mm_e

        rev_mask = torch.zeros((total_m, n_max), device=device, dtype=torch.bool)
        c_drawn = torch.zeros((total_m, n_max), device=device, dtype=torch.long)
        logp_z_old = torch.zeros((total_m, n_max), device=device, dtype=torch.float64)
        _, logp_z_ref_full, _ = masked_categorical_probs_and_logp(z_logits_ref, temp_z, forbid_bottom)

        if s_k < 1.0:
            is_hid = (z_cur == MASK_POSE_TOKEN) & (mm > 0.5)
            rev_mask = is_hid if s_next >= 1.0 - 1e-9 else (is_hid & (torch.rand((total_m, n_max), device=device) < rho_k))
            if bool(rev_mask.any().item()):
                probs_old, lp_old_full, _ = masked_categorical_probs_and_logp(z_logits_old, temp_z, forbid_bottom)
                flat_draw = torch.multinomial(probs_old.reshape(-1, NUM_POSE_TOKENS), 1).reshape(total_m, n_max)
                c_drawn = flat_draw
                logp_z_old = lp_old_full.gather(-1, c_drawn.unsqueeze(-1)).squeeze(-1)
                z_next = torch.where(rev_mask, c_drawn, z_cur)
                if bool(((z_next >= 4) & (z_next < 8) & forbid_bottom.unsqueeze(-1) & (mm > 0.5)).any().item()):
                    raise AssertionError("Illegal bottom token drawn in forbid_bottom slot!")
            else:
                z_next = z_cur
        else:
            z_next = z_cur

        step_records.append(
            {
                "t_k": t_k,
                "s_k": s_k,
                "rho_k": rho_k,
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

    if bool(((z_cur == MASK_POSE_TOKEN) & (mm > 0.5)).any().item()):
        raise AssertionError("Unrevealed MASK_POSE_TOKEN remaining after rollout!")

    xy_np = xy.cpu().numpy()
    z_np = z_cur.cpu().numpy()
    tasks: List[Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, bool]] = []
    for bi, it in enumerate(fx_items):
        fx = it["fx"]
        spec = it["strict_spec_v2"]
        n_mov = int(it["sample"]["n_mov"])
        for gi in range(group_size):
            row = bi * group_size + gi
            force_same = gi < same_layer_per_group
            z_row = z_np[row, 1 : 1 + n_mov]
            assert int(z_row.min()) >= 0 and int(z_row.max()) <= (3 if force_same else 7)
            cr, sr, lr = zrel_to_cs_lay_np(z_row)
            y5 = np.stack([xy_np[row, 1 : 1 + n_mov, 0], xy_np[row, 1 : 1 + n_mov, 1], cr, sr, lr], axis=-1).astype(np.float32)
            tasks.append((fx, spec, y5, force_same))

    evals = rust_pool.eval_batch(tasks)
    r_train, r_strict_np = compute_v4_copper_diversity_rewards(evals, b_cond, group_size)
    adv_mat, new_sigma_ema = compute_ema_normalized_loo_advantages(r_train, sigma_ema)

    return {
        "batch_cpu": {k: v.cpu() for k, v in batch.items()},
        "mu_0_cpu": mu_0.cpu(),
        "forbid_bottom_cpu": forbid_bottom.cpu(),
        "step_records": step_records,
        "rewards_train": r_train,
        "rewards_strict": r_strict_np,
        "advantages": adv_mat,
        "sigma_ema": new_sigma_ema,
        "evals": evals,
    }


def accumulate_v4_domino_grads(
    model: SubcircuitFlowPlacerV3,
    roll: Dict[str, Any],
    sl_a: int,
    sl_b: int,
    device: torch.device,
    k_steps: int,
    sde_amp: float,
    temp_z: float,
    beta_xy: float,
    lambda_ce: float = 0.015,
    lambda_gkl: float = 0.010,
    clip_eps: float = 0.12,
) -> Dict[str, float]:
    """2-pass O(1)-VRAM exact joint-clipped Flow-GRPO v4 + DoMinO posterior CE/gKL backward pass."""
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

    # Pass 1: exact FP64 joint trajectory log-ratio (no_grad)
    log_r_joint = torch.zeros((m_cnt,), device=device, dtype=torch.float64)
    with torch.no_grad():
        for sr in roll["step_records"]:
            t_k, s_k = sr["t_k"], sr["s_k"]
            z_oh = F.one_hot(sr["z_k"][sl_a:sl_b].to(device), num_classes=9).float() * mm_e
            ts_emb = make_ts_embedding_torch(torch.full((m_cnt, 1), t_k, device=device), torch.full((m_cnt, 1), s_k, device=device), T_EMBED_DIM)
            v_th, z_logits_th = model.forward_batch(cond_m, fp_m, sr["xy_k"][sl_a:sl_b].to(device), z_oh, ts_emb, adj_m, node_mask=nm_m)
            mu_th, _ = sde_kernel_step(sr["xy_k"][sl_a:sl_b].to(device), v_th, mu0_m, scale_xy, s=t_k, h=h, amp=sde_amp)
            lr_x, _ = compute_step_xy_logratio_and_kl(mu_th, sr["d_var"].to(device), sr["raw_xy"][sl_a:sl_b].to(device), sr["mu_old"][sl_a:sl_b].to(device), sr["mu_ref"][sl_a:sl_b].to(device), mm_m > 0.5)
            lr_z, _ = compute_step_z_logratio_and_kl(
                z_logits_th, sr["c_drawn"][sl_a:sl_b].to(device), sr["logp_z_old"][sl_a:sl_b].to(device),
                sr["logp_z_ref_full"][sl_a:sl_b].to(device), sr["rev_mask"][sl_a:sl_b].to(device), mm_m, fb_m, temp_z,
            )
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

    # Pass 2: exact step-wise gradient accumulation with DoMinO posterior CE + gKL
    kl_xy_sum = 0.0
    kl_z_sum = 0.0
    n_unmask_steps = 0
    mov_b = mm_m > 0.5
    mov_cnt = mm_m.sum(dim=-1).clamp_min(1.0)

    for sr in roll["step_records"]:
        t_k, s_k, rho_k = sr["t_k"], sr["s_k"], float(sr["rho_k"])
        xy_k = sr["xy_k"][sl_a:sl_b].to(device)
        z_k = sr["z_k"][sl_a:sl_b].to(device)
        raw_xy = sr["raw_xy"][sl_a:sl_b].to(device)
        mu_old = sr["mu_old"][sl_a:sl_b].to(device)
        mu_ref = sr["mu_ref"][sl_a:sl_b].to(device)
        d_var = sr["d_var"].to(device)
        rev_m = sr["rev_mask"][sl_a:sl_b].to(device)
        c_dr = sr["c_drawn"][sl_a:sl_b].to(device)
        lp_old = sr["logp_z_old"][sl_a:sl_b].to(device)
        lp_ref_full = sr["logp_z_ref_full"][sl_a:sl_b].to(device)

        z_oh = F.one_hot(z_k, num_classes=9).float() * mm_e
        ts_emb = make_ts_embedding_torch(torch.full((m_cnt, 1), t_k, device=device), torch.full((m_cnt, 1), s_k, device=device), T_EMBED_DIM)
        v_th, z_logits_th = model.forward_batch(cond_m, fp_m, xy_k, z_oh, ts_emb, adj_m, node_mask=nm_m)
        mu_th, _ = sde_kernel_step(xy_k, v_th, mu0_m, scale_xy, s=t_k, h=h, amp=sde_amp)
        lr_x, kl_xy_row = compute_step_xy_logratio_and_kl(mu_th, d_var, raw_xy, mu_old, mu_ref, mov_b)

        # Discrete log-ratio + DoMinO posterior CE & rate-weighted gKL (Theorem 6.2-6.3)
        _, lp_th_full, legal_mask = masked_categorical_probs_and_logp(z_logits_th, temp_z, fb_m)
        rev_b = rev_m.bool()
        if bool(rev_b.any().item()):
            lp_th_c = lp_th_full.gather(-1, c_dr.unsqueeze(-1)).squeeze(-1)
            lr_z = (lp_th_c - lp_old.double()).masked_fill(~rev_b, 0.0).sum(dim=-1)
        else:
            lr_z = torch.zeros((m_cnt,), device=device, dtype=torch.float64)

        if s_k < 1.0:
            p_ref = torch.where(legal_mask, lp_ref_full.double().exp(), torch.zeros_like(lp_ref_full, dtype=torch.float64))
            ce_tok = torch.where(legal_mask, -p_ref * lp_th_full, torch.zeros_like(lp_th_full)).sum(dim=-1)
            kl_tok = torch.where(legal_mask, p_ref * (lp_ref_full.double() - lp_th_full), torch.zeros_like(lp_th_full)).sum(dim=-1)
            ce_row = ce_tok.masked_fill(~mov_b, 0.0).sum(dim=-1).float() / mov_cnt
            kl_row = kl_tok.masked_fill(~mov_b, 0.0).sum(dim=-1).float() / mov_cnt
            domino_reg = (float(lambda_ce) * ce_row.mean() + float(lambda_gkl) * rho_k * kl_row.mean()) / float(k_steps)
            kl_z_sum += float(kl_row.mean().item())
            n_unmask_steps += 1
        else:
            domino_reg = torch.zeros((), device=device)

        pg_step = (w_joint.double() * (lr_x + lr_z)).mean().float() / float(k_steps)
        kl_xy_step = kl_xy_row.mean() / float(k_steps)
        step_loss = -pg_step + float(beta_xy) * kl_xy_step + domino_reg
        step_loss.backward()
        kl_xy_sum += float(kl_xy_row.mean().item())

    return {
        "max_abs_log_ratio": max_abs_lr,
        "clip_frac": clip_frac,
        "mean_kl_xy": kl_xy_sum / float(k_steps),
        "mean_kl_z": kl_z_sum / max(1, n_unmask_steps),
    }


def _init_curriculum_difficulty(
    train_fxs: List[Dict[str, Any]],
    dagger2_path: Optional[Path],
    dagger3_path: Optional[Path],
) -> Tuple[np.ndarray, np.ndarray]:
    """Cold-start hard-fixture curriculum scores d_b from R2+R3 historical copper variance (§4.2 #4)."""
    hist_cu_var: Dict[str, Tuple[float, bool, float]] = {}
    for p in (dagger2_path, dagger3_path):
        if p is not None and p.exists():
            for row in pickle.load(p.open("rb")):
                fid = str(row.get("fixture_id", ""))
                cands = row.get("candidates", [])
                if len(cands) >= 2:
                    cus = [int(c.get("resolved_conns", 0)) for c in cands]
                    tots = [max(1, int(c.get("total_conns", 1))) for c in cands]
                    vias = [int(c.get("num_vias", 0)) for c in cands]
                    mean_c = float(np.mean([c / t for c, t in zip(cus, tots)]))
                    has_v = max(cus) > min(cus)
                    mean_v = float(np.mean(vias))
                    prev = hist_cu_var.get(fid)
                    if prev is None or has_v:
                        hist_cu_var[fid] = (mean_c, has_v or (prev[1] if prev else False), mean_v)

    diff = np.zeros(len(train_fxs), dtype=np.float64)
    is_hard = np.zeros(len(train_fxs), dtype=bool)
    for i, it in enumerate(train_fxs):
        fid = str(it["fx"]["fixture_id"])
        if fid in hist_cu_var:
            mc, hv, mv = hist_cu_var[fid]
            diff[i] = 0.25 + 1.5 * (1.0 - mc) + (2.0 if hv else 0.0) + 0.3 * min(1.0, mv / 4.0)
            is_hard[i] = hv or (mc < 0.99)
        else:
            diff[i] = 0.50 + 0.05 * len(it["fx"]["parts"])
            is_hard[i] = False
    return diff, is_hard


def _compute_curriculum_probs(diff: np.ndarray, is_hard: np.ndarray) -> np.ndarray:
    """70% sampling mass on copper-variance hard boards + 30% on easy replay boards (§4.2 #4)."""
    n = len(diff)
    if not np.any(is_hard) or np.all(is_hard):
        return diff / np.sum(diff)
    p = np.zeros(n, dtype=np.float64)
    h_w = diff[is_hard]
    e_w = diff[~is_hard]
    p[is_hard] = 0.70 * (h_w / np.sum(h_w))
    p[~is_hard] = 0.30 * (e_w / np.sum(e_w))
    return p / np.sum(p)


def main() -> None:
    parser = argparse.ArgumentParser(description="V3.6 Ablation A3: Flow-GRPO v4 x DoMinO Online Rust RL Trainer.")
    parser.add_argument("--init-ckpt", type=str, required=True)
    parser.add_argument("--grpo-dir", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--dagger3-dir", type=str, default="")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--eda-cli", type=str, required=True)
    parser.add_argument("--rust-workers", type=int, default=10)
    parser.add_argument("--outer-steps", type=int, default=80)
    parser.add_argument("--conds-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--k-steps", type=int, default=10)
    parser.add_argument("--unmask-steps", type=int, default=7)
    parser.add_argument("--lr-vel", type=float, default=3.5e-5)
    parser.add_argument("--lr-pose", type=float, default=7.0e-5)
    parser.add_argument("--temp-z", type=float, default=1.15)
    parser.add_argument("--lambda-gkl", type=float, default=0.005)
    parser.add_argument("--same-layer-per-group", type=int, default=5)
    parser.add_argument("--val-fx-cap", type=int, default=48)
    parser.add_argument("--test-geom-cap", type=int, default=0, help="0=all 1375 v2_test; >0 for quick CPU smoke test")
    parser.add_argument("--max-wall-sec", type=float, default=1080.0)
    parser.add_argument("--dagger-min-step", type=int, default=15)
    parser.add_argument("--dagger-max-per-fx", type=int, default=12)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=202636)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grpo_dir, data_dir = Path(args.grpo_dir), Path(args.data_dir)

    raw_train_fxs = pickle.load((grpo_dir / "v3_grpo_fixtures_train.pkl").open("rb"))
    raw_val_fxs = pickle.load((grpo_dir / "v3_grpo_fixtures_val.pkl").open("rb"))
    val_layout = pickle.load((data_dir / "v3_layout_val.pkl").open("rb"))[: (args.test_geom_cap if args.test_geom_cap > 0 else 300)]
    test_layout_full = pickle.load((data_dir / "v3_layout_test.pkl").open("rb"))
    test_layout = test_layout_full[: args.test_geom_cap] if args.test_geom_cap > 0 else test_layout_full

    train_fxs, train_rem = [], 0
    for it in raw_train_fxs:
        sp2, rem = build_strict_v2_clean_spec(it["fx"], it["strict_spec"])
        train_rem += rem
        if sp2["connections_spec"]:
            it2 = dict(it)
            it2["strict_spec_v2"] = sp2
            train_fxs.append(it2)

    val_fxs_all, val_rem = [], 0
    for it in raw_val_fxs:
        sp2, rem = build_strict_v2_clean_spec(it["fx"], it["strict_spec"])
        val_rem += rem
        if sp2["connections_spec"]:
            it2 = dict(it)
            it2["strict_spec_v2"] = sp2
            val_fxs_all.append(it2)
    val_fxs = _select_balanced_val(val_fxs_all, args.val_fx_cap)

    d2_p = grpo_dir / "v3_phase3_dagger_train.pkl"
    d3_p = (Path(args.dagger3_dir) / "dagger_r3_grpo_train.pkl") if args.dagger3_dir else None
    diff_scores, is_hard = _init_curriculum_difficulty(train_fxs, d2_p, d3_p)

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

    vel_bb_params, pose_params, param_groups = configure_v4_decoupled_param_groups(
        model, lr_vel=args.lr_vel, lr_pose=args.lr_pose, unfreeze_last_layers=3
    )
    opt = torch.optim.AdamW(param_groups)

    n_rw = max(1, min(args.rust_workers, (os.cpu_count() or 4)))
    print(
        f"[Flow-GRPO-v4 x DoMinO] device={device} workers={n_rw} train_fxs={len(train_fxs)} (hard={int(is_hard.sum())}) "
        f"val_fxs={len(val_fxs)} steps={args.outer_steps} | vel_params={sum(p.numel() for p in vel_bb_params):,} "
        f"pose_params={sum(p.numel() for p in pose_params):,} (lr={args.lr_pose:.1e})",
        flush=True,
    )

    rust_pool = PersistentRustPoolV35(Path(args.eda_cli), num_workers=n_rw)
    t0 = time.perf_counter()
    ckpt_path = out_dir / "best_flow_v36_grpo_domino.pt"
    dagger_r4_buf: Dict[str, Dict[str, Any]] = {}
    actual_routed = 0
    eval_steps = {15, 30, 45, 60, args.outer_steps}
    step_snapshots: Dict[str, Any] = {}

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
            f"  [GRPO-v4 Step  0/{args.outer_steps} REF] "
            f"K1: Cu={100*val0_rust['k1']['copper_micro']:.2f}% ({val0_rust['k1']['mean_vias']:.2f}v) | "
            f"All: Cu={100*val0_rust['mean_all']['copper_micro']:.2f}% ({val0_rust['mean_all']['mean_vias']:.2f}v, R={val0_rust['mean_all']['mean_reward_strict']:+.4f}) | "
            f"Orc: Cu={100*val0_rust['oracle_k']['copper_micro']:.2f}% ({val0_rust['oracle_k']['mean_vias']:.2f}v) | "
            f"geom={ref_med_err:.3f}mm",
            flush=True,
        )

        beta_xy = 0.012
        sigma_ema = 0.025
        rollbacks = 0
        completed_steps = 0
        history: List[Dict[str, Any]] = []

        for step in range(1, args.outer_steps + 1):
            if args.max_wall_sec > 0 and (time.perf_counter() - t0) >= args.max_wall_sec:
                print(f"  [GRPO-v4] Hit max_wall_sec={args.max_wall_sec:.0f}s before step {step}; stopping cleanly.", flush=True)
                break
            ts = time.perf_counter()

            # Cosine-annealed SDE exploration 0.55 -> 0.35 (§4.2 #4)
            prog = (step - 1) / max(1, args.outer_steps - 1)
            sde_amp = 0.35 + 0.5 * (0.55 - 0.35) * (1.0 + math.cos(math.pi * prog))

            probs_cur = _compute_curriculum_probs(diff_scores, is_hard)
            chosen_idxs = rng.choice(len(train_fxs), size=min(args.conds_per_step, len(train_fxs)), replace=False, p=probs_cur)
            chosen_fxs = [train_fxs[int(i)] for i in chosen_idxs]

            model_old = copy.deepcopy(model).to(device)
            model_old.eval()
            for p in model_old.parameters():
                p.requires_grad = False

            roll = collect_v4_domino_rollout(
                model_old=model_old,
                model_ref=model_ref,
                fx_items=chosen_fxs,
                rust_pool=rust_pool,
                device=device,
                group_size=args.group_size,
                k_steps=args.k_steps,
                unmask_steps=args.unmask_steps,
                sde_amp=sde_amp,
                temp_z=args.temp_z,
                same_layer_per_group=args.same_layer_per_group,
                sigma_ema=sigma_ema,
            )
            evals = roll["evals"]
            sigma_ema = float(roll["sigma_ema"])
            actual_routed += len(evals)
            completed_steps = step

            # Update online hard-fixture curriculum difficulty scores + harvest R4 DAgger buffer!
            for bi, idx_fx in enumerate(chosen_idxs):
                grp = evals[bi * args.group_size : (bi + 1) * args.group_size]
                cus = [int(e["resolved_conns"]) for e in grp]
                tots = [max(1, int(e["total_conns"])) for e in grp]
                vias = [int(e["num_vias"]) for e in grp]
                mc = float(np.mean([c / t for c, t in zip(cus, tots)]))
                hv = max(cus) > min(cus)
                mv = float(np.mean(vias))
                new_d = 0.25 + 1.5 * (1.0 - mc) + (2.0 if hv else 0.0) + 0.3 * min(1.0, mv / 4.0)
                diff_scores[int(idx_fx)] = 0.5 * diff_scores[int(idx_fx)] + 0.5 * new_d
                is_hard[int(idx_fx)] = bool(hv or (mc < 0.99))

                if step >= args.dagger_min_step:
                    it = train_fxs[int(idx_fx)]
                    fid = str(it["fx"]["fixture_id"])
                    if fid not in dagger_r4_buf:
                        dagger_r4_buf[fid] = {"fixture_id": fid, "sample": it["sample"], "candidates": []}
                    buf_c = dagger_r4_buf[fid]["candidates"]
                    for gi, ev in enumerate(grp):
                        rr = float(ev["resolved_conns"]) / max(1, int(ev["total_conns"]))
                        row_c = {
                            "source": f"v36_domino_s{step}_g{gi}",
                            "y_mov": np.asarray(ev["y_leg"], dtype=np.float32),
                            "zero_collision_300um": bool(ev["zero_collision_300um"]),
                            "zero_collision_0mm": bool(ev.get("zero_collision_0mm", ev["zero_collision_300um"])),
                            "strict_feasible_300um": bool(ev.get("strict_feasible_300um", ev["zero_collision_300um"])),
                            "resolved_conns": int(ev["resolved_conns"]),
                            "total_conns": int(ev["total_conns"]),
                            "resolved_ratio": rr,
                            "copper_ratio": rr,
                            "num_vias": int(ev["num_vias"]),
                            "wirelength_mm": float(ev["wirelength_mm"]),
                            "proj_disp_mm": float(ev.get("proj_disp_mm", 0.0)),
                            "reward_strict": float(ev["reward_strict"]),
                        }
                        if len(buf_c) < args.dagger_max_per_fx:
                            buf_c.append(row_c)
                        else:
                            buf_c.pop(0)
                            buf_c.append(row_c)

            adv_all = roll["advantages"].reshape(-1)
            roll_cu = sum(e["resolved_conns"] for e in evals) / max(1, sum(e["total_conns"] for e in evals))
            roll_vias = float(np.mean([e["num_vias"] for e in evals]))
            roll_r_str = float(roll["rewards_strict"].mean())
            roll_r_std = float(roll["rewards_train"].numpy().std(axis=1).mean())

            rolled_back = False
            mean_kl_xy, mean_kl_z, max_lr, mean_clip = 0.0, 0.0, 0.0, 0.0

            if float(adv_all.abs().max().item()) >= 1e-6:
                snap_m = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                snap_o = copy.deepcopy(opt.state_dict())

                b_cond = len(chosen_fxs)
                half_c = max(1, b_cond // 2)
                mini_slices = [(0, half_c * args.group_size)]
                if half_c < b_cond:
                    mini_slices.append((half_c * args.group_size, b_cond * args.group_size))

                kl_xy_l, kl_z_l, lr_l, cf_l = [], [], [], []
                model.eval()
                for sl_a, sl_b in mini_slices:
                    opt.zero_grad(set_to_none=True)
                    try:
                        st = accumulate_v4_domino_grads(
                            model=model, roll=roll, sl_a=sl_a, sl_b=sl_b, device=device,
                            k_steps=args.k_steps, sde_amp=sde_amp, temp_z=args.temp_z,
                            beta_xy=beta_xy, lambda_ce=0.015, lambda_gkl=args.lambda_gkl, clip_eps=0.12,
                        )
                        for p in vel_bb_params + pose_params:
                            if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                                raise RuntimeError("Non-finite gradient detected before step")
                        # Independent gradient clipping so XY 1/d_var NEVER starves pose_head (§4.2 #3)!
                        torch.nn.utils.clip_grad_norm_(vel_bb_params, 1.0)
                        torch.nn.utils.clip_grad_norm_(pose_params, 1.0)
                        opt.step()
                        kl_xy_l.append(st["mean_kl_xy"])
                        kl_z_l.append(st["mean_kl_z"])
                        lr_l.append(st["max_abs_log_ratio"])
                        cf_l.append(st["clip_frac"])
                    except RuntimeError as exc:
                        print(f"  [GRPO-v4 Step {step:2d}] FULL ROLLBACK: {exc}", flush=True)
                        model.load_state_dict({k: v.to(device) for k, v in snap_m.items()})
                        opt.load_state_dict(snap_o)
                        rollbacks += 1
                        rolled_back = True
                        beta_xy = min(0.035, beta_xy * 1.35)
                        break

                mean_kl_xy = float(np.mean(kl_xy_l)) if kl_xy_l else 0.0
                mean_kl_z = float(np.mean(kl_z_l)) if kl_z_l else 0.0
                max_lr = float(max(lr_l)) if lr_l else 0.0
                mean_clip = float(np.mean(cf_l)) if cf_l else 0.0

                if not rolled_back:
                    beta_xy = pid_update_beta_xy(beta_xy, mean_kl_xy, kl_target=0.012)

            history.append(
                {
                    "step": step,
                    "sde_amp": round(sde_amp, 3),
                    "roll_cu": round(roll_cu, 4),
                    "roll_vias": round(roll_vias, 3),
                    "roll_r_strict": round(roll_r_str, 4),
                    "roll_r_std": round(roll_r_std, 4),
                    "sigma_ema": round(sigma_ema, 4),
                    "kl_xy": round(mean_kl_xy, 5),
                    "kl_z": round(mean_kl_z, 5),
                    "beta_xy": round(beta_xy, 5),
                    "clip_frac": round(mean_clip, 3),
                    "rolled_back": rolled_back,
                }
            )
            print(
                f"  [GRPO-v4 Step {step:2d}/{args.outer_steps}] ({time.perf_counter()-ts:.1f}s) a={sde_amp:.2f} "
                f"Cu={100*roll_cu:.1f}% v={roll_vias:.2f} R={roll_r_str:+.4f} sigE={sigma_ema:.3f} "
                f"kl_xy={mean_kl_xy:.4f} kl_z={mean_kl_z:.4f} beta={beta_xy:.4f} clip={100*mean_clip:.0f}%",
                flush=True,
            )

            if step in eval_steps:
                vr, _ = evaluate_grpo_v35_val_rust(model, val_fxs, rust_pool, device, k_eval=4)
                vg = evaluate_v3_ctmc_validation(model, val_layout, device, steps=16, temp_xy=0.15)
                geom_ok = (vg["median_centroid_err_mm"] <= ref_med_err + 0.45) and (vg["layer_acc"] >= 0.85)
                val_score = (
                    float(vr["mean_all"]["mean_reward_strict"])
                    + 0.5 * float(vr["k1"]["mean_reward_strict"])
                    + 0.5 * float(vr["oracle_k"]["mean_reward_strict"])
                )
                step_snapshots[str(step)] = {
                    "step": step,
                    "beta_xy": round(beta_xy, 5),
                    "kl_xy": round(mean_kl_xy, 5),
                    "kl_z": round(mean_kl_z, 5),
                    "val_score": round(val_score, 5),
                    "val_rust": vr,
                    "val_geom_med_mm": vg["median_centroid_err_mm"],
                    "val_geom_lay": vg["layer_acc"],
                }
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
                    f"    [GRPO-v4 VAL Step {step:2d}] val_score={val_score:+.4f} beta={beta_xy:.4f} kl_xy={mean_kl_xy:.4f} kl_z={mean_kl_z:.4f} | "
                    f"K1: Cu={100*vr['k1']['copper_micro']:.2f}% ({vr['k1']['mean_vias']:.2f}v) | "
                    f"All: Cu={100*vr['mean_all']['copper_micro']:.2f}% ({vr['mean_all']['mean_vias']:.2f}v, R={vr['mean_all']['mean_reward_strict']:+.4f}) | "
                    f"Orc: Cu={100*vr['oracle_k']['copper_micro']:.2f}% ({vr['oracle_k']['mean_vias']:.2f}v) | "
                    f"geom={vg['median_centroid_err_mm']:.3f}mm ok={geom_ok}{saved}",
                    flush=True,
                )

        # Load best checkpoint, harvest R4 DAgger val (K=8), verify v2_test geometry, export strict ONNX!
        best_ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        best_model = SubcircuitFlowPlacerV3(
            cond_dim=best_ck["cond_dim"], hidden_dim=best_ck["hidden_dim"], num_layers=best_ck["num_layers"], dropout=0.0
        )
        best_model.load_state_dict(best_ck["state_dict"])
        best_model.to(device)

        _, dagger_r4_val = evaluate_grpo_v35_val_rust(best_model, val_fxs, rust_pool, device, k_eval=8, return_dagger_records=True)
        dagger_r4_train = [v for v in dagger_r4_buf.values() if len(v["candidates"]) >= 4]
        with (out_dir / "dagger_r4_v36_train.pkl").open("wb") as f:
            pickle.dump(dagger_r4_train, f)
        with (out_dir / "dagger_r4_v36_val.pkl").open("wb") as f:
            pickle.dump(dagger_r4_val, f)

        test_geom = evaluate_v3_ctmc_validation(best_model, test_layout, device, steps=16, temp_xy=0.15)
        ref_test_geom = evaluate_v3_ctmc_validation(model_ref, test_layout, device, steps=16, temp_xy=0.15)
        onnx_info = export_and_verify_v35_flow_onnx_strict(
            best_model, test_layout, out_dir / "flow_v36_grpo_domino.onnx", max_diff_gate=2e-5
        )

        summary = {
            "mode": "v36_flow_grpo_v4_x_domino",
            "train_elapsed_sec": round(time.perf_counter() - t0, 1),
            "planned_outer_steps": args.outer_steps,
            "completed_outer_steps": completed_steps,
            "actual_online_routed_trajectories": actual_routed,
            "best_grpo_step": int(best_ck["grpo_step"]),
            "rollbacks": rollbacks,
            "step_snapshots": step_snapshots,
            "dagger_r4_train_fixtures": len(dagger_r4_train),
            "dagger_r4_train_trajectories": sum(len(r["candidates"]) for r in dagger_r4_train),
            "dagger_r4_val_fixtures": len(dagger_r4_val),
            "dagger_r4_val_trajectories": sum(len(r["candidates"]) for r in dagger_r4_val),
            "val_rust_ref": val0_rust,
            "val_rust_best": best_ck["val_rust"],
            "test_geom_ref": ref_test_geom,
            "test_geom_grpo": test_geom,
            "onnx_verification": onnx_info,
            "history": history,
        }
        (out_dir / "flow_v36_grpo_domino_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[Flow-GRPO-v4 DONE in {summary['train_elapsed_sec']}s] best_step={summary['best_grpo_step']}/{completed_steps} "
            f"routed={actual_routed} | R4=({summary['dagger_r4_train_fixtures']}fx/{summary['dagger_r4_train_trajectories']}tr, {summary['dagger_r4_val_fixtures']}fx/{summary['dagger_r4_val_trajectories']}val) | "
            f"test_med: {ref_test_geom['median_centroid_err_mm']:.3f} -> {test_geom['median_centroid_err_mm']:.3f}mm | "
            f"ONNX={onnx_info['size_mb']}MB diff={onnx_info['max_abs_diff_all']:.2e} unsafe={onnx_info['non_safe_ops']}",
            flush=True,
        )
    finally:
        rust_pool.close()


if __name__ == "__main__":
    main()
