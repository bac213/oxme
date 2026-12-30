"""V3 Core Math Primitives:
- Paper 6 §4.2-4.3: Pre-projection SDE kernel, double-precision equal-variance step_loss, LOO advantage.
- Paper 7 §4.1-4.2: Hybrid 2D continuous flow + C_4 x Z_2 discrete Mask CTMC loss & damped projection.
"""

from __future__ import annotations

from typing import Tuple

import torch

MASK_TOKEN_Z = 8  # 0..7 are valid C_4 x Z_2 absolute poses, 8 is mask token (bottom / ⊥)


def sde_kernel_step(
    y: torch.Tensor,
    v: torch.Tensor,
    m: torch.Tensor,
    scale: torch.Tensor,
    s: float,
    h: float,
    amp: float = 0.4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Whitened Flow-GRPO SDE transition kernel (paper6 §4.2-4.3).

    Returns (mu_y, var_d) where raw action is sampled as `a = mu_y + sqrt(var_d) * xi` BEFORE projection C_PCB.
    Uses k = amp^2 / (2*(s+h)) to avoid (1-s)/(1-s) cancellation error near s->1.
    """
    k = (float(amp) ** 2) / (2.0 * (float(s) + float(h)))
    yf = y.float()
    vf = v.float()
    mf = m.float()
    mu = yf + float(h) * (vf - k * (yf - mf - float(s) * vf))
    d = (2.0 * float(h) * k * max(1e-6, 1.0 - float(s))) * scale.float().square()
    return mu, d


def pre_projection_step_loss(
    mu: torch.Tensor,
    d: torch.Tensor,
    raw: torch.Tensor,
    mu_old: torch.Tensor,
    mu_ref: torch.Tensor,
    move: torch.Tensor,
    adv: torch.Tensor,
    beta: float = 0.02,
    clip_eps: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Double-precision equal-variance PPO/GRPO step loss accounted strictly on pre-projection `raw` (paper6 §4.3).

    Args:
        mu, mu_old, mu_ref, raw: [B, N, D] tensors (mu has grad; raw, mu_old, mu_ref detached)
        d: [D] or broadcastable variance tensor
        move: [B, N] bool mask of movable nodes
        adv: [B] detached group advantage
        beta: KL penalty coefficient per effective dimension
    Returns:
        (total_loss, mean_kl_per_dim, max_abs_log_ratio)
    """
    mask = move.bool().unsqueeze(-1).expand_as(mu)

    def _total(z: torch.Tensor) -> torch.Tensor:
        return z.masked_fill(~mask, 0.0).sum(dim=(-2, -1))

    delta = mu.double() - mu_old.double()
    lr = _total(delta * (raw.double() - mu_old.double() - 0.5 * delta) / d.double())
    max_abs_lr = lr.abs().max()
    if not lr.isfinite().all() or float(max_abs_lr.item()) > 15.0:
        raise RuntimeError(f"Unstable log-ratio (max_abs={float(max_abs_lr.item()):.3f}): rollback and recollect")

    ratio = lr.exp().float()
    a = adv.detach().float().reshape(-1)
    pg = torch.minimum(ratio * a, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * a)
    eff_dims = mask.float().sum(dim=(-2, -1)).clamp_min(1.0)
    kl_total = _total((mu.double() - mu_ref.double()).square() / (2.0 * d.double())).float()
    kl_per_dim = kl_total / eff_dims
    loss = (-pg + float(beta) * kl_per_dim).mean()
    return loss, kl_per_dim.mean().detach(), max_abs_lr.detach()


def compute_loo_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """Unbiased Leave-One-Out baseline per group (paper6 §4.3): A_i = R_i - (sum(R) - R_i) / (G - 1).

    Args:
        rewards: [B_groups, G] tensor with G >= 2
    Returns:
        advantages: [B_groups, G] tensor with exact zero row-mean
    """
    if rewards.ndim != 2 or rewards.shape[1] < 2:
        raise ValueError(f"LOO advantage requires shape [B, G>=2], got {tuple(rewards.shape)}")
    g = rewards.shape[1]
    row_sum = rewards.sum(dim=1, keepdim=True)
    loo_mean = (row_sum - rewards) / float(g - 1)
    return rewards - loo_mean


def damped_projection_update(
    x_t: torch.Tensor,
    v_theta: torch.Tensor,
    a_k: torch.Tensor,
    b_k: torch.Tensor,
    t: float,
    h: float,
    alpha: float = 0.25,
) -> torch.Tensor:
    """Late-stage damped projection update (paper1_followup §2.2 / paper7 §4.2):
        X_next = X_t + h * v_theta + alpha * (h / (1 - t)) * (B_k - A_k)
    Prevents discrete grid slot oscillation while guiding trajectory gently toward legal endpoint B_k.
    """
    denom = max(float(h), 1.0 - float(t))
    return x_t + float(h) * v_theta + (float(alpha) * float(h) / denom) * (b_k - a_k)


def hybrid_flow_ctmc_loss(
    v_pred: torch.Tensor,
    raw_logits: torch.Tensor,
    x0: torch.Tensor,
    x1: torch.Tensor,
    y_tok: torch.Tensor,
    legal_mask: torch.Tensor,
    free_xy: torch.Tensor,
    free_z: torch.Tensor,
    hidden_mask: torch.Tensor,
    lambda_ce: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hybrid 2D OT-CFM velocity + masked C_4 x Z_2 posterior CE loss (paper7 §4.2).

    Args:
        v_pred:      [B, N, 2] predicted 2D velocity
        raw_logits:  [B, N, 8] predicted logits over C_4 x Z_2 tokens
        x0, x1:      [B, N, 2] source and target 2D pin-relative coordinates
        y_tok:       [B, N] int64 ground-truth token in 0..7
        legal_mask:  [B, N, 8] bool mask of statically legal tokens (at least 1 True per row)
        free_xy:     [B, N] float/bool mask of movable xy nodes
        free_z:      [B, N] float/bool mask of polarity/pose-supervised nodes
        hidden_mask: [B, N] bool mask of currently masked (⊥) pose tokens
    Returns:
        (total_loss, loss_xy, loss_ce)
    """
    fx = free_xy.float()
    fz = free_z.float()
    hid = hidden_mask.float()

    # Mask illegal logits to -inf safely (ensure target token or class 0 is unmasked on padding)
    safe_logits = raw_logits.float().masked_fill(~legal_mask.bool(), -1e9)
    log_probs = torch.log_softmax(safe_logits, dim=-1)
    ce_node = -log_probs.gather(-1, y_tok.long().clamp(0, 7).unsqueeze(-1)).squeeze(-1)

    mse_node = (v_pred.float() - (x1.float() - x0.float())).square().sum(dim=-1)
    # Per-graph normalized means (paper7 §4.2)
    loss_xy = ((mse_node * fx).sum(dim=1) / fx.sum(dim=1).clamp_min(1.0)).mean()
    ce_active = fz * hid
    loss_ce = ((ce_node * ce_active).sum(dim=1) / fz.sum(dim=1).clamp_min(1.0)).mean()
    total = loss_xy + float(lambda_ce) * loss_ce
    return total, loss_xy, loss_ce
