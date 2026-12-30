# -*- coding: utf-8 -*-
"""OXME V4 Audited Ranking, Calibration, Debiasing (Unbiased HSIC/CKA), InfoRM & WARM Primitives.

All P0/P1 findings from `research/reports/V4_ALGORITHM_HTML_AUDIT.md` resolved:
  - R2: `tie_aware_listmle_loss` accepts `mask` so zero-padded dummy slots NEVER enter `logsumexp`.
  - R3 & R7: `unbiased_card_hsic_loss` replaces unsafe `cdist` & biased V-stat HSIC with
             Song et al. (2007/2012) unbiased U-statistic HSIC / scale-free unbiased CKA,
             exact delta kernel `Y @ Y.T` for categorical CAD + engine one-hots, and smooth median RBF for continuous covariates.
  - R4: Unified `INFORM_LOGVAR_MIN = -6.0`, `INFORM_LOGVAR_MAX = 2.0` clamp helper shared by forward & KL loss.
  - R6: `zscore_to_bandrank_tier` maps SD-equated z-scores to BandRank grades (zero hardcoded Codex thresholds!).
  - R10: Exact unclamped `btt_tie_loss` (no `[-12, 12]` dead-grad clamp); `pop_second_order_margin_loss`
         uses exact Eq. (7) `extra_gap=0.0`, random/Cartesian pairing, and optional within-engine masking.
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

# BandRank 4-grade probability boundaries (0, 0.4, 0.6, 0.8, 1.0) -> exact logit thresholds sigma^{-1}(b)
BANDRANK_LO_4 = (-1e9, -0.4054651081, 0.4054651081, 1.3862943611)
BANDRANK_HI_4 = (-0.4054651081, 0.4054651081, 1.3862943611, 1e9)

# Unified InfoRM VIB clamp bounds (R4 fix: forward and KL loss MUST share identical bounds!)
INFORM_LOGVAR_MIN = -6.0
INFORM_LOGVAR_MAX = 2.0


def clamp_inform_logvar(logvar: torch.Tensor) -> torch.Tensor:
    return logvar.clamp(INFORM_LOGVAR_MIN, INFORM_LOGVAR_MAX)


def zscore_to_bandrank_tier(
    z_scores: torch.Tensor,
    is_defect: Optional[torch.Tensor] = None,
    cutoffs: Tuple[float, float, float] = (-0.75, 0.0, 0.75),
) -> torch.Tensor:
    """R6 Fix: Map SD-equated z-scores (mean=0, std=1 across calibrated corpus) to 4 BandRank tiers {0,1,2,3}."""
    z = z_scores.float()
    c0, c1, c2 = float(cutoffs[0]), float(cutoffs[1]), float(cutoffs[2])
    tiers = torch.zeros_like(z, dtype=torch.long)
    tiers = torch.where(z >= c0, torch.ones_like(tiers), tiers)
    tiers = torch.where(z >= c1, torch.full_like(tiers, 2), tiers)
    tiers = torch.where(z >= c2, torch.full_like(tiers, 3), tiers)
    if is_defect is not None:
        tiers = torch.where(is_defect.bool(), torch.zeros_like(tiers), tiers)
    return tiers


def bandrank_anchor_loss(
    logits: torch.Tensor,
    grades: torch.Tensor,
    beta: float = 1.0,
    lo_bounds: Sequence[float] = BANDRANK_LO_4,
    hi_bounds: Sequence[float] = BANDRANK_HI_4,
    weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Verified-Exact BandRank Eq. (3) (arXiv:2612.36574)."""
    z = logits.float().view(-1)
    g = grades.long().view(-1).clamp(0, len(lo_bounds) - 1)
    lo_t = torch.tensor(lo_bounds, dtype=torch.float32, device=z.device)[g]
    hi_t = torch.tensor(hi_bounds, dtype=torch.float32, device=z.device)[g]
    has_lo = lo_t > -1e8
    has_hi = hi_t < 1e8

    pen = torch.zeros_like(z)
    if has_lo.any():
        pen = pen + torch.where(
            has_lo,
            F.softplus(beta * (lo_t - z)) / float(beta),
            torch.zeros_like(z),
        )
    if has_hi.any():
        pen = pen + torch.where(
            has_hi,
            F.softplus(beta * (z - hi_t)) / float(beta),
            torch.zeros_like(z),
        )
    if weights is not None:
        w = weights.float().view(-1)
        return (pen * w).sum() / w.sum().clamp_min(1e-6)
    return pen.mean()


def tie_aware_listmle_loss(
    scores: torch.Tensor,
    utilities: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    tie_eps: float = 0.03,
    top_k: Optional[int] = None,
) -> torch.Tensor:
    """R2 Fixed Tie-Aware Plackett-Luce / ListMLE (arXiv:2612.36574 App. B.2 Eq. 12).

    Strictly excludes masked/padded dummy slots (`mask == False`) from BOTH anchor positions `i`
    AND strictly-worse competing sets `S(i)` so finite dummy logits NEVER contaminate `logsumexp`!
    """
    s = scores.float()
    u = utilities.float()
    if s.ndim == 1:
        s = s.unsqueeze(0)
        u = u.unsqueeze(0)
    bsz, k = s.shape
    if mask is None:
        m = torch.ones((bsz, k), dtype=torch.bool, device=s.device)
    else:
        m = mask.bool()
        if m.ndim == 1:
            m = m.unsqueeze(0)

    # Sort valid items first by descending utility; padded items go strictly to the tail
    u_sort = u.masked_fill(~m, -1e30)
    order = torch.argsort(u_sort, dim=-1, descending=True)
    s_ord = torch.gather(s, 1, order)
    u_ord = torch.gather(u, 1, order)
    m_ord = torch.gather(m, 1, order)

    limit = k - 1 if top_k is None else min(int(top_k), k - 1)
    if limit <= 0:
        return s.new_zeros(())

    total = s.new_zeros(())
    valid_terms = 0
    for i in range(limit):
        m_i = m_ord[:, i]
        u_i = u_ord[:, i : i + 1]
        # Only REAL (m_ord[:, i+1:]) candidates strictly worse than real anchor i can compete!
        strictly_worse = m_ord[:, i + 1 :] & (u_ord[:, i + 1 :] < (u_i - float(tie_eps)))
        has_worse = m_i & strictly_worse.any(dim=-1)
        if not has_worse.any():
            continue
        cand_scores = s_ord[:, i:]
        keep = torch.cat([m_i.unsqueeze(-1), strictly_worse], dim=-1)
        masked = cand_scores.masked_fill(~keep, -1e9)
        lse = torch.logsumexp(masked, dim=-1)
        nll = -(s_ord[:, i] - lse)
        total = total + nll[has_worse].mean()
        valid_terms += 1
    if valid_terms == 0:
        return s.new_zeros(())
    return total / float(valid_terms)


def btt_tie_loss(delta_r: torch.Tensor, theta: float = 1.30) -> torch.Tensor:
    """R10 Fixed exact unclamped Rao-Kupper BTT Tie NLL (arXiv:2410.05328 Eq. 3).

    Uses algebraically exact `softplus(log_th - dr) + softplus(log_th + dr) - log(th^2 - 1)`:
    symmetric, overflow-free, and keeps exact non-zero gradient for ALL `delta_r in (-inf, +inf)`.
    """
    dr = delta_r.float()
    th = max(float(theta), 1.001)
    log_th = math.log(th)
    log_num = math.log(max(th * th - 1.0, 1e-6))
    return F.softplus(log_th - dr) + F.softplus(log_th + dr) - log_num


def mmpo_soft_pairwise_loss(
    delta_r: torch.Tensor,
    delta_u: torch.Tensor,
    gamma: float = 0.90,
) -> torch.Tensor:
    """Verified-Exact MMPO soft-target BCE (arXiv:2410.03145 Sec. 3.2).

    Note (R12): Default `gamma=0.90` is calibrated for SD-equated z-score margins (SD=1.0).
    For raw 1..5 grades (SD~0.5), pass `gamma=1.6..1.8`.
    """
    dr = delta_r.float()
    du = delta_u.float().clamp_min(0.0)
    q_soft = torch.sigmoid(float(gamma) * du)
    return F.binary_cross_entropy_with_logits(dr, q_soft, reduction="none")


def pop_second_order_margin_loss(
    strong_delta_r: torch.Tensor,
    weak_ema_delta_r: torch.Tensor,
    extra_gap: float = 0.0,
    max_weak_clip: float = 1.50,
    strong_engine_ids: Optional[torch.Tensor] = None,
    weak_engine_ids: Optional[torch.Tensor] = None,
    all_pairs: bool = True,
) -> torch.Tensor:
    """R10 Fixed Preference-over-Preference (PoP, arXiv:2509.22851 Eq. 5 & 7).

    - Default `extra_gap=0.0` matches exact Eq. (7) without logit spread inflation.
    - Default `all_pairs=True` computes the full Cartesian strong x weak matrix (eliminating biased `[:min]` truncation).
    - Optional `strong_engine_ids` & `weak_engine_ids` restrict comparisons strictly to WITHIN-ENGINE pairs!
    """
    if strong_delta_r.numel() == 0 or weak_ema_delta_r.numel() == 0:
        return strong_delta_r.new_zeros(())
    s_gap = strong_delta_r.float().view(-1)
    w_ref = weak_ema_delta_r.float().detach().view(-1).clamp(0.0, float(max_weak_clip))

    if all_pairs:
        diff = s_gap.unsqueeze(1) - (w_ref.unsqueeze(0) + float(extra_gap))
        losses = F.softplus(-diff)
        if strong_engine_ids is not None and weak_engine_ids is not None:
            se = strong_engine_ids.view(-1, 1)
            we = weak_engine_ids.view(1, -1)
            valid = (se == we)
            if not valid.any():
                return strong_delta_r.new_zeros(())
            return losses[valid].mean()
        return losses.mean()

    n = min(int(s_gap.numel()), int(w_ref.numel()))
    perm_s = torch.randperm(s_gap.numel(), device=s_gap.device)[:n]
    perm_w = torch.randperm(w_ref.numel(), device=w_ref.device)[:n]
    return F.softplus(-(s_gap[perm_s] - (w_ref[perm_w] + float(extra_gap)))).mean()


def _unbiased_hsic_from_grams(k_mat: torch.Tensor, l_mat: torch.Tensor) -> torch.Tensor:
    """Song et al. (2007/2012) unbiased U-statistic HSIC estimator (exact zero expectation under H0!).

    Requires m >= 4. Zeroes diagonals of K and L so O(1/m) diagonal floor & embedding cone-collapse bias vanish!
    """
    m = int(k_mat.shape[0])
    if m < 4:
        return k_mat.new_zeros(())
    eye = torch.eye(m, dtype=torch.bool, device=k_mat.device)
    kt = k_mat.masked_fill(eye, 0.0)
    lt = l_mat.masked_fill(eye, 0.0)

    tr_kl = (kt * lt).sum()
    sum_k = kt.sum()
    sum_l = lt.sum()
    row_k = kt.sum(dim=1)
    row_l = lt.sum(dim=1)
    term2 = (sum_k * sum_l) / float((m - 1) * (m - 2))
    term3 = 2.0 * (row_k * row_l).sum() / float(m - 2)
    return (tr_kl + term2 - term3) / float(m * (m - 3))


def _smooth_sq_dist(x: torch.Tensor) -> torch.Tensor:
    """Smooth squared Euclidean distance with EXACT zero NaN risk on diagonal / duplicate rows (R3 fix)."""
    diff = x.unsqueeze(1) - x.unsqueeze(0)
    return (diff * diff).sum(dim=-1)


def unbiased_card_hsic_loss(
    h_pool: torch.Tensor,
    cat_onehot: Optional[torch.Tensor] = None,
    cont_feats: Optional[torch.Tensor] = None,
    normalize_cka: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """R3 + R7 Fixed CARD-HSIC / Unbiased CKA Debiasing Penalty (arXiv:2510.23751 Sec. 4 + Song et al.).

    Improvements over legacy biased `card_rbf_hsic_loss`:
      1. ZERO `torch.cdist` (no `sqrt(0)` NaN gradient on diagonal or duplicate graphs).
      2. Unbiased U-statistic HSIC (`E[HSIC_u] = 0` under independence -> zero cone-collapse reward!).
      3. Exact categorical delta kernel `Y @ Y.T` for discrete covariates (e.g. `cad_oh` and `engine_oh`),
         combined cleanly with median-bandwidth RBF kernel for continuous covariates (e.g. `zscore(log_N)`).
      4. `normalize_cka=True` returns scale-free unbiased CKA = `HSIC_u(K, L) / sqrt(HSIC_u(K, K) * HSIC_u(L, L))`
         clamped `>= 0.0`, whose O(1) scale lets `w_hsic = 0.15..0.30` actually exert real debiasing force!

    NOTE: Callers should pass **deduplicated unique graphs/boards** (not repeated k_g=8 candidate copies).
    """
    m = int(h_pool.shape[0])
    if m < 6:
        return h_pool.new_zeros(())
    if cat_onehot is None and cont_feats is None:
        return h_pool.new_zeros(())

    x = F.normalize(h_pool.float(), p=2, dim=-1)
    dx2 = _smooth_sq_dist(x)
    with torch.no_grad():
        pos_x = dx2[dx2 > 1e-8]
        sx = torch.median(pos_x).clamp_min(0.1) if pos_x.numel() > 0 else x.new_tensor(1.0)
    kx = torch.exp(-dx2 / (2.0 * sx + eps))

    # Build clean covariate kernel L (multiplicative product of exact delta & RBF kernels, or sum if independent)
    l_terms: List[torch.Tensor] = []
    if cat_onehot is not None:
        y_cat = cat_onehot.float()
        if y_cat.ndim == 1:
            y_cat = y_cat.unsqueeze(-1)
        # Check non-degenerate variance (at least 2 categories present in batch)
        if float((y_cat - y_cat.mean(dim=0, keepdim=True)).abs().sum().item()) > 1e-6:
            # Exact linear/delta Gram matrix (for multi-group one-hots like [cad_oh, engine_oh], normalized average!)
            k_cat = y_cat @ y_cat.T
            l_terms.append(k_cat)
    if cont_feats is not None:
        y_c = cont_feats.float()
        if y_c.ndim == 1:
            y_c = y_c.unsqueeze(-1)
        dy2 = _smooth_sq_dist(y_c)
        with torch.no_grad():
            pos_y = dy2[dy2 > 1e-8]
            sy = torch.median(pos_y).clamp_min(0.1) if pos_y.numel() > 0 else y_c.new_tensor(1.0)
        if pos_y.numel() > 0:
            l_terms.append(torch.exp(-dy2 / (2.0 * sy + eps)))

    if not l_terms:
        return h_pool.new_zeros(())

    # Sum individual unbiased HSIC/CKA penalties across covariate blocks so categorical CAD/Engine
    # and continuous board-size are debias-protected independently without cross-masking!
    total_pen = h_pool.new_zeros(())
    hsic_kk = _unbiased_hsic_from_grams(kx, kx) if normalize_cka else None
    for l_mat in l_terms:
        hsic_kl = _unbiased_hsic_from_grams(kx, l_mat)
        if normalize_cka:
            with torch.no_grad():
                hsic_ll = _unbiased_hsic_from_grams(l_mat, l_mat)
            denom = torch.sqrt(hsic_kk.clamp_min(1e-8) * hsic_ll.clamp_min(1e-8) + 1e-12)
            # Clamp below 0 (finite-sample unbiased U-stat can be slightly negative under H0)
            total_pen = total_pen + (hsic_kl / denom).clamp_min(0.0)
        else:
            total_pen = total_pen + hsic_kl.clamp_min(0.0)
    return total_pen / float(len(l_terms))


def inform_vib_kl_loss(mu: torch.Tensor, logvar: torch.Tensor, per_dim: bool = True) -> torch.Tensor:
    """R4 Fixed InfoRM VIB KL(N(mu, diag(var)) || N(0, I)) sharing unified `clamp_inform_logvar`."""
    lv = clamp_inform_logvar(logvar.float())
    kl_elem = 0.5 * (mu.float().pow(2) + lv.exp() - 1.0 - lv)
    if per_dim:
        return kl_elem.mean()
    return kl_elem.sum(dim=-1).mean()


def warm_average_state_dicts(
    state_dicts: Sequence[Dict[str, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
    reset_temp_keys: Sequence[str] = ("score_inv_temp",),
) -> Dict[str, torch.Tensor]:
    """WARM (ICML 2024, arXiv:2401.12187): linear weight-space average across LMC-connected final EMA endpoints."""
    assert len(state_dicts) >= 1, "Need at least 1 state dict for WARM averaging"
    if weights is None:
        ws = [1.0 / len(state_dicts)] * len(state_dicts)
    else:
        s = float(sum(weights))
        ws = [float(w) / max(s, 1e-12) for w in weights]

    avg: Dict[str, torch.Tensor] = {}
    keys = list(state_dicts[0].keys())
    for k in keys:
        v0 = state_dicts[0][k]
        if any(k == rk or k.endswith("." + rk) for rk in reset_temp_keys):
            avg[k] = torch.ones_like(v0)
        elif torch.is_floating_point(v0):
            acc = torch.zeros_like(v0, dtype=torch.float64)
            for sd, w in zip(state_dicts, ws):
                acc = acc + sd[k].detach().to(dtype=torch.float64, device=v0.device) * w
            avg[k] = acc.to(dtype=v0.dtype)
        else:
            avg[k] = copy.deepcopy(v0)
    return avg
