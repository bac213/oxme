# -*- coding: utf-8 -*-
"""OXME V4 Audited Optimizers, Multi-Task Balancing (FAMO), and Peak-Window SWA.

All P0/P1 findings from `research/reports/V4_ALGORITHM_HTML_AUDIT.md` resolved:
  - O7: Hard guard preventing accidental NorMuon on Track A Fine-Tuning (pretrained / zero-init cols).
  - O8: Unconditionally excludes unembedding (`graph_fc1`, `score_fc1`, `def_fc1`) and raw-input-skip
        head `*_fc1.weight` matrices from NorMuon (`allow_fc1=False` default, matching 2510.05491 Sec. 2.2).
  - O12: Zero CUDA-CPU `.item()` syncs in NorMuon RMS scaling (pure on-device tensor scaling) +
         independent `lr_muon` / `wd_muon` overrides.
  - O3: Masked renormalized `z_act` Jacobian in `PriorSafeFAMO.update()` -> exact `0.0` gradient on inactive tasks.
  - O10: Theoretical entropy-floor `min_losses` + `min_weight_ratio` safety clamp so FAMO never starves
         primary heads (`role`, `blk`, `flow`).
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

NO_DECAY_SUBSTRINGS = (
    "bias",
    "norm",
    "ln",
    "edge_bias",
    "block_hop_w",
    "block_bias",
    "g2c_gate",
    "score_inv_temp",
)

# Unembedding / output / raw-input-skip projections that MUST stay on AdamW (2510.05491 Sec. 2.2)
NORMUON_EXCLUDED_SUBSTRINGS = (
    "bias",
    "norm",
    "input_proj",
    "embed",
    "pool_gate",
    "block_q",
    "block_k",
    "graph_fc1",   # Final 64-d unembedding projection in SubcircuitGPSv2 (no graph_fc2!)
    "score_fc1",   # Critic head where NorMuon orthogonalization stalled CARD-HSIC
    "score_fc2",
    "score_fc3",
    "score_logvar",
    "def_fc",
    "aux_",
)


def is_no_decay_param(name: str, param: torch.Tensor) -> bool:
    if param.ndim < 2:
        return True
    low = name.lower()
    return any(tok in low for tok in NO_DECAY_SUBSTRINGS)


def is_normuon_hidden_matrix(
    name: str,
    param: torch.Tensor,
    min_dim: int = 16,
    allow_fc1: bool = False,
) -> bool:
    """Strict NorMuon 2D hidden matrix predicate (NorMuon arXiv:2510.05491 Sec. 2.2).

    Default `allow_fc1=False` keeps ALL raw-input-skip head `*_fc1.weight` and unembedding layers on AdamW,
    routing only true internal hidden Transformer/GNN/Grid 2D matrices (`layers.`, `grid_steps.`, `blocks.`) to NorMuon.
    """
    if param.ndim != 2 or min(param.shape) < int(min_dim):
        return False
    low = name.lower()
    if any(tok in low for tok in NORMUON_EXCLUDED_SUBSTRINGS):
        return False
    if "layers." in low or "grid_steps." in low or "blocks." in low:
        return True
    if allow_fc1 and ("_fc1.weight" in low or ".fc1.weight" in low) and min(param.shape) >= 64:
        return True
    return False


def _newton_schulz_5_fp32(g: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Exact 5-step quintic Newton-Schulz orthogonalization in FP32 (NorMuon 2510.05491 Eq. 5)."""
    x = g.float()
    transposed = False
    if x.shape[0] > x.shape[1]:
        x = x.T
        transposed = True
    x = x / (x.norm() + eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(5):
        aa = x @ x.T
        x = a * x + (b * aa + c * (aa @ aa)) @ x
    if transposed:
        x = x.T
    return x


class HybridNorMuonAdamW(torch.optim.Optimizer):
    """Unified PyTorch Optimizer: NorMuon on hidden 2D matrices + AdamW on all other params.

    V4 Upgrade (O12): Pure on-device tensor scaling for `eta_hat = 0.2 * lr * sqrt(m*n) / ||O_hat||_F`
    eliminating ~50 CUDA-CPU `.item()` sync barriers per training step while staying bit-faithful to
    NorMuon (arXiv:2510.05491 Alg. 1).
    """

    def __init__(
        self,
        param_groups: List[Dict],
        lr: float = 1e-3,
        betas_adam: Tuple[float, float] = (0.9, 0.95),
        betas_muon: Tuple[float, float] = (0.95, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        defaults = dict(
            lr=lr,
            betas_adam=betas_adam,
            betas_muon=betas_muon,
            eps=eps,
            weight_decay=weight_decay,
            use_normuon=False,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            eps = float(group["eps"])
            use_muon = bool(group.get("use_normuon", False))

            if use_muon:
                b1, b2 = group["betas_muon"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.ndim != 2:
                        continue
                    st = self.state[p]
                    if len(st) == 0:
                        st["m"] = torch.zeros_like(p, dtype=torch.float32)
                        st["v_row"] = torch.zeros((p.shape[0], 1), dtype=torch.float32, device=p.device)
                    m_buf = st["m"]
                    v_row = st["v_row"]
                    # Alg. 1 L5: standard EMA momentum (no Nesterov)
                    m_buf.mul_(b1).add_(g.float(), alpha=1.0 - b1)
                    # Alg. 1 L6: NS5 orthogonalization
                    o_mat = _newton_schulz_5_fp32(m_buf)
                    # Alg. 1 L7-9: Post-NS5 neuron-wise (row-wise) variance normalization
                    row_ms = (o_mat * o_mat).mean(dim=1, keepdim=True)
                    v_row.mul_(b2).add_(row_ms, alpha=1.0 - b2)
                    o_hat = o_mat / (v_row.sqrt() + eps)
                    # Alg. 1 L10: On-device RMS-aligned step scaling (ZERO .item() CUDA sync!)
                    m_dim, n_dim = p.shape
                    rms_target = 0.2 * lr * math.sqrt(float(m_dim * n_dim))
                    scale = rms_target / (o_hat.norm() + 1e-12)
                    # Alg. 1 L11: Decoupled weight decay using lr*wd (not eta_hat*wd)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.sub_((o_hat * scale).to(dtype=p.dtype))
            else:
                b1, b2 = group["betas_adam"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    st["step"] += 1
                    t = st["step"]
                    exp_avg = st["exp_avg"]
                    exp_avg_sq = st["exp_avg_sq"]
                    exp_avg.mul_(b1).add_(g, alpha=1.0 - b1)
                    exp_avg_sq.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** t
                    bc2 = 1.0 - b2 ** t
                    step_size = lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_((exp_avg / denom).to(dtype=p.dtype), alpha=-step_size)
        return loss


def build_clean_param_groups_v4(
    named_params: Iterable[Tuple[str, torch.Tensor]],
    lr: float,
    weight_decay: float,
    is_scratch: bool = True,
    use_normuon: bool = False,
    lr_muon: Optional[float] = None,
    wd_muon: Optional[float] = None,
    allow_fc1: bool = False,
    head_wd_overrides: Optional[Dict[str, float]] = None,
    head_lr_overrides: Optional[Dict[str, float]] = None,
    force_normuon_ft: bool = False,
) -> List[Dict]:
    """V4 audited parameter grouping with hard Track-A FT NorMuon safety guard (O7, O8, O12)."""
    if use_normuon and (not is_scratch) and (not force_normuon_ft):
        raise ValueError(
            "V4 Audit O7 Guard: Refusing to apply NorMuon to Track A Fine-Tuning (`is_scratch=False`). "
            "Use pure AdamW (`use_normuon=False`) for pretrained / partially zero-initialized matrices."
        )

    buckets: Dict[Tuple[bool, float, float], List[torch.Tensor]] = {}
    for name, p in named_params:
        if not p.requires_grad:
            continue
        p_lr = float(lr)
        if head_lr_overrides:
            for k, v in head_lr_overrides.items():
                if k in name:
                    p_lr = float(v)
                    break
        if is_no_decay_param(name, p):
            p_wd = 0.0
            p_muon = False
        else:
            p_wd = float(weight_decay)
            if head_wd_overrides:
                for k, v in head_wd_overrides.items():
                    if k in name:
                        p_wd = float(v)
                        break
            p_muon = bool(use_normuon and is_normuon_hidden_matrix(name, p, allow_fc1=allow_fc1))
            if p_muon:
                if lr_muon is not None:
                    p_lr = float(lr_muon)
                if wd_muon is not None:
                    p_wd = float(wd_muon)
        key = (p_muon, p_lr, p_wd)
        buckets.setdefault(key, []).append(p)

    groups: List[Dict] = []
    for (p_muon, p_lr, p_wd), params in buckets.items():
        groups.append({
            "params": params,
            "lr": p_lr,
            "weight_decay": p_wd,
            "use_normuon": p_muon,
        })
    return groups


class PriorSafeFAMO:
    """V4 Audited Prior-Anchored Safe FAMO (NeurIPS 2023, arXiv:2306.03792).

    Fixes O3 (exact masked-inactive Jacobian -> zero gradient leak on inactive tasks) &
    O10 (theoretical entropy-floor `min_losses` + `min_weight_ratio` safety floor so primary heads
    cannot be starved below `min_weight_ratio * prior`).

    CRITICAL CALLER CONTRACT (O2):
    Callers MUST evaluate both pre-step (`combine_losses`) and post-step (`update`) probe losses
    using IDENTICAL `adj_in` (same `edge_drop` mask, or `edge_drop=0.0`) AND identical deterministic
    dropout state (e.g. `eval()` mode or saved RNG state) — NEVER compare pre-step `edge_drop>0`
    against post-step `edge_drop=0`! And disable FAMO on Track A Fine-Tuning!
    """

    def __init__(
        self,
        prior_weights: Sequence[float],
        device: torch.device,
        xi_lr: float = 0.025,
        gamma: float = 0.01,
        min_losses: Optional[Sequence[float]] = None,
        eps_floor: float = 1e-3,
        min_weight_ratio: float = 0.45,
        min_weight_overrides: Optional[Sequence[float]] = None,
    ):
        self.n_tasks = len(prior_weights)
        self.device = device
        self.eps_floor = float(eps_floor)
        p_t = torch.tensor(prior_weights, dtype=torch.float32, device=device).clamp_min(1e-4)
        self.prior = p_t / p_t.sum()
        self.log_prior = torch.log(self.prior)
        if min_weight_overrides is not None:
            self.min_w = torch.tensor(min_weight_overrides, dtype=torch.float32, device=device).clamp(0.0, 0.95)
        else:
            self.min_w = (self.prior * float(min_weight_ratio)).clamp(0.0, 0.95)
        # Ensure sum(min_w) <= 0.90 so softmax has room to adapt
        if float(self.min_w.sum().item()) > 0.90:
            self.min_w = self.min_w * (0.90 / float(self.min_w.sum().item()))

        self.xi = torch.zeros(self.n_tasks, dtype=torch.float32, device=device, requires_grad=True)
        self.xi_opt = torch.optim.Adam([self.xi], lr=float(xi_lr), weight_decay=float(gamma))
        if min_losses is None:
            self.min_losses = torch.zeros(self.n_tasks, dtype=torch.float32, device=device)
        else:
            self.min_losses = torch.tensor(min_losses, dtype=torch.float32, device=device)
        self._last_log_d: Optional[torch.Tensor] = None
        self._last_mask: Optional[torch.Tensor] = None

    def _effective_z(self) -> torch.Tensor:
        """Compute prior-anchored weights with lower safety floor `z_i >= min_w_i`."""
        z_raw = torch.softmax(self.xi + self.log_prior, dim=0)
        rem = 1.0 - self.min_w.sum()
        return self.min_w + rem * z_raw

    def current_weights(self) -> List[float]:
        with torch.no_grad():
            return [float(v) for v in self._effective_z().cpu().tolist()]

    def combine_losses(
        self,
        losses: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        record_for_update: bool = True,
    ) -> torch.Tensor:
        """Compute exact FAMO Eq. (11) renormalized log-loss objective over active tasks."""
        l_vec = losses.float().view(self.n_tasks)
        if valid_mask is None:
            mask = torch.ones(self.n_tasks, dtype=torch.bool, device=self.device)
        else:
            mask = valid_mask.bool().view(self.n_tasks)
        if not mask.any():
            if record_for_update:
                self._last_log_d = None
            return l_vec.sum() * 0.0

        d = (l_vec - self.min_losses).clamp_min(self.eps_floor)
        z_all = self._effective_z().detach()
        z_act = torch.where(mask, z_all, torch.zeros_like(z_all))
        z_act = z_act / z_act.sum().clamp_min(1e-8)

        inv_sum = (z_act / d.detach()).sum().clamp_min(1e-8)
        c_t = (1.0 / inv_sum).detach()
        loss_famo = (c_t * z_act * torch.log(d)).sum()

        if record_for_update:
            self._last_log_d = torch.log(d.detach())
            self._last_mask = mask.detach()
        return loss_famo

    def record_probe_pre(self, probe_losses: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> None:
        """Explicit deterministic pre-step probe recording (O2 fix: pass identical eval/adj probe pre & post!)."""
        l_vec = probe_losses.detach().float().view(self.n_tasks)
        mask = (
            torch.ones(self.n_tasks, dtype=torch.bool, device=self.device)
            if valid_mask is None
            else valid_mask.bool().view(self.n_tasks)
        )
        if not mask.any():
            self._last_log_d = None
            self._last_mask = None
            return
        d = (l_vec - self.min_losses).clamp_min(self.eps_floor)
        self._last_log_d = torch.log(d)
        self._last_mask = mask.detach()

    def update(self, new_losses: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> None:
        """Update FAMO logits `xi` with exact masked-inactive Jacobian (O3 fix: zero grad on `~mask`)."""
        if self._last_log_d is None or self._last_mask is None:
            return
        mask = self._last_mask
        if valid_mask is not None:
            mask = mask & valid_mask.bool().view(self.n_tasks)
        if int(mask.sum().item()) < 2:
            # Need at least 2 active tasks to compare relative improvement
            self._last_log_d = None
            return

        with torch.no_grad():
            d_new = (new_losses.float().view(self.n_tasks) - self.min_losses).clamp_min(self.eps_floor)
            delta = torch.where(mask, self._last_log_d - torch.log(d_new), torch.zeros_like(d_new))
            delta = delta.clamp(-2.0, 2.0)

        self.xi_opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            # Exact active-subset softmax Jacobian: zero gradient on inactive (~mask) tasks!
            z_raw = torch.softmax(self.xi + self.log_prior, dim=0)
            z_act = torch.where(mask, z_raw, torch.zeros_like(z_raw))
            z_act = z_act / z_act.sum().clamp_min(1e-8)
            z_dot_d = (z_act * delta).sum()
            grad_xi = torch.where(mask, z_act * (delta - z_dot_d), torch.zeros_like(z_act))
        self.xi.grad = grad_xi
        self.xi_opt.step()
        with torch.no_grad():
            self.xi.clamp_(-3.0, 3.0)
        self._last_log_d = None


class PeakWindowSWA:
    """Maintains top-K validation-peak checkpoints and produces their exact weight-space average."""

    def __init__(self, max_k: int = 5):
        self.max_k = int(max_k)
        self.entries: List[Tuple[float, int, Dict[str, torch.Tensor]]] = []

    def maybe_add(self, score: float, epoch: int, state_dict: Dict[str, torch.Tensor]) -> bool:
        if len(self.entries) >= self.max_k and score <= self.entries[-1][0]:
            return False
        cpu_sd = {k: v.detach().cpu().clone() for k, v in state_dict.items()}
        self.entries.append((float(score), int(epoch), cpu_sd))
        self.entries.sort(key=lambda x: x[0], reverse=True)
        if len(self.entries) > self.max_k:
            self.entries = self.entries[: self.max_k]
        return True

    def summary(self) -> List[Dict[str, Any]]:
        return [{"epoch": ep, "score": round(sc, 6)} for sc, ep, _ in self.entries]

    def average_state_dict(self, top_k: Optional[int] = None) -> Optional[Dict[str, torch.Tensor]]:
        if not self.entries:
            return None
        use = self.entries[: int(top_k)] if top_k is not None else self.entries
        avg: Dict[str, torch.Tensor] = {}
        keys = list(use[0][2].keys())
        n = float(len(use))
        for k in keys:
            v0 = use[0][2][k]
            if torch.is_floating_point(v0):
                acc = torch.zeros_like(v0, dtype=torch.float64)
                for _, _, sd in use:
                    acc = acc + sd[k].to(dtype=torch.float64)
                avg[k] = (acc / n).to(dtype=v0.dtype)
            else:
                avg[k] = v0.clone()
        return avg
