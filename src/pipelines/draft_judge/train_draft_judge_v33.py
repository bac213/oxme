# -*- coding: utf-8 -*-
r"""Dual-Track Trainer & ONNX Exporter for Draft-Judge v3.3 (`draft_judge_v33_3cad` — `SchCriticGNN`).

Upgrades over `next4` (`draft_judge_v32_w4`) with all P0 Historical Pitfall Audit Fixes baked in:
  1. 3-CAD aesthetically-gated structural defect supervision (`KiCad 1x` + `AD26 1x` + `JLC 2x` locked)
     with synthesized AD26/JLC text bboxes (`[P0-DJ1]`) & `evaluate_sheet_aesthetics()` hygiene (`[P0-DJ2]`).
  2. Unified Tie-Aware Adaptive-Margin Debiased Objective (zero ONNX change, strict FP32):
       L_DJ = L_def_pair
            + 0.65 * L_MMPO_AM(gamma=1.6, m=clip(0.45*(dg - 0.45), 0, 1.25))
            + 0.30 * L_BTT_tie(theta=1.35)
            + 0.15 * HSIC(h_pool, [cad_onehot(3), zscore(log N_comp)])   # [P0-DJ3] NO log(1+N_wire)!
            + 0.0006 * E[s^2]
  3. `[P0-DJ4]` Cures 8:1 defect dominance & sparse-tie variance:
       - Rotating 3-CAD defect subsampling (`--defects-per-epoch 6000`: ~50% KiCad / ~35% AD26 / ~15% JLC 2x).
       - Stratified 26-pair minibatches: `14` defect + `8` strict Codex (`Δg > 0.20`) + `4` BTT tie (`|Δg| <= 0.20`)
         with node-budget splitting preserving all 3 strata and `M >= 8` graphs per step.
  4. `[P0-X1]` Dual-Track support + proper regularization & EMA:
       - `--track ft`: initializes from `sch_critic_v3_best.pt`, UNFREEZES all 4 GraphGPS backbone layers!
         Differential AdamW (`wd=1e-4`, `0.0` on norm/bias/`edge_bias`): `lr_bb=2e-5`, `lr_heads=1e-4`,
         10 ep (1 ep warmup -> cosine), EMA(0.995, no warmup).
       - `--track scratch`: random-init `SchCriticGNN()`, AdamW (`wd=2e-4`, `0.0` on norm/bias/`edge_bias`),
         `lr=1e-3`, 45 ep (3 ep warmup -> cosine to 3e-5), EMA(0.996, step warmup `min(d, (1+t)/(10+t))`),
         early stopping (`patience=8` after ep 20).
       - Evaluates BOTH `raw` and `EMA` each epoch, immediately persists the strictly better peak checkpoint,
         and finalizes test eval + ONNX export inside `try / finally`.
  5. Full 3-CAD evaluation + locked KiCad test guard + CAD-invariance audit (mean score gap on clean val &
     matched-grade `[3.9, 4.2]` sheets, empirical 4-dim HSIC, 5-fold CAD linear probe AUC on `h_pool`).
  6. Exact 19-op Opset-17 `sch_critic_gnn_v3.onnx` export + single-vs-batched parity `< 1e-5`
     + PT/ORT parity check `< 1e-4`.

Safety:
  - `--dry-run-cpu` forces `CUDA_VISIBLE_DEVICES=-1` and runs full CPU verification (never touches local GPU).
  - Non-dry-run `--device cuda` asserts `torch.cuda.is_available()` and strictly requires Colab Linux `/content`.
  - Never modifies `packages/`, `release/`, `tools/pcb-sch-lab/`, or `next4_colab/`.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SEED = 261221
CAD_TO_IDX = {"kicad": 0, "ad26": 1, "jlc": 2}
CAD_NAMES = ("kicad", "ad26", "jlc")

PAIR_TYPE_DEFECT = 0
PAIR_TYPE_STRICT = 1
PAIR_TYPE_TIE = 2

# Exact verified production contract from E:\rwkk\packages\agent-assets\models\sch\sch_critic_gnn_v3.onnx
EXACT_PROD_19_OPS = {
    "Add", "Concat", "Constant", "Div", "Gather", "Gemm", "Identity",
    "MatMul", "Mul", "ReduceMean", "ReduceSum", "Reshape", "Shape",
    "Sigmoid", "Softmax", "Sqrt", "Sub", "Transpose", "Unsqueeze",
}
EXPECTED_INPUTS = [
    ("geom_node_feats", ["N", 36], 1),
    ("geom_adj", [5, "N", "N"], 1),
]
EXPECTED_OUTPUTS = [
    ("readability_score", [1], 1),
    ("node_defect_logits", ["N", 6], 1),
]

_OXME_CAND = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) > 2 else Path.cwd()
if (_OXME_CAND / "paths.py").is_file() and str(_OXME_CAND) not in sys.path:
    sys.path.insert(0, str(_OXME_CAND))
try:
    import paths as _P  # type: ignore
    DEFAULT_DATA_DIR = _P.DS_DRAFT_JUDGE_DIR
    DEFAULT_OUT_ROOT = _P.NEXT5_OUT_DIR
    DEFAULT_V3_SRC_PARENT = _P.CORE_DRAFT_DIR
    DEFAULT_PARENT_CKPT = _P.PARENT_CKPTS_DIR / "sch_critic_v3_best.pt"
except Exception:
    DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
    DEFAULT_OUT_ROOT = Path(__file__).resolve().parent / "out"
    DEFAULT_V3_SRC_PARENT = Path.cwd()
    DEFAULT_PARENT_CKPT = Path("ckpts/sch_critic_v3_best.pt")


def _resolve_device(device_arg: str, dry_run: bool) -> torch.device:
    if dry_run or device_arg == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        return torch.device("cpu")
    if device_arg == "cuda":
        assert torch.cuda.is_available(), "Requested --device cuda, but torch.cuda.is_available() is False!"
    if not (Path("/content").is_dir() and sys.platform == "linux" and torch.cuda.is_available()):
        raise RuntimeError(
            "GPU training is strictly restricted to Colab Linux /content CUDA VMs! "
            "Use --dry-run-cpu for local CPU verification."
        )
    return torch.device("cuda")


def _import_v3_src(v3_src_parent: Path):
    p = str(v3_src_parent.resolve())
    if p not in sys.path:
        sys.path.insert(0, p)
    from v3_src.sch_models import SchCriticGNN, silu_basic
    from v3_src.sch_schema import (
        CRITIC_DEFECT_MODES,
        CRITIC_NODE_FEAT_DIM,
        CRITIC_NUM_RELATIONS,
        NUM_CRITIC_DEFECTS,
    )
    return SchCriticGNN, silu_basic, CRITIC_DEFECT_MODES, CRITIC_NODE_FEAT_DIM, CRITIC_NUM_RELATIONS, NUM_CRITIC_DEFECTS


def seed_all(seed: int = SEED) -> np.random.Generator:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump_json(p: Path, obj: Any) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda v: v.item() if isinstance(v, np.generic) else str(v),
        ),
        encoding="utf-8",
    )
    os.replace(tmp, p)


class ModelEMA:
    """[P0-X1] Exponential Moving Average with optional step warmup decay for Track B Scratch."""

    def __init__(self, model: nn.Module, decay: float = 0.995, use_warmup: bool = False) -> None:
        self.decay = float(decay)
        self.use_warmup = bool(use_warmup)
        self.updates = 0
        self.last_effective_decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone().float() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay
        if self.use_warmup:
            d = min(d, (1.0 + self.updates) / (10.0 + self.updates))
        self.last_effective_decay = float(d)
        for k, v in model.state_dict().items():
            if not v.is_floating_point():
                self.shadow[k] = v.detach().clone()
            else:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def copy_to(self, target_model: nn.Module) -> None:
        sd = target_model.state_dict()
        new_sd = {k: self.shadow[k].to(device=v.device, dtype=v.dtype) for k, v in sd.items()}
        target_model.load_state_dict(new_sd, strict=True)

    def state_dict_cpu(self, ref_model: nn.Module) -> Dict[str, torch.Tensor]:
        return {
            k: self.shadow[k].detach().to(device="cpu", dtype=v.dtype).clone()
            for k, v in ref_model.state_dict().items()
        }


# ---------------------------------------------------------------------------
# Exact Training Forward (exposes h_pool = sh [M, 128] without touching SchCriticGNN)
# ---------------------------------------------------------------------------

def forward_batch_graphs_with_pool(
    model: nn.Module,
    silu_fn: Any,
    geom_node_feats: torch.Tensor,
    geom_adj: torch.Tensor,
    attn_mask: torch.Tensor,
    graph_slices: List[Tuple[int, int]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched forward returning (scores [M], node_defect_logits [N_tot, 6], h_pool [M, 128])."""
    hx, node_defect_logits = model.encode(geom_node_feats, geom_adj, attn_mask=attn_mask)
    gate_logits = model.pool_gate(hx)  # [N_tot, 1]
    combs: List[torch.Tensor] = []
    for s, e in graph_slices:
        hx_g = hx[s:e]
        mean_g = hx_g.mean(dim=0)
        w_g = torch.softmax(gate_logits[s:e], dim=0)
        attn_g = (w_g * hx_g).sum(dim=0)
        combs.append(torch.cat([mean_g, attn_g], dim=-1))
    comb_batch = torch.stack(combs, dim=0)  # [M, 2*(hidden+in)]
    h_pool = silu_fn(model.score_norm(model.score_fc1(comb_batch)))  # [M, 128]
    scores = model.score_fc2(h_pool).squeeze(-1)  # [M]
    return scores, node_defect_logits, h_pool


# ---------------------------------------------------------------------------
# Unified Loss: L_def_pair + MMPO-AM + Rao-Kupper BTT Tie + CARD HSIC (4-dim) + L2
# ---------------------------------------------------------------------------

def compute_card_hsic(
    h_pool: torch.Tensor,
    cad_ids: torch.Tensor,
    log_n: torch.Tensor,
    min_graphs: int = 8,
) -> torch.Tensor:
    """[P0-DJ3] Strict FP32 RBF HSIC(normalize(h_pool), [onehot_CAD(3), zscore(log N_comp)]).

    NEVER includes `log(1 + N_wire)` because Defect Modes 2 & 3 delete/add wire segments!
    Skips (`0.0`) when `M < min_graphs` (default 8).
    """
    m = int(h_pool.shape[0])
    if m < min_graphs:
        return h_pool.new_tensor(0.0, dtype=torch.float32)

    h_fp32 = h_pool.float()
    ln_fp32 = log_n.float()
    cad_oh = F.one_hot(cad_ids.clamp(0, 2), num_classes=3).to(dtype=torch.float32)
    ln_z = (ln_fp32 - ln_fp32.mean()) / ln_fp32.std(unbiased=False).clamp_min(1e-6)
    s_cov = torch.cat([cad_oh, ln_z.unsqueeze(-1)], dim=-1)  # [M, 4] strictly spurious covariates!

    h_u = F.normalize(h_fp32, p=2, dim=-1, eps=1e-6)  # [M, 128]
    # Direct squared Euclidean distance (no sqrt!) for 100% smooth zero-NaN diagonal gradients
    d2_h = (h_u.unsqueeze(1) - h_u.unsqueeze(0)).pow(2).sum(dim=-1)
    d2_s = (s_cov.unsqueeze(1) - s_cov.unsqueeze(0)).pow(2).sum(dim=-1)
    k_mat = torch.exp(-0.5 * d2_h)
    l_mat = torch.exp(-0.5 * d2_s)

    kc = k_mat - k_mat.mean(dim=1, keepdim=True) - k_mat.mean(dim=0, keepdim=True) + k_mat.mean()
    lc = l_mat - l_mat.mean(dim=1, keepdim=True) - l_mat.mean(dim=0, keepdim=True) + l_mat.mean()
    hsic = (kc * lc).sum() / float((m - 1) ** 2)
    return torch.clamp(hsic, min=0.0)


def compute_draft_judge_v33_loss(
    scores: torch.Tensor,
    def_logits: torch.Tensor,
    h_pool: torch.Tensor,
    batch: Dict[str, Any],
    pos_weight: torch.Tensor,
    w_mmpo: float = 0.65,
    w_btt: float = 0.30,
    w_hsic: float = 0.15,
    w_score_l2: float = 0.0006,
    w_def_bce: float = 1.4,
    mmpo_gamma: float = 1.6,
    btt_theta: float = 1.35,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute exact 5-component Draft-Judge v3.3 loss strictly in FP32."""
    scores_f = scores.float()
    def_logits_f = def_logits.float()
    s_w = scores_f[0::2]
    s_l = scores_f[1::2]
    delta_s = s_w - s_l

    ptypes = batch["pair_types"]
    pweights = batch["pair_weights"].float()
    pmargins = batch["pair_margins"].float()
    zero = scores_f.new_tensor(0.0)

    # 1. Structural defect pairwise BT + 6-mode localization BCE
    def_mask_p = ptypes == PAIR_TYPE_DEFECT
    if bool(def_mask_p.any()):
        wd = pweights[def_mask_p]
        l_def_bt = (F.softplus(-delta_s[def_mask_p]) * wd).sum() / wd.sum().clamp_min(1e-6)
    else:
        l_def_bt = zero

    d_node_mask = batch["defect_mask"].float()
    if float(d_node_mask.sum().item()) > 0.5:
        bce_raw = F.binary_cross_entropy_with_logits(
            def_logits_f, batch["defect_targets"].float(), pos_weight=pos_weight.float(), reduction="none"
        ).mean(dim=-1)
        l_def_bce = (bce_raw * d_node_mask).sum() / d_node_mask.sum().clamp_min(1.0)
    else:
        l_def_bce = zero
    l_def_pair = l_def_bt + w_def_bce * l_def_bce

    # 2. MMPO Soft-Target + Capped Adaptive-Margin Loss (strict Codex pairs: Δg > 0.20)
    strict_mask = ptypes == PAIR_TYPE_STRICT
    if bool(strict_mask.any()):
        dg = pmargins[strict_mask].clamp_min(0.0)
        ws = pweights[strict_mask]
        q_wl = torch.sigmoid(mmpo_gamma * dg)
        m_wl = torch.clamp(0.45 * (dg - 0.45), min=0.0, max=1.25)
        tilde_ds = delta_s[strict_mask] - m_wl
        per_pair = -(q_wl * F.logsigmoid(tilde_ds) + (1.0 - q_wl) * F.logsigmoid(-tilde_ds))
        l_mmpo_am = (per_pair * ws).sum() / ws.sum().clamp_min(1e-6)
    else:
        l_mmpo_am = zero

    # 3. Exact Rao-Kupper BTT Tie Loss (explicit ties: |Δg| <= 0.20, theta=1.35)
    tie_mask = ptypes == PAIR_TYPE_TIE
    if bool(tie_mask.any()):
        wt = pweights[tie_mask]
        ds_tie = delta_s[tie_mask]
        log_th = math.log(btt_theta)
        log_th2_m1 = math.log(btt_theta * btt_theta - 1.0)
        per_tie = F.softplus(log_th - ds_tie) + F.softplus(log_th + ds_tie) - log_th2_m1
        l_btt_tie = (per_tie * wt).sum() / wt.sum().clamp_min(1e-6)
    else:
        l_btt_tie = zero

    # 4. [P0-DJ3] CARD Causal HSIC Debiasing Regularizer (strictly [cad_onehot(3), zscore(log N_comp)])
    l_hsic = compute_card_hsic(h_pool, batch["graph_cads"], batch["graph_log_n"], min_graphs=8)

    # 5. Score L2 scale anchor
    l_score_l2 = scores_f.pow(2).mean()

    l_total = (
        l_def_pair
        + w_mmpo * l_mmpo_am
        + w_btt * l_btt_tie
        + w_hsic * l_hsic
        + w_score_l2 * l_score_l2
    )

    parts = {
        "total": float(l_total.item()),
        "def_pair": float(l_def_pair.item()),
        "def_bt": float(l_def_bt.item()),
        "def_bce": float(l_def_bce.item()),
        "mmpo_am": float(l_mmpo_am.item()),
        "btt_tie": float(l_btt_tie.item()),
        "hsic": float(l_hsic.item()),
        "score_l2": float(l_score_l2.item()),
    }
    return l_total, parts


# ---------------------------------------------------------------------------
# Batch Packing & [P0-DJ4] Rotating 3-CAD Defect Subsampler + Stratified 14+8+4 Batcher
# ---------------------------------------------------------------------------

def pack_v33_pairs(
    items: List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]],
    device: torch.device,
    feat_dim: int = 36,
    num_rels: int = 5,
    num_defects: int = 6,
) -> Dict[str, Any]:
    """Pack B tuples of (g_w, g_l, weight, pair_type, margin) into one block-diagonal batch."""
    graphs: List[Dict[str, Any]] = []
    pair_types = np.zeros((len(items),), dtype=np.int64)
    pair_weights = np.zeros((len(items),), dtype=np.float32)
    pair_margins = np.zeros((len(items),), dtype=np.float32)

    for pi, (gw, gl, w, ptype, margin) in enumerate(items):
        graphs.append(gw)
        graphs.append(gl)
        pair_types[pi] = int(ptype)
        pair_weights[pi] = float(w)
        pair_margins[pi] = float(margin)

    n_tot = sum(int(g["node_feats"].shape[0]) for g in graphs)
    nf = np.zeros((n_tot, feat_dim), dtype=np.float32)
    adj = np.zeros((num_rels, n_tot, n_tot), dtype=np.float32)
    d_tgt = np.zeros((n_tot, num_defects), dtype=np.float32)
    d_mask = np.zeros((n_tot,), dtype=np.float32)
    gid = np.zeros((n_tot,), dtype=np.int64)
    graph_cads = np.zeros((len(graphs),), dtype=np.int64)
    graph_log_n = np.zeros((len(graphs),), dtype=np.float32)
    slices: List[Tuple[int, int]] = []

    cur = 0
    for gi, g in enumerate(graphs):
        n = int(g["node_feats"].shape[0])
        nf[cur : cur + n] = g["node_feats"]
        adj[:, cur : cur + n, cur : cur + n] = g["adj"]
        pi = gi // 2
        if pair_types[pi] == PAIR_TYPE_DEFECT and "defect_targets" in g:
            d_tgt[cur : cur + n] = g["defect_targets"]
            d_mask[cur : cur + n] = 1.0
        gid[cur : cur + n] = gi
        graph_cads[gi] = CAD_TO_IDX.get(str(g.get("cad") or "kicad").lower(), 0)
        graph_log_n[gi] = math.log(float(max(1, n)))
        slices.append((cur, cur + n))
        cur += n

    gid_t = torch.from_numpy(gid).to(device)
    attn_mask = torch.full((n_tot, n_tot), -1e4, dtype=torch.float32, device=device)
    attn_mask.masked_fill_(gid_t.unsqueeze(1).eq(gid_t.unsqueeze(0)), 0.0)

    return {
        "node_feats": torch.from_numpy(nf).to(device),
        "adj": torch.from_numpy(adj).to(device),
        "defect_targets": torch.from_numpy(d_tgt).to(device),
        "defect_mask": torch.from_numpy(d_mask).to(device),
        "pair_types": torch.from_numpy(pair_types).to(device),
        "pair_weights": torch.from_numpy(pair_weights).to(device),
        "pair_margins": torch.from_numpy(pair_margins).to(device),
        "graph_cads": torch.from_numpy(graph_cads).to(device),
        "graph_log_n": torch.from_numpy(graph_log_n).to(device),
        "attn_mask": attn_mask,
        "graph_slices": slices,
    }


class RotatingDefectPool:
    """[P0-DJ4] Rotating per-CAD defect subsampler (~50% KiCad / ~35% AD26 / ~15% JLC 2x) across epochs."""

    def __init__(
        self,
        train_defects: List[Dict[str, Any]],
        jlc_upsample: int = 2,
        seed: int = SEED,
    ) -> None:
        self.by_cad: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]]] = {
            c: [] for c in CAD_NAMES
        }
        for rec in train_defects:
            cad = str(rec.get("cad") or "kicad")
            if cad not in self.by_cad:
                continue
            rep = jlc_upsample if cad == "jlc" else 1
            cl = rec["clean"]
            for _ in range(rep):
                for neg in rec["negatives"]:
                    self.by_cad[cad].append((cl, neg, 1.0, PAIR_TYPE_DEFECT, 0.0))

        self.rng = np.random.default_rng(seed + 777)
        self.orders: Dict[str, List[int]] = {}
        self.cursors: Dict[str, int] = {}
        for c in CAD_NAMES:
            self.orders[c] = self.rng.permutation(len(self.by_cad[c])).tolist() if self.by_cad[c] else []
            self.cursors[c] = 0

    def total_available_counts(self) -> Dict[str, int]:
        return {c: len(self.by_cad[c]) for c in CAD_NAMES}

    def _take_rotating(self, cad: str, k: int) -> List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]]:
        pool = self.by_cad[cad]
        n = len(pool)
        if n == 0 or k <= 0:
            return []
        out: List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]] = []
        while len(out) < k:
            cur = self.cursors[cad]
            if cur >= n:
                self.orders[cad] = self.rng.permutation(n).tolist()
                cur = 0
            need = min(k - len(out), n - cur)
            for idx in self.orders[cad][cur : cur + need]:
                out.append(pool[idx])
            self.cursors[cad] = cur + need
        return out

    def sample_epoch(self, defects_per_epoch: int) -> List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]]:
        # Balanced ~50% KiCad / ~35% AD26 / ~15% JLC (2x upsampled)
        target_k = int(round(defects_per_epoch * 0.50))
        target_a = int(round(defects_per_epoch * 0.35))
        target_j = max(0, defects_per_epoch - target_k - target_a)
        rows = (
            self._take_rotating("kicad", target_k)
            + self._take_rotating("ad26", target_a)
            + self._take_rotating("jlc", target_j)
        )
        if len(rows) > 1:
            perm = self.rng.permutation(len(rows))
            rows = [rows[int(i)] for i in perm]
        return rows


def _pair_nodes(p: Tuple[Dict[str, Any], Dict[str, Any], float, int, float]) -> int:
    return int(p[0]["node_feats"].shape[0] + p[1]["node_feats"].shape[0])


def _split_stratified_by_node_budget(
    def_part: List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]],
    str_part: List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]],
    tie_part: List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]],
    max_nodes: int,
) -> List[List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]]]:
    """Split a stratified batch into sub-batches <= max_nodes while keeping all 3 strata present."""
    comb = def_part + str_part + tie_part
    tot_nodes = sum(_pair_nodes(x) for x in comb)
    if tot_nodes <= max_nodes or len(comb) <= 4:
        return [comb]
    # Split each stratum proportionally across k buckets so every sub-batch preserves ~14:8:4 mix!
    k = max(2, int(math.ceil(tot_nodes / float(max(256, max_nodes)))))
    k = min(k, max(2, len(comb) // 4))
    sub_batches: List[List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]]] = [[] for _ in range(k)]
    for part in (def_part, str_part, tie_part):
        for idx, item in enumerate(part):
            sub_batches[idx % k].append(item)
    return [sb for sb in sub_batches if sb]


def build_stratified_epoch_chunks(
    defect_rows: List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]],
    strict_rows: List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]],
    tie_rows: List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]],
    rng: np.random.Generator,
    n_def: int = 14,
    n_strict: int = 8,
    n_tie: int = 4,
    max_nodes: int = 1200,
) -> List[List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]]]:
    """[P0-DJ4] Build stratified 26-pair minibatches (14 defect + 8 strict Codex + 4 BTT tie)."""
    if not defect_rows:
        return []
    n_steps = max(1, int(math.ceil(len(defect_rows) / float(max(1, n_def)))))

    def _cyclic_stream(rows: List[Any], need_total: int) -> List[Any]:
        if not rows or need_total <= 0:
            return []
        out: List[Any] = []
        while len(out) < need_total:
            perm = rng.permutation(len(rows))
            for i in perm:
                out.append(rows[int(i)])
                if len(out) >= need_total:
                    break
        return out

    d_stream = _cyclic_stream(defect_rows, n_steps * n_def)
    s_stream = _cyclic_stream(strict_rows, n_steps * n_strict)
    t_stream = _cyclic_stream(tie_rows, n_steps * n_tie)

    chunks: List[List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]]] = []
    for step in range(n_steps):
        dp = d_stream[step * n_def : (step + 1) * n_def]
        sp = s_stream[step * n_strict : (step + 1) * n_strict] if s_stream else []
        tp = t_stream[step * n_tie : (step + 1) * n_tie] if t_stream else []
        chunks.extend(_split_stratified_by_node_budget(dp, sp, tp, max_nodes=max_nodes))
    return chunks


# ---------------------------------------------------------------------------
# Evaluation Suite: Per-CAD Defects + Same-L2 Strict/Tie + CAD-Invariance Audit
# ---------------------------------------------------------------------------

def _resolve_pref_graphs(
    pair: Dict[str, Any],
    graphs_store: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if "winner" in pair and "loser" in pair:
        return pair["winner"], pair["loser"]
    return graphs_store[pair["winner_key"]], graphs_store[pair["loser_key"]]


@torch.no_grad()
def evaluate_defect_records(
    model: nn.Module,
    silu_fn: Any,
    records: List[Dict[str, Any]],
    defect_modes: Tuple[str, ...],
    device: torch.device,
    max_pairs: int = 24,
    max_nodes: int = 1200,
) -> Dict[str, Any]:
    if not records:
        return {"pairwise_acc": 0.0, "defect_macro_auc": 0.0, "per_mode_auc": {}, "total_pairs": 0, "n_sheets": 0}
    model.eval()
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]] = []
    for rec in records:
        cl = rec["clean"]
        for neg in rec["negatives"]:
            pairs.append((cl, neg, 1.0, PAIR_TYPE_DEFECT, 0.0))

    pair_wins = 0
    pair_tot = 0
    all_def_gt: List[np.ndarray] = []
    all_def_pr: List[np.ndarray] = []

    idx = 0
    while idx < len(pairs):
        chunk = []
        nodes = 0
        while idx < len(pairs):
            n_i = _pair_nodes(pairs[idx])
            if chunk and (len(chunk) >= max_pairs or nodes + n_i > max_nodes):
                break
            chunk.append(pairs[idx])
            nodes += n_i
            idx += 1
        batch = pack_v33_pairs(chunk, device)
        scores, def_logits, _ = forward_batch_graphs_with_pool(
            model, silu_fn, batch["node_feats"], batch["adj"], batch["attn_mask"], batch["graph_slices"]
        )
        pair_wins += int((scores[0::2] > scores[1::2]).sum().item())
        pair_tot += len(chunk)
        all_def_pr.append(torch.sigmoid(def_logits).cpu().numpy())
        all_def_gt.append(batch["defect_targets"].cpu().numpy())

    cat_pr = np.concatenate(all_def_pr, axis=0)
    cat_gt = np.concatenate(all_def_gt, axis=0)
    aucs: Dict[str, float] = {}
    for mi, mname in enumerate(defect_modes):
        yt = cat_gt[:, mi]
        if len(np.unique(yt)) >= 2:
            aucs[mname] = round(float(roc_auc_score(yt, cat_pr[:, mi])), 4)
        else:
            aucs[mname] = 0.5
    return {
        "pairwise_acc": round(pair_wins / max(1, pair_tot), 4),
        "defect_macro_auc": round(float(np.mean(list(aucs.values()))), 4),
        "per_mode_auc": aucs,
        "total_pairs": pair_tot,
        "n_sheets": len(records),
    }


@torch.no_grad()
def evaluate_pref_subset(
    model: nn.Module,
    silu_fn: Any,
    pref_pairs: List[Dict[str, Any]],
    graphs_store: Dict[str, Dict[str, Any]],
    device: torch.device,
    btt_theta: float = 1.35,
    max_pairs: int = 24,
    max_nodes: int = 1200,
) -> Dict[str, Any]:
    strict_pairs = [p for p in pref_pairs if not bool(p.get("is_tie", False))]
    tie_pairs = [p for p in pref_pairs if bool(p.get("is_tie", False))]

    out: Dict[str, Any] = {
        "n_strict": len(strict_pairs),
        "n_ties": len(tie_pairs),
        "same_l2_pref_acc": 0.0,
        "same_l2_weighted_acc": 0.0,
        "spearman_margin_corr": 0.0,
        "tie_mean_abs_ds": 0.0,
        "tie_abs_err": 0.0,
        "tie_btt_prob": 0.0,
    }
    model.eval()

    if strict_pairs:
        wins = 0
        w_wins = 0.0
        w_tot = 0.0
        all_ds: List[float] = []
        all_dg: List[float] = []
        idx = 0
        while idx < len(strict_pairs):
            chunk_meta = []
            chunk_t = []
            nodes = 0
            while idx < len(strict_pairs):
                p = strict_pairs[idx]
                gw, gl = _resolve_pref_graphs(p, graphs_store)
                n_i = int(gw["node_feats"].shape[0] + gl["node_feats"].shape[0])
                if chunk_t and (len(chunk_t) >= max_pairs or nodes + n_i > max_nodes):
                    break
                chunk_meta.append(p)
                chunk_t.append((gw, gl, float(p.get("weight", 1.0)), PAIR_TYPE_STRICT, float(p.get("margin", 1.0))))
                nodes += n_i
                idx += 1
            batch = pack_v33_pairs(chunk_t, device)
            scores, _, _ = forward_batch_graphs_with_pool(
                model, silu_fn, batch["node_feats"], batch["adj"], batch["attn_mask"], batch["graph_slices"]
            )
            ds = (scores[0::2] - scores[1::2]).cpu().numpy()
            ok = (ds > 0.0).astype(np.float64)
            ws = np.asarray([float(p.get("weight", 1.0)) for p in chunk_meta], dtype=np.float64)
            wins += int(ok.sum())
            w_wins += float((ok * ws).sum())
            w_tot += float(ws.sum())
            all_ds.extend(ds.tolist())
            all_dg.extend([float(p.get("margin", 0.0)) for p in chunk_meta])

        out["same_l2_pref_acc"] = round(wins / max(1, len(strict_pairs)), 4)
        out["same_l2_weighted_acc"] = round(w_wins / max(1e-8, w_tot), 4)
        if len(all_ds) >= 3 and np.std(all_dg) > 1e-8 and np.std(all_ds) > 1e-8:
            rho = float(spearmanr(all_ds, all_dg).statistic)
            out["spearman_margin_corr"] = round(rho if math.isfinite(rho) else 0.0, 4)

    if tie_pairs:
        abs_ds_list: List[float] = []
        prob_err_list: List[float] = []
        btt_p_list: List[float] = []
        idx = 0
        while idx < len(tie_pairs):
            chunk_t = []
            nodes = 0
            while idx < len(tie_pairs):
                p = tie_pairs[idx]
                gw, gl = _resolve_pref_graphs(p, graphs_store)
                n_i = int(gw["node_feats"].shape[0] + gl["node_feats"].shape[0])
                if chunk_t and (len(chunk_t) >= max_pairs or nodes + n_i > max_nodes):
                    break
                chunk_t.append((gw, gl, float(p.get("weight", 1.0)), PAIR_TYPE_TIE, float(p.get("margin", 0.0))))
                nodes += n_i
                idx += 1
            batch = pack_v33_pairs(chunk_t, device)
            scores, _, _ = forward_batch_graphs_with_pool(
                model, silu_fn, batch["node_feats"], batch["adj"], batch["attn_mask"], batch["graph_slices"]
            )
            ds = scores[0::2] - scores[1::2]
            abs_ds_list.extend(ds.abs().cpu().numpy().tolist())
            prob_err_list.extend((2.0 * torch.sigmoid(ds) - 1.0).abs().cpu().numpy().tolist())
            log_th = math.log(btt_theta)
            log_p_tie = math.log(btt_theta * btt_theta - 1.0) - F.softplus(log_th - ds) - F.softplus(log_th + ds)
            btt_p_list.extend(torch.exp(log_p_tie).cpu().numpy().tolist())

        out["tie_mean_abs_ds"] = round(float(np.mean(abs_ds_list)), 4)
        out["tie_abs_err"] = round(float(np.mean(prob_err_list)), 4)
        out["tie_btt_prob"] = round(float(np.mean(btt_p_list)), 4)

    return out


@torch.no_grad()
def _score_graph_list(
    model: nn.Module,
    silu_fn: Any,
    graphs: List[Dict[str, Any]],
    device: torch.device,
    max_nodes: int = 1200,
) -> Tuple[np.ndarray, np.ndarray]:
    if not graphs:
        return np.zeros((0,), dtype=np.float32), np.zeros((0, 128), dtype=np.float32)
    model.eval()
    all_scores: List[np.ndarray] = []
    all_pools: List[np.ndarray] = []
    idx = 0
    while idx < len(graphs):
        chunk: List[Dict[str, Any]] = []
        nodes = 0
        while idx < len(graphs):
            n_i = int(graphs[idx]["node_feats"].shape[0])
            if chunk and (len(chunk) >= 32 or nodes + n_i > max_nodes):
                break
            chunk.append(graphs[idx])
            nodes += n_i
            idx += 1
        n_tot = sum(int(g["node_feats"].shape[0]) for g in chunk)
        nf = np.zeros((n_tot, chunk[0]["node_feats"].shape[1]), dtype=np.float32)
        adj = np.zeros((chunk[0]["adj"].shape[0], n_tot, n_tot), dtype=np.float32)
        gid = np.zeros((n_tot,), dtype=np.int64)
        slices: List[Tuple[int, int]] = []
        cur = 0
        for gi, g in enumerate(chunk):
            n = int(g["node_feats"].shape[0])
            nf[cur : cur + n] = g["node_feats"]
            adj[:, cur : cur + n, cur : cur + n] = g["adj"]
            gid[cur : cur + n] = gi
            slices.append((cur, cur + n))
            cur += n
        gid_t = torch.from_numpy(gid).to(device)
        attn_mask = torch.full((n_tot, n_tot), -1e4, dtype=torch.float32, device=device)
        attn_mask.masked_fill_(gid_t.unsqueeze(1).eq(gid_t.unsqueeze(0)), 0.0)
        sc, _, hp = forward_batch_graphs_with_pool(
            model, silu_fn, torch.from_numpy(nf).to(device), torch.from_numpy(adj).to(device), attn_mask, slices
        )
        all_scores.append(sc.cpu().numpy())
        all_pools.append(hp.cpu().numpy())
    return np.concatenate(all_scores, axis=0), np.concatenate(all_pools, axis=0)


@torch.no_grad()
def evaluate_cad_invariance_audit(
    model: nn.Module,
    silu_fn: Any,
    val_records: List[Dict[str, Any]],
    val_prefs: List[Dict[str, Any]],
    graphs_store: Dict[str, Dict[str, Any]],
    device: torch.device,
    max_nodes: int = 1200,
) -> Dict[str, Any]:
    """Audit CAD invariance on clean 3-CAD val sheets + matched-grade [3.9, 4.2] val sheets:
    1) Per-CAD score mean/std & max pairwise mean gap
    2) Matched-grade [3.9, 4.2] |mean(s_AD26)-mean(s_KiCad)| & |mean(s_JLC)-mean(s_KiCad)| ([P1-DJ5])
    3) Empirical 4-dim HSIC(h_pool, [cad_onehot(3), zscore(log N_comp)]) & HSIC(score, cad_onehot)
    4) 5-fold stratified linear probe macro ROC-AUC predicting CAD from h_pool
    """
    if not val_records:
        return {}

    clean_graphs = [rec["clean"] for rec in val_records]
    scores_np, pools_np = _score_graph_list(model, silu_fn, clean_graphs, device, max_nodes=max_nodes)
    cads_np = np.asarray([CAD_TO_IDX.get(str(g.get("cad") or "kicad").lower(), 0) for g in clean_graphs], dtype=np.int64)
    log_n_np = np.asarray([math.log(float(max(1, int(g["node_feats"].shape[0])))) for g in clean_graphs], dtype=np.float32)

    mean_by_cad: Dict[str, float] = {}
    std_by_cad: Dict[str, float] = {}
    count_by_cad: Dict[str, int] = {}
    for c_name, c_idx in CAD_TO_IDX.items():
        m = cads_np == c_idx
        count_by_cad[c_name] = int(m.sum())
        if int(m.sum()) > 0:
            mean_by_cad[c_name] = round(float(scores_np[m].mean()), 4)
            std_by_cad[c_name] = round(float(scores_np[m].std()), 4)

    max_gap = round(float(max(mean_by_cad.values()) - min(mean_by_cad.values())), 4) if len(mean_by_cad) >= 2 else 0.0

    # [P0-DJ3] Exact 4-dim HSIC(h_pool, [cad_onehot(3), zscore(log N_comp)])
    val_hsic_pool = float(
        compute_card_hsic(torch.from_numpy(pools_np), torch.from_numpy(cads_np), torch.from_numpy(log_n_np), min_graphs=4).item()
    )

    # HSIC of scalar score vs CAD one-hot
    m_tot = int(scores_np.shape[0])
    if m_tot >= 4:
        sc_t = torch.from_numpy(scores_np).float().unsqueeze(-1)
        sc_z = (sc_t - sc_t.mean()) / sc_t.std(unbiased=False).clamp_min(1e-6)
        cad_oh = F.one_hot(torch.from_numpy(cads_np).clamp(0, 2), num_classes=3).float()
        k_s = torch.exp(-0.5 * (sc_z.unsqueeze(1) - sc_z.unsqueeze(0)).pow(2).sum(-1))
        l_c = torch.exp(-0.5 * (cad_oh.unsqueeze(1) - cad_oh.unsqueeze(0)).pow(2).sum(-1))
        kc = k_s - k_s.mean(1, keepdim=True) - k_s.mean(0, keepdim=True) + k_s.mean()
        lc = l_c - l_c.mean(1, keepdim=True) - l_c.mean(0, keepdim=True) + l_c.mean()
        val_hsic_score_cad = float(torch.clamp((kc * lc).sum() / float((m_tot - 1) ** 2), min=0.0).item())
    else:
        val_hsic_score_cad = 0.0

    # Linear Probe AUC predicting CAD from unit-normalized h_pool
    probe_auc = 0.5
    unique_cads, cad_cnts = np.unique(cads_np, return_counts=True)
    min_cls = int(cad_cnts.min()) if len(cad_cnts) >= 2 else 0
    if len(unique_cads) >= 2 and min_cls >= 2:
        n_splits = min(5, min_cls)
        x_norm = pools_np / np.maximum(1e-6, np.linalg.norm(pools_np, axis=1, keepdims=True))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        oof_probs = np.zeros((len(cads_np), len(unique_cads)), dtype=np.float64)
        for tr_i, va_i in skf.split(x_norm, cads_np):
            clf = LogisticRegression(max_iter=300, random_state=SEED)
            clf.fit(x_norm[tr_i], cads_np[tr_i])
            oof_probs[va_i] = clf.predict_proba(x_norm[va_i])
        try:
            if len(unique_cads) == 2:
                probe_auc = float(roc_auc_score((cads_np == unique_cads[1]).astype(int), oof_probs[:, 1]))
            else:
                probe_auc = float(roc_auc_score(cads_np, oof_probs, multi_class="ovr", average="macro"))
        except Exception:
            probe_auc = 0.5

    # [P1-DJ5] Matched-grade [3.9, 4.2] validation preference sheets CAD score gap!
    mg_graphs: Dict[str, Dict[str, Any]] = {}
    for p in val_prefs:
        for kk, gk in (("winner_key", "g_w"), ("loser_key", "g_l")):
            key = p.get(kk)
            if not key or key in mg_graphs or key not in graphs_store:
                continue
            gval = float(p.get(gk, graphs_store[key].get("sch_grade", -1.0)))
            if 3.90 <= gval <= 4.20:
                mg_graphs[key] = graphs_store[key]
    mg_audit: Dict[str, Any] = {"count_by_cad": {}, "mean_score_by_cad": {}}
    if mg_graphs:
        mg_list = list(mg_graphs.values())
        mg_sc, _ = _score_graph_list(model, silu_fn, mg_list, device, max_nodes=max_nodes)
        mg_cads = [str(g.get("cad") or "kicad").lower() for g in mg_list]
        for c in CAD_NAMES:
            vals = [float(s) for s, cc in zip(mg_sc, mg_cads) if cc == c]
            mg_audit["count_by_cad"][c] = len(vals)
            if vals:
                mg_audit["mean_score_by_cad"][c] = round(float(np.mean(vals)), 4)
        mk = mg_audit["mean_score_by_cad"].get("kicad")
        ma = mg_audit["mean_score_by_cad"].get("ad26")
        mj = mg_audit["mean_score_by_cad"].get("jlc")
        if mk is not None and ma is not None:
            mg_audit["abs_gap_ad26_vs_kicad"] = round(abs(ma - mk), 4)
        if mk is not None and mj is not None:
            mg_audit["abs_gap_jlc_vs_kicad"] = round(abs(mj - mk), 4)

    return {
        "n_clean_val_sheets": int(len(clean_graphs)),
        "count_by_cad": count_by_cad,
        "mean_score_by_cad": mean_by_cad,
        "std_score_by_cad": std_by_cad,
        "max_cad_mean_score_gap": max_gap,
        "matched_grade_39_42": mg_audit,
        "val_hsic_pool_vs_cov": round(val_hsic_pool, 6),
        "val_hsic_score_vs_cad": round(val_hsic_score_cad, 6),
        "cad_linear_probe_macro_auc": round(probe_auc, 4),
    }


def evaluate_all_3cad(
    model: nn.Module,
    silu_fn: Any,
    val_defects: List[Dict[str, Any]],
    val_prefs: List[Dict[str, Any]],
    graphs_store: Dict[str, Dict[str, Any]],
    defect_modes: Tuple[str, ...],
    device: torch.device,
    btt_theta: float = 1.35,
    run_cad_audit: bool = True,
) -> Dict[str, Any]:
    """Full 3-CAD validation suite + exact composite selection score."""
    by_cad_def = {c: [r for r in val_defects if r.get("cad") == c] for c in CAD_NAMES}
    def_metrics: Dict[str, Any] = {}
    pair_accs: List[float] = []
    def_aucs: List[float] = []
    for c in CAD_NAMES:
        m = evaluate_defect_records(model, silu_fn, by_cad_def[c], defect_modes, device)
        def_metrics[c] = m
        if m["total_pairs"] > 0:
            pair_accs.append(float(m["pairwise_acc"]))
            def_aucs.append(float(m["defect_macro_auc"]))

    pair_acc_3cad = round(float(np.mean(pair_accs)) if pair_accs else 0.0, 4)
    def_auc_3cad = round(float(np.mean(def_aucs)) if def_aucs else 0.0, 4)

    pref_buckets: Dict[str, List[Dict[str, Any]]] = {
        "kicad": [p for p in val_prefs if p.get("cad_w") == "kicad" and p.get("cad_l") == "kicad"],
        "ad26": [p for p in val_prefs if p.get("cad_w") == "ad26" and p.get("cad_l") == "ad26"],
        "jlc": [p for p in val_prefs if p.get("cad_w") == "jlc" and p.get("cad_l") == "jlc"],
        "cross_cad": [p for p in val_prefs if p.get("cad_w") != p.get("cad_l")],
        "all_3cad": list(val_prefs),
    }
    pref_metrics: Dict[str, Any] = {}
    cad_waccs: List[float] = []
    for bname, plist in pref_buckets.items():
        pm = evaluate_pref_subset(model, silu_fn, plist, graphs_store, device, btt_theta=btt_theta)
        pref_metrics[bname] = pm
        if bname in CAD_NAMES and pm["n_strict"] > 0:
            cad_waccs.append(float(pm["same_l2_weighted_acc"]))

    same_l2_3cad_wacc = round(
        float(np.mean(cad_waccs)) if cad_waccs else float(pref_metrics["all_3cad"]["same_l2_weighted_acc"]),
        4,
    )
    tie_abs_err = float(pref_metrics["all_3cad"]["tie_abs_err"])

    sel_score = round(
        0.30 * pair_acc_3cad
        + 0.25 * def_auc_3cad
        + 0.30 * same_l2_3cad_wacc
        + 0.15 * (1.0 - tie_abs_err),
        6,
    )

    res: Dict[str, Any] = {
        "selection_score": sel_score,
        "pair_acc_3cad": pair_acc_3cad,
        "def_auc_3cad": def_auc_3cad,
        "same_l2_3cad_wacc": same_l2_3cad_wacc,
        "tie_abs_err_3cad": round(tie_abs_err, 4),
        "defects_by_cad": def_metrics,
        "prefs_by_bucket": pref_metrics,
    }
    if run_cad_audit:
        res["cad_invariance_audit"] = evaluate_cad_invariance_audit(
            model, silu_fn, val_defects, val_prefs, graphs_store, device
        )
    return res


# ---------------------------------------------------------------------------
# Single-vs-Batched Parity (< 1e-5) + Exact 19-Op Opset-17 ONNX Export (< 1e-4)
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_single_vs_batched_parity(
    model: nn.Module,
    silu_fn: Any,
    val_records: List[Dict[str, Any]],
) -> float:
    """[P0-X1] Assert single-graph model.forward() matches batched-mask forward_batch_graphs_with_pool (< 1e-5)."""
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    sample_recs = []
    for c in CAD_NAMES:
        sample_recs.extend([r for r in val_records if r.get("cad") == c][:2])
    if len(sample_recs) < 2:
        sample_recs = val_records[:4]
    pair_items = [(r["clean"], r["negatives"][0], 1.0, PAIR_TYPE_DEFECT, 0.0) for r in sample_recs[:3]]
    batch = pack_v33_pairs(pair_items, torch.device("cpu"))
    b_scores, b_defs, _ = forward_batch_graphs_with_pool(
        model_cpu, silu_fn, batch["node_feats"], batch["adj"], batch["attn_mask"], batch["graph_slices"]
    )
    max_diff = 0.0
    for gi, (s, e) in enumerate(batch["graph_slices"]):
        g = pair_items[gi // 2][gi % 2]
        s_score, s_def = model_cpu(
            torch.from_numpy(np.asarray(g["node_feats"], dtype=np.float32)),
            torch.from_numpy(np.asarray(g["adj"], dtype=np.float32)),
        )
        max_diff = max(max_diff, float(torch.max(torch.abs(s_score.squeeze() - b_scores[gi])).item()))
        max_diff = max(max_diff, float(torch.max(torch.abs(s_def - b_defs[s:e])).item()))
    assert max_diff < 1e-5, f"Single-vs-batched parity violation: max_diff={max_diff:.3e} >= 1e-5"
    return max_diff


def export_and_verify_critic_onnx_strict(
    model: nn.Module,
    silu_fn: Any,
    val_records: List[Dict[str, Any]],
    onnx_path: Path,
    feat_dim: int = 36,
    num_rels: int = 5,
    max_parity_sheets: int = 30,
) -> Dict[str, Any]:
    """Export `sch_critic_gnn_v3.onnx` and assert exact 19-op Opset-17 contract + PT/ORT < 1e-4."""
    single_vs_batch_diff = verify_single_vs_batched_parity(model, silu_fn, val_records)
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    g0 = val_records[0]["clean"]
    gnf = torch.from_numpy(np.asarray(g0["node_feats"], dtype=np.float32))
    gadj = torch.from_numpy(np.asarray(g0["adj"], dtype=np.float32))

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
    extra_ops = sorted(set(ops) - EXACT_PROD_19_OPS)
    missing_ops = sorted(EXACT_PROD_19_OPS - set(ops))

    actual_inputs = [
        (i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim], int(i.type.tensor_type.elem_type))
        for i in om.graph.input
    ]
    actual_outputs = [
        (o.name, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim], int(o.type.tensor_type.elem_type))
        for o in om.graph.output
    ]

    assert opset == 17, f"Expected opset 17, got {opset}"
    assert actual_inputs == EXPECTED_INPUTS, f"Input contract mismatch: {actual_inputs} vs {EXPECTED_INPUTS}"
    assert actual_outputs == EXPECTED_OUTPUTS, f"Output contract mismatch: {actual_outputs} vs {EXPECTED_OUTPUTS}"
    assert not extra_ops and not missing_ops and len(ops) == 19, (
        f"Exact 19-op contract violation! len={len(ops)} extra={extra_ops} missing={missing_ops} ops={ops}"
    )

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    parity_recs: List[Dict[str, Any]] = []
    per_cad_cap = max(2, max_parity_sheets // 3)
    for c in CAD_NAMES:
        parity_recs.extend([r for r in val_records if r.get("cad") == c][:per_cad_cap])
    if not parity_recs:
        parity_recs = val_records[:max_parity_sheets]

    max_diff = 0.0
    max_diff_by_cad: Dict[str, float] = {}
    lat_ms: List[float] = []
    with torch.no_grad():
        for rec in parity_recs:
            cl = rec["clean"]
            nf_np = np.asarray(cl["node_feats"], dtype=np.float32)
            adj_np = np.asarray(cl["adj"], dtype=np.float32)
            pt_outs = model_cpu(torch.from_numpy(nf_np), torch.from_numpy(adj_np))
            t0 = time.perf_counter()
            ort_outs = sess.run(None, {"geom_node_feats": nf_np, "geom_adj": adj_np})
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            diff_r = 0.0
            for a, b in zip(pt_outs, ort_outs):
                diff_r = max(diff_r, float(np.max(np.abs(a.numpy() - b))))
            max_diff = max(max_diff, diff_r)
            cad_k = str(rec.get("cad") or "kicad")
            max_diff_by_cad[cad_k] = max(max_diff_by_cad.get(cad_k, 0.0), diff_r)

    assert max_diff < 1e-4, f"PT vs ORT parity check failed: max_diff={max_diff:.3e} >= 1e-4"

    rng = np.random.default_rng(42)
    syn_feed = {
        "geom_node_feats": rng.standard_normal((45, feat_dim), dtype=np.float32),
        "geom_adj": np.clip(rng.standard_normal((num_rels, 45, 45)), 0.0, 1.0).astype(np.float32),
    }
    for _ in range(3):
        sess.run(None, syn_feed)
    syn_times = []
    for _ in range(30):
        t0 = time.perf_counter()
        sess.run(None, syn_feed)
        syn_times.append((time.perf_counter() - t0) * 1000.0)

    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    return {
        "onnx_path": str(onnx_path),
        "onnx_sha256": sha256(onnx_path),
        "size_mb": round(size_mb, 3),
        "opset": int(opset),
        "num_ops": len(ops),
        "ops": ops,
        "extra_ops": extra_ops,
        "missing_ops": missing_ops,
        "exact_19_op_match": True,
        "inputs": actual_inputs,
        "outputs": actual_outputs,
        "single_vs_batched_max_diff": float(single_vs_batch_diff),
        "parity_sheets_checked": len(parity_recs),
        "max_diff_pt_vs_ort": float(max_diff),
        "max_diff_by_cad": {k: float(v) for k, v in max_diff_by_cad.items()},
        "cpu_p50_ms_sheets": round(float(np.median(lat_ms)), 3) if lat_ms else 0.0,
        "cpu_p50_ms_n45": round(float(np.median(syn_times)), 3),
    }


def audit_backbone_and_head_grads(model: nn.Module) -> Dict[str, float]:
    """Compute per-layer gradient L2 norms across input, all 4 GraphGPS layers, and heads."""
    buckets: Dict[str, float] = {
        "input_proj_norm": 0.0,
        "layers.0": 0.0,
        "layers.1": 0.0,
        "layers.2": 0.0,
        "layers.3": 0.0,
        "def_head": 0.0,
        "score_head": 0.0,
    }
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        g2 = float(param.grad.detach().float().pow(2).sum().item())
        assert math.isfinite(g2), f"Non-finite gradient in parameter {name}!"
        if name.startswith("layers.0."):
            buckets["layers.0"] += g2
        elif name.startswith("layers.1."):
            buckets["layers.1"] += g2
        elif name.startswith("layers.2."):
            buckets["layers.2"] += g2
        elif name.startswith("layers.3."):
            buckets["layers.3"] += g2
        elif name.startswith("input_"):
            buckets["input_proj_norm"] += g2
        elif name.startswith("def_"):
            buckets["def_head"] += g2
        else:
            buckets["score_head"] += g2
    return {k: round(math.sqrt(v), 6) for k, v in buckets.items()}


def _is_no_decay_param(name: str, param: nn.Parameter) -> bool:
    """[P0-X1] Zero weight decay on 1D tensors, norms, biases, edge_bias, and block_hop_w."""
    return (
        param.ndim < 2
        or "bias" in name
        or "norm" in name
        or "edge_bias" in name
        or "block_hop_w" in name
    )


def build_optimizer_and_scheduler(
    model: nn.Module,
    track: str,
    lr_bb: float,
    lr_heads: float,
    lr_scratch: float,
    weight_decay: float,
    total_steps: int,
    warmup_steps: int,
    eta_min_ratio: float,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR, Dict[str, int]]:
    """[P0-X1] Unfreeze all 4 GraphGPS layers + proper decay/no-decay AdamW parameter grouping."""
    for p in model.parameters():
        p.requires_grad_(True)

    bb_decay: List[nn.Parameter] = []
    bb_nodecay: List[nn.Parameter] = []
    hd_decay: List[nn.Parameter] = []
    hd_nodecay: List[nn.Parameter] = []

    for name, p in model.named_parameters():
        is_bb = name.startswith("input_") or name.startswith("layers.")
        is_nd = _is_no_decay_param(name, p)
        if is_bb:
            (bb_nodecay if is_nd else bb_decay).append(p)
        else:
            (hd_nodecay if is_nd else hd_decay).append(p)

    assert len(bb_decay) + len(bb_nodecay) + len(hd_decay) + len(hd_nodecay) == len(list(model.parameters()))

    if track == "ft":
        param_groups = [
            {"params": bb_decay, "lr": lr_bb, "weight_decay": weight_decay, "name": "backbone_decay"},
            {"params": bb_nodecay, "lr": lr_bb, "weight_decay": 0.0, "name": "backbone_nodecay"},
            {"params": hd_decay, "lr": lr_heads, "weight_decay": weight_decay, "name": "heads_decay"},
            {"params": hd_nodecay, "lr": lr_heads, "weight_decay": 0.0, "name": "heads_nodecay"},
        ]
    else:
        param_groups = [
            {"params": bb_decay + hd_decay, "lr": lr_scratch, "weight_decay": weight_decay, "name": "all_decay"},
            {"params": bb_nodecay + hd_nodecay, "lr": lr_scratch, "weight_decay": 0.0, "name": "all_nodecay"},
        ]
    param_groups = [pg for pg in param_groups if pg["params"]]

    opt = torch.optim.AdamW(param_groups)

    def _lr_lambda(step: int) -> float:
        if total_steps <= 1:
            return 1.0
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
        return eta_min_ratio + (1.0 - eta_min_ratio) * cosine

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    counts = {
        "backbone_params": sum(p.numel() for p in bb_decay + bb_nodecay),
        "head_params": sum(p.numel() for p in hd_decay + hd_nodecay),
        "decay_params": sum(p.numel() for p in bb_decay + hd_decay),
        "no_decay_params": sum(p.numel() for p in bb_nodecay + hd_nodecay),
        "total_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    return opt, sched, counts


def build_pref_pools(
    train_prefs: List[Dict[str, Any]],
    graphs_store: Dict[str, Dict[str, Any]],
    jlc_upsample: int = 2,
) -> Tuple[
    List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]],
    List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]],
    Dict[str, int],
]:
    """Build strict Codex pool & BTT tie pool with locked JLC within-CAD upsampling."""
    strict_pool: List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]] = []
    tie_pool: List[Tuple[Dict[str, Any], Dict[str, Any], float, int, float]] = []
    counts: collections.Counter = collections.Counter()

    for p in train_prefs:
        gw, gl = _resolve_pref_graphs(p, graphs_store)
        cad_w = str(p.get("cad_w") or gw.get("cad") or "kicad")
        cad_l = str(p.get("cad_l") or gl.get("cad") or "kicad")
        is_tie = bool(p.get("is_tie", False))
        w = float(p.get("weight", 1.0))
        margin = float(p.get("margin", 0.0))
        # Upsample within-CAD JLC pairs only (keeps cross-CAD strictly 50/50 balanced!)
        rep = jlc_upsample if (cad_w == "jlc" and cad_l == "jlc") else 1
        tag = "tie" if is_tie else ("cross" if cad_w != cad_l else "strict")
        for _ in range(rep):
            if is_tie:
                tie_pool.append((gw, gl, w, PAIR_TYPE_TIE, margin))
            else:
                strict_pool.append((gw, gl, w, PAIR_TYPE_STRICT, margin))
            counts[f"{tag}_{cad_w}_{cad_l}"] += 1

    counts["total_strict"] = len(strict_pool)
    counts["total_ties"] = len(tie_pool)
    return strict_pool, tie_pool, dict(sorted(counts.items()))


def _make_dry_run_subset(
    train_defects: List[Dict[str, Any]],
    val_defects: List[Dict[str, Any]],
    test_defects: List[Dict[str, Any]],
    prefs_pack: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Slice a balanced 3-CAD mini-corpus so CPU dry-run exercises every CAD, pair type & loss term."""
    tr_d: List[Dict[str, Any]] = []
    va_d: List[Dict[str, Any]] = []
    for c in CAD_NAMES:
        tr_d.extend([r for r in train_defects if r.get("cad") == c][:4])
        va_d.extend([r for r in val_defects if r.get("cad") == c][:5])
    te_d = test_defects[:5]

    def _slice_prefs(plist: List[Dict[str, Any]], per_bucket: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for c in CAD_NAMES:
            out.extend([p for p in plist if p.get("cad_w") == c and p.get("cad_l") == c and not p.get("is_tie")][:per_bucket])
            out.extend([p for p in plist if p.get("cad_w") == c and p.get("cad_l") == c and p.get("is_tie")][:per_bucket])
        out.extend([p for p in plist if p.get("cad_w") != p.get("cad_l")][: per_bucket * 2])
        return out

    mini_prefs = {
        "graphs": prefs_pack.get("graphs", {}),
        "train": _slice_prefs(prefs_pack.get("train", []), 6),
        "val": _slice_prefs(prefs_pack.get("val", []), 6),
        "test": _slice_prefs(prefs_pack.get("test", []), 4),
    }
    return tr_d, va_d, te_d, mini_prefs


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Draft-Judge v3.3 (SchCriticGNN) Dual-Track FT / Scratch.")
    ap.add_argument("--track", choices=["ft", "scratch"], required=True, help="Track A ('ft') or Track B ('scratch')")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--parent-ckpt", type=str, default=str(DEFAULT_PARENT_CKPT))
    ap.add_argument("--v3-src-parent", type=str, default=str(DEFAULT_V3_SRC_PARENT))
    ap.add_argument("--jlc-upsample", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=0, help="0 = track default (10 for ft, 45 for scratch)")
    ap.add_argument("--warmup-epochs", type=int, default=0, help="0 = track default (1 for ft, 3 for scratch)")
    ap.add_argument("--lr-bb", type=float, default=2e-5, help="Backbone LR for --track ft")
    ap.add_argument("--lr-heads", type=float, default=1e-4, help="Heads LR for --track ft")
    ap.add_argument("--lr-scratch", type=float, default=1e-3, help="Unified LR for --track scratch")
    ap.add_argument("--weight-decay", type=float, default=-1.0, help="<0 = track default (1e-4 ft, 2e-4 scratch)")
    ap.add_argument("--ema-decay", type=float, default=-1.0, help="<0 = track default (0.995 ft, 0.996 scratch)")
    ap.add_argument("--defects-per-epoch", type=int, default=6000, help="[P0-DJ4] Rotating 3-CAD defect pairs/epoch")
    ap.add_argument("--batch-def", type=int, default=14, help="[P0-DJ4] Defect pairs per stratified 26-pair batch")
    ap.add_argument("--batch-strict", type=int, default=8, help="[P0-DJ4] Strict Codex pairs per stratified batch")
    ap.add_argument("--batch-tie", type=int, default=4, help="[P0-DJ4] BTT tie pairs per stratified batch")
    ap.add_argument("--max-nodes", type=int, default=1200)
    ap.add_argument("--w-mmpo", type=float, default=0.65)
    ap.add_argument("--w-btt", type=float, default=0.30)
    ap.add_argument("--w-hsic", type=float, default=0.15)
    ap.add_argument("--w-score-l2", type=float, default=0.0006)
    ap.add_argument("--mmpo-gamma", type=float, default=1.6)
    ap.add_argument("--btt-theta", type=float, default=1.35)
    ap.add_argument("--early-stop-patience", type=int, default=8, help="Patience on --track scratch after min-ep")
    ap.add_argument("--early-stop-min-ep", type=int, default=20)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--dry-run-cpu", action="store_true", help="CPU-only end-to-end verification (never uses GPU)")
    args = ap.parse_args()

    dev = _resolve_device(args.device, args.dry_run_cpu)
    rng = seed_all(args.seed + (0 if args.track == "ft" else 101))

    epochs = args.epochs if args.epochs > 0 else (10 if args.track == "ft" else 45)
    warmup_epochs = args.warmup_epochs if args.warmup_epochs > 0 else (1 if args.track == "ft" else 3)
    weight_decay = args.weight_decay if args.weight_decay >= 0.0 else (1e-4 if args.track == "ft" else 2e-4)
    ema_decay = args.ema_decay if args.ema_decay >= 0.0 else (0.995 if args.track == "ft" else 0.996)
    eta_min_ratio = 0.10 if args.track == "ft" else 0.03
    defects_per_epoch = args.defects_per_epoch

    run_name = f"draft_judge_v33_{args.track}" + ("_dryrun" if args.dry_run_cpu else "")
    out_dir = Path(args.out_dir) if args.out_dir else (DEFAULT_OUT_ROOT / run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    v3_src_parent = Path(args.v3_src_parent)

    SchCriticGNN, silu_basic, CRITIC_DEFECT_MODES, CRITIC_NODE_FEAT_DIM, CRITIC_NUM_RELATIONS, NUM_CRITIC_DEFECTS = (
        _import_v3_src(v3_src_parent)
    )

    t0 = time.monotonic()
    print(
        f"========== Draft-Judge v3.3 ({run_name}) | device={dev} | jlc_upsample={args.jlc_upsample} "
        f"| epochs={epochs} | ema={ema_decay} (warmup={args.track=='scratch'}) "
        f"| strat={args.batch_def}d+{args.batch_strict}s+{args.batch_tie}t | dry_run={args.dry_run_cpu} ==========",
        flush=True,
    )

    # Load 3-CAD datasets
    train_defects = pickle.loads((data_dir / "critic_3cad_train.pkl").read_bytes())
    val_defects = pickle.loads((data_dir / "critic_3cad_val.pkl").read_bytes())
    test_defects = pickle.loads((data_dir / "critic_3cad_test.pkl").read_bytes())
    prefs_pack = pickle.loads((data_dir / "critic_prefs_3cad_v5.pkl").read_bytes())

    if args.dry_run_cpu:
        train_defects, val_defects, test_defects, prefs_pack = _make_dry_run_subset(
            train_defects, val_defects, test_defects, prefs_pack
        )
        epochs = 1
        warmup_epochs = 0
        defects_per_epoch = 28  # Exactly 2 stratified 14+8+4 batches!

    graphs_store = prefs_pack.get("graphs", {})
    rot_def_pool = RotatingDefectPool(train_defects, jlc_upsample=args.jlc_upsample, seed=args.seed)
    strict_pool, tie_pool, pref_counts = build_pref_pools(
        prefs_pack.get("train", []), graphs_store, jlc_upsample=args.jlc_upsample
    )
    print(
        f"[data] defect_pool={rot_def_pool.total_available_counts()} (defects/ep={defects_per_epoch}) "
        f"| strict_pool={len(strict_pool)} | tie_pool={len(tie_pool)} "
        f"| val_defects={len(val_defects)} | val_prefs={len(prefs_pack.get('val', []))} | test_kicad={len(test_defects)}",
        flush=True,
    )

    # Initialize Model (Track A: FT from sch_critic_v3_best.pt with ALL 4 GraphGPS layers unfrozen; Track B: random init)
    model = SchCriticGNN()
    parent_ckpt_info: Dict[str, Any] = {"mode": args.track}
    ck_meta: Dict[str, Any] = {}
    if args.track == "ft":
        p_ckpt = Path(args.parent_ckpt)
        ck = torch.load(p_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"], strict=True)
        ck_meta = {k: v for k, v in ck.items() if k != "model_state"}
        parent_ckpt_info.update(parent=p_ckpt.name, parent_sha256=sha256(p_ckpt))
    model.to(dev)

    # Estimate steps/epoch for step-wise linear warmup + cosine schedule
    est_steps_per_ep = max(1, int(math.ceil(defects_per_epoch / float(max(1, args.batch_def)))))
    # Account for node-budget half-splits (~1.3x) on real runs
    steps_per_ep = max(1, 2 if args.dry_run_cpu else int(round(est_steps_per_ep * 1.3)))
    total_steps = max(1, steps_per_ep * epochs)
    warmup_steps = warmup_epochs * steps_per_ep

    opt, sched, param_counts = build_optimizer_and_scheduler(
        model=model,
        track=args.track,
        lr_bb=args.lr_bb,
        lr_heads=args.lr_heads,
        lr_scratch=args.lr_scratch,
        weight_decay=weight_decay,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        eta_min_ratio=eta_min_ratio,
    )
    ema = ModelEMA(model, decay=ema_decay, use_warmup=(args.track == "scratch"))
    eval_model = SchCriticGNN().to(dev)
    pos_weight = torch.full((NUM_CRITIC_DEFECTS,), 4.0, dtype=torch.float32, device=dev)

    print(
        f"[model] trainable_params={param_counts['total_trainable_params']:,} "
        f"(backbone={param_counts['backbone_params']:,}, heads={param_counts['head_params']:,}, "
        f"decay={param_counts['decay_params']:,}, no_decay={param_counts['no_decay_params']:,})",
        flush=True,
    )

    # Baseline evaluation (before training)
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    base_val = evaluate_all_3cad(
        model, silu_basic, val_defects, prefs_pack.get("val", []), graphs_store,
        CRITIC_DEFECT_MODES, dev, btt_theta=args.btt_theta, run_cad_audit=True,
    )
    print(
        f"[BASELINE {run_name}] sel={base_val['selection_score']:.4f} "
        f"pair3={base_val['pair_acc_3cad']:.4f} auc3={base_val['def_auc_3cad']:.4f} "
        f"l2_3={base_val['same_l2_3cad_wacc']:.4f} tieErr={base_val['tie_abs_err_3cad']:.4f} "
        f"cadGap={base_val['cad_invariance_audit']['max_cad_mean_score_gap']:.4f} "
        f"probeAUC={base_val['cad_invariance_audit']['cad_linear_probe_macro_auc']:.4f}",
        flush=True,
    )

    pt_path = out_dir / f"{run_name}_best.pt"
    onnx_path = out_dir / "sch_critic_gnn_v3.onnx"

    report: Dict[str, Any] = {
        "name": run_name,
        "track": args.track,
        "dry_run_cpu": bool(args.dry_run_cpu),
        "p0_fixes_enabled": [
            "P0-DJ1_synth_text_bbox",
            "P0-DJ2_aesthetic_hygiene_gate",
            "P0-DJ3_hsic_4dim_no_nwire",
            "P0-DJ4_rotating_6k_defects_stratified_14_8_4",
            "P0-X1_ema_warmup_zero_wd_norm_bias_raw_vs_ema_try_finally",
        ],
        "device": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu",
        "seed": int(args.seed),
        "jlc_upsample": int(args.jlc_upsample),
        "hyperparams": {
            "epochs": epochs,
            "warmup_epochs": warmup_epochs,
            "lr_bb": args.lr_bb if args.track == "ft" else args.lr_scratch,
            "lr_heads": args.lr_heads if args.track == "ft" else args.lr_scratch,
            "weight_decay": weight_decay,
            "zero_wd_on_norm_bias_edge_bias": True,
            "ema_decay": ema_decay,
            "ema_warmup": bool(args.track == "scratch"),
            "defects_per_epoch": defects_per_epoch,
            "batch_strata": {"defect": args.batch_def, "strict": args.batch_strict, "tie": args.batch_tie},
            "max_nodes": args.max_nodes,
            "w_mmpo": args.w_mmpo,
            "w_btt": args.w_btt,
            "w_hsic": args.w_hsic,
            "w_score_l2": args.w_score_l2,
            "mmpo_gamma": args.mmpo_gamma,
            "btt_theta": args.btt_theta,
            "hsic_covariates": ["cad_onehot(3)", "zscore(log N_comp)"],
        },
        "parent_info": parent_ckpt_info,
        "param_counts": param_counts,
        "defect_pool_counts": rot_def_pool.total_available_counts(),
        "pref_pool_counts": pref_counts,
        "baseline_val": base_val,
        "grad_audit_step1": {},
        "history": [],
    }

    best_score = -float("inf")
    best_epoch = 0
    best_source = "ema"
    best_val: Dict[str, Any] = {}
    grad_audited = False
    no_improve_epochs = 0

    try:
        for ep in range(1, epochs + 1):
            t_ep = time.monotonic()
            model.train()
            ep_defects = rot_def_pool.sample_epoch(defects_per_epoch)
            chunks = build_stratified_epoch_chunks(
                defect_rows=ep_defects,
                strict_rows=strict_pool,
                tie_rows=tie_pool,
                rng=rng,
                n_def=args.batch_def,
                n_strict=args.batch_strict,
                n_tie=args.batch_tie,
                max_nodes=args.max_nodes,
            )
            if args.dry_run_cpu:
                chunks = chunks[:2]

            loss_acc: Dict[str, List[float]] = collections.defaultdict(list)
            for step_i, chunk in enumerate(chunks, 1):
                batch = pack_v33_pairs(
                    chunk, dev, feat_dim=CRITIC_NODE_FEAT_DIM, num_rels=CRITIC_NUM_RELATIONS, num_defects=NUM_CRITIC_DEFECTS
                )
                scores, def_logits, h_pool = forward_batch_graphs_with_pool(
                    model, silu_basic, batch["node_feats"], batch["adj"], batch["attn_mask"], batch["graph_slices"]
                )
                loss, parts = compute_draft_judge_v33_loss(
                    scores=scores,
                    def_logits=def_logits,
                    h_pool=h_pool,
                    batch=batch,
                    pos_weight=pos_weight,
                    w_mmpo=args.w_mmpo,
                    w_btt=args.w_btt,
                    w_hsic=args.w_hsic,
                    w_score_l2=args.w_score_l2,
                    mmpo_gamma=args.mmpo_gamma,
                    btt_theta=args.btt_theta,
                )
                for k, v in parts.items():
                    assert math.isfinite(v), f"Non-finite loss component {k}={v} at ep={ep} step={step_i}"
                    loss_acc[k].append(v)

                opt.zero_grad(set_to_none=True)
                loss.backward()

                if not grad_audited:
                    ga = audit_backbone_and_head_grads(model)
                    report["grad_audit_step1"] = ga
                    for lk in ("layers.0", "layers.1", "layers.2", "layers.3"):
                        assert ga[lk] > 0.0 and math.isfinite(ga[lk]), (
                            f"GraphGPS backbone layer {lk} has zero/non-finite grad in track={args.track}: {ga}"
                        )
                    print(f"[grad_audit ep=1 step=1] {json.dumps(ga)}", flush=True)
                    grad_audited = True

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
                opt.step()
                sched.step()
                ema.update(model)

            # [P0-X1] Evaluate BOTH raw AND EMA models, pick the strictly better one!
            raw_val = evaluate_all_3cad(
                model, silu_basic, val_defects, prefs_pack.get("val", []), graphs_store,
                CRITIC_DEFECT_MODES, dev, btt_theta=args.btt_theta, run_cad_audit=True,
            )
            ema.copy_to(eval_model)
            ema_val = evaluate_all_3cad(
                eval_model, silu_basic, val_defects, prefs_pack.get("val", []), graphs_store,
                CRITIC_DEFECT_MODES, dev, btt_theta=args.btt_theta, run_cad_audit=True,
            )

            if float(ema_val["selection_score"]) >= float(raw_val["selection_score"]):
                ep_src = "ema"
                val_m = ema_val
                cand_state = ema.state_dict_cpu(model)
            else:
                ep_src = "raw"
                val_m = raw_val
                cand_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            mean_losses = {k: round(float(np.mean(vs)), 5) for k, vs in loss_acc.items()}
            sc = float(val_m["selection_score"])
            ep_row = {
                "epoch": ep,
                "steps": len(chunks),
                "elapsed_s": round(time.monotonic() - t_ep, 2),
                "lrs": [round(float(pg["lr"]), 8) for pg in opt.param_groups],
                "ema_eff_decay": round(float(ema.last_effective_decay), 5),
                "losses": mean_losses,
                "raw_sel_score": float(raw_val["selection_score"]),
                "ema_sel_score": float(ema_val["selection_score"]),
                "chosen_source": ep_src,
                "val_summary": {
                    "selection_score": val_m["selection_score"],
                    "pair_acc_3cad": val_m["pair_acc_3cad"],
                    "def_auc_3cad": val_m["def_auc_3cad"],
                    "same_l2_3cad_wacc": val_m["same_l2_3cad_wacc"],
                    "tie_abs_err_3cad": val_m["tie_abs_err_3cad"],
                    "cad_gap": val_m["cad_invariance_audit"]["max_cad_mean_score_gap"],
                    "val_hsic": val_m["cad_invariance_audit"]["val_hsic_pool_vs_cov"],
                    "probe_auc": val_m["cad_invariance_audit"]["cad_linear_probe_macro_auc"],
                },
            }
            report["history"].append(ep_row)
            print(
                f"ep={ep:02d}/{epochs:02d} ({ep_row['elapsed_s']:.1f}s, {len(chunks)}st) "
                f"L={mean_losses['total']:.4f} [def={mean_losses['def_pair']:.4f} mmpo={mean_losses['mmpo_am']:.4f} "
                f"btt={mean_losses['btt_tie']:.4f} hsic={mean_losses['hsic']:.5f}] | "
                f"sel({ep_src})={sc:.4f} (raw={raw_val['selection_score']:.4f} ema={ema_val['selection_score']:.4f}) "
                f"pair3={val_m['pair_acc_3cad']:.4f} auc3={val_m['def_auc_3cad']:.4f} "
                f"l2_3={val_m['same_l2_3cad_wacc']:.4f} tieErr={val_m['tie_abs_err_3cad']:.4f} "
                f"gap={val_m['cad_invariance_audit']['max_cad_mean_score_gap']:.4f} "
                f"probe={val_m['cad_invariance_audit']['cad_linear_probe_macro_auc']:.4f}",
                flush=True,
            )

            if sc > best_score:
                best_score = sc
                best_epoch = ep
                best_source = ep_src
                best_val = val_m
                no_improve_epochs = 0
                ck_save = dict(ck_meta)
                ck_save["model_state"] = cand_state
                ck_save["raw_model_state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                ck_save["ema_model_state"] = ema.state_dict_cpu(model)
                ck_save["version"] = run_name
                ck_save["track"] = args.track
                ck_save["epoch"] = ep
                ck_save["best_source"] = ep_src
                ck_save["val_metrics"] = val_m
                tmp_pt = pt_path.with_suffix(".pt.tmp")
                torch.save(ck_save, tmp_pt)
                os.replace(tmp_pt, pt_path)
            else:
                no_improve_epochs += 1

            report["best_epoch"] = best_epoch
            report["best_source"] = best_source
            report["best_score"] = best_score
            report["best_val"] = best_val
            dump_json(out_dir / "metrics.json", report)

            # [P1-DJ5] Early stopping on Track B Scratch
            if (
                args.track == "scratch"
                and not args.dry_run_cpu
                and ep >= args.early_stop_min_ep
                and no_improve_epochs >= args.early_stop_patience
            ):
                print(
                    f"[early_stop] No improvement for {no_improve_epochs} epochs after ep={args.early_stop_min_ep}; "
                    f"stopping at ep={ep} (best_ep={best_epoch}, best_sel={best_score:.4f})",
                    flush=True,
                )
                break
    finally:
        # [P0-X1] Always finalize locked KiCad test evaluation & exact 19-op ONNX export if best checkpoint exists!
        if pt_path.is_file():
            eval_model.load_state_dict(base_state, strict=True)
            eval_model.to(dev)
            base_test = evaluate_defect_records(eval_model, silu_basic, test_defects, CRITIC_DEFECT_MODES, dev)
            if prefs_pack.get("test"):
                base_test["pref_test"] = evaluate_pref_subset(
                    eval_model, silu_basic, prefs_pack["test"], graphs_store, dev, btt_theta=args.btt_theta
                )
            report["baseline_kicad_test"] = base_test

            best_ck = torch.load(pt_path, map_location="cpu", weights_only=False)
            eval_model.load_state_dict(best_ck["model_state"], strict=True)
            eval_model.to(dev)
            cand_test = evaluate_defect_records(eval_model, silu_basic, test_defects, CRITIC_DEFECT_MODES, dev)
            if prefs_pack.get("test"):
                cand_test["pref_test"] = evaluate_pref_subset(
                    eval_model, silu_basic, prefs_pack["test"], graphs_store, dev, btt_theta=args.btt_theta
                )
            report["candidate_kicad_test"] = cand_test

            export_info = export_and_verify_critic_onnx_strict(
                eval_model,
                silu_basic,
                val_defects,
                onnx_path,
                feat_dim=CRITIC_NODE_FEAT_DIM,
                num_rels=CRITIC_NUM_RELATIONS,
                max_parity_sheets=9 if args.dry_run_cpu else 30,
            )
            report["export"] = export_info
            report["pt_path"] = str(pt_path)
            report["pt_sha256"] = sha256(pt_path)
            report["elapsed_s"] = round(time.monotonic() - t0, 2)
            dump_json(out_dir / "metrics.json", report)

            print(
                f"DRAFT_JUDGE_V33_DONE [{run_name}] in {report['elapsed_s']}s | "
                f"best_ep={best_epoch}({best_source}) sel={best_score:.4f} | "
                f"kicad_test pair={cand_test['pairwise_acc']:.4f} auc={cand_test['defect_macro_auc']:.4f} | "
                f"onnx ops={export_info['num_ops']} opset={export_info['opset']} "
                f"s_vs_b={export_info['single_vs_batched_max_diff']:.2e} max_diff={export_info['max_diff_pt_vs_ort']:.3e}",
                flush=True,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
