# -*- coding: utf-8 -*-
r"""Dual-Track Training & ONNX Export Driver for Module 6: Sense (`sense_v25_3cad` — `SubcircuitGPSv2`).

Patched with all "朝花夕拾" P0 Historical Pitfall Audit fixes (`SCRATCH_AUDIT_SENSE_DRAFT.md`):
  - [P0-S1] Fixes the sign-inverted `CB-AsymFocal` bug:
      * Replaces saturated `beta_cb=0.9995` with proven inverse-power class weights:
        `w_c = clip((total / (10 * n_c)) ** 0.42, 0.65, 4.2)` with hard startup assertions
        `w[diff_pair_leg] >= 2.2`, `w[rc_lc_filter_feed] >= 1.5`, `w[pull_bias_series] <= 0.80`.
      * Restores UNIFORM `gamma = 1.25` across all 10 classes (`label_smoothing = 0.04`).
      * Preserves hard-negative margin guard `0.14 * ReLU(logit[3] - logit[y_true] + 0.6)` on classes `8, 9`.
      * Restricts `+1x` rare-role subgraph replay STRICTLY to `diff_pair_leg` (class 3) subgraphs (~4-10%
        inflation, zero AD26 40% bloat!).
  - [P0-S2] `graph_embedding[64]` Template Index (`PGIX`) compatibility:
      * Track A (`--track ft`): frozen-parent embedding cosine anchor loss
        `0.15 * (1 - cos(emb, emb_parent_frozen)).mean()` so `template_index_v2.bin` stays compatible!
      * Track B (`--track scratch`): logs `requires_template_index_rebuild: true` in `metrics.json` and
        supports `--export-embeddings-for-index <path.npz>` to dump train+val embeddings for atomic `PGIX` rebuild.
  - [P0-X1] Track B Scratch & Track A FT hygiene:
      * `ModelEMA` step warmup `d = min(decay, (1 + step) / (10 + step))` on Scratch (off on FT).
      * Restores `edge_drop_p = 0.12` on Scratch (`0.06` on FT) in `collate_block_diagonal_v2`.
      * Restores proven Scratch 3-tier WD (`0.0` norm/bias/`edge_bias`; `4.0e-3` body; `1.2e-2` `own_fc`+`prior_fc`)
        and `dropout = 0.22` (`1,644,081` params, exact 20-op Opset-17 `subcircuit_gnn.onnx`).
      * Track A FT includes ALL 4 heads (`role_`, `own_`, `graph_`, `prior_`) in `head_params` (`0.0` WD on
        norm/bias/`edge_bias`, `1e-4` on linear weights).
      * Raises `sch_dropout_p = 0.58` and weights val selection `0.65 * pure_pcb + 0.35 * paired` across
        `k_val (0.45) + ad_val (0.30) + jlc_val (0.25)` to strictly protect Pure-PCB accuracy.
      * Early stopping on Scratch (`patience=6` after ep 16), `--device` GPU assertion, single-vs-batched parity
        `< 1e-5`, strict PT/ORT parity `< 1e-4`, and immediate atomic best-peak `.pt`/`.onnx` save with `try/finally`.

Safety:
  - Local GPU is HARD-BLOCKED: real CUDA training requires Linux `/content` Colab VM.
  - `--dry-run-cpu` forces `CUDA_VISIBLE_DEVICES=-1` and runs full CPU end-to-end verification.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import os
import pickle
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

SEED = 261221
PROD_SENSE_PARAMS = 1_644_081

# Exact 20-op Opset-17 production ONNX contract for `packages/agent-assets/models/pcb-gnn/subcircuit_gnn.onnx`
EXPECTED_INPUTS = [
    ("node_feats", ["num_nodes", 32], 1),
    ("adj", [4, "num_nodes", "num_nodes"], 1),
    ("pair_indices", ["num_pairs", 3], 7),
    ("pair_feats", ["num_pairs", 20], 1),
]
EXPECTED_OUTPUTS = [
    ("role_logits", ["num_nodes", 10], 1),
    ("ownership_logits", ["num_pairs"], 1),
    ("graph_embedding", [64], 1),
    ("placement_prior", ["num_nodes", 6], 1),
]
EXPECTED_SENSE_OPS: Set[str] = {
    "Add", "Concat", "Constant", "Div", "Gather", "Gemm", "Identity",
    "MatMul", "Mul", "ReduceMean", "ReduceSum", "Reshape", "Shape",
    "Sigmoid", "Softmax", "Sqrt", "Squeeze", "Sub", "Transpose", "Unsqueeze",
}
PURE_RUST_SAFE_OPS: Set[str] = {
    "MatMul", "Gemm", "Add", "Sub", "Mul", "Div", "Sqrt", "Pow",
    "Sigmoid", "Relu", "Tanh", "Softmax",
    "ReduceMean", "ReduceSum", "Concat", "Gather", "Slice",
    "Squeeze", "Unsqueeze", "Reshape", "Transpose", "Shape",
    "Constant", "Cast", "Clip", "Where", "Identity",
}

DIFF_PAIR_LEG_IDX = 3
RC_LC_FILTER_IDX = 2
DIFF_BRIDGE_CAP_IDX = 4
XTAL_LOAD_CAP_IDX = 5
PULL_BIAS_SERIES_IDX = 8
OTHER_ROLE_IDX = 9
LOGGED_RARE_INDICES: Tuple[int, ...] = (RC_LC_FILTER_IDX, DIFF_PAIR_LEG_IDX, DIFF_BRIDGE_CAP_IDX)

THIS_DIR = Path(__file__).resolve().parent
_OXME_CAND = THIS_DIR.parents[2] if len(THIS_DIR.parents) > 2 else Path.cwd()
if (_OXME_CAND / "paths.py").is_file() and str(_OXME_CAND) not in sys.path:
    sys.path.insert(0, str(_OXME_CAND))
try:
    import paths as _P  # type: ignore
    DEFAULT_LOCAL_BASE = _P.OXME_ROOT
    DEFAULT_LOCAL_RAG_DIR = _P.DS_RAG_V3_OUT_DIR
    _OXME_CORE_SENSE = _P.CORE_SENSE_DIR
except Exception:
    DEFAULT_LOCAL_BASE = Path.cwd()
    DEFAULT_LOCAL_RAG_DIR = Path.cwd() / "data"
    _OXME_CORE_SENSE = Path.cwd() / "pcb-gnn-lab"


def _resolve_device(device_arg: str, dry_run: bool) -> torch.device:
    if dry_run or device_arg == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        return torch.device("cpu")
    if device_arg == "cuda":
        assert torch.cuda.is_available(), "Requested --device cuda, but torch.cuda.is_available() is False!"
    if not (Path("/content").is_dir() and sys.platform == "linux" and torch.cuda.is_available()):
        raise RuntimeError(
            "CUDA training is strictly restricted to Colab VM (/content + Linux CUDA). "
            "Local GPU runs are HARD-BLOCKED! Pass --dry-run-cpu for local CPU verification."
        )
    return torch.device("cuda")


def seed_all(seed: int = SEED) -> np.random.Generator:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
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


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _norm_repo(r: Any) -> str:
    return str(r or "").strip().lower().rstrip("/").removesuffix(".git")


def _norm_bid(b: Any) -> str:
    return str(b or "").strip().lower()


def iter_batches(items: List[Any], bs: int, rng: np.random.Generator) -> List[List[Any]]:
    idx = rng.permutation(len(items))
    return [[items[int(j)] for j in idx[i : i + bs]] for i in range(0, len(items), bs)]


class ModelEMA:
    """Proven ModelEMA pattern with step warmup decay on Track B Scratch."""

    def __init__(self, model: nn.Module, decay: float = 0.996, warmup: bool = False) -> None:
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.num_updates = 0
        self.last_effective_decay = float(decay)
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        self.num_updates += 1
        d = self.decay
        if self.warmup:
            d = min(d, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        self.last_effective_decay = d
        for sp, mp in zip(self.shadow.parameters(), model.parameters()):
            sp.data.mul_(d).add_(mp.data.to(sp.device), alpha=1.0 - d)
        for sb, mb in zip(self.shadow.buffers(), model.buffers()):
            sb.copy_(mb.to(sb.device))
        return d

    def cpu_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.state_dict().items()}


def build_sense_optimizer(
    model: nn.Module,
    is_scratch: bool,
    lr_backbone: float,
    lr_heads: float,
    ft_weight_decay: float = 1e-4,
    scratch_body_wd: float = 4.0e-3,
    scratch_head_wd: float = 1.2e-2,
) -> Tuple[torch.optim.AdamW, List[nn.Parameter], Dict[str, Any]]:
    """[P0-X1] Proper AdamW grouping:
      - Scratch: 3-tier WD (0.0 norm/bias/edge_bias; 4e-3 body; 1.2e-2 own_fc+prior_fc).
      - FT: Differential LR with ALL 4 heads (role_, own_, graph_, prior_) in head_params & 0.0 WD on norm/bias/edge_bias.
    """
    def _is_no_decay(name: str, p: torch.Tensor) -> bool:
        return p.ndim < 2 or "bias" in name or "norm" in name or "edge_bias" in name

    all_params: List[nn.Parameter] = []
    if is_scratch:
        no_decay_p: List[nn.Parameter] = []
        head_decay_p: List[nn.Parameter] = []
        body_decay_p: List[nn.Parameter] = []
        for pname, p in model.named_parameters():
            p.requires_grad_(True)
            all_params.append(p)
            if _is_no_decay(pname, p):
                no_decay_p.append(p)
            elif pname.startswith("own_fc") or pname.startswith("prior_fc"):
                head_decay_p.append(p)
            else:
                body_decay_p.append(p)
        groups = [
            {"params": no_decay_p, "lr": lr_backbone, "weight_decay": 0.0, "base_lr": lr_backbone, "group": "no_decay"},
            {"params": head_decay_p, "lr": lr_heads, "weight_decay": scratch_head_wd, "base_lr": lr_heads, "group": "own_prior_decay"},
            {"params": body_decay_p, "lr": lr_backbone, "weight_decay": scratch_body_wd, "base_lr": lr_backbone, "group": "body_decay"},
        ]
        stats = {
            "mode": "scratch_3tier",
            "no_decay": len(no_decay_p),
            "own_prior_decay": len(head_decay_p),
            "body_decay": len(body_decay_p),
            "wd_body": scratch_body_wd,
            "wd_own_prior": scratch_head_wd,
        }
    else:
        bb_decay: List[nn.Parameter] = []
        bb_no_decay: List[nn.Parameter] = []
        hd_decay: List[nn.Parameter] = []
        hd_no_decay: List[nn.Parameter] = []
        head_names: List[str] = []
        for pname, p in model.named_parameters():
            p.requires_grad_(True)
            all_params.append(p)
            is_head = pname.startswith(("role_", "own_", "graph_", "prior_"))
            no_dec = _is_no_decay(pname, p)
            if is_head:
                head_names.append(pname)
                (hd_no_decay if no_dec else hd_decay).append(p)
            else:
                (bb_no_decay if no_dec else bb_decay).append(p)
        # Assert ALL 4 heads are represented in head_params
        for prefix in ("role_", "own_", "graph_", "prior_"):
            assert any(h.startswith(prefix) for h in head_names), f"Missing head prefix {prefix} in FT head_params!"
        groups = [
            {"params": bb_decay, "lr": lr_backbone, "weight_decay": ft_weight_decay, "base_lr": lr_backbone, "group": "bb_decay"},
            {"params": bb_no_decay, "lr": lr_backbone, "weight_decay": 0.0, "base_lr": lr_backbone, "group": "bb_no_decay"},
            {"params": hd_decay, "lr": lr_heads, "weight_decay": ft_weight_decay, "base_lr": lr_heads, "group": "hd_decay"},
            {"params": hd_no_decay, "lr": lr_heads, "weight_decay": 0.0, "base_lr": lr_heads, "group": "hd_no_decay"},
        ]
        stats = {
            "mode": "ft_diff_4head",
            "bb_decay": len(bb_decay),
            "bb_no_decay": len(bb_no_decay),
            "hd_decay": len(hd_decay),
            "hd_no_decay": len(hd_no_decay),
            "wd_lin": ft_weight_decay,
        }

    groups = [g for g in groups if len(g["params"]) > 0]
    opt = torch.optim.AdamW(groups)
    return opt, all_params, stats


def load_pcb_flawed_boards(
    rag_manifest: Optional[Path],
    visual_audit_path: Optional[Path],
) -> Tuple[Set[str], Dict[str, Any]]:
    """Collect board_ids tagged `pcb_tier == 'flawed'` from RAG manifest / Codex visual audit."""
    flawed: Set[str] = set()
    sources: List[str] = []

    def _ingest_rec(rec: Dict[str, Any]) -> None:
        src = rec.get("source") or {}
        bid = _norm_bid(src.get("board_id") or rec.get("board_id"))
        if not bid:
            return
        if str(rec.get("pcb_tier") or "").strip().lower() == "flawed":
            flawed.add(bid)

    if visual_audit_path is not None and visual_audit_path.is_file():
        sources.append(str(visual_audit_path))
        obj = json.loads(visual_audit_path.read_text(encoding="utf-8"))
        fb = obj.get("flawed_boards")
        if isinstance(fb, dict):
            for b, info in fb.items():
                nb = _norm_bid(b)
                if not nb:
                    continue
                if isinstance(info, dict):
                    tiers = [str(t).strip().lower() for t in (info.get("tiers") or [])]
                    pt = str(info.get("pcb_tier") or "").strip().lower()
                    if pt == "flawed" or "flawed" in tiers:
                        flawed.add(nb)
        elif isinstance(fb, list):
            flawed.update(_norm_bid(x) for x in fb if _norm_bid(x))

    if rag_manifest is not None and rag_manifest.exists():
        sources.append(str(rag_manifest))
        if rag_manifest.is_dir():
            for jf in sorted(rag_manifest.glob("*.jsonl")):
                with jf.open("r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                            if isinstance(rec, dict):
                                _ingest_rec(rec)
                        except Exception:
                            continue
        elif rag_manifest.suffix.lower() == ".jsonl":
            with rag_manifest.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        if isinstance(rec, dict):
                            _ingest_rec(rec)
                    except Exception:
                        continue
        else:
            obj = json.loads(rag_manifest.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                for rec in obj:
                    if isinstance(rec, dict):
                        _ingest_rec(rec)
            elif isinstance(obj, dict):
                for key in ("records", "boards", "items"):
                    if isinstance(obj.get(key), list):
                        for rec in obj[key]:
                            if isinstance(rec, dict):
                                _ingest_rec(rec)
                for key in ("pcb_flawed_boards", "flawed_boards"):
                    fb = obj.get(key)
                    if isinstance(fb, list):
                        flawed.update(_norm_bid(x) for x in fb if _norm_bid(x))
                    elif isinstance(fb, dict):
                        for b, info in fb.items():
                            nb = _norm_bid(b)
                            if not nb:
                                continue
                            if isinstance(info, dict):
                                tiers = [str(t).strip().lower() for t in (info.get("tiers") or [])]
                                pt = str(info.get("pcb_tier") or "").strip().lower()
                                if pt == "flawed" or "flawed" in tiers:
                                    flawed.add(nb)

    return flawed, {"sources": sources, "n_pcb_flawed_boards": len(flawed)}


def _is_sg_pcb_flawed(sg: Dict[str, Any], flawed_bids: Set[str]) -> bool:
    bid = _norm_bid(sg.get("board_id"))
    if bid and bid in flawed_bids:
        return True
    return str(sg.get("pcb_tier") or "").strip().lower() == "flawed"


def subgraph_has_diff_pair_leg(sg: Dict[str, Any]) -> bool:
    """[P0-S1/S3] Strictly check for `diff_pair_leg` (class 3) labeled nodes."""
    lbls = sg["role_labels"][sg["node_mask"]]
    return len(lbls) > 0 and bool(np.any(lbls == DIFF_PAIR_LEG_IDX))


def compute_inv_power_class_weights(
    train_sgs: List[Dict[str, Any]],
    num_roles: int,
    device: torch.device,
    power: float = 0.42,
    w_min: float = 0.65,
    w_max: float = 4.2,
) -> Tuple[torch.Tensor, np.ndarray]:
    """[P0-S1] Proven inverse-power class weights:
        w_c = clip((total / (10 * n_c)) ** 0.42, 0.65, 4.2)
    Hard-asserts w[diff_pair_leg] >= 2.2, w[rc_lc_filter_feed] >= 1.5, w[pull_bias_series] <= 0.80.
    """
    counts = np.zeros(num_roles, dtype=np.float64)
    for sg in train_sgs:
        lbls = sg["role_labels"][sg["node_mask"]]
        for r in lbls:
            ri = int(r)
            if 0 <= ri < num_roles:
                counts[ri] += 1.0
    total = float(counts.sum())
    weights = np.ones(num_roles, dtype=np.float32)
    for c in range(num_roles):
        if counts[c] > 0:
            w = (total / (float(num_roles) * counts[c])) ** power
            weights[c] = float(np.clip(w, w_min, w_max))

    assert weights[DIFF_PAIR_LEG_IDX] >= 2.2, (
        f"[P0-S1] w[diff_pair_leg]={weights[DIFF_PAIR_LEG_IDX]:.3f} < 2.2! counts={counts.tolist()}"
    )
    assert weights[RC_LC_FILTER_IDX] >= 1.5, (
        f"[P0-S1] w[rc_lc_filter_feed]={weights[RC_LC_FILTER_IDX]:.3f} < 1.5! counts={counts.tolist()}"
    )
    assert weights[PULL_BIAS_SERIES_IDX] <= 0.80, (
        f"[P0-S1] w[pull_bias_series]={weights[PULL_BIAS_SERIES_IDX]:.3f} > 0.80! counts={counts.tolist()}"
    )
    return torch.from_numpy(weights).to(device), counts


def compute_uniform_focal_role_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor,
    gamma: float = 1.25,
    label_smoothing: float = 0.04,
) -> torch.Tensor:
    """[P0-S1] Uniform gamma=1.25 weighted focal cross-entropy (no rare-class gamma penalty!)."""
    ce_smooth = F.cross_entropy(logits, targets, reduction="none", label_smoothing=label_smoothing)
    ce_raw = F.cross_entropy(logits, targets, reduction="none")
    pt = torch.exp(-ce_raw).clamp(1e-7, 1.0 - 1e-7)
    w_i = class_weights[targets]
    return (w_i * ((1.0 - pt) ** float(gamma)) * ce_smooth).mean()


def compute_gt_multitask_loss_v25(
    role_logits: torch.Tensor,
    own_logits: torch.Tensor,
    graph_embs: torch.Tensor,
    prior_out: torch.Tensor,
    batch: Dict[str, Any],
    class_weights: torch.Tensor,
    masked_smoothed_ce_fn: Any,
    focal_gamma: float = 1.25,
    label_smoothing: float = 0.04,
    parent_embs: Optional[torch.Tensor] = None,
    emb_anchor_weight: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Sense v2.5 multitask loss: inverse-power uniform focal (gamma=1.25) + hard-neg guard + FT emb anchor."""
    mask = batch["node_mask"]
    r_logits_m = role_logits[mask].float()
    r_targets_m = batch["role_labels"][mask]

    loss_role = compute_uniform_focal_role_loss(
        r_logits_m,
        r_targets_m,
        class_weights=class_weights.float(),
        gamma=focal_gamma,
        label_smoothing=label_smoothing,
    )

    # Strictly preserved hard-negative margin guard against pull_bias_series(8)/other(9) -> diff_pair_leg(3) FPs
    hn_mask = (r_targets_m == PULL_BIAS_SERIES_IDX) | (r_targets_m == OTHER_ROLE_IDX)
    hn_guard_val = 0.0
    if hn_mask.any():
        hn_logits = r_logits_m[hn_mask]
        hn_true = hn_logits.gather(1, r_targets_m[hn_mask].unsqueeze(1)).squeeze(1)
        hn_diff = hn_logits[:, DIFF_PAIR_LEG_IDX]
        hn_term = 0.14 * F.relu(hn_diff - hn_true + 0.6).mean()
        loss_role = loss_role + hn_term
        hn_guard_val = float(hn_term.item())

    # Calibrated ownership loss: Pos/Neg balanced BCE + Pairwise Smooth-AUC + Pin/IC ranking
    own_f = own_logits.float()
    ov = batch["own_valid"]
    if ov.any():
        o_logits = own_f[ov]
        o_lbl = batch["own_labels"][ov].float()
        o_sh_w = torch.where(batch["own_shared"][ov], 2.0, 1.0)
        bce_raw = F.binary_cross_entropy_with_logits(o_logits, o_lbl, reduction="none")
        pos_m = o_lbl > 0.5
        neg_m = ~pos_m
        loss_pos = (
            (bce_raw[pos_m] * o_sh_w[pos_m]).sum() / o_sh_w[pos_m].sum().clamp_min(1.0)
            if pos_m.any()
            else o_logits.new_tensor(0.0)
        )
        loss_neg = (
            (bce_raw[neg_m] * o_sh_w[neg_m]).sum() / o_sh_w[neg_m].sum().clamp_min(1.0)
            if neg_m.any()
            else o_logits.new_tensor(0.0)
        )
        loss_bce = 0.5 * loss_pos + 0.5 * loss_neg
        if pos_m.any() and neg_m.any():
            pos_s = o_logits[pos_m]
            neg_s = o_logits[neg_m]
            k_p = min(256, int(pos_s.numel()))
            k_n = min(512, int(neg_s.numel()))
            if k_p < int(pos_s.numel()):
                pos_s = pos_s[torch.randperm(pos_s.numel(), device=o_logits.device)[:k_p]]
            if k_n < int(neg_s.numel()):
                neg_s = neg_s[torch.randperm(neg_s.numel(), device=o_logits.device)[:k_n]]
            loss_auc = F.softplus(neg_s.unsqueeze(0) - pos_s.unsqueeze(1)).mean()
        else:
            loss_auc = o_logits.new_tensor(0.0)
    else:
        loss_bce = r_logits_m.new_tensor(0.0)
        loss_auc = r_logits_m.new_tensor(0.0)

    if batch["pin_pack"] is not None:
        p_idx, p_mask, p_tgt, p_w = batch["pin_pack"]
        p_scores = own_f[p_idx].masked_fill(~p_mask, -1e4)
        loss_pin_rank = masked_smoothed_ce_fn(p_scores, p_mask, p_tgt, p_w, eps=0.05)
    else:
        loss_pin_rank = r_logits_m.new_tensor(0.0)

    if batch["ic_pack"] is not None:
        ic_idx, ic_pmask, ic_cmask, ic_tgt, ic_w = batch["ic_pack"]
        ic_pin_scores = own_f[ic_idx].masked_fill(~ic_pmask, -1e4)
        ic_scores = torch.logsumexp(ic_pin_scores * 2.0, dim=-1) * 0.5
        ic_scores = ic_scores.masked_fill(~ic_cmask, -1e4)
        loss_ic_rank = masked_smoothed_ce_fn(ic_scores, ic_cmask, ic_tgt, ic_w, eps=0.05)
    else:
        loss_ic_rank = r_logits_m.new_tensor(0.0)

    loss_own = 0.85 * loss_bce + 0.85 * loss_auc + 0.70 * loss_pin_rank + 1.30 * loss_ic_rank

    # Graph embedding alignment + [P0-S2] frozen-parent cosine anchor (Track A FT)
    emb_f = graph_embs.float()
    if emb_f.shape[0] >= 4:
        h_norm = F.normalize(batch["graph_hists"].float() + 1e-6, dim=-1)
        sim_pred = torch.matmul(emb_f, emb_f.t())
        sim_tgt = torch.matmul(h_norm, h_norm.t())
        loss_emb = F.mse_loss(sim_pred, sim_tgt)
    else:
        loss_emb = r_logits_m.new_tensor(0.0)

    if parent_embs is not None and emb_anchor_weight > 0.0 and emb_f.shape[0] > 0:
        cos_sim = F.cosine_similarity(emb_f, parent_embs.float().detach(), dim=-1)
        loss_emb_anchor = (1.0 - cos_sim).mean()
    else:
        loss_emb_anchor = r_logits_m.new_tensor(0.0)

    # Head 4 Placement Prior loss
    pr_f = prior_out.float()
    pv = batch["prior_valid"]
    if pv.any():
        tgt_dist = batch["prior_dist_mm"][pv].float()
        tgt_log_dist = torch.log1p(tgt_dist)
        loss_dist_log = F.smooth_l1_loss(pr_f[pv, 0], tgt_log_dist, beta=0.15)
        pred_dist_mm = torch.expm1(pr_f[pv, 0].clamp(-1.0, 4.0))
        loss_dist_mm = F.smooth_l1_loss(pred_dist_mm, tgt_dist, beta=1.0)
        loss_dist = loss_dist_log + 0.12 * loss_dist_mm
        loss_layer = F.binary_cross_entropy_with_logits(pr_f[pv, 5], batch["prior_same_layer"][pv].float())

        ov_m = pv & (batch["prior_orient"] >= 0)
        if ov_m.any():
            loss_orient = F.cross_entropy(pr_f[ov_m, 1:4], batch["prior_orient"][ov_m], label_smoothing=0.08)
        else:
            loss_orient = r_logits_m.new_tensor(0.0)

        cv_m = pv & (batch["prior_chain_rank"] >= 0.0)
        if cv_m.any():
            loss_chain = F.binary_cross_entropy_with_logits(pr_f[cv_m, 4], batch["prior_chain_rank"][cv_m].float())
        else:
            loss_chain = r_logits_m.new_tensor(0.0)

        loss_prior = 1.0 * loss_dist + 0.70 * loss_orient + 0.40 * loss_chain + 0.50 * loss_layer
    else:
        loss_prior = r_logits_m.new_tensor(0.0)

    total = (
        2.4 * loss_role
        + 0.45 * loss_own
        + 0.20 * loss_emb
        + float(emb_anchor_weight) * loss_emb_anchor
        + 0.45 * loss_prior
    )
    return total, {
        "role": float(loss_role.item()),
        "hn_guard": hn_guard_val,
        "own": float(loss_own.item()),
        "emb": float(loss_emb.item()),
        "emb_anchor": float(loss_emb_anchor.item()),
        "prior": float(loss_prior.item()),
    }


def _verify_single_vs_batched_parity(model: nn.Module, S: Any, sgs: List[Dict[str, Any]]) -> float:
    """Assert single-graph vs block-diagonal batched attn_mask parity < 1e-5."""
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    pair = [sg for sg in sgs if sg["pair_feats"].shape[0] > 0][:2]
    b = S.collate_block_diagonal_v2(pair, torch.device("cpu"), sch_dropout_p=0.0, force_no_sch=False, edge_drop_p=0.0)
    max_d = 0.0
    with torch.no_grad():
        rb, ob, eb, pb = model_cpu.forward_batch(
            b["node_feats"], b["adj"], b["pair_indices"], b["pair_feats"], b["attn_mask"], b["graph_slices"]
        )
        m_off = 0
        for gi, ((s_idx, e_idx), sg) in enumerate(zip(b["graph_slices"], pair)):
            m_len = sg["pair_feats"].shape[0]
            rs, os_, es, ps = model_cpu(
                torch.from_numpy(sg["node_feats"]),
                torch.from_numpy(sg["adj"]),
                torch.from_numpy(sg["pair_indices"]),
                torch.from_numpy(sg["pair_feats"]),
            )
            max_d = max(
                max_d,
                float((rb[s_idx:e_idx] - rs).abs().max().item()),
                float((ob[m_off : m_off + m_len] - os_).abs().max().item()),
                float((eb[gi] - es).abs().max().item()),
                float((pb[s_idx:e_idx] - ps).abs().max().item()),
            )
            m_off += m_len
    assert max_d < 1e-5, f"Sense single vs batched parity violated: {max_d:.2e} >= 1e-5"
    return max_d


def _verify_sense_onnx_contract(onnx_path: Path) -> Dict[str, Any]:
    om = onnx.load(str(onnx_path))
    onnx.checker.check_model(om)
    opset = max((imp.version for imp in om.opset_import if imp.domain in ("", "ai.onnx")), default=0)
    ins = [
        (i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim], int(i.type.tensor_type.elem_type))
        for i in om.graph.input
    ]
    outs = [
        (o.name, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim], int(o.type.tensor_type.elem_type))
        for o in om.graph.output
    ]
    assert opset == 17, f"Expected ONNX opset 17, got {opset}"
    assert ins == EXPECTED_INPUTS, f"ONNX input signature mismatch: {ins} != {EXPECTED_INPUTS}"
    assert outs == EXPECTED_OUTPUTS, f"ONNX output signature mismatch: {outs} != {EXPECTED_OUTPUTS}"
    ops = sorted({n.op_type for n in om.graph.node})
    non_safe = sorted(set(ops) - PURE_RUST_SAFE_OPS)
    assert not non_safe, f"Disallowed non-Rust-safe ONNX ops found: {non_safe}"
    assert set(ops) == EXPECTED_SENSE_OPS, (
        f"Sense ONNX op set mismatch: got {len(ops)} ops ({ops}), expected exact 20 ops ({sorted(EXPECTED_SENSE_OPS)})"
    )
    return {
        "opset": opset,
        "num_ops": len(ops),
        "op_types": ops,
        "non_safe_ops": non_safe,
        "inputs": ins,
        "outputs": outs,
        "size_bytes": onnx_path.stat().st_size,
        "size_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3),
    }


def export_and_verify_sense_onnx(
    model: nn.Module,
    sample_sgs: List[Dict[str, Any]],
    onnx_path: Path,
    n_parity: int = 30,
    run_bench: bool = True,
    max_diff_tol: float = 1e-4,
) -> Dict[str, Any]:
    """Device-parity safe export of exact 20-op Opset-17 `subcircuit_gnn.onnx` + strict PT/ORT parity < 1e-4."""
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    valid_sgs = [sg for sg in sample_sgs if sg["pair_feats"].shape[0] > 0]
    assert valid_sgs, "No valid subgraphs with pair_feats > 0 for ONNX export!"
    sg0 = valid_sgs[0]
    dummy_nf = torch.from_numpy(sg0["node_feats"])
    dummy_adj = torch.from_numpy(sg0["adj"])
    dummy_pi = torch.from_numpy(sg0["pair_indices"])
    dummy_pf = torch.from_numpy(sg0["pair_feats"])

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_onnx = onnx_path.with_suffix(".onnx.tmp")
    export_kwargs: Dict[str, Any] = dict(
        opset_version=17,
        do_constant_folding=True,
        input_names=["node_feats", "adj", "pair_indices", "pair_feats"],
        output_names=["role_logits", "ownership_logits", "graph_embedding", "placement_prior"],
        dynamic_axes={
            "node_feats": {0: "num_nodes"},
            "adj": {1: "num_nodes", 2: "num_nodes"},
            "pair_indices": {0: "num_pairs"},
            "pair_feats": {0: "num_pairs"},
            "role_logits": {0: "num_nodes"},
            "ownership_logits": {0: "num_pairs"},
            "placement_prior": {0: "num_nodes"},
        },
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model_cpu, (dummy_nf, dummy_adj, dummy_pi, dummy_pf), str(tmp_onnx), **export_kwargs)
    os.replace(tmp_onnx, onnx_path)

    info = _verify_sense_onnx_contract(onnx_path)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    eval_subset = valid_sgs[:n_parity]
    max_diffs = [0.0, 0.0, 0.0, 0.0]
    with torch.no_grad():
        for sg in eval_subset:
            pt_outs = model_cpu(
                torch.from_numpy(sg["node_feats"]),
                torch.from_numpy(sg["adj"]),
                torch.from_numpy(sg["pair_indices"]),
                torch.from_numpy(sg["pair_feats"]),
            )
            ort_outs = sess.run(
                None,
                {
                    "node_feats": sg["node_feats"],
                    "adj": sg["adj"],
                    "pair_indices": sg["pair_indices"],
                    "pair_feats": sg["pair_feats"],
                },
            )
            for idx in range(4):
                assert np.all(np.isfinite(ort_outs[idx])), f"Non-finite ONNX output idx={idx}!"
                max_diffs[idx] = max(max_diffs[idx], float(np.max(np.abs(pt_outs[idx].numpy() - ort_outs[idx]))))

    max_all = max(max_diffs)
    assert max_all < max_diff_tol, f"Sense PT vs ORT parity exceeded strict threshold ({max_diff_tol}): {max_all}"
    info.update(
        {
            "onnx_path": str(onnx_path),
            "max_abs_diff_role": max_diffs[0],
            "max_abs_diff_own": max_diffs[1],
            "max_abs_diff_emb": max_diffs[2],
            "max_abs_diff_prior": max_diffs[3],
            "max_abs_diff_all": max_all,
        }
    )

    if run_bench:
        rng = np.random.default_rng(42)
        syn_feed = {
            "node_feats": rng.standard_normal((57, 32), dtype=np.float32),
            "adj": np.clip(rng.standard_normal((4, 57, 57), dtype=np.float32), 0.0, 1.0),
            "pair_indices": rng.integers(0, 57, size=(48, 3), dtype=np.int64),
            "pair_feats": rng.standard_normal((48, 20), dtype=np.float32),
        }
        for _ in range(5):
            sess.run(None, syn_feed)
        lat_syn = []
        for _ in range(100):
            t0 = time.perf_counter()
            sess.run(None, syn_feed)
            lat_syn.append((time.perf_counter() - t0) * 1000.0)
        info["cpu_p50_ms_ak5552_scale"] = round(float(np.median(lat_syn)), 3)
        info["cpu_mean_ms_ak5552_scale"] = round(float(np.mean(lat_syn)), 3)
    return info


@torch.no_grad()
def export_embeddings_for_index(
    model: nn.Module,
    S: Any,
    subgraphs: List[Dict[str, Any]],
    dev: torch.device,
    out_npz: Path,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """[P0-S2] Export L2-normalized graph_embedding[64] + role histograms for atomic `template_index_v2.bin` (PGIX) rebuild."""
    model.eval()
    embs: List[np.ndarray] = []
    hists: List[np.ndarray] = []
    board_ids: List[str] = []
    anchor_ics: List[str] = []
    splits: List[str] = []

    for start in range(0, len(subgraphs), batch_size):
        chunk = subgraphs[start : start + batch_size]
        b = S.collate_block_diagonal_v2(chunk, dev, sch_dropout_p=0.0, force_no_sch=True, edge_drop_p=0.0)
        _, _, g_emb, _ = model.forward_batch(
            b["node_feats"], b["adj"], b["pair_indices"], b["pair_feats"], b["attn_mask"], b["graph_slices"]
        )
        embs.append(F.normalize(g_emb.float(), dim=-1).cpu().numpy().astype(np.float32))
        hists.append(b["graph_hists"].cpu().numpy().astype(np.float32))
        for sg in chunk:
            board_ids.append(str(sg.get("board_id", "")))
            anchor_ics.append(str(sg.get("anchor_ic_ref", "")))
            splits.append(str(sg.get("split", "")))

    emb_mat = np.concatenate(embs, axis=0) if embs else np.zeros((0, 64), dtype=np.float32)
    hist_mat = np.concatenate(hists, axis=0) if hists else np.zeros((0, 10), dtype=np.float32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_npz),
        embeddings=emb_mat,
        role_hists=hist_mat,
        board_ids=np.array(board_ids),
        anchor_ic_refs=np.array(anchor_ics),
        splits=np.array(splits),
    )
    return {"path": str(out_npz), "count": int(emb_mat.shape[0]), "emb_dim": int(emb_mat.shape[1])}


def _resolve_base(base_arg: str, dry_run: bool) -> Path:
    if base_arg:
        return Path(base_arg)
    if dry_run or not Path("/content").is_dir():
        return DEFAULT_LOCAL_BASE
    return Path("/content/next5_sense_v25")


def _import_gnn_lab(base: Path):
    for k in list(sys.modules):
        if k == "src" or k.startswith("src."):
            del sys.modules[k]
    candidates = [
        base / "pcb-gnn-lab",
        _OXME_CORE_SENSE,
        DEFAULT_LOCAL_BASE / "pcb-gnn-lab",
    ]
    for cand in candidates:
        if (cand / "src" / "train_and_export_v2.py").is_file():
            p = str(cand)
            if p in sys.path:
                sys.path.remove(p)
            sys.path.insert(0, p)
            break
    from src import train_and_export_v2 as S
    from src.model_v2 import SubcircuitGPSv2
    from src.schema import NUM_ROLES, ROLE_CLASSES
    return S, SubcircuitGPSv2, NUM_ROLES, ROLE_CLASSES


def _load_sense_ckpt(
    ckpt_path: Path, SubcircuitGPSv2: Any, dev: torch.device, dropout: float = 0.12
) -> Tuple[nn.Module, Dict[str, Any], str]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hidden_dim = int(ck.get("hidden_dim", 128))
    num_layers = int(ck.get("num_layers", 6))
    num_heads = int(ck.get("num_heads", 4))
    model = SubcircuitGPSv2(hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads, dropout=dropout)
    for key in ("model_state_dict", "state_dict", "model_state"):
        if key in ck and isinstance(ck[key], dict):
            model.load_state_dict(ck[key], strict=True)
            return model.to(dev), {"hidden_dim": hidden_dim, "num_layers": num_layers, "num_heads": num_heads}, key
    raise KeyError(f"Unrecognized Sense checkpoint keys in {ckpt_path}: {list(ck.keys())}")


def _extract_rare_summary(eval_pair: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for mode in ("pcb", "paired"):
        m = eval_pair[mode]
        pcf = m.get("per_class_f1", {})
        out[mode] = {
            "composite": float(m["composite"]),
            "macro_f1": float(m["macro_f1"]),
            "pair_roc_auc": float(m.get("ownership", {}).get("pair_roc_auc", 0.0)),
            "diff_pair_leg": float(pcf.get("diff_pair_leg", 0.0)),
            "rc_lc_filter_feed": float(pcf.get("rc_lc_filter_feed", 0.0)),
            "diff_bridge_cap": float(pcf.get("diff_bridge_cap", 0.0)),
            "bulk_decoupling": float(pcf.get("bulk_decoupling", 0.0)),
            "xtal_load_cap": float(pcf.get("xtal_load_cap", 0.0)),
        }
    return out


def _format_rare_line(tag: str, eval_pair: Dict[str, Any]) -> str:
    rs = _extract_rare_summary(eval_pair)
    p = rs["pcb"]
    q = rs["paired"]
    return (
        f"  [{tag:10s}] pcb={p['composite']:.4f} (mF1={p['macro_f1']:.4f} "
        f"diff={p['diff_pair_leg']:.3f} rclc={p['rc_lc_filter_feed']:.3f} bridge={p['diff_bridge_cap']:.3f}) | "
        f"paired={q['composite']:.4f} (mF1={q['macro_f1']:.4f} "
        f"diff={q['diff_pair_leg']:.3f} rclc={q['rc_lc_filter_feed']:.3f} bridge={q['diff_bridge_cap']:.3f})"
    )


def _count_other_to_xtal_fp(S: Any, model: nn.Module, rows: List[Dict[str, Any]], dev: torch.device) -> Dict[str, int]:
    """Audit diagnostic from [P0-S1/v2_large_cup_eval]: count `other(9) -> xtal_load_cap(5)` false positives."""
    if not rows:
        return {"n_subgraphs": 0, "other_to_xtal_fp": 0}
    res = S.evaluate_models_v2([model], rows, dev, force_no_sch=True, batch_size=32, return_raw=True)
    y_true = res["raw_role_true"]
    y_pred = np.argmax(res["raw_role_logits"], axis=-1) if len(y_true) > 0 else np.array([], dtype=np.int64)
    fp = int(np.sum((y_true == OTHER_ROLE_IDX) & (y_pred == XTAL_LOAD_CAP_IDX))) if len(y_true) > 0 else 0
    return {"n_subgraphs": len(rows), "other_to_xtal_fp": fp}


def _logit_adjusted_check(
    S: Any,
    model: nn.Module,
    rows: List[Dict[str, Any]],
    dev: torch.device,
    class_counts: np.ndarray,
    num_roles: int,
    role_classes: Tuple[str, ...],
    tau: float = 0.25,
) -> Dict[str, Any]:
    priors = np.maximum(class_counts.astype(np.float64), 1.0)
    priors = priors / priors.sum()
    log_prior = np.log(priors).astype(np.float32)

    raw_res = S.evaluate_models_v2([model], rows, dev, force_no_sch=True, batch_size=32, return_raw=True)
    logits = raw_res["raw_role_logits"]
    y_true = raw_res["raw_role_true"]
    if len(y_true) == 0:
        return {"tau": tau, "raw_macro_f1": 0.0, "adj_macro_f1": 0.0}

    y_raw = np.argmax(logits, axis=-1)
    y_adj = np.argmax(logits - tau * log_prior[None, :], axis=-1)
    raw_f1 = f1_score(y_true, y_raw, labels=list(range(num_roles)), average=None, zero_division=0)
    adj_f1 = f1_score(y_true, y_adj, labels=list(range(num_roles)), average=None, zero_division=0)
    return {
        "tau": tau,
        "raw_macro_f1": round(float(np.mean(raw_f1)), 4),
        "adj_macro_f1": round(float(np.mean(adj_f1)), 4),
        "raw_rare_f1": {role_classes[i]: round(float(raw_f1[i]), 4) for i in LOGGED_RARE_INDICES},
        "adj_rare_f1": {role_classes[i]: round(float(adj_f1[i]), 4) for i in LOGGED_RARE_INDICES},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Sense v2.5 3-CAD Dual-Track (FT / Scratch) Trainer & ONNX Exporter")
    ap.add_argument("--track", choices=["ft", "scratch"], default="ft")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--base", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--init-ckpt", type=str, default="", help="FT parent checkpoint (default: <base>/ckpts/exp_b_gps_deploy_best.pt)")
    ap.add_argument("--rag-manifest", type=str, default="", help="Optional RAG manifest (.jsonl, .json, or dir of .jsonl) for PCB flawed exclusion")
    ap.add_argument("--export-embeddings-for-index", type=str, default="", help="[P0-S2] Optional .npz path to export train+val graph_embedding[64] for PGIX rebuild")
    ap.add_argument("--epochs", type=int, default=0, help="0 => track default (ft=10, scratch=35)")
    ap.add_argument("--warmup-epochs", type=int, default=-1, help="-1 => track default (ft=1, scratch=2)")
    ap.add_argument("--batch-size", type=int, default=0, help="0 => track default (ft=32, scratch=64)")
    ap.add_argument("--lr-backbone", type=float, default=-1.0, help="<0 => track default (ft=1.5e-5, scratch=9.0e-4)")
    ap.add_argument("--lr-heads", type=float, default=-1.0, help="<0 => track default (ft=7.5e-5, scratch=9.0e-4)")
    ap.add_argument("--lr", type=float, default=-1.0, help="Convenience uniform LR override (primarily for scratch)")
    ap.add_argument("--dropout", type=float, default=-1.0, help="<0 => track default (ft=0.12, scratch=0.22)")
    ap.add_argument("--edge-drop", type=float, default=-1.0, help="<0 => track default (ft=0.06, scratch=0.12)")
    ap.add_argument("--sch-dropout-p", type=float, default=0.58)
    ap.add_argument("--class-weight-power", type=float, default=0.42)
    ap.add_argument("--focal-gamma", type=float, default=1.25, help="[P0-S1] Uniform focal gamma across all 10 classes")
    ap.add_argument("--label-smoothing", type=float, default=0.04)
    ap.add_argument("--emb-anchor-weight", type=float, default=-1.0, help="<0 => track default (ft=0.15, scratch=0.0)")
    ap.add_argument("--rare-replay", type=int, default=1, help="[P0-S1/S3] +1x replay strictly for diff_pair_leg(3) subgraphs")
    ap.add_argument("--ema-decay", type=float, default=-1.0, help="<0 => track default (ft=0.996, scratch=0.997 w/ warmup)")
    ap.add_argument("--early-stop-patience", type=int, default=6)
    ap.add_argument("--early-stop-min-ep", type=int, default=16)
    ap.add_argument("--jlc-upsample", type=int, default=2)
    ap.add_argument("--seed", type=int, default=SEED + 3)
    ap.add_argument("--dry-run-cpu", action="store_true")
    args = ap.parse_args()

    is_scratch = args.track == "scratch"
    epochs = args.epochs if args.epochs > 0 else (35 if is_scratch else 10)
    warmup_epochs = args.warmup_epochs if args.warmup_epochs >= 0 else (2 if is_scratch else 1)
    batch_size = args.batch_size if args.batch_size > 0 else (64 if is_scratch else 32)
    if args.lr > 0:
        lr_backbone = args.lr
        lr_heads = args.lr
    else:
        lr_backbone = args.lr_backbone if args.lr_backbone > 0 else (9.0e-4 if is_scratch else 1.5e-5)
        lr_heads = args.lr_heads if args.lr_heads > 0 else (9.0e-4 if is_scratch else 7.5e-5)
    dropout = args.dropout if args.dropout >= 0 else (0.22 if is_scratch else 0.12)
    edge_drop_p = args.edge_drop if args.edge_drop >= 0 else (0.12 if is_scratch else 0.06)
    ema_decay = args.ema_decay if args.ema_decay > 0 else (0.997 if is_scratch else 0.996)
    emb_anchor_weight = args.emb_anchor_weight if args.emb_anchor_weight >= 0 else (0.0 if is_scratch else 0.15)
    min_lr_mult = (3e-5 / lr_heads) if is_scratch else 0.05
    requires_template_rebuild = bool(is_scratch or emb_anchor_weight <= 0.0)

    t0 = time.monotonic()
    dev = _resolve_device(args.device, args.dry_run_cpu)
    rng = seed_all(args.seed)

    base = _resolve_base(args.base, args.dry_run_cpu)
    run_name = f"sense_v25_{args.track}"
    S, SubcircuitGPSv2, NUM_ROLES, ROLE_CLASSES = _import_gnn_lab(base)

    dev_label = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(
        f"[Sense v2.5 | track={args.track}] device={dev_label} | base={base} | "
        f"epochs={epochs} warmup={warmup_epochs} bs={batch_size} lr=({lr_backbone:.2e}/{lr_heads:.2e}) "
        f"dropout={dropout} edge_drop={edge_drop_p} sch_drop={args.sch_dropout_p} "
        f"cw_pow={args.class_weight_power} gamma_uniform={args.focal_gamma} "
        f"emb_anchor={emb_anchor_weight} rare_replay(diff_pair_leg)=+{args.rare_replay}x "
        f"ema={ema_decay}(warm={is_scratch}) jlc_up={args.jlc_upsample}",
        flush=True,
    )

    sdir = base / "sense_data"
    k_va = pickle.loads((sdir / "val_subgraphs_v2.pkl").read_bytes())
    k_te = pickle.loads((sdir / "test_subgraphs_v2.pkl").read_bytes())
    ad_tr_raw = pickle.loads((sdir / "ad_sense_train_v22.pkl").read_bytes())
    ad_va = pickle.loads((sdir / "ad_sense_val_v22.pkl").read_bytes())
    jlc_tr_raw = pickle.loads((sdir / "jlc_sense_train_v2.pkl").read_bytes())
    jlc_va = pickle.loads((sdir / "jlc_sense_val_v2.pkl").read_bytes())
    ad_ext = pickle.loads((sdir / "external_45_subgraphs_v2.pkl").read_bytes())
    if args.dry_run_cpu:
        k_tr_raw = k_va[:128]
    else:
        k_tr_raw = pickle.loads((sdir / "train_subgraphs_v2.pkl").read_bytes())

    # 1. Hard anti-leakage checks across ALL raw splits
    def _repos(rows: List[Dict[str, Any]]) -> Set[str]:
        return {_norm_repo(x.get("repo", "")) for x in rows if x.get("repo")}

    assert not (_repos(ad_tr_raw) & _repos(ad_va)), "LEAK: AD sense train/val repo overlap!"
    assert not (_repos(jlc_tr_raw) & _repos(jlc_va)), "LEAK: JLC sense train/val repo overlap!"
    assert not ((_repos(ad_tr_raw) | _repos(jlc_tr_raw)) & _repos(ad_ext)), "LEAK: Sense train overlaps ext45!"
    assert not ((_repos(ad_tr_raw) | _repos(jlc_tr_raw)) & (_repos(k_va) | _repos(k_te))), "LEAK: Sense AD/JLC train overlaps KiCad val/test!"

    # 2. Exclude Codex PCB-flawed boards strictly on training splits
    rag_path: Optional[Path] = Path(args.rag_manifest) if args.rag_manifest else None
    if rag_path is None:
        for cand in (base / "data" / "rag_manifest.jsonl", DEFAULT_LOCAL_RAG_DIR):
            if cand.exists():
                rag_path = cand
                break
    vis_audit = base / "data" / "codex_visual_audit_boards.json"
    pcb_flawed_bids, audit_info = load_pcb_flawed_boards(
        rag_path, vis_audit if vis_audit.is_file() else None
    )

    k_tr = [sg for sg in k_tr_raw if not _is_sg_pcb_flawed(sg, pcb_flawed_bids)]
    ad_tr = [sg for sg in ad_tr_raw if not _is_sg_pcb_flawed(sg, pcb_flawed_bids)]
    jlc_tr = [sg for sg in jlc_tr_raw if not _is_sg_pcb_flawed(sg, pcb_flawed_bids)]
    flawed_dropped = {
        "kicad": len(k_tr_raw) - len(k_tr),
        "ad26": len(ad_tr_raw) - len(ad_tr),
        "jlc": len(jlc_tr_raw) - len(jlc_tr),
    }

    # 3. [P0-S1/S3] Build 3-CAD pool: locked JLC 2x + targeted +1x replay STRICTLY on diff_pair_leg(3) subgraphs
    k_diff = [sg for sg in k_tr if subgraph_has_diff_pair_leg(sg)]
    ad_diff = [sg for sg in ad_tr if subgraph_has_diff_pair_leg(sg)]
    jlc_diff = [sg for sg in jlc_tr if subgraph_has_diff_pair_leg(sg)]

    base_pool: List[Dict[str, Any]] = list(k_tr) + list(ad_tr) + list(jlc_tr) * max(1, args.jlc_upsample)
    rare_bonus_list = (k_diff + ad_diff + jlc_diff) * args.rare_replay if args.rare_replay > 0 else []
    train_pool: List[Dict[str, Any]] = list(base_pool) + list(rare_bonus_list)
    replay_inflation = len(rare_bonus_list) / float(max(1, len(base_pool)))
    assert replay_inflation <= 0.15, (
        f"[P0-S3] Rare replay inflation {replay_inflation:.3f} > 15% cap! Only diff_pair_leg(3) should be replayed."
    )

    print(
        f"[Data] KiCad(tr={len(k_tr)}/-{flawed_dropped['kicad']}, diff3={len(k_diff)}, va={len(k_va)}, te={len(k_te)}) | "
        f"AD26(tr={len(ad_tr)}/-{flawed_dropped['ad26']}, diff3={len(ad_diff)}, va={len(ad_va)}) | "
        f"JLC(tr={len(jlc_tr)}/-{flawed_dropped['jlc']} x{args.jlc_upsample}, diff3={len(jlc_diff)}, va={len(jlc_va)}) | "
        f"ext45={len(ad_ext)} | diff_pair_leg_replay=+{len(rare_bonus_list)} ({100.0*replay_inflation:.1f}%) => pool={len(train_pool)}",
        flush=True,
    )

    # [P0-S1] Proven inverse-power class weights + hard assertions
    class_weights, role_counts = compute_inv_power_class_weights(
        base_pool, NUM_ROLES, dev, power=args.class_weight_power, w_min=0.65, w_max=4.2
    )
    print(
        "[InvPow-Focal] weights="
        + json.dumps({ROLE_CLASSES[i]: round(float(class_weights[i].item()), 3) for i in range(NUM_ROLES)})
        + f" | gamma_uniform={args.focal_gamma} | w[diff_pair_leg]={float(class_weights[DIFF_PAIR_LEG_IDX]):.3f} >= 2.2 PASS",
        flush=True,
    )

    # 4. Initialize model: FT loads parent (+ frozen parent anchor); Scratch is random-init dropout=0.22
    parent_label = "random_init"
    parent_sha = ""
    arch_meta = {"hidden_dim": 128, "num_layers": 6, "num_heads": 4}
    parent_frozen: Optional[nn.Module] = None
    if not is_scratch:
        ckpt_path = Path(args.init_ckpt) if args.init_ckpt else (base / "ckpts" / "exp_b_gps_deploy_best.pt")
        assert ckpt_path.is_file(), f"Missing FT parent checkpoint: {ckpt_path}"
        model, arch_meta, sd_key = _load_sense_ckpt(ckpt_path, SubcircuitGPSv2, dev, dropout=dropout)
        parent_label = ckpt_path.name
        parent_sha = sha256(ckpt_path)
        if emb_anchor_weight > 0.0:
            parent_frozen = copy.deepcopy(model).to(dev).eval()
            for p in parent_frozen.parameters():
                p.requires_grad_(False)
        print(
            f"[Model] Track FT loaded {ckpt_path.name} (key={sd_key}, sha={parent_sha[:16]}, "
            f"emb_anchor_weight={emb_anchor_weight})",
            flush=True,
        )
    else:
        model = SubcircuitGPSv2(hidden_dim=128, num_layers=6, num_heads=4, dropout=dropout).to(dev)
        print(
            f"[Model] Track SCRATCH initialized random SubcircuitGPSv2(128, 6, 4, dropout={dropout}) "
            f"[requires_template_index_rebuild=True]",
            flush=True,
        )

    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == PROD_SENSE_PARAMS, f"Expected exact {PROD_SENSE_PARAMS:,} Sense params, got {n_params:,}"
    print(f"[Model] Verified SubcircuitGPSv2 parameters = {n_params:,}", flush=True)

    ema = ModelEMA(model, decay=ema_decay, warmup=is_scratch)
    opt, all_params, opt_stats = build_sense_optimizer(
        model, is_scratch, lr_backbone, lr_heads, ft_weight_decay=1e-4, scratch_body_wd=4.0e-3, scratch_head_wd=1.2e-2
    )
    print(f"[Opt] AdamW groups={opt_stats}", flush=True)

    def ev_both(m: nn.Module, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "pcb": S.evaluate_models_v2([m], rows, dev, force_no_sch=True, batch_size=32),
            "paired": S.evaluate_models_v2([m], rows, dev, force_no_sch=False, batch_size=32),
        }

    # [P0-S4/X1] Protect Pure-PCB accuracy: 0.65 * pure_pcb + 0.35 * paired!
    def comp(m_dict: Dict[str, Any]) -> float:
        return 0.65 * float(m_dict["pcb"]["composite"]) + 0.35 * float(m_dict["paired"]["composite"])

    def score_triple(kv: Dict[str, Any], av: Dict[str, Any], jv: Dict[str, Any]) -> float:
        return 0.45 * comp(kv) + 0.30 * comp(av) + 0.25 * comp(jv)

    # --- DRY-RUN CPU VERIFICATION MODE ---
    if args.dry_run_cpu:
        print("[DryRun] Running 2-step 3-CAD CPU InvPow-Focal forward/backward + edge_drop + emb_anchor + EMA + parity...", flush=True)
        dry_k_tr = k_tr[:16]
        dry_ad_tr = ad_tr[:16]
        dry_jlc_tr = jlc_tr[:16]
        dry_k_te = k_te[:24]
        dry_ext = ad_ext[:24]
        dry_ad_va = ad_va[:24]
        dry_jlc_va = jlc_va[:24]
        dry_diff_mix = k_diff[:2] + ad_diff[:2] + jlc_diff[:2]
        for subset in (dry_k_tr, dry_ad_tr, dry_jlc_tr, dry_diff_mix, dry_k_te, dry_ext, dry_ad_va, dry_jlc_va):
            S.precompute_subgraph_collate_meta(subset)

        ema_before = [p.detach().cpu().clone() for p in ema.shadow.parameters()]
        step_losses: List[float] = []
        step_gnorms: List[float] = []
        step_emb_anchors: List[float] = []
        last_parts: Dict[str, float] = {}
        model.train()
        for step_i in range(2):
            mix_rows = [dry_k_tr[step_i * 2], dry_ad_tr[step_i * 2], dry_jlc_tr[step_i * 2]]
            if dry_diff_mix:
                mix_rows.append(dry_diff_mix[step_i % len(dry_diff_mix)])
            b = S.collate_block_diagonal_v2(mix_rows, dev, sch_dropout_p=args.sch_dropout_p, edge_drop_p=edge_drop_p)
            r, o, e, p = model.forward_batch(
                b["node_feats"], b["adj"], b["pair_indices"], b["pair_feats"], b["attn_mask"], b["graph_slices"]
            )
            parent_e = None
            if parent_frozen is not None:
                with torch.no_grad():
                    _, _, parent_e, _ = parent_frozen.forward_batch(
                        b["node_feats"], b["adj"], b["pair_indices"], b["pair_feats"], b["attn_mask"], b["graph_slices"]
                    )
            loss, parts = compute_gt_multitask_loss_v25(
                r, o, e, p, b,
                class_weights=class_weights,
                masked_smoothed_ce_fn=S._masked_smoothed_ce,
                focal_gamma=args.focal_gamma,
                label_smoothing=args.label_smoothing,
                parent_embs=parent_e,
                emb_anchor_weight=emb_anchor_weight,
            )
            assert torch.isfinite(loss), f"Non-finite dry-run Sense loss at step {step_i}: {loss}"
            for pk, pv in parts.items():
                assert math.isfinite(pv), f"Non-finite Sense loss part {pk}: {pv}"
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0, error_if_nonfinite=True).item())
            opt.step()
            eff_d = ema.update(model)
            step_losses.append(float(loss.item()))
            step_gnorms.append(gnorm)
            step_emb_anchors.append(float(parts["emb_anchor"]))
            last_parts = parts
            if is_scratch:
                assert eff_d < ema_decay, f"Expected Scratch EMA warmup decay < {ema_decay}, got {eff_d}"

        if not is_scratch and emb_anchor_weight > 0.0:
            assert all(math.isfinite(v) for v in step_emb_anchors) and max(step_emb_anchors) > 0.0, (
                f"[P0-S2] Expected finite non-zero FT emb_anchor_loss, got {step_emb_anchors}"
            )

        ema_delta_l2 = math.sqrt(
            sum(
                float((p_after.detach().cpu().float() - p_before.float()).square().sum().item())
                for p_after, p_before in zip(ema.shadow.parameters(), ema_before)
            )
        )
        assert ema.num_updates == 2 and ema_delta_l2 > 0.0, (
            f"EMA shadow did not update! updates={ema.num_updates}, delta_l2={ema_delta_l2}"
        )
        sb_diff = _verify_single_vs_batched_parity(ema.shadow, S, dry_k_te[:4])
        print(
            f"[DryRun] 2-step 3-CAD backward PASS: losses={[round(x, 4) for x in step_losses]} "
            f"gnorms={[round(x, 4) for x in step_gnorms]} parts={ {k: round(v, 5) for k, v in last_parts.items()} } "
            f"edge_drop={edge_drop_p} emb_anchors={[round(v, 5) for v in step_emb_anchors]} "
            f"ema_updates={ema.num_updates}(d_eff={ema.last_effective_decay:.4f}) ema_delta_l2={ema_delta_l2:.3e} "
            f"single_vs_batch={sb_diff:.2e}",
            flush=True,
        )

        ev = {
            "kicad_test": ev_both(ema.shadow, dry_k_te),
            "ext45": ev_both(ema.shadow, dry_ext),
            "ad_val": ev_both(ema.shadow, dry_ad_va),
            "jlc_val": ev_both(ema.shadow, dry_jlc_va),
        }
        rare_summary = {sp: _extract_rare_summary(mv) for sp, mv in ev.items()}
        for sp, mv in ev.items():
            print(_format_rare_line(f"EMA {sp}", mv), flush=True)

        v1_68_sub = [sg for sg in dry_k_te if sg.get("is_v1_test_68")]
        xtal_fp_diag = _count_other_to_xtal_fp(S, ema.shadow, v1_68_sub or dry_k_te, dev)
        la_check = _logit_adjusted_check(S, ema.shadow, dry_k_te, dev, role_counts, NUM_ROLES, ROLE_CLASSES)

        def _run_export_check(target_dir: Path) -> Dict[str, Any]:
            onnx_p = target_dir / "subcircuit_gnn.onnx"
            mix_samples = dry_k_te[:3] + dry_ad_va[:3] + dry_jlc_va[:3] + dry_ext[:3]
            ex = export_and_verify_sense_onnx(ema.shadow, mix_samples, onnx_p, n_parity=8, run_bench=False, max_diff_tol=1e-4)
            ex["single_vs_batched_max_diff"] = sb_diff
            emb_export_info = None
            if args.export_embeddings_for_index:
                emb_export_info = export_embeddings_for_index(
                    ema.shadow, S, dry_k_tr[:8], dev, Path(args.export_embeddings_for_index), batch_size=8
                )
            dry_report = {
                "name": run_name,
                "track": args.track,
                "dry_run_cpu": True,
                "parameters": n_params,
                "requires_template_index_rebuild": requires_template_rebuild,
                "emb_anchor_weight": emb_anchor_weight,
                "emb_anchor_steps": step_emb_anchors,
                "focal_gamma_uniform": args.focal_gamma,
                "edge_drop": edge_drop_p,
                "dropout": dropout,
                "sch_dropout_p": args.sch_dropout_p,
                "val_weights": {"pcb": 0.65, "paired": 0.35},
                "opt_groups": opt_stats,
                "jlc_upsample": args.jlc_upsample,
                "rare_replay_target": "diff_pair_leg_only",
                "rare_replay_added": len(rare_bonus_list),
                "rare_replay_inflation_pct": round(100.0 * replay_inflation, 2),
                "class_weights": {ROLE_CLASSES[i]: round(float(class_weights[i].item()), 4) for i in range(NUM_ROLES)},
                "step_losses": step_losses,
                "ema_updates": ema.num_updates,
                "ema_last_effective_decay": ema.last_effective_decay,
                "ema_delta_l2": ema_delta_l2,
                "other_to_xtal_fp_diag": xtal_fp_diag,
                "rare_role_summary": rare_summary,
                "logit_adjusted_check": la_check,
                "embeddings_export": emb_export_info,
                "export": ex,
            }
            dump_json(target_dir / "metrics.json", dry_report)
            return ex

        if args.out_dir:
            ex = _run_export_check(Path(args.out_dir))
        else:
            with tempfile.TemporaryDirectory() as td:
                ex = _run_export_check(Path(td))

        print(
            f"[DryRun] ONNX PASS: opset={ex['opset']} n_ops={ex['num_ops']} size={ex['size_mb']}MB "
            f"non_safe={ex['non_safe_ops']} max_diff={ex['max_abs_diff_all']:.2e} "
            f"requires_template_index_rebuild={requires_template_rebuild}",
            flush=True,
        )
        print(f"DRY_RUN_SENSE_V25_{args.track.upper()}_OK ({time.monotonic() - t0:.1f}s)", flush=True)
        return 0

    # --- FULL COLAB CUDA TRAINING ---
    for rows in (k_tr, k_va, k_te, ad_tr, ad_va, jlc_tr, jlc_va, ad_ext):
        S.precompute_subgraph_collate_meta(rows)

    out_dir = Path(args.out_dir) if args.out_dir else (base / "out" / run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / f"{run_name}.pt"
    onnx_path = out_dir / "subcircuit_gnn.onnx"
    metrics_path = out_dir / "metrics.json"

    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print("[Baseline] Evaluating initial model on 3-CAD val splits (0.65 pure + 0.35 paired)...", flush=True)
    base_kv = ev_both(model, k_va)
    base_av = ev_both(model, ad_va)
    base_jv = ev_both(model, jlc_va)
    base_sc = score_triple(base_kv, base_av, base_jv)
    print(f"[Baseline] k={comp(base_kv):.4f} ad={comp(base_av):.4f} jlc={comp(base_jv):.4f} score={base_sc:.4f}", flush=True)
    print(_format_rare_line("BASE k_va", base_kv), flush=True)
    print(_format_rare_line("BASE ad_va", base_av), flush=True)
    print(_format_rare_line("BASE jlc_v", base_jv), flush=True)

    def _lr_mult(step_frac: float) -> float:
        warm = max(0.0, float(warmup_epochs)) / max(1.0, float(epochs))
        if warm > 0.0 and step_frac < warm:
            return min_lr_mult + (1.0 - min_lr_mult) * (step_frac / warm)
        prog = min(1.0, max(0.0, (step_frac - warm) / max(1e-6, 1.0 - warm)))
        return min_lr_mult + (1.0 - min_lr_mult) * 0.5 * (1.0 + math.cos(math.pi * prog))

    parity_quick = k_va[:4] + ad_va[:4] + jlc_va[:2]

    def _save_best_peak(sd_cpu: Dict[str, torch.Tensor], ep: int, src_tag: str, sc: float, export_now: bool = True) -> None:
        _atomic_torch_save(
            {
                "state_dict": sd_cpu,
                "model_class": "SubcircuitGPSv2",
                "hidden_dim": arch_meta["hidden_dim"],
                "num_layers": arch_meta["num_layers"],
                "num_heads": arch_meta["num_heads"],
                "version": run_name,
                "track": args.track,
                "epoch": ep,
                "source": src_tag,
                "val_score": sc,
                "seed": args.seed,
                "requires_template_index_rebuild": requires_template_rebuild,
            },
            pt_path,
        )
        if export_now:
            tmp_m = SubcircuitGPSv2(
                hidden_dim=arch_meta["hidden_dim"],
                num_layers=arch_meta["num_layers"],
                num_heads=arch_meta["num_heads"],
                dropout=dropout,
            )
            tmp_m.load_state_dict(sd_cpu, strict=True)
            export_and_verify_sense_onnx(tmp_m, parity_quick, onnx_path, n_parity=6, run_bench=False, max_diff_tol=1e-4)

    best_sc = base_sc if not is_scratch else -float("inf")
    best_epoch = 0
    best_source = "baseline"
    _save_best_peak(base_state, 0, best_source, base_sc, export_now=False)

    report: Dict[str, Any] = {
        "name": run_name,
        "track": args.track,
        "status": "running",
        "parent": parent_label,
        "parent_sha256": parent_sha,
        "requires_template_index_rebuild": requires_template_rebuild,
        "template_index_note": (
            "Track B Scratch rotates graph_embedding[64] orthogonally; MUST atomically rebuild "
            "template_index_v2.bin (PGIX v1, strictly train+val only) and pass CODER AK5552 >=4/5 gate!"
            if requires_template_rebuild
            else f"Track A FT anchored to frozen parent graph_embedding via emb_anchor_weight={emb_anchor_weight}."
        ),
        "device": dev_label,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "seed": args.seed,
        "parameters": n_params,
        "hyperparams": {
            "epochs": epochs,
            "warmup_epochs": warmup_epochs,
            "batch_size": batch_size,
            "lr_backbone": lr_backbone,
            "lr_heads": lr_heads,
            "dropout": dropout,
            "edge_drop": edge_drop_p,
            "sch_dropout_p": args.sch_dropout_p,
            "class_weight_power": args.class_weight_power,
            "focal_gamma_uniform": args.focal_gamma,
            "label_smoothing": args.label_smoothing,
            "emb_anchor_weight": emb_anchor_weight,
            "rare_replay": args.rare_replay,
            "rare_replay_target": "diff_pair_leg_only",
            "ema_decay": ema_decay,
            "ema_warmup": is_scratch,
            "val_weights": {"pcb": 0.65, "paired": 0.35},
            "jlc_upsample": args.jlc_upsample,
        },
        "opt_groups": opt_stats,
        "audit": audit_info,
        "class_weights": {ROLE_CLASSES[i]: round(float(class_weights[i].item()), 4) for i in range(NUM_ROLES)},
        "role_counts_base": {ROLE_CLASSES[i]: int(role_counts[i]) for i in range(NUM_ROLES)},
        "splits": {
            "k_tr_raw": len(k_tr_raw), "k_tr": len(k_tr), "k_diff3": len(k_diff), "k_va": len(k_va), "k_te": len(k_te),
            "ad_tr_raw": len(ad_tr_raw), "ad_tr": len(ad_tr), "ad_diff3": len(ad_diff), "ad_va": len(ad_va),
            "jlc_tr_raw": len(jlc_tr_raw), "jlc_tr": len(jlc_tr), "jlc_diff3": len(jlc_diff), "jlc_va": len(jlc_va),
            "ext45": len(ad_ext),
            "flawed_dropped": flawed_dropped,
            "rare_replay_added": len(rare_bonus_list),
            "rare_replay_inflation_pct": round(100.0 * replay_inflation, 2),
            "train_pool_total": len(train_pool),
        },
        "baseline_k_val": base_kv,
        "baseline_ad_val": base_av,
        "baseline_jlc_val": base_jv,
        "baseline_score": round(base_sc, 6),
        "history": [],
    }

    no_improve = 0
    interrupted = False
    try:
        for ep in range(1, epochs + 1):
            t_ep = time.monotonic()
            model.train()
            batch_list = iter_batches(train_pool, batch_size, rng)
            ep_losses: List[float] = []
            ep_parts: Dict[str, List[float]] = {k: [] for k in ("role", "hn_guard", "own", "emb", "emb_anchor", "prior")}

            for bi, rows in enumerate(batch_list):
                frac = ((ep - 1) + (bi / max(1, len(batch_list)))) / float(epochs)
                mult = _lr_mult(frac)
                for pg in opt.param_groups:
                    pg["lr"] = pg["base_lr"] * mult

                b = S.collate_block_diagonal_v2(rows, dev, sch_dropout_p=args.sch_dropout_p, edge_drop_p=edge_drop_p)
                r, o, e, p = model.forward_batch(
                    b["node_feats"], b["adj"], b["pair_indices"], b["pair_feats"], b["attn_mask"], b["graph_slices"]
                )
                parent_e = None
                if parent_frozen is not None:
                    with torch.no_grad():
                        _, _, parent_e, _ = parent_frozen.forward_batch(
                            b["node_feats"], b["adj"], b["pair_indices"], b["pair_feats"], b["attn_mask"], b["graph_slices"]
                        )
                loss, parts = compute_gt_multitask_loss_v25(
                    r, o, e, p, b,
                    class_weights=class_weights,
                    masked_smoothed_ce_fn=S._masked_smoothed_ce,
                    focal_gamma=args.focal_gamma,
                    label_smoothing=args.label_smoothing,
                    parent_embs=parent_e,
                    emb_anchor_weight=emb_anchor_weight,
                )
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite Sense v2.5 loss at ep={ep}, step={bi}: {loss}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, 1.0, error_if_nonfinite=True)
                opt.step()
                ema.update(model)

                ep_losses.append(float(loss.item()))
                for k in ep_parts:
                    ep_parts[k].append(float(parts.get(k, 0.0)))

            kv_raw, av_raw, jv_raw = ev_both(model, k_va), ev_both(model, ad_va), ev_both(model, jlc_va)
            sc_raw = score_triple(kv_raw, av_raw, jv_raw)

            kv_ema, av_ema, jv_ema = ev_both(ema.shadow, k_va), ev_both(ema.shadow, ad_va), ev_both(ema.shadow, jlc_va)
            sc_ema = score_triple(kv_ema, av_ema, jv_ema)

            rec = {
                "epoch": ep,
                "steps": len(batch_list),
                "lr_backbone": round(opt.param_groups[0]["lr"], 8),
                "lr_heads": round(opt.param_groups[-1]["lr"], 8),
                "loss": round(float(np.mean(ep_losses)), 4),
                "loss_parts": {k: round(float(np.mean(v)), 5) for k, v in ep_parts.items()},
                "raw_score": round(sc_raw, 6),
                "ema_score": round(sc_ema, 6),
                "ema_updates": ema.num_updates,
                "ema_effective_decay": round(ema.last_effective_decay, 6),
                "raw_rare": {"k_val": _extract_rare_summary(kv_raw), "ad_val": _extract_rare_summary(av_raw), "jlc_val": _extract_rare_summary(jv_raw)},
                "ema_rare": {"k_val": _extract_rare_summary(kv_ema), "ad_val": _extract_rare_summary(av_ema), "jlc_val": _extract_rare_summary(jv_ema)},
                "elapsed_s": round(time.monotonic() - t_ep, 2),
            }
            report["history"].append(rec)

            improved = False
            marker = ""
            for cand_src, cand_sc, cand_kv, cand_av, cand_jv, cand_sd_fn in (
                ("raw", sc_raw, kv_raw, av_raw, jv_raw, lambda: {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}),
                ("ema", sc_ema, kv_ema, av_ema, jv_ema, ema.cpu_state_dict),
            ):
                if cand_sc > best_sc:
                    best_sc = cand_sc
                    best_epoch = ep
                    best_source = cand_src
                    improved = True
                    report.update(
                        best_epoch=ep,
                        best_source=cand_src,
                        best_score=round(best_sc, 6),
                        best_k_val=cand_kv,
                        best_ad_val=cand_av,
                        best_jlc_val=cand_jv,
                    )
                    _save_best_peak(cand_sd_fn(), ep, cand_src, best_sc, export_now=True)
                    marker = f" *BEST({cand_src})*"

            no_improve = 0 if improved else (no_improve + 1)
            print(
                f"Ep {ep:02d}/{epochs} ({rec['elapsed_s']:.1f}s) loss={rec['loss']:.4f} | "
                f"raw={sc_raw:.4f} (k={comp(kv_raw):.4f} ad={comp(av_raw):.4f} jlc={comp(jv_raw):.4f}) | "
                f"ema={sc_ema:.4f} (k={comp(kv_ema):.4f} ad={comp(av_ema):.4f} jlc={comp(jv_ema):.4f}) | "
                f"best={best_sc:.4f}[{best_source}]{marker}",
                flush=True,
            )
            dump_json(metrics_path, report)

            if is_scratch and ep >= args.early_stop_min_ep and no_improve >= args.early_stop_patience:
                print(
                    f"[EarlyStop] Stopping Track B Scratch at ep {ep} (no improvement for {no_improve} ep; best ep {best_epoch}).",
                    flush=True,
                )
                break
    except KeyboardInterrupt:
        interrupted = True
        print("[WARN] KeyboardInterrupt caught — finalizing best saved peak checkpoint & ONNX!", flush=True)
    finally:
        # Full 4-set blind eval (locked KiCad test 2,517 + ext45 + AD val + JLC val)
        model.load_state_dict(base_state, strict=True)
        model.to(dev)
        report["baseline_k_test"] = ev_both(model, k_te)
        report["baseline_ext45"] = ev_both(model, ad_ext)

        ck_best = torch.load(pt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck_best["state_dict"], strict=True)
        model.to(dev)

        cand_k_te = ev_both(model, k_te)
        cand_ext45 = ev_both(model, ad_ext)
        cand_ad_va = ev_both(model, ad_va)
        cand_jlc_va = ev_both(model, jlc_va)
        report["candidate_k_test"] = cand_k_te
        report["candidate_ext45"] = cand_ext45
        report["candidate_ad_val"] = cand_ad_va
        report["candidate_jlc_val"] = cand_jlc_va
        report["rare_role_summary"] = {
            "baseline": {
                "kicad_test": _extract_rare_summary(report["baseline_k_test"]),
                "ext45": _extract_rare_summary(report["baseline_ext45"]),
                "ad_val": _extract_rare_summary(base_av),
                "jlc_val": _extract_rare_summary(base_jv),
            },
            "candidate": {
                "kicad_test": _extract_rare_summary(cand_k_te),
                "ext45": _extract_rare_summary(cand_ext45),
                "ad_val": _extract_rare_summary(cand_ad_va),
                "jlc_val": _extract_rare_summary(cand_jlc_va),
            },
        }
        v1_68_rows = [sg for sg in k_te if sg.get("is_v1_test_68")]
        report["other_to_xtal_fp_v1_test_68"] = _count_other_to_xtal_fp(S, model, v1_68_rows, dev)
        report["logit_adjusted_eval"] = {
            "kicad_test": _logit_adjusted_check(S, model, k_te, dev, role_counts, NUM_ROLES, ROLE_CLASSES),
            "ad_val": _logit_adjusted_check(S, model, ad_va, dev, role_counts, NUM_ROLES, ROLE_CLASSES),
            "jlc_val": _logit_adjusted_check(S, model, jlc_va, dev, role_counts, NUM_ROLES, ROLE_CLASSES),
            "ext45": _logit_adjusted_check(S, model, ad_ext, dev, role_counts, NUM_ROLES, ROLE_CLASSES),
        }

        if args.export_embeddings_for_index:
            index_sgs = list(k_tr) + list(k_va) + list(ad_tr) + list(ad_va) + list(jlc_tr) + list(jlc_va)
            report["embeddings_export"] = export_embeddings_for_index(
                model, S, index_sgs, dev, Path(args.export_embeddings_for_index), batch_size=64
            )

        print("\n=== SENSE v2.5 FINAL 4-SPLIT BLIND EVAL ===", flush=True)
        print(_format_rare_line("kicad_test", cand_k_te), flush=True)
        print(_format_rare_line("ext45", cand_ext45), flush=True)
        print(_format_rare_line("ad_val", cand_ad_va), flush=True)
        print(_format_rare_line("jlc_val", cand_jlc_va), flush=True)
        print(f"  [v1_test_68] other->xtal_load_cap FP: {report['other_to_xtal_fp_v1_test_68']}", flush=True)

        sb_diff = _verify_single_vs_batched_parity(model, S, k_te[:4])
        parity_samples = k_te[:10] + ad_va[:10] + jlc_va[:5] + ad_ext[:5]
        export_info = export_and_verify_sense_onnx(model, parity_samples, onnx_path, n_parity=30, run_bench=True, max_diff_tol=1e-4)
        export_info["single_vs_batched_max_diff"] = sb_diff
        report["status"] = "interrupted_finalized" if interrupted else "completed"
        report["export"] = export_info
        report["onnx_sha256"] = sha256(onnx_path)
        report["pt_sha256"] = sha256(pt_path)
        report["elapsed_s"] = round(time.monotonic() - t0, 2)
        dump_json(metrics_path, report)

        print(
            f"\n=== SENSE v2.5 ({args.track.upper()}) FINALIZED [winner={best_source} @ ep {best_epoch}] ===\n"
            f"ONNX: {onnx_path} ({export_info['size_mb']} MB, n_ops={export_info['num_ops']}, max_diff={export_info['max_abs_diff_all']:.2e})\n"
            f"requires_template_index_rebuild={requires_template_rebuild} | Elapsed: {report['elapsed_s']}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
