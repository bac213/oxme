# -*- coding: utf-8 -*-
r"""Dual-Track Training & ONNX Export Driver for Module 5: Draft (`draft_v33_3cad` — `SchLayoutGPS`).

Patched with all "朝花夕拾" P0 Historical Pitfall Audit fixes (`SCRATCH_AUDIT_SENSE_DRAFT.md`):
  - [P0-D1] Strict production `SchLayoutGPS` import EXCLUSIVELY from `v3_src/sch_models.py` (NEVER
    `tools/pcb-sch-lab/src/sch_models.py`) + hard startup assertion `params == 1_825_050`.
  - [P0-D2] Electrically-coherent rectangle filter (`max_blk_cap = max(12, int(0.55 * n_c))` +
    `in_w >= 2.5 * ex_w`, falling back to permutation-invariant topological clustering on decorative
    frames) + `w_r = 1.0` everywhere (removes `1.6` upweighting on decorative rects) + per-sheet
    normalized `loss_blk` (`mean_sheet(mean_pair_in_sheet(BCE))`) so 241-node AD26 outliers don't
    dominate batches.
  - [P0-D3] Strict ONNX Opset-17 22-op contract + PT/ORT parity `< 1e-4` + single-vs-batched parity `< 1e-5`
    (paired with sibling `extract_3cad_draft_v33.py` for AD26 `elec=7 -> power_out` Wave A+B extraction).
  - [P0-X1] Track B Scratch & Track A FT hygiene:
      * `ModelEMA` step warmup `d = min(decay, (1 + step) / (10 + step))` on Scratch (off on FT).
      * `edge_drop = 0.12` on Scratch (`0.06` on FT) matching `lab/train_sch_layout.py:209`.
      * Proper AdamW param groups: `0.0` WD on 1D/norm/bias/`edge_bias`/`block_hop_w`; `2.0e-3` WD
        on Scratch linear weights (`1.0e-4` on FT linear weights).
      * SWA over final checkpoints (`5` FT / `15` Scratch with `1e-4` tail LR floor), strictly
        selecting best of `{raw, EMA, SWA}` on 3-CAD val.
      * Hard flawed exclusion (`sch_tier == "flawed"` or `0 < sch_grade < 2.2`), locked `jlc_upsample = 2`,
        `label_smoothing = 0.04`, `--device` GPU assertion, and immediate atomic best-peak `.pt`/`.onnx`
        save guarded by `try/finally`.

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
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 261221
PROD_DRAFT_PARAMS = 1_825_050

EXPECTED_INPUTS = [
    ("node_feats", ["N", 44], 1),
    ("adj", [8, "N", "N"], 1),
    ("pin_side_feats", ["N", 12], 1),
]
EXPECTED_OUTPUTS = [
    ("block_pair_logits", ["N", "N"], 1),
    ("flow_coords", ["N", 2], 1),
    ("pin_axis_logits", ["N", 8], 1),
    ("net_policy_logits", ["N", 3], 1),
    ("slot_prior", ["N", 8], 1),
]
EXPECTED_DRAFT_OPS: Set[str] = {
    "Add", "Clip", "Concat", "Constant", "Div", "Gather", "Gemm", "Identity",
    "MatMul", "Mul", "ReduceMean", "ReduceSum", "Reshape", "Shape", "Sigmoid",
    "Slice", "Softmax", "Sqrt", "Sub", "Tanh", "Transpose", "Unsqueeze",
}
PURE_SAFE_OPS: Set[str] = {
    "MatMul", "Gemm", "Add", "Sub", "Mul", "Div", "Sqrt", "Pow",
    "Sigmoid", "Relu", "Tanh", "Softmax",
    "ReduceMean", "ReduceSum", "Concat", "Gather", "Slice",
    "Squeeze", "Unsqueeze", "Reshape", "Transpose", "Shape",
    "Constant", "Cast", "Clip", "Where", "Identity",
}

THIS_DIR = Path(__file__).resolve().parent
_OXME_CAND = THIS_DIR.parents[2] if len(THIS_DIR.parents) > 2 else Path.cwd()
if (_OXME_CAND / "paths.py").is_file() and str(_OXME_CAND) not in sys.path:
    sys.path.insert(0, str(_OXME_CAND))
try:
    import paths as _P  # type: ignore
    DEFAULT_LOCAL_BASE = _P.OXME_ROOT
    DEFAULT_LOCAL_RAG_DIR = _P.DS_RAG_V3_OUT_DIR
    _OXME_CORE_DRAFT = _P.CORE_DRAFT_DIR
except Exception:
    DEFAULT_LOCAL_BASE = Path.cwd()
    DEFAULT_LOCAL_RAG_DIR = Path.cwd() / "data"
    _OXME_CORE_DRAFT = Path.cwd()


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


def composite_score(m: Dict[str, float]) -> float:
    """Exact Draft v3 / v3.2 / v3.3 selection score formula."""
    return round(
        0.32 * float(m["pin_axis_2pin_acc"])
        + 0.20 * float(m["net_policy_macro_f1"])
        + 0.28 * float(m["block_pair_auc"])
        + 0.20 * max(0.0, float(m["flow_spearman_rho"])),
        6,
    )


class ModelEMA:
    """Exponential Moving Average shadow model with step warmup for Track B Scratch."""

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


class SWAAccumulator:
    """CPU-side Stochastic Weight Averaging accumulator over final epochs."""

    def __init__(self) -> None:
        self.count = 0
        self.avg_state: Optional[Dict[str, torch.Tensor]] = None

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self.count += 1
        if self.avg_state is None:
            self.avg_state = {k: (v.float() if v.is_floating_point() else v.clone()) for k, v in sd.items()}
        else:
            alpha = 1.0 / float(self.count)
            for k, v in sd.items():
                if v.is_floating_point():
                    self.avg_state[k].mul_(1.0 - alpha).add_(v.float(), alpha=alpha)
                else:
                    self.avg_state[k] = v.clone()

    def state_dict_like(self, template_model: nn.Module) -> Dict[str, torch.Tensor]:
        assert self.avg_state is not None and self.count > 0, "SWA accumulator is empty"
        ref = template_model.state_dict()
        return {k: self.avg_state[k].to(dtype=ref[k].dtype).clone() for k in ref}


def build_draft_optimizer(
    model: nn.Module,
    is_scratch: bool,
    lr_backbone: float,
    lr_heads: float,
    weight_decay: float,
) -> Tuple[torch.optim.AdamW, Dict[str, int]]:
    """[P0-X1] Proper AdamW param groups: zero WD on 1D/norm/bias/edge_bias/block_hop_w."""
    def _is_no_decay(name: str, p: torch.Tensor) -> bool:
        return (
            p.ndim < 2
            or "bias" in name
            or "norm" in name
            or "edge_bias" in name
            or "block_hop_w" in name
        )

    bb_decay: List[nn.Parameter] = []
    bb_no_decay: List[nn.Parameter] = []
    hd_decay: List[nn.Parameter] = []
    hd_no_decay: List[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_bb = name.startswith(("input_", "layers."))
        no_dec = _is_no_decay(name, p)
        if is_bb:
            (bb_no_decay if no_dec else bb_decay).append(p)
        else:
            (hd_no_decay if no_dec else hd_decay).append(p)

    groups = [
        {"params": bb_decay, "lr": lr_backbone, "weight_decay": weight_decay, "base_lr": lr_backbone, "group": "bb_decay"},
        {"params": bb_no_decay, "lr": lr_backbone, "weight_decay": 0.0, "base_lr": lr_backbone, "group": "bb_no_decay"},
        {"params": hd_decay, "lr": lr_heads, "weight_decay": weight_decay, "base_lr": lr_heads, "group": "hd_decay"},
        {"params": hd_no_decay, "lr": lr_heads, "weight_decay": 0.0, "base_lr": lr_heads, "group": "hd_no_decay"},
    ]
    groups = [g for g in groups if len(g["params"]) > 0]
    opt = torch.optim.AdamW(groups)
    stats = {
        "bb_decay": len(bb_decay),
        "bb_no_decay": len(bb_no_decay),
        "hd_decay": len(hd_decay),
        "hd_no_decay": len(hd_no_decay),
        "mode": "scratch" if is_scratch else "ft",
    }
    return opt, stats


def _recluster_coherent_blocks_from_adj(item: Dict[str, Any]) -> Tuple[np.ndarray, bool]:
    """[P0-D2] Electrically-coherent rectangle filter ported from `lab/sch_dataset.py:38-147`.

    For pickled training items with `has_explicit_rects == 1`, checks:
      1. Every explicit block size <= `max_blk_cap = max(12, int(0.55 * n_c))`
      2. At least 2 blocks with >= 2 components
      3. Electrical coherence `in_w >= 2.5 * ex_w` over signal/power co-net edges
    If decorative/incoherent frames fail this gate, replaces `gt_blocks` with pure
    permutation-invariant electrical-topological community clustering (cap <= 24).
    """
    nc = int(item["n_comps"])
    nn_cnt = int(item["n_nets"])
    gb = np.asarray(item["gt_blocks"], dtype=np.int64)
    if nc < 2 or not item.get("has_explicit_rects", 0):
        return gb, False

    adj = item["adj"]
    sig_weight: Dict[Tuple[int, int], float] = defaultdict(float)
    for u in range(nc, nc + nn_cnt):
        c_sig = np.nonzero(adj[0, :nc, u] > 0.0)[0]
        if 2 <= len(c_sig) <= 10:
            w = 5.0 if len(c_sig) <= 3 else 3.0
            for a_i in range(len(c_sig)):
                for b_i in range(a_i + 1, len(c_sig)):
                    u_c, v_c = int(c_sig[a_i]), int(c_sig[b_i])
                    if u_c > v_c:
                        u_c, v_c = v_c, u_c
                    sig_weight[(u_c, v_c)] += w
        c_pwr = np.nonzero(adj[1, :nc, u] > 0.0)[0]
        if 2 <= len(c_pwr) <= 10:
            for a_i in range(len(c_pwr)):
                for b_i in range(a_i + 1, len(c_pwr)):
                    u_c, v_c = int(c_pwr[a_i]), int(c_pwr[b_i])
                    if u_c > v_c:
                        u_c, v_c = v_c, u_c
                    sig_weight[(u_c, v_c)] += 0.4

    max_blk_cap = max(12, int(0.55 * nc))
    _, cnts = np.unique(gb, return_counts=True)
    too_big = bool(np.any(cnts > max_blk_cap))
    n_multi = int(np.sum(cnts >= 2))

    in_w = 0.0
    ex_w = 0.0
    for (u_c, v_c), w in sig_weight.items():
        if gb[u_c] == gb[v_c]:
            in_w += w
        else:
            ex_w += w

    coherent = (not too_big) and (n_multi >= 2) and ((in_w + ex_w == 0.0) or (in_w >= ex_w * 2.5))
    if coherent:
        return gb, False

    # Pure electrical-topological subcircuit community clustering (exact lab/sch_dataset.py:121-146)
    is_2pin = np.asarray(item["is_2pin_mask"], dtype=np.float32)
    comp_deg = (adj[0, :nc, nc:].sum(axis=1) + adj[1, :nc, nc:].sum(axis=1) + adj[2, :nc, nc:].sum(axis=1))
    parent = list(range(nc))
    sizes = [1] * nc

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges: List[Tuple[float, float, int, int]] = []
    for (i, j), w in sig_weight.items():
        ic_bonus = 6.0 if (is_2pin[i] < 0.5 or is_2pin[j] < 0.5) else 0.0
        sc = round(w * 10.0 + ic_bonus, 3)
        if sc >= 20.0:
            deg_k = -float(comp_deg[i] + comp_deg[j])
            edges.append((sc, deg_k, i, j))

    edges.sort(reverse=True)
    for _, _, i, j in edges:
        ri, rj = _find(i), _find(j)
        if ri != rj and sizes[ri] + sizes[rj] <= 24:
            parent[rj] = ri
            sizes[ri] += sizes[rj]

    rmap: Dict[int, int] = {}
    new_gb = np.array([rmap.setdefault(_find(i), len(rmap)) for i in range(nc)], dtype=np.int64)
    return new_gb, True


def apply_coherent_rect_filter(items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Apply [P0-D2] coherent rectangle filter on training sheets (non-destructive shallow copy)."""
    out: List[Dict[str, Any]] = []
    n_explicit = 0
    n_reclustered = 0
    for it in items:
        if it.get("has_explicit_rects", 0):
            n_explicit += 1
            new_gb, changed = _recluster_coherent_blocks_from_adj(it)
            if changed:
                n_reclustered += 1
                it_copy = dict(it)
                it_copy["gt_blocks"] = new_gb
                it_copy["has_explicit_rects"] = 0
                out.append(it_copy)
                continue
        out.append(it)
    return out, {"explicit_rects_seen": n_explicit, "decorative_reclustered": n_reclustered}


def load_rag_sch_audit(
    rag_manifest: Optional[Path],
    gold_json_path: Optional[Path],
    flawed_grade_cutoff: float = 2.2,
    gold_grade_cutoff: float = 3.65,
) -> Tuple[Set[str], Set[str], Dict[str, Any]]:
    """Load hard-flawed (sch_tier=='flawed' or 0 < sch_grade < 2.2) and gold (>=3.65) board_ids."""
    flawed: Set[str] = set()
    gold: Set[str] = set()
    best_grade: Dict[str, float] = {}
    sources_used: List[str] = []

    if gold_json_path is not None and gold_json_path.is_file():
        sources_used.append(str(gold_json_path))
        obj = json.loads(gold_json_path.read_text(encoding="utf-8"))
        for b in obj.get("gold_boards") or []:
            nb = _norm_bid(b)
            if nb:
                gold.add(nb)
        for key in ("flawed_boards", "sch_flawed_boards"):
            fb = obj.get(key)
            if isinstance(fb, list):
                flawed.update(_norm_bid(x) for x in fb if _norm_bid(x))
            elif isinstance(fb, dict):
                for b, info in fb.items():
                    nb = _norm_bid(b)
                    if not nb:
                        continue
                    if isinstance(info, dict):
                        tiers = [str(t).lower() for t in (info.get("tiers") or [])]
                        st = str(info.get("sch_tier") or "").strip().lower()
                        sg = info.get("sch_grade", info.get("mean_sch_grade"))
                        if st == "flawed" or "flawed" in tiers or (isinstance(sg, (int, float)) and 0.0 < float(sg) < flawed_grade_cutoff):
                            flawed.add(nb)
                    else:
                        flawed.add(nb)

    def _ingest_rec(rec: Dict[str, Any]) -> None:
        src = rec.get("source") or {}
        bid = _norm_bid(src.get("board_id") or rec.get("board_id"))
        if not bid:
            return
        st = str(rec.get("sch_tier") or "").strip().lower()
        sg = rec.get("sch_grade")
        if sg is None:
            sg = rec.get("sch_grade_overall")
        if st == "flawed":
            flawed.add(bid)
        if isinstance(sg, (int, float)) and math.isfinite(float(sg)) and float(sg) > 0.0:
            sf = float(sg)
            if sf < flawed_grade_cutoff:
                flawed.add(bid)
            if sf > best_grade.get(bid, -1.0):
                best_grade[bid] = sf

    if rag_manifest is not None and rag_manifest.exists():
        sources_used.append(str(rag_manifest))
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
                for key in ("flawed_boards", "sch_flawed_boards"):
                    fb = obj.get(key)
                    if isinstance(fb, list):
                        flawed.update(_norm_bid(x) for x in fb if _norm_bid(x))
                    elif isinstance(fb, dict):
                        for b, info in fb.items():
                            nb = _norm_bid(b)
                            if not nb:
                                continue
                            if isinstance(info, dict):
                                st = str(info.get("sch_tier") or "").strip().lower()
                                tiers = [str(t).lower() for t in (info.get("tiers") or [])]
                                sg = info.get("sch_grade", info.get("mean_sch_grade"))
                                if st == "flawed" or "flawed" in tiers or (isinstance(sg, (int, float)) and 0.0 < float(sg) < flawed_grade_cutoff):
                                    flawed.add(nb)
                            else:
                                flawed.add(nb)
                for b in obj.get("gold_boards") or []:
                    nb = _norm_bid(b)
                    if nb:
                        gold.add(nb)

    for b, g in best_grade.items():
        if g >= gold_grade_cutoff and b not in flawed:
            gold.add(b)
    gold -= flawed

    return flawed, gold, {
        "sources": sources_used,
        "n_flawed_boards": len(flawed),
        "n_gold_boards": len(gold),
        "flawed_grade_cutoff": flawed_grade_cutoff,
        "gold_grade_cutoff": gold_grade_cutoff,
    }


def _is_item_flawed(it: Dict[str, Any], flawed_bids: Set[str], cutoff: float = 2.2) -> bool:
    bid = _norm_bid(it.get("board_id"))
    if bid and bid in flawed_bids:
        return True
    if str(it.get("sch_tier") or "").strip().lower() == "flawed":
        return True
    for k in ("sch_grade", "codex_sch_grade", "sch_grade_overall"):
        v = it.get(k)
        if isinstance(v, (int, float)) and math.isfinite(float(v)) and 0.0 < float(v) < cutoff:
            return True
    return False


def iter_node_budget_chunks(
    items: List[Dict[str, Any]],
    max_items: int = 24,
    max_nodes: int = 1250,
    rng: Optional[np.random.Generator] = None,
) -> List[List[Dict[str, Any]]]:
    if not items:
        return []
    indices = rng.permutation(len(items)).tolist() if rng is not None else list(range(len(items)))
    chunks: List[List[Dict[str, Any]]] = []
    macro = max(64, max_items * 8)
    for start in range(0, len(indices), macro):
        sub = indices[start : start + macro]
        sub.sort(key=lambda idx: int(items[idx]["node_feats"].shape[0]))
        cur: List[Dict[str, Any]] = []
        cur_nodes = 0
        for idx in sub:
            it = items[idx]
            n_it = int(it["node_feats"].shape[0])
            if cur and (len(cur) >= max_items or cur_nodes + n_it > max_nodes):
                chunks.append(cur)
                cur = []
                cur_nodes = 0
            cur.append(it)
            cur_nodes += n_it
        if cur:
            chunks.append(cur)
    if rng is not None and len(chunks) > 1:
        order = rng.permutation(len(chunks))
        chunks = [chunks[int(k)] for k in order]
    return chunks


def pack_layout_batch_v33(
    items: List[Dict[str, Any]],
    device: torch.device,
    pack_fn: Any,
    include_targets: bool = True,
) -> Dict[str, Any]:
    """[P0-D2] Per-sheet normalized block-pair weights with w_r = 1.0 everywhere (no 1.6 decorative-rect bias)."""
    batch = pack_fn(items, device, include_targets=include_targets)
    if not include_targets:
        return batch

    blk_norm_w: List[np.ndarray] = []
    n_blk_sheets = 0
    for (_, nc, _), _ in zip(batch["slices"], items):
        if nc < 2:
            continue
        n_pairs = (nc * (nc - 1)) // 2
        w_r = 1.0  # [P0-D2] Strictly uniform w_r = 1.0 (removed legacy 1.6 upweight on decorative rects)
        blk_norm_w.append(np.full((n_pairs,), w_r / float(n_pairs), dtype=np.float32))
        n_blk_sheets += 1

    batch["blk_norm_w"] = (
        torch.from_numpy(np.concatenate(blk_norm_w)).to(device) if blk_norm_w else None
    )
    batch["blk_sheet_w_sum"] = float(n_blk_sheets)
    batch["n_blk_sheets"] = int(n_blk_sheets)
    batch["blk_rect_weight"] = 1.0
    return batch


def _soft_spearman_axis_loss(pred: torch.Tensor, target: torch.Tensor, tau: float = 0.05) -> torch.Tensor:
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


def compute_batch_loss_v33(
    model: nn.Module,
    batch: Dict[str, Any],
    axis_weights: torch.Tensor,
    net_weights: torch.Tensor,
    device: torch.device,
    lambda_dir: float = 0.35,
    label_smoothing: float = 0.04,
    edge_drop: float = 0.12,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """v3.3 multitask loss: edge_drop + per-sheet normalized loss_blk (w_r=1.0) + label_smoothing=0.04."""
    adj_in = batch["adj"]
    if edge_drop > 0.0 and model.training:
        adj_in = adj_in * (torch.rand_like(adj_in) > edge_drop).float()

    bp_logits, flow_pred, pin_logits, net_logits, slot_pred = model(
        batch["node_feats"], adj_in, batch["pin_side_feats"], attn_mask=batch["attn_mask"]
    )

    # Head 1: Per-sheet normalized pairwise functional block affinity (w_r = 1.0 everywhere)
    if batch["blk_u"] is not None and batch["blk_norm_w"] is not None and batch["blk_sheet_w_sum"] > 0.0:
        sub_bp = bp_logits[batch["blk_u"], batch["blk_v"]]
        bce_pair = F.binary_cross_entropy_with_logits(sub_bp.float(), batch["blk_y"].float(), reduction="none")
        loss_blk = (bce_pair * batch["blk_norm_w"].float()).sum() / float(batch["blk_sheet_w_sum"])
    else:
        loss_blk = torch.tensor(0.0, device=device)

    # Head 2: V3 DAG-aligned flow loss in FP32
    gt_fl = batch["flow_target"].float()
    fl_pr = flow_pred.float()
    cidx = batch["comp_idx"]
    nidx = batch["net_idx"]
    loss_comp_huber = F.smooth_l1_loss(fl_pr[cidx], gt_fl[cidx], beta=0.04)
    loss_net_huber = (
        F.smooth_l1_loss(fl_pr[nidx], gt_fl[nidx], beta=0.04)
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
        pr_fc = fl_pr[s : s + nc]
        sr_x = _soft_spearman_axis_loss(pr_fc[:, 0], gt_fc[:, 0], tau=0.05)
        sr_y = _soft_spearman_axis_loss(pr_fc[:, 1], gt_fc[:, 1], tau=0.08)
        soft_rho_loss = soft_rho_loss + 0.5 * (sr_x + sr_y)
        n_rho += 1

        g_dir = torch.tensor(0.0, device=device)
        g_cnt = 0
        if gi < len(dag_px_list) and dag_px_list[gi].numel() > 0:
            ix, jx = dag_px_list[gi].unbind(1)
            g_dir = g_dir + F.relu(0.06 - (fl_pr[jx, 0] - fl_pr[ix, 0])).mean()
            g_cnt += 1
        if gi < len(dag_py_list) and dag_py_list[gi].numel() > 0:
            iy, jy = dag_py_list[gi].unbind(1)
            g_dir = g_dir + F.relu(0.06 - (fl_pr[jy, 1] - fl_pr[iy, 1])).mean()
            g_cnt += 1
        if g_cnt > 0:
            dir_margin_loss = dir_margin_loss + (g_dir / float(g_cnt))
            n_dir += 1

    loss_flow = loss_comp_huber + 0.1 * loss_net_huber
    if n_rho > 0:
        loss_flow = loss_flow + 0.6 * (soft_rho_loss / float(n_rho))
    if n_dir > 0 and lambda_dir > 0.0:
        loss_flow = loss_flow + float(lambda_dir) * (dir_margin_loss / float(n_dir))

    # Head 3: Pin-Axis Intent + Polarity + Mirror with mild label_smoothing=0.04 on CE heads
    pr_pin = pin_logits[cidx].float()
    m2p = batch["is_2pin_mask"].float()
    l_ax = (
        F.cross_entropy(
            pr_pin[:, :5],
            batch["axis_target"],
            weight=axis_weights.float(),
            reduction="none",
            label_smoothing=label_smoothing,
        )
        * (0.45 + 0.55 * m2p)
    ).mean()
    l_pol = (
        F.cross_entropy(
            pr_pin[:, 5:7],
            batch["pol_target"],
            reduction="none",
            label_smoothing=label_smoothing,
        )
        * (0.2 + 0.8 * m2p)
    ).mean()
    l_mir = (
        F.binary_cross_entropy_with_logits(pr_pin[:, 7], batch["mir_target"].float(), reduction="none")
        * (1.0 - m2p + 0.1)
    ).mean()
    loss_pin = l_ax + 0.5 * l_pol + 0.3 * l_mir

    # Head 4: Net Policy with mild label_smoothing=0.04
    if nidx.numel() > 0:
        loss_net = F.cross_entropy(
            net_logits[nidx].float(),
            batch["net_policy_target"],
            weight=net_weights.float(),
            label_smoothing=label_smoothing,
        )
    else:
        loss_net = torch.tensor(0.0, device=device)

    # Head 5: Slot Prior with mild label_smoothing=0.04 on attach_side CE
    pr_slot = slot_pred[cidx].float()
    l_side = F.cross_entropy(pr_slot[:, :4], batch["attach_side_target"], label_smoothing=label_smoothing)
    l_off = F.smooth_l1_loss(pr_slot[:, 4:], batch["slot_target"][:, 4:].float(), beta=0.1)
    loss_slot = 0.6 * l_side + 0.5 * l_off

    # [P0-D2] Balanced loss_blk weight (1.8) vs loss_flow (2.1), loss_pin (1.8), loss_net (1.6), loss_slot (0.8)
    total = 1.8 * loss_blk + 2.1 * loss_flow + 1.8 * loss_pin + 1.6 * loss_net + 0.8 * loss_slot
    return total, {
        "blk": float(loss_blk.item()),
        "flow": float(loss_flow.item()),
        "dir_margin": float((dir_margin_loss / max(1, n_dir)).item()),
        "pin": float(loss_pin.item()),
        "net": float(loss_net.item()),
        "slot": float(loss_slot.item()),
    }


def _verify_single_vs_batched_parity(model: nn.Module, items: List[Dict[str, Any]], pack_fn: Any) -> float:
    """Assert single-graph vs block-diagonal batched attn_mask parity < 1e-5."""
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    pair = items[:2]
    b = pack_fn(pair, torch.device("cpu"), include_targets=False)
    max_d = 0.0
    with torch.no_grad():
        bp_b, fl_b, pi_b, ne_b, sl_b = model_cpu(
            b["node_feats"], b["adj"], b["pin_side_feats"], attn_mask=b["attn_mask"]
        )
        for (s, nc, nn_cnt), it in zip(b["slices"], pair):
            n = nc + nn_cnt
            bp_s, fl_s, pi_s, ne_s, sl_s = model_cpu(
                torch.from_numpy(it["node_feats"]),
                torch.from_numpy(it["adj"]),
                torch.from_numpy(it["pin_side_feats"]),
            )
            max_d = max(
                max_d,
                float((bp_b[s : s + n, s : s + n] - bp_s).abs().max().item()),
                float((fl_b[s : s + n] - fl_s).abs().max().item()),
                float((pi_b[s : s + n] - pi_s).abs().max().item()),
                float((ne_b[s : s + n] - ne_s).abs().max().item()),
                float((sl_b[s : s + n] - sl_s).abs().max().item()),
            )
    assert max_d < 1e-5, f"Draft single vs batched parity violated: {max_d:.2e} >= 1e-5"
    return max_d


def _verify_onnx_contract(onnx_path: Path) -> Dict[str, Any]:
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
    bad_ops = sorted(set(ops) - PURE_SAFE_OPS)
    assert not bad_ops, f"Disallowed ONNX ops found: {bad_ops}"
    assert set(ops) == EXPECTED_DRAFT_OPS, (
        f"Draft ONNX op set mismatch: got {len(ops)} ops ({ops}), expected exact 22 ops ({sorted(EXPECTED_DRAFT_OPS)})"
    )
    return {
        "opset": opset,
        "num_ops": len(ops),
        "ops": ops,
        "inputs": ins,
        "outputs": outs,
        "bad_ops": bad_ops,
        "size_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3),
    }


def export_and_verify_onnx(
    model: nn.Module,
    sample_items: List[Dict[str, Any]],
    onnx_path: Path,
    n_parity: int = 30,
    run_bench: bool = True,
    max_diff_tol: float = 1e-4,
) -> Dict[str, Any]:
    """Device-parity safe export: deepcopies to CPU without mutating training model device."""
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    sg0 = sample_items[0]
    dnf = torch.from_numpy(sg0["node_feats"])
    dadj = torch.from_numpy(sg0["adj"])
    dpsf = torch.from_numpy(sg0["pin_side_feats"])

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = onnx_path.with_suffix(".onnx.tmp")
    export_kwargs: Dict[str, Any] = dict(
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
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model_cpu, (dnf, dadj, dpsf), str(tmp), **export_kwargs)
    os.replace(tmp, onnx_path)

    info = _verify_onnx_contract(onnx_path)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    max_diff = 0.0
    lat_ms: List[float] = []
    with torch.no_grad():
        for it in sample_items[:n_parity]:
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
                assert np.all(np.isfinite(b)), "Non-finite ONNX output!"
                max_diff = max(max_diff, float(np.max(np.abs(a.numpy() - b))))

    assert max_diff < max_diff_tol, f"PT vs ORT parity exceeded strict threshold ({max_diff_tol}): {max_diff}"
    info["onnx_path"] = str(onnx_path)
    info["max_diff_pt_vs_ort"] = float(max_diff)
    info["cpu_p50_ms_sheets"] = round(float(np.median(lat_ms)), 3) if lat_ms else 0.0

    if run_bench:
        rng = np.random.default_rng(42)
        syn_feed = {
            "node_feats": rng.standard_normal((57, 44), dtype=np.float32),
            "adj": np.clip(rng.standard_normal((8, 57, 57)), 0.0, 1.0).astype(np.float32),
            "pin_side_feats": rng.standard_normal((57, 12), dtype=np.float32),
        }
        for _ in range(5):
            sess.run(None, syn_feed)
        syn_times = []
        for _ in range(50):
            t0 = time.perf_counter()
            sess.run(None, syn_feed)
            syn_times.append((time.perf_counter() - t0) * 1000.0)
        info["cpu_p50_ms_n57"] = round(float(np.median(syn_times)), 3)
    return info


def _resolve_base(base_arg: str, dry_run: bool) -> Path:
    if base_arg:
        return Path(base_arg)
    if dry_run or not Path("/content").is_dir():
        return DEFAULT_LOCAL_BASE
    return Path("/content/next5_draft_v33")


def _import_v3_src_strict(base: Path):
    """[P0-D1] Strictly import production `SchLayoutGPS` ONLY from `v3_src/sch_models.py`."""
    for k in list(sys.modules):
        if k == "v3_src" or k.startswith("v3_src."):
            del sys.modules[k]
    candidates = [
        base,
        _OXME_CORE_DRAFT,
        DEFAULT_LOCAL_BASE,
    ]
    chosen: Optional[Path] = None
    for cand in candidates:
        if (cand / "v3_src" / "sch_models.py").is_file():
            chosen = cand
            break
    assert chosen is not None, f"Could not locate production v3_src/sch_models.py under {candidates}"
    p = str(chosen)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

    from v3_src.sch_models import SchLayoutGPS
    from v3_src.train_sch_layout import (
        _compute_class_weights,
        evaluate_layout,
        pack_layout_batch,
    )
    src_file = str(Path(inspect.getfile(SchLayoutGPS)).resolve()).replace("\\", "/").lower()
    assert src_file.endswith("/v3_src/sch_models.py"), f"[P0-D1] Refusing non-v3_src SchLayoutGPS: {src_file}"
    assert "pcb-sch-lab" not in src_file, f"[P0-D1] Divergent pcb-sch-lab SchLayoutGPS detected: {src_file}"
    return SchLayoutGPS, _compute_class_weights, evaluate_layout, pack_layout_batch, src_file


def _load_draft_ckpt(ckpt_path: Path, model: nn.Module, dev: torch.device) -> str:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for key in ("model_state", "model_state_dict", "state_dict"):
        if key in ck and isinstance(ck[key], dict):
            model.load_state_dict(ck[key], strict=True)
            model.to(dev)
            return key
    raise KeyError(f"Unrecognized Draft checkpoint keys in {ckpt_path}: {list(ck.keys())}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Draft v3.3 3-CAD Dual-Track (FT / Scratch) Trainer & ONNX Exporter")
    ap.add_argument("--track", choices=["ft", "scratch"], default="ft")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--base", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--init-ckpt", type=str, default="", help="FT parent checkpoint (default: <base>/ckpts/sch_layout_v3_best.pt)")
    ap.add_argument("--rag-manifest", type=str, default="", help="Optional RAG manifest (.jsonl, .json, or dir of .jsonl)")
    ap.add_argument("--epochs", type=int, default=0, help="0 => track default (ft=20, scratch=85)")
    ap.add_argument("--warmup-epochs", type=int, default=-1, help="-1 => track default (ft=2, scratch=4)")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--max-batch-nodes", type=int, default=1250)
    ap.add_argument("--lr-backbone", type=float, default=-1.0, help="<0 => track default (ft=2.5e-5, scratch=1.4e-3)")
    ap.add_argument("--lr-heads", type=float, default=-1.0, help="<0 => track default (ft=1.2e-4, scratch=1.4e-3)")
    ap.add_argument("--lr", type=float, default=-1.0, help="Uniform LR override (primarily for scratch)")
    ap.add_argument("--weight-decay", type=float, default=-1.0, help="<0 => track default (ft=1e-4, scratch=2.0e-3 on linear weights; 0 on norms/biases)")
    ap.add_argument("--edge-drop", type=float, default=-1.0, help="<0 => track default (ft=0.06, scratch=0.12)")
    ap.add_argument("--lambda-dir", type=float, default=0.35)
    ap.add_argument("--label-smoothing", type=float, default=0.04)
    ap.add_argument("--ema-decay", type=float, default=-1.0, help="<0 => track default (ft=0.996, scratch=0.997 w/ warmup)")
    ap.add_argument("--swa-last", type=int, default=-1, help="<0 => track default (ft=5, scratch=15)")
    ap.add_argument("--jlc-upsample", type=int, default=2)
    ap.add_argument("--gold-bonus", type=int, default=1)
    ap.add_argument("--flawed-grade-cutoff", type=float, default=2.2)
    ap.add_argument("--kicad-guard-tol", type=float, default=0.003)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--dry-run-cpu", action="store_true")
    args = ap.parse_args()

    is_scratch = args.track == "scratch"
    epochs = args.epochs if args.epochs > 0 else (85 if is_scratch else 20)
    warmup_epochs = args.warmup_epochs if args.warmup_epochs >= 0 else (4 if is_scratch else 2)
    if args.lr > 0:
        lr_backbone = args.lr
        lr_heads = args.lr
    else:
        lr_backbone = args.lr_backbone if args.lr_backbone > 0 else (1.4e-3 if is_scratch else 2.5e-5)
        lr_heads = args.lr_heads if args.lr_heads > 0 else (1.4e-3 if is_scratch else 1.2e-4)
    weight_decay = args.weight_decay if args.weight_decay >= 0 else (2.0e-3 if is_scratch else 1.0e-4)
    edge_drop = args.edge_drop if args.edge_drop >= 0 else (0.12 if is_scratch else 0.06)
    ema_decay = args.ema_decay if args.ema_decay > 0 else (0.997 if is_scratch else 0.996)
    swa_last = args.swa_last if args.swa_last >= 0 else (15 if is_scratch else 5)
    # [P1-D4] Keep SWA tail LR floor at 1e-4 on Scratch (0.05x on FT)
    min_lr_mult = (1e-4 / lr_heads) if (is_scratch and swa_last > 0) else ((4e-5 / lr_heads) if is_scratch else 0.05)

    t0 = time.monotonic()
    dev = _resolve_device(args.device, args.dry_run_cpu)
    rng = seed_all(args.seed)

    base = _resolve_base(args.base, args.dry_run_cpu)
    run_name = f"draft_v33_{args.track}"
    SchLayoutGPS, _compute_class_weights, evaluate_layout, pack_layout_batch, sch_models_file = _import_v3_src_strict(base)

    dev_label = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(
        f"[Draft v3.3 | track={args.track}] device={dev_label} | base={base} | "
        f"epochs={epochs} warmup={warmup_epochs} lr=({lr_backbone:.2e}/{lr_heads:.2e}) "
        f"wd_lin={weight_decay:.1e} edge_drop={edge_drop} ema={ema_decay}(warm={is_scratch}) "
        f"swa_last={swa_last} ls={args.label_smoothing} w_r=1.0 jlc_up={args.jlc_upsample}",
        flush=True,
    )

    data_dir = base / "data"
    k_tr_raw = pickle.loads((data_dir / "layout_v3_train.pkl").read_bytes())
    k_va = pickle.loads((data_dir / "layout_v3_val.pkl").read_bytes())
    k_te = pickle.loads((data_dir / "layout_v3_test.pkl").read_bytes())
    ad_tr_raw = pickle.loads((data_dir / "ad_draft_v3_train.pkl").read_bytes())
    ad_va = pickle.loads((data_dir / "ad_draft_v3_val.pkl").read_bytes())
    jlc_tr_raw = pickle.loads((data_dir / "jlc_draft_v3_train.pkl").read_bytes())
    jlc_va = pickle.loads((data_dir / "jlc_draft_v3_val.pkl").read_bytes())

    rag_path: Optional[Path] = Path(args.rag_manifest) if args.rag_manifest else None
    if rag_path is None:
        for cand in (data_dir / "rag_manifest.jsonl", data_dir / "codex_sch_audit.json", DEFAULT_LOCAL_RAG_DIR):
            if cand.exists():
                rag_path = cand
                break
    gold_p = data_dir / "codex_sch_gold_boards.json"
    flawed_bids, gold_bids, audit_info = load_rag_sch_audit(
        rag_path,
        gold_p if gold_p.is_file() else None,
        flawed_grade_cutoff=args.flawed_grade_cutoff,
        gold_grade_cutoff=3.65,
    )

    # 1. Hard anti-leakage assertions across ALL raw splits
    kr_tr = {_norm_repo(x.get("repo", "")) for x in k_tr_raw if x.get("repo")}
    kr_va = {_norm_repo(x.get("repo", "")) for x in k_va if x.get("repo")}
    kr_te = {_norm_repo(x.get("repo", "")) for x in k_te if x.get("repo")}
    kr_all = kr_tr | kr_va | kr_te
    ar_tr = {_norm_repo(x.get("repo", "")) for x in ad_tr_raw if x.get("repo")}
    ar_va = {_norm_repo(x.get("repo", "")) for x in ad_va if x.get("repo")}
    jr_tr = {_norm_repo(x.get("repo", "")) for x in jlc_tr_raw if x.get("repo")}
    jr_va = {_norm_repo(x.get("repo", "")) for x in jlc_va if x.get("repo")}

    assert len((ar_tr | ar_va) & kr_all) == 0, "LEAK: AD26 overlaps KiCad repos!"
    assert len((jr_tr | jr_va) & kr_all) == 0, "LEAK: JLC overlaps KiCad repos!"
    assert len((jr_tr | jr_va) & (ar_tr | ar_va)) == 0, "LEAK: JLC overlaps AD26 repos!"
    assert len(ar_tr & ar_va) == 0, "LEAK: AD26 train/val repo overlap!"
    assert len(jr_tr & jr_va) == 0, "LEAK: JLC train/val repo overlap!"
    assert len(kr_tr & kr_te) == 0, "LEAK: KiCad train/test repo overlap!"

    # 2. Hard flawed exclusion + [P0-D2] coherent rectangle filter strictly on training splits
    k_tr_ok = [it for it in k_tr_raw if not _is_item_flawed(it, flawed_bids, args.flawed_grade_cutoff)]
    ad_tr_ok = [it for it in ad_tr_raw if not _is_item_flawed(it, flawed_bids, args.flawed_grade_cutoff)]
    jlc_tr_ok = [it for it in jlc_tr_raw if not _is_item_flawed(it, flawed_bids, args.flawed_grade_cutoff)]
    flawed_dropped = {
        "kicad": len(k_tr_raw) - len(k_tr_ok),
        "ad26": len(ad_tr_raw) - len(ad_tr_ok),
        "jlc": len(jlc_tr_raw) - len(jlc_tr_ok),
    }

    k_tr, k_rect_stats = apply_coherent_rect_filter(k_tr_ok)
    ad_tr, ad_rect_stats = apply_coherent_rect_filter(ad_tr_ok)
    jlc_tr, jlc_rect_stats = apply_coherent_rect_filter(jlc_tr_ok)
    rect_filter_stats = {"kicad": k_rect_stats, "ad26": ad_rect_stats, "jlc": jlc_rect_stats}

    # 3. Build 3-CAD training pool (locked JLC 2x + Codex schematic-gold >=3.65 +1x)
    train_pool: List[Dict[str, Any]] = []
    k_gold_n = ad_gold_n = jlc_gold_n = 0
    for it in k_tr:
        train_pool.append(it)
        if args.gold_bonus > 0 and _norm_bid(it.get("board_id")) in gold_bids:
            k_gold_n += 1
            for _ in range(args.gold_bonus):
                train_pool.append(it)
    for it in ad_tr:
        train_pool.append(it)
        if args.gold_bonus > 0 and (bool(it.get("codex_sch_gold")) or _norm_bid(it.get("board_id")) in gold_bids):
            ad_gold_n += 1
            for _ in range(args.gold_bonus):
                train_pool.append(it)
    for it in jlc_tr:
        for _ in range(max(1, args.jlc_upsample)):
            train_pool.append(it)
        if args.gold_bonus > 0 and (bool(it.get("codex_sch_gold")) or _norm_bid(it.get("board_id")) in gold_bids):
            jlc_gold_n += 1
            for _ in range(args.gold_bonus):
                train_pool.append(it)

    print(
        f"[Data] KiCad(tr={len(k_tr)}/-{flawed_dropped['kicad']}, rect_clean={k_rect_stats['decorative_reclustered']}/{k_rect_stats['explicit_rects_seen']}, gold+={k_gold_n}, va={len(k_va)}, te={len(k_te)}) | "
        f"AD26(tr={len(ad_tr)}/-{flawed_dropped['ad26']}, gold+={ad_gold_n}, va={len(ad_va)}) | "
        f"JLC(tr={len(jlc_tr)}/-{flawed_dropped['jlc']} x{args.jlc_upsample}, rect_clean={jlc_rect_stats['decorative_reclustered']}/{jlc_rect_stats['explicit_rects_seen']}, gold+={jlc_gold_n}, va={len(jlc_va)}) "
        f"=> pool={len(train_pool)}",
        flush=True,
    )

    # 4. [P0-D1] Instantiate exact production SchLayoutGPS & hard-assert 1,825,050 params!
    model = SchLayoutGPS().to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == PROD_DRAFT_PARAMS, (
        f"[P0-D1] Parameter count mismatch: got {n_params:,}, expected exact production {PROD_DRAFT_PARAMS:,}!"
    )

    parent_label = "random_init"
    parent_sha = ""
    if not is_scratch:
        ckpt_path = Path(args.init_ckpt) if args.init_ckpt else (base / "ckpts" / "sch_layout_v3_best.pt")
        assert ckpt_path.is_file(), f"Missing FT parent checkpoint: {ckpt_path}"
        sd_key = _load_draft_ckpt(ckpt_path, model, dev)
        parent_label = str(ckpt_path.name)
        parent_sha = sha256(ckpt_path)
        print(f"[Model] Track FT loaded {ckpt_path.name} (key={sd_key}, sha={parent_sha[:16]})", flush=True)
    else:
        print("[Model] Track SCRATCH initialized random SchLayoutGPS from epoch 0", flush=True)
    print(f"[Model] Verified production v3_src SchLayoutGPS: params={n_params:,} ({sch_models_file})", flush=True)

    axis_w, net_w = _compute_class_weights(train_pool, dev)
    ema = ModelEMA(model, decay=ema_decay, warmup=is_scratch)
    swa = SWAAccumulator()
    opt, opt_stats = build_draft_optimizer(model, is_scratch, lr_backbone, lr_heads, weight_decay)
    print(f"[Opt] AdamW groups={opt_stats} (wd_lin={weight_decay}, wd_norm_bias_edge=0.0)", flush=True)

    def _eval_split(m: nn.Module, items: List[Dict[str, Any]]) -> Dict[str, float]:
        res = evaluate_layout(m, items, dev, batch_size=args.batch_size)
        res["score"] = composite_score(res)
        return res

    def _sel_3cad(kv: Dict[str, float], av: Dict[str, float], jv: Dict[str, float]) -> float:
        return 0.50 * kv["score"] + 0.30 * av["score"] + 0.20 * jv["score"]

    # --- DRY-RUN CPU VERIFICATION MODE ---
    if args.dry_run_cpu:
        print("[DryRun] Running 2-step 3-CAD CPU forward/backward + edge_drop + EMA + SWA + parity...", flush=True)
        ema_before = [p.detach().cpu().clone() for p in ema.shadow.parameters()]
        step_losses: List[float] = []
        step_gnorms: List[float] = []
        last_parts: Dict[str, float] = {}
        model.train()
        for step_i in range(2):
            mixed_items = [
                k_tr[(step_i * 2) % len(k_tr)],
                k_tr[(step_i * 2 + 1) % len(k_tr)],
                ad_tr[(step_i * 2) % len(ad_tr)],
                ad_tr[(step_i * 2 + 1) % len(ad_tr)],
                jlc_tr[(step_i * 2) % len(jlc_tr)],
                jlc_tr[(step_i * 2 + 1) % len(jlc_tr)],
            ]
            batch = pack_layout_batch_v33(mixed_items, dev, pack_layout_batch, include_targets=True)
            assert batch["blk_rect_weight"] == 1.0, f"Expected w_r=1.0, got {batch['blk_rect_weight']}"
            opt.zero_grad(set_to_none=True)
            loss, parts = compute_batch_loss_v33(
                model, batch, axis_w, net_w, dev,
                lambda_dir=args.lambda_dir,
                label_smoothing=args.label_smoothing,
                edge_drop=edge_drop,
            )
            assert torch.isfinite(loss), f"Non-finite dry-run loss at step {step_i}: {loss}"
            for pk, pv in parts.items():
                assert math.isfinite(pv), f"Non-finite loss part {pk}: {pv}"
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item())
            opt.step()
            eff_d = ema.update(model)
            swa.update(model)
            step_losses.append(float(loss.item()))
            step_gnorms.append(gnorm)
            last_parts = parts
            if is_scratch:
                assert eff_d < ema_decay, f"Expected Scratch EMA warmup decay < {ema_decay}, got {eff_d}"

        ema_delta_l2 = math.sqrt(
            sum(
                float((p_after.detach().cpu().float() - p_before.float()).square().sum().item())
                for p_after, p_before in zip(ema.shadow.parameters(), ema_before)
            )
        )
        assert ema.num_updates == 2 and ema_delta_l2 > 0.0, (
            f"EMA shadow did not update! updates={ema.num_updates}, delta_l2={ema_delta_l2}"
        )
        assert swa.count == 2
        swa_sd = swa.state_dict_like(model)
        assert all(torch.isfinite(v).all() for v in swa_sd.values())

        sb_diff = _verify_single_vs_batched_parity(ema.shadow, [k_va[0], ad_va[0]], pack_layout_batch)
        print(
            f"[DryRun] 2-step 3-CAD backward PASS: losses={[round(x, 4) for x in step_losses]} "
            f"gnorms={[round(x, 4) for x in step_gnorms]} parts={ {k: round(v, 4) for k, v in last_parts.items()} } "
            f"edge_drop={edge_drop} w_r=1.0 ema_updates={ema.num_updates}(d_eff={ema.last_effective_decay:.4f}) "
            f"ema_delta_l2={ema_delta_l2:.3e} swa_count={swa.count} single_vs_batch={sb_diff:.2e}",
            flush=True,
        )

        ev = {
            "kicad_val": _eval_split(ema.shadow, k_va[:16]),
            "kicad_test": _eval_split(ema.shadow, k_te[:16]),
            "ad_val": _eval_split(ema.shadow, ad_va[:16]),
            "jlc_val": _eval_split(ema.shadow, jlc_va[:16]),
        }
        for sp, mv in ev.items():
            print(
                f"  [DryRun EMA {sp:10s}] sc={mv['score']:.4f} pin2p={mv['pin_axis_2pin_acc']:.3f} "
                f"netF1={mv['net_policy_macro_f1']:.3f} blkAUC={mv['block_pair_auc']:.3f} rho={mv['flow_spearman_rho']:.3f}",
                flush=True,
            )

        def _run_export_check(target_dir: Path) -> Dict[str, Any]:
            onnx_p = target_dir / "sch_layout_gps_v3.onnx"
            mix_samples = [k_va[0], k_te[0], ad_va[0], ad_va[1], jlc_va[0], jlc_va[1]]
            ex = export_and_verify_onnx(ema.shadow, mix_samples, onnx_p, n_parity=6, run_bench=False, max_diff_tol=1e-4)
            ex["single_vs_batched_max_diff"] = sb_diff
            dry_report = {
                "name": run_name,
                "track": args.track,
                "dry_run_cpu": True,
                "parameters": n_params,
                "edge_drop": edge_drop,
                "blk_rect_weight": 1.0,
                "rect_filter_stats": rect_filter_stats,
                "opt_groups": opt_stats,
                "jlc_upsample": args.jlc_upsample,
                "label_smoothing": args.label_smoothing,
                "flawed_dropped": flawed_dropped,
                "step_losses": step_losses,
                "ema_updates": ema.num_updates,
                "ema_last_effective_decay": ema.last_effective_decay,
                "ema_delta_l2": ema_delta_l2,
                "swa_count": swa.count,
                "eval_subsets": ev,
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
            f"bad_ops={ex['bad_ops']} max_diff={ex['max_diff_pt_vs_ort']:.2e}",
            flush=True,
        )
        print(f"DRY_RUN_DRAFT_V33_{args.track.upper()}_OK ({time.monotonic() - t0:.1f}s)", flush=True)
        return 0

    # --- FULL COLAB CUDA TRAINING ---
    out_dir = Path(args.out_dir) if args.out_dir else (base / "out" / run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_pt = out_dir / "best.pt"
    onnx_out = out_dir / "sch_layout_gps_v3.onnx"
    metrics_out = out_dir / "metrics.json"

    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print("[Baseline] Evaluating initial model across ALL 4 splits...", flush=True)
    baseline = {
        "kicad_val": _eval_split(model, k_va),
        "kicad_test": _eval_split(model, k_te),
        "ad_val": _eval_split(model, ad_va),
        "jlc_val": _eval_split(model, jlc_va),
    }
    base_sel = _sel_3cad(baseline["kicad_val"], baseline["ad_val"], baseline["jlc_val"])
    print(
        f"[Baseline] kicad_val={baseline['kicad_val']['score']:.4f} | kicad_test={baseline['kicad_test']['score']:.4f} | "
        f"ad_val={baseline['ad_val']['score']:.4f} | jlc_val={baseline['jlc_val']['score']:.4f} | sel={base_sel:.4f}",
        flush=True,
    )

    def _lr_mult(step_frac: float) -> float:
        warm = max(0.0, float(warmup_epochs)) / max(1.0, float(epochs))
        if warm > 0.0 and step_frac < warm:
            return min_lr_mult + (1.0 - min_lr_mult) * (step_frac / warm)
        prog = min(1.0, max(0.0, (step_frac - warm) / max(1e-6, 1.0 - warm)))
        return min_lr_mult + (1.0 - min_lr_mult) * 0.5 * (1.0 + math.cos(math.pi * prog))

    best_sel = base_sel if not is_scratch else -float("inf")
    best_epoch = 0
    best_source = "baseline"
    best_val_snapshot = {
        "kicad_val": baseline["kicad_val"],
        "ad_val": baseline["ad_val"],
        "jlc_val": baseline["jlc_val"],
    }
    _atomic_torch_save(
        {
            "model_state": base_state,
            "val_metrics": best_val_snapshot,
            "epoch": 0,
            "source": best_source,
            "track": args.track,
            "lambda_dir": args.lambda_dir,
            "version": run_name,
        },
        best_pt,
    )

    swa_start_ep = max(1, epochs - swa_last + 1) if swa_last > 0 else (epochs + 1)
    history: List[Dict[str, Any]] = []
    parity_quick = k_va[:4] + ad_va[:4] + jlc_va[:2]
    interrupted = False

    def _save_best_peak(sd_cpu: Dict[str, torch.Tensor], ep: int, src: str, val_snap: Dict[str, Any], sel_v: float) -> None:
        _atomic_torch_save(
            {
                "model_state": sd_cpu,
                "val_metrics": val_snap,
                "epoch": ep,
                "source": src,
                "track": args.track,
                "lambda_dir": args.lambda_dir,
                "version": run_name,
                "sel_score": sel_v,
            },
            best_pt,
        )
        # Immediate peak ONNX export so mid-run preemption never loses the best deployable artifact
        tmp_m = SchLayoutGPS()
        tmp_m.load_state_dict(sd_cpu, strict=True)
        export_and_verify_onnx(tmp_m, parity_quick, onnx_out, n_parity=6, run_bench=False, max_diff_tol=1e-4)

    try:
        for ep in range(1, epochs + 1):
            t_ep = time.monotonic()
            model.train()
            chunks = iter_node_budget_chunks(train_pool, max_items=args.batch_size, max_nodes=args.max_batch_nodes, rng=rng)
            ep_losses: List[float] = []
            ep_parts: Dict[str, List[float]] = {k: [] for k in ("blk", "flow", "dir_margin", "pin", "net", "slot")}

            for ch_i, chunk in enumerate(chunks):
                frac = ((ep - 1) + (ch_i / max(1, len(chunks)))) / float(epochs)
                mult = _lr_mult(frac)
                for pg in opt.param_groups:
                    pg["lr"] = pg["base_lr"] * mult

                batch = pack_layout_batch_v33(chunk, dev, pack_layout_batch, include_targets=True)
                opt.zero_grad(set_to_none=True)
                loss, parts = compute_batch_loss_v33(
                    model, batch, axis_w, net_w, dev,
                    lambda_dir=args.lambda_dir,
                    label_smoothing=args.label_smoothing,
                    edge_drop=edge_drop,
                )
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite Draft v3.3 loss at ep={ep}, step={ch_i}: {loss}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                ema.update(model)

                ep_losses.append(float(loss.item()))
                for k in ep_parts:
                    ep_parts[k].append(float(parts.get(k, 0.0)))

            if ep >= swa_start_ep:
                swa.update(model)

            kv_raw, av_raw, jv_raw = _eval_split(model, k_va), _eval_split(model, ad_va), _eval_split(model, jlc_va)
            sel_raw = _sel_3cad(kv_raw, av_raw, jv_raw)

            kv_ema, av_ema, jv_ema = _eval_split(ema.shadow, k_va), _eval_split(ema.shadow, ad_va), _eval_split(ema.shadow, jlc_va)
            sel_ema = _sel_3cad(kv_ema, av_ema, jv_ema)

            cur_bb_lr = opt.param_groups[0]["lr"]
            cur_hd_lr = opt.param_groups[-1]["lr"]
            ep_rec = {
                "epoch": ep,
                "steps": len(chunks),
                "lr_backbone": round(cur_bb_lr, 8),
                "lr_heads": round(cur_hd_lr, 8),
                "loss": round(float(np.mean(ep_losses)), 4),
                "loss_parts": {k: round(float(np.mean(v)), 4) for k, v in ep_parts.items()},
                "raw": {"kicad_val": kv_raw, "ad_val": av_raw, "jlc_val": jv_raw, "sel_score": round(sel_raw, 6)},
                "ema": {"kicad_val": kv_ema, "ad_val": av_ema, "jlc_val": jv_ema, "sel_score": round(sel_ema, 6)},
                "ema_updates": ema.num_updates,
                "ema_effective_decay": round(ema.last_effective_decay, 6),
                "swa_count": swa.count,
                "elapsed_s": round(time.monotonic() - t_ep, 2),
            }
            history.append(ep_rec)

            marker = ""
            for cand_src, cand_sel, cand_kv, cand_av, cand_jv, cand_sd_fn in (
                ("raw", sel_raw, kv_raw, av_raw, jv_raw, lambda: {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}),
                ("ema", sel_ema, kv_ema, av_ema, jv_ema, ema.cpu_state_dict),
            ):
                kicad_ok = True if is_scratch else (cand_kv["score"] >= baseline["kicad_val"]["score"] - args.kicad_guard_tol)
                if kicad_ok and cand_sel > best_sel:
                    best_sel = cand_sel
                    best_epoch = ep
                    best_source = cand_src
                    best_val_snapshot = {"kicad_val": cand_kv, "ad_val": cand_av, "jlc_val": cand_jv}
                    _save_best_peak(cand_sd_fn(), ep, cand_src, best_val_snapshot, best_sel)
                    marker = f" *BEST({cand_src})*"

            print(
                f"Ep {ep:02d}/{epochs} ({ep_rec['elapsed_s']:.1f}s) loss={ep_rec['loss']:.4f} | "
                f"raw={sel_raw:.4f} (k={kv_raw['score']:.4f} ad={av_raw['score']:.4f} jlc={jv_raw['score']:.4f}) | "
                f"ema={sel_ema:.4f} (k={kv_ema['score']:.4f} ad={av_ema['score']:.4f} jlc={jv_ema['score']:.4f}) | "
                f"best={best_sel:.4f}[{best_source}]{marker}",
                flush=True,
            )
            dump_json(metrics_out, {"name": run_name, "track": args.track, "status": "running", "best_epoch": best_epoch, "best_source": best_source, "best_sel_score": round(best_sel, 6), "history": history})

        # Evaluate SWA checkpoint over final epochs
        swa_eval: Optional[Dict[str, Any]] = None
        if swa.count > 0:
            swa_sd = swa.state_dict_like(model)
            model.load_state_dict(swa_sd, strict=True)
            model.to(dev)
            kv_swa, av_swa, jv_swa = _eval_split(model, k_va), _eval_split(model, ad_va), _eval_split(model, jlc_va)
            sel_swa = _sel_3cad(kv_swa, av_swa, jv_swa)
            swa_eval = {
                "swa_count": swa.count,
                "kicad_val": kv_swa,
                "ad_val": av_swa,
                "jlc_val": jv_swa,
                "sel_score": round(sel_swa, 6),
            }
            kicad_ok = True if is_scratch else (kv_swa["score"] >= baseline["kicad_val"]["score"] - args.kicad_guard_tol)
            print(
                f"[SWA] count={swa.count} k={kv_swa['score']:.4f} ad={av_swa['score']:.4f} "
                f"jlc={jv_swa['score']:.4f} sel={sel_swa:.4f} (best={best_sel:.4f})",
                flush=True,
            )
            if kicad_ok and sel_swa > best_sel:
                best_sel = sel_swa
                best_epoch = epochs
                best_source = "swa"
                best_val_snapshot = {"kicad_val": kv_swa, "ad_val": av_swa, "jlc_val": jv_swa}
                _save_best_peak(swa_sd, epochs, "swa", best_val_snapshot, best_sel)
    except KeyboardInterrupt:
        interrupted = True
        print("[WARN] KeyboardInterrupt caught — finalizing best saved peak checkpoint & ONNX!", flush=True)
        swa_eval = None
    finally:
        # 5. Finalize evaluation & export of strictly best saved checkpoint (survives preemption!)
        best_ck = torch.load(best_pt, map_location="cpu", weights_only=False)
        model.load_state_dict(best_ck["model_state"], strict=True)
        model.to(dev)
        candidate = {
            "kicad_val": _eval_split(model, k_va),
            "kicad_test": _eval_split(model, k_te),
            "ad_val": _eval_split(model, ad_va),
            "jlc_val": _eval_split(model, jlc_va),
        }

        delta_l2 = math.sqrt(
            sum(
                float((best_ck["model_state"][k].detach().cpu().float() - base_state[k].detach().cpu().float()).square().sum().item())
                for k in base_state
            )
        )

        sb_diff = _verify_single_vs_batched_parity(model, [k_te[0], ad_va[0]], pack_layout_batch)
        parity_samples = k_te[:12] + ad_va[:12] + jlc_va[:6]
        export_info = export_and_verify_onnx(model, parity_samples, onnx_out, n_parity=30, run_bench=True, max_diff_tol=1e-4)
        export_info["single_vs_batched_max_diff"] = sb_diff

        deltas = {
            sp: {
                "score": round(candidate[sp]["score"] - baseline[sp]["score"], 4),
                "pin_axis_2pin_acc": round(candidate[sp]["pin_axis_2pin_acc"] - baseline[sp]["pin_axis_2pin_acc"], 4),
                "polarity_acc": round(candidate[sp]["polarity_acc"] - baseline[sp]["polarity_acc"], 4),
                "net_policy_macro_f1": round(candidate[sp]["net_policy_macro_f1"] - baseline[sp]["net_policy_macro_f1"], 4),
                "block_pair_auc": round(candidate[sp]["block_pair_auc"] - baseline[sp]["block_pair_auc"], 4),
                "flow_spearman_rho": round(candidate[sp]["flow_spearman_rho"] - baseline[sp]["flow_spearman_rho"], 4),
            }
            for sp in ("kicad_val", "kicad_test", "ad_val", "jlc_val")
        }

        report = {
            "name": run_name,
            "track": args.track,
            "status": "interrupted_finalized" if interrupted else "completed",
            "parent": parent_label,
            "parent_sha256": parent_sha,
            "sch_models_source": sch_models_file,
            "seed": args.seed,
            "device": dev_label,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": sys.version.split()[0],
            "parameters": n_params,
            "hyperparams": {
                "epochs": epochs,
                "warmup_epochs": warmup_epochs,
                "batch_size": args.batch_size,
                "max_batch_nodes": args.max_batch_nodes,
                "lr_backbone": lr_backbone,
                "lr_heads": lr_heads,
                "weight_decay_linear": weight_decay,
                "weight_decay_norm_bias_edge": 0.0,
                "edge_drop": edge_drop,
                "lambda_dir": args.lambda_dir,
                "label_smoothing": args.label_smoothing,
                "blk_rect_weight": 1.0,
                "ema_decay": ema_decay,
                "ema_warmup": is_scratch,
                "swa_last": swa_last,
                "jlc_upsample": args.jlc_upsample,
                "gold_bonus": args.gold_bonus,
                "flawed_grade_cutoff": args.flawed_grade_cutoff,
                "kicad_guard_tol": args.kicad_guard_tol,
            },
            "opt_groups": opt_stats,
            "rect_filter_stats": rect_filter_stats,
            "audit": audit_info,
            "data": {
                "kicad_train_raw": len(k_tr_raw),
                "kicad_train": len(k_tr),
                "kicad_train_gold_bonus": k_gold_n,
                "kicad_val": len(k_va),
                "kicad_test": len(k_te),
                "ad_train_raw": len(ad_tr_raw),
                "ad_train": len(ad_tr),
                "ad_train_gold_bonus": ad_gold_n,
                "ad_val": len(ad_va),
                "jlc_train_raw": len(jlc_tr_raw),
                "jlc_train": len(jlc_tr),
                "jlc_train_gold_bonus": jlc_gold_n,
                "jlc_val": len(jlc_va),
                "flawed_dropped": flawed_dropped,
                "train_pool_total": len(train_pool),
            },
            "baseline": baseline,
            "baseline_sel_score": round(base_sel, 6),
            "best_epoch": best_epoch,
            "best_source": best_source,
            "best_sel_score": round(best_sel, 6),
            "swa_eval": swa_eval if "swa_eval" in locals() else None,
            "candidate": candidate,
            "deltas_vs_parent": deltas,
            "delta_l2": round(delta_l2, 4),
            "history": history,
            "pt_path": str(best_pt),
            "pt_sha256": sha256(best_pt),
            "export": export_info,
            "onnx_sha256": sha256(onnx_out),
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        dump_json(metrics_out, report)
        print(f"\n=== DRAFT v3.3 ({args.track.upper()}) FINALIZED [winner={best_source} @ ep {best_epoch}] ===", flush=True)
        print("DELTAS vs INIT:", json.dumps(deltas, indent=2), flush=True)
        print(f"ONNX: {onnx_out} ({export_info['size_mb']} MB, n_ops={export_info['num_ops']}, max_diff={export_info['max_diff_pt_vs_ort']:.2e})", flush=True)
        print(f"Total elapsed: {report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
