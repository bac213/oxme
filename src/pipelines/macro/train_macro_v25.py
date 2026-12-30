# -*- coding: utf-8 -*-
"""Macro v2.5 (`macro_v25_3cad` — `BoardFlowHGv21CompactSch`) Dual-Track 2-Stage Trainer.

Patched per `SCRATCH_AUDIT_MACRO_MICRO.md` (`[M-P0-1]`, `[M-P0-2]`, `[M-P0-3]`, `[X-P0-7]`):
  - `[M-P0-1]` STRICT 2-Stage Decoupled Training (ZERO joint unfrozen `base_model + SchCrossAdapter`!):
      * Track A (`--track ft`):
          Stage A1 (`12 ep`, `force_drop_sch=True`, `base_model`-only unfrozen at `lr_base=1.5e-5`,
                    EMA `0.995`, step-1 `178/178` grad assertion via `BoardFlowHGv21CompactSchV25`)
          -> PERMANENTLY FREEZE `base_model` (`0.00e+00` delta asserted!)
          -> Stage A2 (`10 ep`, `SchCrossAdapter`-only at `lr_sch=8e-4`, `sch_dropout=0.30`, EMA `0.995`,
                       decoupled `aug_rng`/`shuf_rng`, Paper 8 §4.4 aux losses).
      * Track B (`--track scratch`, random-init 3-CAD foundation base — `B2b` DROPPED!):
          Stage B1 (`60 ep`, `force_drop_sch=True`, `BoardFlowHG` `hier_bounded`, `lr_b1=8e-4`,
                    EMA `0.996`, step-1 `178/178` grad assertion)
          -> PERMANENTLY FREEZE `base_model` (`0.00e+00` delta asserted!)
          -> Stage B2 (`20 ep`, `SchCrossAdapter`-only at `lr_b2=1.5e-3`, `sch_dropout=0.30`, EMA `0.995`,
                       decoupled `aug_rng`/`shuf_rng`, Paper 8 §4.4 aux losses).
  - `[M-P0-2]` `poseV2_eq` (`compute_c2_symmetry_pose_loss` + `0.25 * L_pad_align`) + `rot50_priormix` aug.
  - `[M-P0-3]` `0.40 * L_decoup` + area-utilization scaled `L_dens_8x8` + capped/degree-normalized `L_rect_ov`
               + Phase-2 `lam_q >= 0.75` + `S_macro` guard (`-0.10 * decoup_p95_ref/15 - 0.15 * oob_ref`)
               with fixed deterministic `ref4_damped` seed.
  - `[X-P0-7]` Line-1 CUDA assertion when `--device cuda` (never burns CU on CPU), immediate atomic
               best `.pt` + `.onnx` peak persistence, and `try/finally` disconnect protection.
  - 100% Production Opset-17 ONNX Contract (`boardflow_hg_v21_sch_compact.onnx`: 28 inputs, 3 outputs,
    40 ops, `6,852,854` bytes, PT/ORT `max_diff < 1e-4`, `lock_drift == 0`, `has_sch=0` bit-parity `0.00e+00`,
    and Same-Weights-Shuffle `Arm C` causal check).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch


SEED_DEFAULT = 261221

# Verified production ONNX contract (`packages/agent-assets/models/macro/boardflow_hg_v21_sch_compact.onnx`)
PROD_ONNX_INPUT_NAMES: List[str] = [
    "Xv", "Xu", "Xp", "b",
    "pad_comp", "pad_role", "pad_to_nc",
    "nc_comp", "nc_net", "nc_to_nm", "nm_net", "nc_same_mod_cnt",
    "net_type", "net_deg_pad", "net_deg_comp", "net_deg_mod",
    "group", "mod_board_id", "node_board_id",
    "lock_mask", "q_lock", "pose_lock",
    "Xs", "sch_valid", "sch_q", "sch_edge_index", "sch_edge_attr", "has_sch",
]
PROD_ONNX_OUTPUT_NAMES: List[str] = ["q_pred", "pose_logits", "halo_log_pred"]
PROD_ONNX_ALLOWED_OPS = {
    "Add", "And", "Cast", "Clip", "Concat", "Constant", "ConstantOfShape", "Div",
    "Equal", "Expand", "Gather", "Gemm", "Greater", "GreaterOrEqual", "IsInf",
    "IsNaN", "LayerNormalization", "Less", "LessOrEqual", "Log", "MatMul", "Mul",
    "Not", "OneHot", "Or", "Reciprocal", "ReduceMean", "ReduceSum", "Reshape",
    "ScatterElements", "Shape", "Sigmoid", "Slice", "Softplus", "Sqrt", "Squeeze",
    "Sub", "Tanh", "Unsqueeze", "Where",
}


# ---------------------------------------------------------------------------
# Utilities: Seeding, Atomic I/O, Hashing, Splits, EMA, LR Schedule
# ---------------------------------------------------------------------------

def seed_all(seed: int) -> np.random.Generator:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, Path):
        return str(obj)
    return obj


def dump_json(path: Path, obj: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(_sanitize_for_json(obj), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def atomic_export_onnx(model, sample_batch: Dict[str, torch.Tensor], onnx_path: Path, L) -> None:
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = onnx_path.with_suffix(".onnx.tmp")
    L.export_v21_compact_onnx(model, sample_batch, str(tmp))
    tmp.replace(onnx_path)


def repo_disjoint_split(items: List[Dict[str, Any]], get_repo, val_frac: float = 0.15, seed: int = SEED_DEFAULT):
    repos = sorted({str(get_repo(x) or "").strip().lower() for x in items})
    rng = random.Random(seed)
    rng.shuffle(repos)
    n_val = max(1, int(round(len(repos) * val_frac)))
    val_repos = set(repos[:n_val])
    tr = [x for x in items if str(get_repo(x) or "").strip().lower() not in val_repos]
    va = [x for x in items if str(get_repo(x) or "").strip().lower() in val_repos]
    return tr, va, sorted(val_repos)


def iter_batches(items: List[Any], bs: int, rng: np.random.Generator):
    ids = rng.permutation(len(items))
    for i in range(0, len(items), bs):
        yield [items[int(j)] for j in ids[i : i + bs]]


class ModelEMA:
    """EMA of trainable parameters (bit-exact passthrough on frozen parameters)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.step = 0
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().float().clone() if v.is_floating_point() else v.detach().clone()
            for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.step += 1
        d = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
        param_req_grad = {n: p.requires_grad for n, p in model.named_parameters()}
        msd = model.state_dict()
        for k, v in msd.items():
            if v.is_floating_point() and param_req_grad.get(k, True):
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())

    def state_dict_cpu(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}

    def load_into(self, model: torch.nn.Module) -> None:
        ref = model.state_dict()
        casted = {k: self.shadow[k].to(device=ref[k].device, dtype=ref[k].dtype) for k in ref}
        model.load_state_dict(casted, strict=True)


def make_warmup_cosine_lambda(warmup_epochs: int, total_epochs: int, min_lr_ratio: float = 0.05):
    def _lr_mult(ep_idx: int) -> float:
        if total_epochs <= 1:
            return 1.0
        w = max(0, min(warmup_epochs, total_epochs))
        if w > 0 and ep_idx < w:
            return float(ep_idx + 1) / float(w)
        start = max(1, w)
        denom = max(1, total_epochs - start)
        prog = min(1.0, max(0.0, float(ep_idx - start + 1) / float(denom)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return _lr_mult


# ---------------------------------------------------------------------------
# Dataset Loading, Codex Audit Filtering & Stratified Validation Subset
# ---------------------------------------------------------------------------

def _resolve_bundle(data_dir: Path, explicit: Optional[str], candidates: List[str], label: str) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"Explicit {label} bundle not found: {p}")
        return p
    for name in candidates:
        p = data_dir / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not find {label} bundle in {data_dir} (tried {candidates})")


def _bid_norm(board: Dict[str, Any]) -> str:
    s = str(board["meta"].get("board_id", "")).strip().lower()
    return s[3:] if s.startswith("ad_") else s


def _select_dry_run_subset(boards: List[Dict[str, Any]], n_want: int, need_both_sch: bool = False) -> List[Dict[str, Any]]:
    """Select small deterministic subset ensuring rich schematic edges, decoupling pairs & has_sch=0 coverage."""
    if len(boards) <= n_want:
        return list(boards)
    sch_dp = [
        b for b in boards
        if b["meta"].get("has_sch") and b["sch_edge_index"].size(1) > 0 and b["decoup_pairs"].numel() > 0
    ]
    sch_rich = [b for b in boards if b["meta"].get("has_sch") and b["sch_edge_index"].size(1) > 0]
    sch_any = [b for b in boards if b["meta"].get("has_sch")]
    no_sch = [b for b in boards if not b["meta"].get("has_sch")]

    picked: List[Dict[str, Any]] = []
    seen_ids = set()

    def _add(pool: List[Dict[str, Any]], k: int) -> None:
        for b in pool:
            if len(picked) >= n_want or k <= 0:
                break
            bid = id(b)
            if bid not in seen_ids:
                seen_ids.add(bid)
                picked.append(b)
                k -= 1

    if need_both_sch and no_sch:
        n_no = max(1, n_want // 2)
        n_sch = n_want - n_no
        _add(sch_dp, n_sch)
        _add(sch_rich, max(0, n_sch - len(picked)))
        _add(no_sch, n_no)
    else:
        _add(sch_dp, n_want)
        _add(sch_rich, n_want)
    _add(sch_any, n_want)
    _add(boards, n_want)
    return picked[:n_want]


def load_3cad_datasets(args: argparse.Namespace, M) -> Dict[str, Any]:
    """Load 3-CAD (KiCad + AD26 + JLC) datasets with anti-leakage checks & Codex visual filtering."""
    data_dir = Path(args.data_dir)
    k_path = _resolve_bundle(data_dir, args.kicad_bundle, ["boardflow_macro_v1.pt.gz"], "KiCad")
    ad_path = _resolve_bundle(
        data_dir,
        args.ad_bundle,
        [
            "ad_macro_boardflow_v23_waveab_5gate.pt.gz",
            "ad_macro_boardflow_v23_5gate.pt.gz",
            "ad_macro_boardflow_v22_5gate.pt.gz",
        ],
        "AD26",
    )
    jlc_path = _resolve_bundle(data_dir, args.jlc_bundle, ["jlc_macro_boardflow_v2.pt.gz"], "JLC")

    audit_path: Optional[Path] = None
    if args.audit_json:
        audit_path = Path(args.audit_json)
    elif (data_dir / "codex_visual_audit_boards.json").is_file():
        audit_path = data_dir / "codex_visual_audit_boards.json"

    k_max = 32 if args.dry_run_cpu else 0
    k_data = M.load_bundle(k_path)
    k_tr = M.unpack_split_to_boards(k_data["train"], max_boards=k_max)
    k_va = M.unpack_split_to_boards(k_data["val"], max_boards=k_max)
    k_te = M.unpack_split_to_boards(k_data["test"], max_boards=k_max)

    ad_data = M.load_bundle(ad_path)
    ad_va_raw = (
        M.unpack_split_to_boards(ad_data["val"], max_boards=0)
        if ("val" in ad_data and ad_data["val"] is not None)
        else []
    )
    if len(ad_va_raw) > 0:
        ad_tr = M.unpack_split_to_boards(ad_data["train"], max_boards=0)
        ad_va = ad_va_raw
        ad_val_repos = sorted({str(b["meta"].get("repo", "")).lower() for b in ad_va})
    else:
        ad_all = M.unpack_split_to_boards(ad_data["train"], max_boards=0)
        ad_tr, ad_va, ad_val_repos = repo_disjoint_split(
            ad_all, lambda b: b["meta"].get("repo", ""), val_frac=0.15, seed=args.seed
        )

    jlc_data = M.load_bundle(jlc_path)
    jlc_tr = M.unpack_split_to_boards(jlc_data["train"], max_boards=0)
    jlc_va = M.unpack_split_to_boards(jlc_data["val"], max_boards=0)
    jlc_val_repos = sorted({str(b["meta"].get("repo", "")).lower() for b in jlc_va})

    # Strict anti-leakage assertions
    ad_tr_r = {str(b["meta"].get("repo", "")).lower() for b in ad_tr}
    ad_va_r = {str(b["meta"].get("repo", "")).lower() for b in ad_va}
    jlc_tr_r = {str(b["meta"].get("repo", "")).lower() for b in jlc_tr}
    jlc_va_r = {str(b["meta"].get("repo", "")).lower() for b in jlc_va}
    assert not (ad_tr_r & ad_va_r), "AD macro repo leak between train & val"
    assert not (jlc_tr_r & jlc_va_r), "JLC macro repo leak between train & val"
    assert not ((ad_tr_r | ad_va_r) & (jlc_tr_r | jlc_va_r)), "AD vs JLC macro repo leak"

    # Codex visual audit filtering (TRAINING SPLITS ONLY — val/test untouched!)
    gold_bids = set()
    flawed_bids = set()
    if audit_path is not None and audit_path.is_file():
        audit_obj = json.loads(audit_path.read_text(encoding="utf-8"))
        for k, meta in audit_obj.get("gold_boards", {}).items():
            grade = float(meta.get("mean_pcb_grade", 4.0)) if isinstance(meta, dict) else 4.0
            if grade >= 3.65:
                gold_bids.add(str(k).strip().lower())
        for k in audit_obj.get("flawed_boards", {}):
            flawed_bids.add(str(k).strip().lower())

    def _filter_flawed(boards: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
        if not flawed_bids:
            return boards, 0
        kept = [b for b in boards if _bid_norm(b) not in flawed_bids]
        return kept, len(boards) - len(kept)

    k_tr, n_flaw_k = _filter_flawed(k_tr)
    ad_tr, n_flaw_ad = _filter_flawed(ad_tr)
    jlc_tr, n_flaw_jlc = _filter_flawed(jlc_tr)
    flawed_excluded = n_flaw_k + n_flaw_ad + n_flaw_jlc

    if args.dry_run_cpu:
        k_tr = _select_dry_run_subset(k_tr, 4, need_both_sch=True)
        ad_tr = _select_dry_run_subset(ad_tr, 4, need_both_sch=False)
        jlc_tr = _select_dry_run_subset(jlc_tr, 4, need_both_sch=False)
        k_va = _select_dry_run_subset(k_va, 4, need_both_sch=True)
        ad_va = _select_dry_run_subset(ad_va, 2, need_both_sch=False)
        jlc_va = _select_dry_run_subset(jlc_va, 2, need_both_sch=False)
        k_te = _select_dry_run_subset(k_te, 4, need_both_sch=True)

    gold_extra = [b for b in (list(k_tr) + list(ad_tr) + list(jlc_tr)) if _bid_norm(b) in gold_bids]
    train_pool = list(k_tr) + list(ad_tr) * args.ad_upsample + list(jlc_tr) * args.jlc_upsample + gold_extra

    return {
        "k_tr": k_tr, "k_va": k_va, "k_te": k_te,
        "ad_tr": ad_tr, "ad_va": ad_va, "ad_val_repos": ad_val_repos,
        "jlc_tr": jlc_tr, "jlc_va": jlc_va, "jlc_val_repos": jlc_val_repos,
        "gold_extra": gold_extra,
        "flawed_excluded": flawed_excluded,
        "flawed_breakdown": {"kicad": n_flaw_k, "ad26": n_flaw_ad, "jlc": n_flaw_jlc},
        "train_pool": train_pool,
        "paths": {
            "kicad": str(k_path),
            "ad26": str(ad_path),
            "jlc": str(jlc_path),
            "audit": str(audit_path) if audit_path else None,
        },
    }


def make_stratified_val_subset(
    k_va: List[Dict[str, Any]],
    ad_va: List[Dict[str, Any]],
    jlc_va: List[Dict[str, Any]],
    total_cap: int = 120,
    seed: int = SEED_DEFAULT,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], bool]:
    """Deterministic stratified val subset (0.45 KiCad / 0.30 AD26 / 0.25 JLC)."""
    if total_cap <= 0 or (len(k_va) + len(ad_va) + len(jlc_va)) <= total_cap:
        return k_va, ad_va, jlc_va, True

    rng = random.Random(seed + 777)
    n_k = min(len(k_va), max(1, int(round(total_cap * 0.45))))
    n_ad = min(len(ad_va), max(1, int(round(total_cap * 0.30))))
    n_jlc = min(len(jlc_va), max(1, total_cap - n_k - n_ad))

    def _sample(arr: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
        if len(arr) <= n:
            return arr
        idxs = sorted(rng.sample(range(len(arr)), n))
        return [arr[i] for i in idxs]

    sk = _sample(k_va, n_k)
    sa = _sample(ad_va, n_ad)
    sj = _sample(jlc_va, n_jlc)
    is_full = (len(sk) == len(k_va)) and (len(sa) == len(ad_va)) and (len(sj) == len(jlc_va))
    return sk, sa, sj, is_full


# ---------------------------------------------------------------------------
# Evaluation, C_2 Pose Metric, Fixed-Seed ref4_damped, & Hardened S_macro
# ---------------------------------------------------------------------------

def compute_c2_pose_acc_boards(boards: List[Dict[str, Any]], poses: List[np.ndarray], L) -> float:
    """Physical C_2 pose accuracy across movable components (0/180 equiv on 2-pin R/C/L/FB)."""
    accs: List[float] = []
    for bd, p_pred in zip(boards, poses):
        mov = bd["lock_mask"].numpy() < 0.5
        if not mov.any():
            continue
        gt = bd["Y_pose"].numpy()[mov]
        pr = p_pred[mov]
        sym = L.compute_sym2pin_mask(bd["Xv"].float()).numpy()[mov]
        ok = (pr == gt) | (sym & (pr == (gt ^ 2)))
        accs.append(float(ok.mean()))
    return float(np.mean(accs)) if accs else 0.0


def summarize_macro_rows(M, rows: List[Dict[str, float]], pose_acc_c2: Optional[float] = None) -> Dict[str, Any]:
    v = M.summarize_metrics(rows)
    out: Dict[str, Any] = {
        "boards": len(rows),
        "mae": float(v["coord_mae_norm"]["mean"]),
        "mae_mm": float(v["coord_mae_mm"]["mean"]),
        "hpwl_median": float(v["hpwl_ratio"]["median"]),
        "overlap": float(v["overlap_comp_rate"]["mean"]),
        "oob": float(v["oob_rate"]["mean"]),
        "lock_max_mm": float(max((x["lock_drift_mm"] for x in rows), default=0.0)),
        "pose_acc": float(v["pose_acc_8"]["mean"]),
    }
    if pose_acc_c2 is not None:
        out["pose_acc_c2"] = round(float(pose_acc_c2), 4)
    if "decoup_p95_mm" in v:
        out["decoup_p95_mm"] = float(v["decoup_p95_mm"]["mean"])
        out["decoup_p95_median_mm"] = float(v["decoup_p95_mm"]["median"])
    else:
        out["decoup_p95_mm"] = 0.0
        out["decoup_p95_median_mm"] = 0.0
    if "thermal_peak" in v:
        out["thermal_peak"] = float(v["thermal_peak"]["mean"])
    if "halo_cov" in v:
        out["halo_cov"] = float(v["halo_cov"]["mean"])
    return out


def eval_boards_macro(
    M,
    L,
    model,
    boards: List[Dict[str, Any]],
    device: torch.device,
    refine: bool = True,
    refine_steps: int = 25,
    force_drop_sch: bool = False,
    shuffle_sch: bool = False,
    ref_seed: int = SEED_DEFAULT,
) -> Dict[str, Any]:
    """Deterministic raw + `ref4_damped` evaluation (fixed RNG seed before refiner!)."""
    model.eval()
    # Save and restore RNG states around deterministic eval so eval never perturbs train RNG
    py_state = random.getstate()
    np_state = np.random.get_state()
    try:
        random.seed(ref_seed)
        np.random.seed(ref_seed)
        preds = M.predict_v21_boards(
            model, boards, device, force_drop_sch=force_drop_sch, shuffle_sch=shuffle_sch
        )
        qs, ps, hs = [x[0] for x in preds], [x[1] for x in preds], [x[2] for x in preds]
        pose_c2 = compute_c2_pose_acc_boards(boards, ps, L)
        stats = summarize_macro_rows(
            M,
            [M.evaluate_single_placement(row, q, p, h) for row, q, p, h in zip(boards, qs, ps, hs)],
            pose_acc_c2=pose_c2,
        )
        if refine:
            random.seed(ref_seed)
            np.random.seed(ref_seed)
            ref_rows = M.eval_preds_ref(boards, qs, ps, hs, "ref4_damped", steps=refine_steps)
            stats["refined"] = summarize_macro_rows(M, ref_rows, pose_acc_c2=pose_c2)
        return stats
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def score_split_v25(stats: Dict[str, Any]) -> float:
    """`[M-P0-3]` Hardened per-CAD composite score including `decoup_p95_ref` and `oob_ref`."""
    ref = stats["refined"]
    decoup_ref = float(ref.get("decoup_p95_mm", 0.0) or 0.0)
    if math.isnan(decoup_ref) or math.isinf(decoup_ref):
        decoup_ref = 0.0
    return (
        -0.35 * float(ref["mae"])
        - 0.35 * float(ref["hpwl_median"])
        - 0.20 * float(ref["overlap"])
        - 0.10 * float(stats["overlap"])
        + 0.10 * float(stats["pose_acc"])
        - 0.10 * (decoup_ref / 15.0)
        - 0.15 * float(ref["oob"])
    )


def score_triple_v25(kv: Dict[str, Any], av: Dict[str, Any], jv: Dict[str, Any]) -> float:
    """`UPGRADE_PLAN_VNEXT.md` §1.2 + `[M-P0-3]` 3-CAD composite score."""
    return 0.45 * score_split_v25(kv) + 0.30 * score_split_v25(av) + 0.25 * score_split_v25(jv)


def run_same_weights_shuffle_audit(
    M,
    L,
    model,
    boards: List[Dict[str, Any]],
    device: torch.device,
    refine_steps: int,
    ref_seed: int,
) -> Dict[str, Any]:
    """`[M-P0-1]` Same-Weights-Shuffle (`Arm C`) causal check on `has_sch=1` boards + `has_sch=0` slice."""
    sch_boards = [b for b in boards if b["meta"].get("has_sch")]
    nosch_boards = [b for b in boards if not b["meta"].get("has_sch")]
    res: Dict[str, Any] = {"n_has_sch1": len(sch_boards), "n_has_sch0": len(nosch_boards)}
    if sch_boards:
        m_on = eval_boards_macro(M, L, model, sch_boards, device, refine=True, refine_steps=refine_steps, force_drop_sch=False, shuffle_sch=False, ref_seed=ref_seed)
        m_off = eval_boards_macro(M, L, model, sch_boards, device, refine=True, refine_steps=refine_steps, force_drop_sch=True, shuffle_sch=False, ref_seed=ref_seed)
        m_shuf = eval_boards_macro(M, L, model, sch_boards, device, refine=True, refine_steps=refine_steps, force_drop_sch=False, shuffle_sch=True, ref_seed=ref_seed)
        res["sch_on"] = m_on
        res["sch_off"] = m_off
        res["sch_shuffled"] = m_shuf
        res["delta_raw_mae_on_vs_off"] = round(m_on["mae"] - m_off["mae"], 6)
        res["delta_raw_mae_on_vs_shuf"] = round(m_on["mae"] - m_shuf["mae"], 6)
        res["delta_ref_mae_on_vs_shuf"] = round(m_on["refined"]["mae"] - m_shuf["refined"]["mae"], 6)
        res["delta_score_on_vs_shuf"] = round(score_split_v25(m_on) - score_split_v25(m_shuf), 6)
        res["real_sch_beats_shuffled_mae"] = bool(m_on["mae"] <= m_shuf["mae"] + 1e-9)
        res["real_sch_beats_shuffled_score"] = bool(score_split_v25(m_on) >= score_split_v25(m_shuf) - 1e-9)
    if nosch_boards:
        res["has_sch0_slice"] = eval_boards_macro(M, L, model, nosch_boards, device, refine=True, refine_steps=refine_steps, force_drop_sch=False, shuffle_sch=False, ref_seed=ref_seed)
    return res


# ---------------------------------------------------------------------------
# Generic Decoupled Stage Training Loop (`[M-P0-1]`, `[M-P0-2]`, `[M-P0-3]`, `[X-P0-7]`)
# ---------------------------------------------------------------------------

def run_training_stage(
    stage_name: str,
    model,
    train_pool: List[Dict[str, Any]],
    val_sub: Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], bool],
    val_full: Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]],
    device: torch.device,
    epochs: int,
    batch_size: int,
    param_groups: List[Dict[str, Any]],
    warmup_epochs: int,
    ema_decay: float,
    eval_every: int,
    refine_steps: int,
    seed: int,
    rot_prob: float,
    M,
    L,
    base_only: bool = False,
    verify_base_grad: bool = False,
    verify_adapter_grad: bool = False,
    top_k_full_eval: int = 3,
    on_new_peak: Optional[Callable[[Dict[str, torch.Tensor], int, float, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Train one decoupled stage with `rot50_priormix`, `L_pose_c2 + L_pad_align`, `L_decoup`, EMA, & immediate peak save."""
    rng = np.random.default_rng(seed)
    # Strictly decoupled RNG streams (`aug_rng` vs `shuf_rng`)
    aug_rng = random.Random(seed)
    shuf_rng = random.Random(seed + 99991)
    use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()

    fwd_keys_full = [k for k in inspect.signature(model.forward).parameters if k not in ("force_drop_sch", "return_aux")]
    trainable_params = [p for g in param_groups for p in g["params"] if p.requires_grad]
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, make_warmup_cosine_lambda(warmup_epochs, epochs, min_lr_ratio=0.05))
    ema = ModelEMA(model, decay=ema_decay)

    k_sub, ad_sub, jlc_sub, sub_is_full = val_sub
    k_va, ad_va, jlc_va = val_full

    stage_t0 = time.monotonic()
    history: List[Dict[str, Any]] = []
    grad_check_report: Optional[Dict[str, Any]] = None
    adapter_grad_report: Optional[Dict[str, Any]] = None
    top_candidates: List[Tuple[float, int, Dict[str, torch.Tensor], Dict[str, Any]]] = []
    best_sub_score = -float("inf")
    grad_checked = False

    print(
        f"\n--- [{stage_name}] epochs={epochs} bs={batch_size} pool={len(train_pool)} "
        f"trainable={sum(p.numel() for p in trainable_params):,} ema={ema_decay} "
        f"rot_prob={rot_prob} base_only={base_only} ---",
        flush=True,
    )

    for ep in range(1, epochs + 1):
        model.train()
        if not base_only:
            # Stage 2 (`adapter_only`): keep frozen `base_model` strictly in `.eval()`!
            model.base_model.eval()

        ep_stats_accum: Dict[str, List[float]] = {}
        for rows in iter_batches(train_pool, batch_size, rng):
            aug_rows = [
                L.augment_board_v25(
                    r, aug_rng, rot_prob=rot_prob, partial_lock_prob=0.25, shuffle_sch=False, shuf_rng=shuf_rng
                )
                for r in rows
            ]
            batch = L.collate_macro_batch_v25(aug_rows, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                # Always call `model(...)` directly so Stage A1/B1 explicitly exercises
                # `BoardFlowHGv21CompactSchV25.forward()`'s fixed `torch.set_grad_enabled(...)`!
                out = model(
                    **{k: batch[k] for k in fwd_keys_full},
                    force_drop_sch=base_only,
                    return_aux=(not base_only),
                )

            out_fp32 = {k: v.float() for k, v in out.items()}
            loss, lstats = L.compute_macro_loss_v25(
                out_fp32,
                batch,
                epoch=ep,
                total_epochs=epochs,
                include_sch_aux=(not base_only),
            )
            if not torch.isfinite(loss):
                raise ValueError(f"[{stage_name}] Non-finite loss at ep={ep}: {lstats}")
            for lk, lv in lstats.items():
                if not math.isfinite(lv):
                    raise ValueError(f"[{stage_name}] Non-finite loss component {lk}={lv} at ep={ep}")

            loss.backward()

            if verify_base_grad and not grad_checked:
                grad_check_report = L.check_backbone_gradients(model.base_model, assert_ok=True)
                grad_checked = True
                print(
                    f"  [{stage_name} STEP-1 GRAD CHECK PASS] base_model nonzero="
                    f"{grad_check_report['nonzero_grad_tensors']}/{grad_check_report['active_param_tensors']} "
                    f"(dead_last_net={grad_check_report['dead_last_layer_net_tensors']}) "
                    f"grad_l2={grad_check_report['grad_l2_norm']:.4e} "
                    f"mean_abs={grad_check_report['grad_mean_abs']:.4e}",
                    flush=True,
                )

            if verify_adapter_grad and not grad_checked:
                base_has_grad = [n for n, p in model.base_model.named_parameters() if p.grad is not None and p.grad.abs().sum().item() > 0]
                assert not base_has_grad, f"[{stage_name}] Frozen base_model leaked gradients: {base_has_grad[:5]}"
                ad_nz = 0
                ad_tot = 0
                ad_sq = 0.0
                for n, p in model.named_parameters():
                    if not n.startswith("base_model.") and p.requires_grad:
                        ad_tot += 1
                        if p.grad is not None and torch.isfinite(p.grad).all().item() and p.grad.abs().sum().item() > 0:
                            ad_nz += 1
                            ad_sq += float(p.grad.pow(2).sum().item())
                assert ad_nz > 0, f"[{stage_name}] Adapter received ZERO gradients!"
                adapter_grad_report = {
                    "base_leaked_grad_tensors": 0,
                    "adapter_nonzero_tensors": ad_nz,
                    "adapter_total_tensors": ad_tot,
                    "adapter_grad_l2": float(ad_sq ** 0.5),
                }
                grad_checked = True
                print(
                    f"  [{stage_name} STEP-1 ADAPTER CHECK PASS] base_leaked=0 | "
                    f"adapter nonzero={ad_nz}/{ad_tot} grad_l2={adapter_grad_report['adapter_grad_l2']:.4e}",
                    flush=True,
                )

            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True)
            opt.step()
            ema.update(model)

            for k, v in lstats.items():
                ep_stats_accum.setdefault(k, []).append(v)

        sched.step()
        ep_means = {k: float(np.mean(vs)) for k, vs in ep_stats_accum.items()}
        rec: Dict[str, Any] = {
            "epoch": ep,
            "lrs": [float(pg["lr"]) for pg in opt.param_groups],
            "train_loss": ep_means,
        }

        should_eval = (ep % max(1, eval_every) == 0) or (ep == epochs) or (epochs <= 2)
        if should_eval:
            live_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ema.load_into(model)
            kv = eval_boards_macro(M, L, model, k_sub, device, refine=True, refine_steps=refine_steps, force_drop_sch=base_only, ref_seed=seed)
            av = eval_boards_macro(M, L, model, ad_sub, device, refine=True, refine_steps=refine_steps, force_drop_sch=base_only, ref_seed=seed)
            jv = eval_boards_macro(M, L, model, jlc_sub, device, refine=True, refine_steps=refine_steps, force_drop_sch=base_only, ref_seed=seed)
            sc = score_triple_v25(kv, av, jv)
            ema_cpu = ema.state_dict_cpu()
            model.load_state_dict(live_state, strict=True)

            val_rec = {"k_val": kv, "ad_val": av, "jlc_val": jv, "score": sc, "is_full": sub_is_full}
            rec["val_subset"] = val_rec
            top_candidates.append((sc, ep, ema_cpu, val_rec))
            top_candidates.sort(key=lambda x: x[0], reverse=True)
            top_candidates = top_candidates[: max(1, top_k_full_eval)]

            # [X-P0-7] Immediate peak checkpoint (+ ONNX) persistence on every val peak!
            if sc > best_sub_score:
                best_sub_score = sc
                if on_new_peak is not None:
                    on_new_peak(ema_cpu, ep, sc, val_rec)

            print(
                f"  [{stage_name}] ep={ep:02d}/{epochs} ph={int(ep_means['phase'])} "
                f"loss={ep_means['loss']:.4f} (q={ep_means['L_q']:.4f} c2={ep_means['L_pose_c2']:.3f} "
                f"pa={ep_means['L_pad_align']:.3f} dp={ep_means['L_decoup']:.4f} "
                f"ov={ep_means['L_rect_ov']:.4f} dens={ep_means['L_dens_8x8']:.4f}) | "
                f"S={sc:.4f} | ref_hpwl(K/A/J)={kv['refined']['hpwl_median']:.3f}/{av['refined']['hpwl_median']:.3f}/{jv['refined']['hpwl_median']:.3f} "
                f"dp95(K/A/J)={kv['refined']['decoup_p95_mm']:.1f}/{av['refined']['decoup_p95_mm']:.1f}/{jv['refined']['decoup_p95_mm']:.1f} "
                f"poseC2(K/A/J)={kv['pose_acc_c2']:.3f}/{av['pose_acc_c2']:.3f}/{jv['pose_acc_c2']:.3f}",
                flush=True,
            )
        else:
            print(
                f"  [{stage_name}] ep={ep:02d}/{epochs} ph={int(ep_means['phase'])} "
                f"loss={ep_means['loss']:.4f} (q={ep_means['L_q']:.4f} c2={ep_means['L_pose_c2']:.3f} "
                f"pa={ep_means['L_pad_align']:.3f} dp={ep_means['L_decoup']:.4f} "
                f"ov={ep_means['L_rect_ov']:.4f} dens={ep_means['L_dens_8x8']:.4f})",
                flush=True,
            )

        history.append(rec)

    # Full-val selection over top-K checkpoints (skipped if subset already equaled full val!)
    best_full_score = -float("inf")
    best_epoch = -1
    best_state_cpu: Optional[Dict[str, torch.Tensor]] = None
    best_full_metrics: Optional[Dict[str, Any]] = None
    top_k_summary: List[Dict[str, Any]] = []

    for sub_sc, ep_cand, sd_cpu, sub_metrics in top_candidates:
        if sub_is_full:
            full_sc = sub_sc
            full_metrics = sub_metrics
        else:
            model.load_state_dict({k: v.to(device) for k, v in sd_cpu.items()}, strict=True)
            kv = eval_boards_macro(M, L, model, k_va, device, refine=True, refine_steps=refine_steps, force_drop_sch=base_only, ref_seed=seed)
            av = eval_boards_macro(M, L, model, ad_va, device, refine=True, refine_steps=refine_steps, force_drop_sch=base_only, ref_seed=seed)
            jv = eval_boards_macro(M, L, model, jlc_va, device, refine=True, refine_steps=refine_steps, force_drop_sch=base_only, ref_seed=seed)
            full_sc = score_triple_v25(kv, av, jv)
            full_metrics = {"k_val": kv, "ad_val": av, "jlc_val": jv, "score": full_sc, "is_full": True}
        top_k_summary.append({"epoch": ep_cand, "subset_score": sub_sc, "full_score": full_sc})
        if full_sc > best_full_score:
            best_full_score = full_sc
            best_epoch = ep_cand
            best_state_cpu = sd_cpu
            best_full_metrics = full_metrics

    assert best_state_cpu is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state_cpu.items()}, strict=True)
    if on_new_peak is not None:
        on_new_peak(best_state_cpu, best_epoch, best_full_score, best_full_metrics or {})

    print(
        f"  [{stage_name} DONE] best_ep={best_epoch} full_S={best_full_score:.4f} "
        f"elapsed={time.monotonic() - stage_t0:.1f}s",
        flush=True,
    )

    return {
        "stage": stage_name,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_score": best_full_score,
        "best_val": best_full_metrics,
        "best_state_cpu": best_state_cpu,
        "top_k_selection": top_k_summary,
        "grad_check": grad_check_report,
        "adapter_grad_check": adapter_grad_report,
        "history": history,
        "elapsed_s": round(time.monotonic() - stage_t0, 2),
    }


# ---------------------------------------------------------------------------
# Production ONNX Export, Contract Assertion, PT/ORT & has_sch=0 Parity
# ---------------------------------------------------------------------------

def export_and_verify_macro_onnx(
    model,
    k_va: List[Dict[str, Any]],
    ad_va: List[Dict[str, Any]],
    jlc_va: List[Dict[str, Any]],
    onnx_path: Path,
    M,
    L,
) -> Dict[str, Any]:
    import onnx
    import onnxruntime as ort

    model_cpu = model.to("cpu").eval()
    fwd_keys = [k for k in inspect.signature(model_cpu.forward).parameters if k not in ("force_drop_sch", "return_aux")]
    base_keys = [
        k for k in inspect.signature(model_cpu.base_model.forward).parameters
        if k not in ("Xs", "sch_valid", "sch_q", "sch_edge_index", "sch_edge_attr", "has_sch", "force_drop_sch", "return_diags")
    ]

    sample_bd = next(
        (x for x in (k_va + ad_va + jlc_va) if x["meta"].get("has_sch") and x["sch_edge_index"].size(1) > 0),
        k_va[0],
    )
    sample_batch = M.collate_macro_batch([sample_bd], device=torch.device("cpu"))
    atomic_export_onnx(model_cpu, sample_batch, onnx_path, L)

    om = onnx.load(str(onnx_path))
    onnx.checker.check_model(om)

    opset_versions = [op.version for op in om.opset_import]
    in_names = [i.name for i in om.graph.input]
    out_names = [o.name for o in om.graph.output]
    op_types = sorted({n.op_type for n in om.graph.node})
    extra_ops = sorted(set(op_types) - PROD_ONNX_ALLOWED_OPS)
    file_bytes = onnx_path.stat().st_size

    assert 17 in opset_versions, f"Expected Opset 17, got {opset_versions}"
    assert in_names == PROD_ONNX_INPUT_NAMES, f"ONNX input mismatch! Actual={len(in_names)} Expected={len(PROD_ONNX_INPUT_NAMES)}"
    assert out_names == PROD_ONNX_OUTPUT_NAMES, f"ONNX output mismatch! Actual={out_names}"
    assert not extra_ops, f"Unexpected ONNX ops outside production 40-op envelope: {extra_ops}"

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    ort_in_names = [i.name for i in sess.get_inputs()]
    wrapper = L.BoardFlowHGv21OnnxWrapper(model_cpu).eval()

    check_boards = k_va[:10] + ad_va[:10] + jlc_va[:10]
    pt_ort_diffs: List[float] = []
    onnx_lock_drifts: List[float] = []
    has_sch0_pt_vs_drop_diffs: List[float] = []
    has_sch0_pt_vs_base_diffs: List[float] = []
    has_sch0_ort_vs_base_diffs: List[float] = []
    pose_sch_invariance_diffs: List[float] = []

    with torch.no_grad():
        for row in check_boards:
            b = M.collate_macro_batch([row], device=torch.device("cpu"))
            out_pt = wrapper(*(b[k] for k in fwd_keys))
            out_ort = sess.run(None, {k: b[k].numpy() for k in ort_in_names})
            diff = max(float(np.max(np.abs(y.numpy() - a))) for y, a in zip(out_pt, out_ort))
            pt_ort_diffs.append(diff)

            lk = b["lock_mask"].numpy() > 0.5
            if lk.any():
                lk_d = float(np.max(np.abs(out_ort[0][lk] - b["q_lock"].numpy()[lk])))
                onnx_lock_drifts.append(lk_d)

            b_zero = dict(b)
            b_zero["has_sch"] = torch.zeros_like(b["has_sch"])

            out_sch0 = model_cpu(**{k: b_zero[k] for k in fwd_keys}, force_drop_sch=False, return_aux=False)
            out_drop = model_cpu(**{k: b[k] for k in fwd_keys}, force_drop_sch=True, return_aux=False)
            out_base = model_cpu.base_model(**{k: b[k] for k in base_keys}, force_drop_sch=True, return_diags=False)
            out_ort_sch0 = sess.run(None, {k: b_zero[k].numpy() for k in ort_in_names})

            d_drop = max(float(torch.max(torch.abs(out_sch0[t] - out_drop[t])).item()) for t in PROD_ONNX_OUTPUT_NAMES)
            d_base = max(float(torch.max(torch.abs(out_sch0[t] - out_base[t])).item()) for t in PROD_ONNX_OUTPUT_NAMES)
            d_ort_base = max(float(np.max(np.abs(out_base[t].numpy() - a))) for t, a in zip(PROD_ONNX_OUTPUT_NAMES, out_ort_sch0))
            d_pose_inv = float(torch.max(torch.abs(out_pt[1] - out_sch0["pose_logits"])).item())

            has_sch0_pt_vs_drop_diffs.append(d_drop)
            has_sch0_pt_vs_base_diffs.append(d_base)
            has_sch0_ort_vs_base_diffs.append(d_ort_base)
            pose_sch_invariance_diffs.append(d_pose_inv)

    max_pt_ort = max(pt_ort_diffs)
    max_lock_drift = max(onnx_lock_drifts) if onnx_lock_drifts else 0.0
    max_sch0_drop = max(has_sch0_pt_vs_drop_diffs)
    max_sch0_base = max(has_sch0_pt_vs_base_diffs)
    max_sch0_ort_base = max(has_sch0_ort_vs_base_diffs)
    max_pose_inv = max(pose_sch_invariance_diffs)

    assert max_pt_ort < 1e-4, f"PT vs ORT parity FAILED: {max_pt_ort:.3e} >= 1e-4"
    assert max_lock_drift == 0.0, f"ONNX lock drift FAILED: {max_lock_drift:.3e}"
    assert max_sch0_drop == 0.0, f"has_sch=0 vs force_drop_sch parity FAILED: {max_sch0_drop:.3e}"
    assert max_sch0_base == 0.0, f"has_sch=0 vs base_model parity FAILED: {max_sch0_base:.3e}"
    assert max_sch0_ort_base < 1e-4, f"has_sch=0 ORT vs base_model parity FAILED: {max_sch0_ort_base:.3e}"
    assert max_pose_inv == 0.0, f"pose_logits schematic invariance FAILED: {max_pose_inv:.3e}"

    return {
        "onnx_path": str(onnx_path),
        "onnx_sha256": sha256_file(onnx_path),
        "size_bytes": file_bytes,
        "size_mb": round(file_bytes / (1024 * 1024), 3),
        "opset": opset_versions,
        "num_inputs": len(in_names),
        "input_names": in_names,
        "output_names": out_names,
        "op_count": len(op_types),
        "op_types": op_types,
        "cases_checked": len(check_boards),
        "max_diff_pt_vs_ort": max_pt_ort,
        "onnx_max_lock_drift_norm": max_lock_drift,
        "has_sch0_max_diff_pt_vs_drop": max_sch0_drop,
        "has_sch0_max_diff_pt_vs_base": max_sch0_base,
        "has_sch0_max_diff_ort_vs_base": max_sch0_ort_base,
        "pose_sch_invariance_max_diff": max_pose_inv,
    }


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Macro v2.5 Patched 2-Stage Decoupled (FT + Scratch) 3-CAD Trainer.")
    parser.add_argument("--track", type=str, choices=["ft", "scratch"], default="ft", help="Training track: ft (Track A) or scratch (Track B).")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with KiCad, AD26, JLC macro .pt.gz bundles & optional codex audit JSON.")
    parser.add_argument("--kicad-bundle", type=str, default=None)
    parser.add_argument("--ad-bundle", type=str, default=None)
    parser.add_argument("--jlc-bundle", type=str, default=None)
    parser.add_argument("--audit-json", type=str, default=None)
    parser.add_argument("--parent-ckpt", type=str, default=None, help="Parent checkpoint (ckpt_armB_v21_compact.pt) required for --track ft.")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for best .pt, boardflow_hg_v21_sch_compact.onnx, and metrics.json.")
    parser.add_argument("--macro-lab-dir", type=str, default=None, help="Optional explicit path to tools/pcb-macro-lab.")

    # Locked default jlc_upsample=2
    parser.add_argument("--jlc-upsample", type=int, default=2, help="JLC training upsample factor (default 2 locked).")
    parser.add_argument("--ad-upsample", type=int, default=1, help="AD26 training upsample factor (default 1).")

    # [M-P0-1] Strict 2-Stage Decoupled Schedules
    parser.add_argument("--epochs", type=int, default=None, help="Optional Stage 1 epoch override (A1 or B1).")
    parser.add_argument("--a1-epochs", type=int, default=12, help="Track A Stage A1 base-only epochs (default 12).")
    parser.add_argument("--a2-epochs", type=int, default=10, help="Track A Stage A2 frozen-base adapter epochs (default 10).")
    parser.add_argument("--b1-epochs", type=int, default=60, help="Track B Stage B1 base-only epochs (default 60).")
    parser.add_argument("--b2-epochs", type=int, default=20, help="Track B Stage B2 frozen-base adapter epochs (default 20).")

    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr-base", type=float, default=1.5e-5, help="Track A Stage A1 base LR (default 1.5e-5 <= 2e-5).")
    parser.add_argument("--lr-sch", type=float, default=8e-4, help="Track A Stage A2 adapter LR (default 8e-4).")
    parser.add_argument("--lr-b1", type=float, default=8e-4, help="Track B Stage B1 base LR (default 8e-4).")
    parser.add_argument("--lr-b2", type=float, default=1.5e-3, help="Track B Stage B2 adapter LR (default 1.5e-3).")
    parser.add_argument("--sch-dropout", type=float, default=0.30, help="Adapter stage schematic dropout (default 0.30).")
    parser.add_argument("--rot-prob", type=float, default=0.50, help="rot50_priormix C4 rotation probability (default 0.50).")
    parser.add_argument("--ema-decay", type=float, default=0.995, help="EMA decay for A1/A2/B2 (default 0.995).")
    parser.add_argument("--b1-ema-decay", type=float, default=0.996, help="EMA decay for B1 base (default 0.996).")

    # Eval & Hardware
    parser.add_argument("--val-subset", type=int, default=120, help="Stratified val subset size for mid-training ref4_damped eval.")
    parser.add_argument("--eval-every", type=int, default=2, help="Eval frequency in epochs for A1/A2/B2 (default 2).")
    parser.add_argument("--b1-eval-every", type=int, default=5, help="Stage B1 eval frequency in epochs (default 5).")
    parser.add_argument("--refine-steps", type=int, default=25, help="ref4_damped steps (default 25).")
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, or cuda.")
    parser.add_argument("--dry-run-cpu", action="store_true", help="CPU-only end-to-end verification on tiny subset (1 epoch/stage).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # [X-P0-7] Line-1 Colab GPU assertion BEFORE loading datasets or burning CU!
    if args.dry_run_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        device = torch.device("cpu")
    elif args.device == "cuda":
        assert torch.cuda.is_available(), (
            f"FATAL [X-P0-7]: --device cuda requested but torch.cuda.is_available() is False! "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        if Path("/content").is_dir() and sys.platform == "linux":
            assert torch.cuda.is_available(), (
                f"FATAL [X-P0-7]: Running on Colab Linux without CUDA! "
                f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
            )
            device = torch.device("cuda")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.macro_lab_dir:
        os.environ["PCB_MACRO_LAB_DIR"] = str(Path(args.macro_lab_dir).resolve())

    this_dir = str(Path(__file__).resolve().parent)
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)

    import losses_macro_v25 as L
    from v21_closure import train_v21_compact as M

    seed_all(args.seed)
    t0 = time.monotonic()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"macro_v25_{args.track}_3cad"
    print(
        f"\n========== {run_name.upper()} (2-STAGE DECOUPLED | device={device} | "
        f"dry_run={args.dry_run_cpu} | jlc_upsample={args.jlc_upsample} | rot_prob={args.rot_prob}) ==========",
        flush=True,
    )

    ds = load_3cad_datasets(args, M)
    k_tr, k_va, k_te = ds["k_tr"], ds["k_va"], ds["k_te"]
    ad_tr, ad_va, ad_val_repos = ds["ad_tr"], ds["ad_va"], ds["ad_val_repos"]
    jlc_tr, jlc_va, jlc_val_repos = ds["jlc_tr"], ds["jlc_va"], ds["jlc_val_repos"]
    train_pool = ds["train_pool"]

    print(
        f"3-CAD splits: k_tr={len(k_tr)} ad_tr={len(ad_tr)}x{args.ad_upsample} "
        f"jlc_tr={len(jlc_tr)}x{args.jlc_upsample} codex_gold_extra={len(ds['gold_extra'])} "
        f"flawed_excluded={ds['flawed_excluded']} -> pool={len(train_pool)} | "
        f"k_va={len(k_va)} k_te={len(k_te)} ad_va={len(ad_va)} ({len(ad_val_repos)}r) "
        f"jlc_va={len(jlc_va)} ({len(jlc_val_repos)}r)",
        flush=True,
    )

    val_sub = make_stratified_val_subset(k_va, ad_va, jlc_va, total_cap=args.val_subset, seed=args.seed)
    val_full = (k_va, ad_va, jlc_va)

    bs = 8 if args.dry_run_cpu else args.batch_size
    ref_steps = 5 if args.dry_run_cpu else args.refine_steps

    pt_path = out_dir / f"{run_name}.pt"
    onnx_path = out_dir / "boardflow_hg_v21_sch_compact.onnx"
    metrics_path = out_dir / "metrics.json"

    sample_bd_onnx = next(
        (x for x in (k_va + ad_va + jlc_va) if x["meta"].get("has_sch") and x["sch_edge_index"].size(1) > 0),
        k_va[0],
    )
    sample_batch_cpu = M.collate_macro_batch([sample_bd_onnx], device=torch.device("cpu"))

    report: Dict[str, Any] = {
        "name": run_name,
        "track": args.track,
        "architecture_policy": "strict_2stage_decoupled_M_P0_1",
        "dry_run_cpu": bool(args.dry_run_cpu),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "seed": args.seed,
        "jlc_upsample": args.jlc_upsample,
        "ad_upsample": args.ad_upsample,
        "rot_prob": args.rot_prob,
        "sch_dropout": args.sch_dropout,
        "batch_size": bs,
        "refine_steps": ref_steps,
        "data_paths": ds["paths"],
        "splits": {
            "k_tr": len(k_tr), "k_va": len(k_va), "k_te": len(k_te),
            "ad_tr": len(ad_tr), "ad_va": len(ad_va), "ad_val_repos": len(ad_val_repos),
            "jlc_tr": len(jlc_tr), "jlc_va": len(jlc_va), "jlc_val_repos": len(jlc_val_repos),
            "codex_gold_extra": len(ds["gold_extra"]),
            "flawed_excluded": ds["flawed_excluded"],
            "flawed_breakdown": ds["flawed_breakdown"],
            "train_pool": len(train_pool),
        },
        "status": "running",
    }

    model = None
    best_state_cpu: Optional[Dict[str, torch.Tensor]] = None
    baseline_state: Optional[Dict[str, torch.Tensor]] = None
    final_exported = False

    def _persist_peak(
        save_pt: Path,
        stage_tag: str,
        also_export_onnx: bool,
    ) -> Callable[[Dict[str, torch.Tensor], int, float, Dict[str, Any]], None]:
        def _cb(sd_cpu: Dict[str, torch.Tensor], ep: int, sc: float, _m: Dict[str, Any]) -> None:
            nonlocal best_state_cpu
            if also_export_onnx:
                best_state_cpu = sd_cpu
            atomic_torch_save(
                {
                    "state_dict": sd_cpu,
                    "version": run_name,
                    "track": args.track,
                    "stage": stage_tag,
                    "epoch": ep,
                    "score": sc,
                    "seed": args.seed,
                    "jlc_upsample": args.jlc_upsample,
                    "ad_val_repos": ad_val_repos,
                    "jlc_val_repos": jlc_val_repos,
                },
                save_pt,
            )
            if also_export_onnx and model is not None:
                # Export ONNX on CPU clone so GPU training state is untouched
                tmp_m = L.build_v25_model_scratch(device=torch.device("cpu"))
                tmp_m.load_state_dict(sd_cpu, strict=True)
                tmp_m.eval()
                atomic_export_onnx(tmp_m, sample_batch_cpu, onnx_path, L)
                del tmp_m
            report["last_peak"] = {"stage": stage_tag, "epoch": ep, "score": sc}
            dump_json(metrics_path, report)
        return _cb

    try:
        if args.track == "ft":
            if not args.parent_ckpt:
                raise ValueError("--parent-ckpt is required for --track ft")
            parent_p = Path(args.parent_ckpt)
            if not parent_p.is_file():
                raise FileNotFoundError(f"Parent checkpoint not found: {parent_p}")

            a1_epochs = 1 if args.dry_run_cpu else (args.epochs if args.epochs is not None else args.a1_epochs)
            a2_epochs = 1 if args.dry_run_cpu else args.a2_epochs
            lr_a1 = args.lr_base
            lr_a2 = args.lr_sch

            model = L.build_v25_model_from_parent(
                parent_ckpt=parent_p,
                device=device,
                sch_dropout=args.sch_dropout,
                freeze_backbone=False,
            )
            baseline_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            base_kv = eval_boards_macro(M, L, model, k_va, device, refine=True, refine_steps=ref_steps, ref_seed=args.seed)
            base_av = eval_boards_macro(M, L, model, ad_va, device, refine=True, refine_steps=ref_steps, ref_seed=args.seed)
            base_jv = eval_boards_macro(M, L, model, jlc_va, device, refine=True, refine_steps=ref_steps, ref_seed=args.seed)
            base_sc = score_triple_v25(base_kv, base_av, base_jv)
            print(
                f"BASELINE parent ({parent_p.name}) | S={base_sc:.4f} | "
                f"ref_hpwl(K/A/J)={base_kv['refined']['hpwl_median']:.3f}/{base_av['refined']['hpwl_median']:.3f}/{base_jv['refined']['hpwl_median']:.3f} "
                f"dp95(K/A/J)={base_kv['refined']['decoup_p95_mm']:.1f}/{base_av['refined']['decoup_p95_mm']:.1f}/{base_jv['refined']['decoup_p95_mm']:.1f} "
                f"poseC2(K/A/J)={base_kv['pose_acc_c2']:.3f}/{base_av['pose_acc_c2']:.3f}/{base_jv['pose_acc_c2']:.3f}",
                flush=True,
            )

            base_params = list(model.base_model.parameters())
            sch_params = [p for n, p in model.named_parameters() if not n.startswith("base_model.")]
            report.update({
                "parent": str(parent_p),
                "parent_sha256": sha256_file(parent_p),
                "stage_epochs": {"a1": a1_epochs, "a2": a2_epochs},
                "lrs": {"a1_base": lr_a1, "a2_sch": lr_a2},
                "ema_decay": args.ema_decay,
                "param_counts": {
                    "base_model": sum(p.numel() for p in base_params),
                    "sch_adapter": sum(p.numel() for p in sch_params),
                },
                "baseline_val": {"k_val": base_kv, "ad_val": base_av, "jlc_val": base_jv, "score": base_sc},
            })
            dump_json(metrics_path, report)

            # Stage A1: Pure has_sch=0 base_model-only FT (`lr_base=1.5e-5`, 12 ep, EMA 0.995)
            model.set_train_stage("base_only")
            st_a1 = run_training_stage(
                stage_name="TrackA_StageA1_BaseOnly",
                model=model,
                train_pool=train_pool,
                val_sub=val_sub,
                val_full=val_full,
                device=device,
                epochs=a1_epochs,
                batch_size=bs,
                param_groups=[{"params": base_params, "lr": lr_a1, "weight_decay": 1e-4}],
                warmup_epochs=2,
                ema_decay=args.ema_decay,
                eval_every=1 if args.dry_run_cpu else args.eval_every,
                refine_steps=ref_steps,
                seed=args.seed + 11,
                rot_prob=args.rot_prob,
                M=M,
                L=L,
                base_only=True,
                verify_base_grad=True,
                verify_adapter_grad=False,
                top_k_full_eval=3,
                on_new_peak=_persist_peak(out_dir / "stage_a1_base_best.pt", "a1", also_export_onnx=False),
            )
            a1_state_cpu = st_a1.pop("best_state_cpu")
            report["stage_a1"] = st_a1
            dump_json(metrics_path, report)

            # Stage A2: PERMANENTLY FREEZE `base_model`, train ONLY `SchCrossAdapter` (`lr_sch=8e-4`, 10 ep, `sch_dropout=0.30`)
            model.set_train_stage("adapter_only")
            model.sch_dropout = args.sch_dropout
            sch_train_pool = [b for b in train_pool if b["meta"].get("has_sch")] or train_pool
            st_a2 = run_training_stage(
                stage_name="TrackA_StageA2_AdapterOnly",
                model=model,
                train_pool=sch_train_pool,
                val_sub=val_sub,
                val_full=val_full,
                device=device,
                epochs=a2_epochs,
                batch_size=bs,
                param_groups=[{"params": sch_params, "lr": lr_a2, "weight_decay": 1e-4}],
                warmup_epochs=1,
                ema_decay=args.ema_decay,
                eval_every=1 if args.dry_run_cpu else args.eval_every,
                refine_steps=ref_steps,
                seed=args.seed + 22,
                rot_prob=args.rot_prob,
                M=M,
                L=L,
                base_only=False,
                verify_base_grad=False,
                verify_adapter_grad=True,
                top_k_full_eval=3,
                on_new_peak=_persist_peak(pt_path, "a2", also_export_onnx=True),
            )
            best_state_cpu = st_a2.pop("best_state_cpu")
            base_delta_stage2 = max(
                float((a1_state_cpu[k] - best_state_cpu[k]).abs().max().item())
                for k in a1_state_cpu if k.startswith("base_model.")
            )
            assert base_delta_stage2 == 0.0, f"FATAL [M-P0-1]: Stage A2 mutated frozen base_model by {base_delta_stage2:.3e}!"
            report["stage_a2"] = st_a2
            report["stage2_base_model_max_delta"] = base_delta_stage2
            report["best_epoch"] = st_a2["best_epoch"]
            report["best_score"] = st_a2["best_score"]

        else:
            # Track B: Strict 2-Stage Random-Init 3-CAD Foundation Base (`B1` -> FREEZE -> `B2`; NO `B2b`!)
            b1_epochs = 1 if args.dry_run_cpu else (args.epochs if args.epochs is not None else args.b1_epochs)
            b2_epochs = 1 if args.dry_run_cpu else args.b2_epochs
            lr_b1 = args.lr_b1
            lr_b2 = args.lr_b2

            model = L.build_v25_model_scratch(
                device=device,
                hidden_dim=128,
                pin_dim=32,
                num_layers=4,
                sch_dim=32,
                edge_hidden=64,
                sch_dropout=args.sch_dropout,
                freeze_backbone=False,
            )
            base_params = list(model.base_model.parameters())
            sch_params = [p for n, p in model.named_parameters() if not n.startswith("base_model.")]
            report.update({
                "parent": "random_init",
                "stage_epochs": {"b1": b1_epochs, "b2": b2_epochs},
                "lrs": {"b1_base": lr_b1, "b2_sch": lr_b2},
                "ema_decays": {"b1": args.b1_ema_decay, "b2": args.ema_decay},
                "param_counts": {
                    "base_model": sum(p.numel() for p in base_params),
                    "sch_adapter": sum(p.numel() for p in sch_params),
                },
            })
            dump_json(metrics_path, report)

            # Stage B1: Pure has_sch=0 `BoardFlowHG` (`hier_bounded`, 60 ep, lr=8e-4, EMA 0.996)
            model.set_train_stage("base_only")
            st_b1 = run_training_stage(
                stage_name="TrackB_StageB1_BaseOnly",
                model=model,
                train_pool=train_pool,
                val_sub=val_sub,
                val_full=val_full,
                device=device,
                epochs=b1_epochs,
                batch_size=bs,
                param_groups=[{"params": base_params, "lr": lr_b1, "weight_decay": 1e-4}],
                warmup_epochs=3,
                ema_decay=args.b1_ema_decay,
                eval_every=1 if args.dry_run_cpu else args.b1_eval_every,
                refine_steps=ref_steps,
                seed=args.seed + 101,
                rot_prob=args.rot_prob,
                M=M,
                L=L,
                base_only=True,
                verify_base_grad=True,
                verify_adapter_grad=False,
                top_k_full_eval=3,
                on_new_peak=_persist_peak(out_dir / "stage_b1_base_best.pt", "b1", also_export_onnx=False),
            )
            b1_state_cpu = st_b1.pop("best_state_cpu")
            report["stage_b1"] = st_b1
            dump_json(metrics_path, report)

            # Stage B2: PERMANENTLY FREEZE `base_model`, train ONLY `SchCrossAdapter` (`lr_b2=1.5e-3`, 20 ep, `sch_dropout=0.30`)
            model.set_train_stage("adapter_only")
            model.sch_dropout = args.sch_dropout
            sch_train_pool = [b for b in train_pool if b["meta"].get("has_sch")] or train_pool
            st_b2 = run_training_stage(
                stage_name="TrackB_StageB2_AdapterOnly",
                model=model,
                train_pool=sch_train_pool,
                val_sub=val_sub,
                val_full=val_full,
                device=device,
                epochs=b2_epochs,
                batch_size=bs,
                param_groups=[{"params": sch_params, "lr": lr_b2, "weight_decay": 1e-4}],
                warmup_epochs=1,
                ema_decay=args.ema_decay,
                eval_every=1 if args.dry_run_cpu else args.eval_every,
                refine_steps=ref_steps,
                seed=args.seed + 202,
                rot_prob=args.rot_prob,
                M=M,
                L=L,
                base_only=False,
                verify_base_grad=False,
                verify_adapter_grad=True,
                top_k_full_eval=3,
                on_new_peak=_persist_peak(pt_path, "b2", also_export_onnx=True),
            )
            best_state_cpu = st_b2.pop("best_state_cpu")
            base_delta_stage2 = max(
                float((b1_state_cpu[k] - best_state_cpu[k]).abs().max().item())
                for k in b1_state_cpu if k.startswith("base_model.")
            )
            assert base_delta_stage2 == 0.0, f"FATAL [M-P0-1]: Stage B2 mutated frozen base_model by {base_delta_stage2:.3e}!"
            report["stage_b2"] = st_b2
            report["stage2_base_model_max_delta"] = base_delta_stage2
            report["best_epoch"] = st_b2["best_epoch"]
            report["best_score"] = st_b2["best_score"]

        # Persist final best .pt atomically
        assert best_state_cpu is not None
        atomic_torch_save(
            {
                "state_dict": best_state_cpu,
                "version": run_name,
                "track": args.track,
                "epoch": report["best_epoch"],
                "score": report["best_score"],
                "seed": args.seed,
                "jlc_upsample": args.jlc_upsample,
                "ad_val_repos": ad_val_repos,
                "jlc_val_repos": jlc_val_repos,
            },
            pt_path,
        )
        report["pt_path"] = str(pt_path)
        report["pt_sha256"] = sha256_file(pt_path)

        # Full 3-CAD Final Evaluation (raw + ref4_damped) + Same-Weights-Shuffle (`Arm C`) Causal Check
        if baseline_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in baseline_state.items()}, strict=True)
            report["baseline_k_test"] = eval_boards_macro(M, L, model, k_te, device, refine=True, refine_steps=ref_steps, ref_seed=args.seed)

        model.load_state_dict({k: v.to(device) for k, v in best_state_cpu.items()}, strict=True)
        cand_k_va = eval_boards_macro(M, L, model, k_va, device, refine=True, refine_steps=ref_steps, ref_seed=args.seed)
        cand_k_te = eval_boards_macro(M, L, model, k_te, device, refine=True, refine_steps=ref_steps, ref_seed=args.seed)
        cand_ad_va = eval_boards_macro(M, L, model, ad_va, device, refine=True, refine_steps=ref_steps, ref_seed=args.seed)
        cand_jlc_va = eval_boards_macro(M, L, model, jlc_va, device, refine=True, refine_steps=ref_steps, ref_seed=args.seed)
        report["candidate_final"] = {
            "k_val": cand_k_va,
            "k_test": cand_k_te,
            "ad_val": cand_ad_va,
            "jlc_val": cand_jlc_va,
            "val_score": score_triple_v25(cand_k_va, cand_ad_va, cand_jlc_va),
        }

        # [M-P0-1] Same-Weights-Shuffle causal audit across KiCad test + 3-CAD val
        report["causal_audit"] = {
            "kicad_test": run_same_weights_shuffle_audit(M, L, model, k_te, device, refine_steps=ref_steps, ref_seed=args.seed),
            "val_3cad": run_same_weights_shuffle_audit(M, L, model, k_va + ad_va + jlc_va, device, refine_steps=ref_steps, ref_seed=args.seed),
        }

        # Exact Opset-17 ONNX Export + Contract + PT/ORT + has_sch=0 Parity Verification
        report["export"] = export_and_verify_macro_onnx(
            model=model,
            k_va=k_va,
            ad_va=ad_va,
            jlc_va=jlc_va,
            onnx_path=onnx_path,
            M=M,
            L=L,
        )
        final_exported = True
        report["status"] = "completed"
        report["elapsed_s"] = round(time.monotonic() - t0, 2)
        dump_json(metrics_path, report)

        exp = report["export"]
        ca_val = report["causal_audit"]["val_3cad"]
        print(
            f"\n[{run_name.upper()} COMPLETE in {report['elapsed_s']}s] "
            f"val_S={report['candidate_final']['val_score']:.4f} | "
            f"stage2_base_delta={report['stage2_base_model_max_delta']:.2e} | "
            f"causal_val_dMAE(on-shuf)={ca_val.get('delta_raw_mae_on_vs_shuf', 0.0):+.6f} | "
            f"ONNX opset={exp['opset']} bytes={exp['size_bytes']} in={exp['num_inputs']} out={len(exp['output_names'])} ops={exp['op_count']} | "
            f"pt_vs_ort={exp['max_diff_pt_vs_ort']:.2e} "
            f"has_sch0_pt_base={exp['has_sch0_max_diff_pt_vs_base']:.2e} "
            f"has_sch0_ort_base={exp['has_sch0_max_diff_ort_vs_base']:.2e} "
            f"lock_drift={exp['onnx_max_lock_drift_norm']:.2e}",
            flush=True,
        )

    except BaseException as exc:
        report["status"] = f"interrupted: {type(exc).__name__}: {exc}"
        raise
    finally:
        # [X-P0-7] Disconnect protection: always flush metrics & export best checkpoint if not yet exported
        if not final_exported and best_state_cpu is not None and not onnx_path.is_file():
            try:
                tmp_m = L.build_v25_model_scratch(device=torch.device("cpu"))
                tmp_m.load_state_dict(best_state_cpu, strict=True)
                tmp_m.eval()
                atomic_export_onnx(tmp_m, sample_batch_cpu, onnx_path, L)
                report["emergency_onnx_exported"] = True
            except Exception as e:
                report["emergency_onnx_error"] = str(e)
        report["elapsed_s"] = round(time.monotonic() - t0, 2)
        try:
            dump_json(metrics_path, report)
        except Exception:
            pass


if __name__ == "__main__":
    main()
