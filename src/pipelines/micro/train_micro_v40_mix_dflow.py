# -*- coding: utf-8 -*-
r"""Micro v4.0 Unified Dual-Track Trainer (S5 + "朝花夕拾" P0-Hardened).

Implements Modules 2 & 3 (`micro_v40_fast_3cad` & `micro_v40_turbo_3cad`) across Track A (`ft`)
and Track B (`scratch`) with ALL 7 mandatory P0 fixes from `SCRATCH_AUDIT_MACRO_MICRO.md` baked in:

  [U-P0-1] Exact unbounded pin-local Gaussian source prior `x0 = (0.22*n + 0.16*randn) * mm`
           (NO `clamp(x0, -1.5, 1.5)` truncation — preserves exact SFT <-> MixGRPO Gaussian score identity!).
  [U-P0-2] All 5 S5 SFT fixes in `--stage sft_scratch`:
           (1) S5-fixed `apply_c4_sample_s5_fixed` (no obstacle double-swap on 90/270 deg);
           (2) Hidden-only `loss_z_ce` normalized by fixed `free_z` (`vis_w=0.0`, zero `s=1` cancel-out!) +
               exact `logsumexp` marginal fallback layer CE for `pm==0`;
           (3) `compute_s5_clean_state_physics_losses` (exact discrete-marginal rotated-AABB repulsion
               `p_same`/`p_even`/`p_odd`, smooth `t` ramp `((t-0.50)/0.35).clamp(0,1)`, zero `p8@LUT` collapse);
           (4) Mask `pm==0` from `z_in` and `pair_edges` orientation consistency (`2:4`);
           (5) Full 3-CAD val + top-3/milestone checkpoints (`ep 60/75/90`) + optional real-Rust `ROUTE3D`
               base selection gate before launching Stage-2 RL!
  [U-P0-3] Multi-seed stratified `x_0` + window cap `l_max = 4` + `zero_var_copper_frac` circuit breaker:
           - NEVER single shared `x_0`! Fast: 4 stratified `x_0` (`[0.35, 0.55, 0.70, 0.85]`) x 2 forks;
             Turbo: 8 independent stratified `x_0`!
           - Window capped at `l_max = 4` (`W(l) subset {0..6}` Fast `w=3`, `{0..7}` Turbo `w=4`) so every
             step overlaps `unmask_steps = 7`.
           - Auto-switches Fast to all-independent `x_0` + bumps `sde_amp` if `zero_var_copper_frac > 0.50`
             for 2 consecutive steps.
  [U-P0-4] Exact absorbing CTMC (`--rev-rate-h 0.0` default matching 22-op ONNX inference) + exact analytical
           FP64 8-class legal-support `KL(p_theta || p_ref)` (`beta_z = 0.008`) & DoMinO `CE(p_ref, p_theta)`
           (`lambda_ce = 0.015`) — ZERO inverted Schulman KL explosion!
  [U-P0-5] Per-step `k in W(l)` PPO clipping with `1/sqrt(2*N_i)` & `1/sqrt(N_i)` variance normalization
           (`clip_eps = 0.10`, targeting `clip_frac in [2%, 15%]`, whole-graph `kl_xy > 0.10` or
           `clip_frac > 0.25` full model+AdamW rollback) + TWO SEPARATE `clip_grad_norm_(..., 1.0)` for
           `vel` vs `pose` + proven hyperparams (`temp_z=1.05/1.15`, `lr_pose=6e-5/7e-5`,
           `unfreeze_last_layers=3`, `damped_alpha=0.15`).
  [U-P0-6] ZERO neural Critic in RL reward (pure real-Rust physical tie-breaking!), HF-chain bonus strictly
           bounded `< 1` copper connection (`min(0.04, 0.40/n_i) * hf_rate * 1[n_hf > 0]`), S5 P0-C pre-swap
           `proj_disp_mm` by `ref`, and hardened `VerifiedPersistentRustPool` (`VERIFY_V1` + watchdog timeout).
  [X-P0-7] Startup CUDA assertion on Colab (protects `CUDA_VISIBLE_DEVICES` from module imports), immediate
           best-peak `.pt` + `.onnx` persistence inside `try/finally`, exact 22 `PURE_RUST_SAFE_OPS` Opset-17
           ONNX contract (`max_diff < 2e-5`), and zero competitor strings (`0` `kicad|ngspice`).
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

# [X-P0-7] Protect CUDA_VISIBLE_DEVICES before any lab module imports:
# - Locally or with --dry-run-cpu: strictly force CPU (`CUDA_VISIBLE_DEVICES=-1`).
# - On Colab Linux VM (non-dry-run): preserve GPU visibility and assert CUDA immediately!
_IS_DRY_RUN_ARGV = "--dry-run-cpu" in sys.argv
_IS_COLAB_LINUX = Path("/content").is_dir() and sys.platform == "linux"
_ALLOW_LOCAL_CUDA = os.environ.get("OXME_ALLOW_LOCAL_CUDA") == "1"
if _IS_DRY_RUN_ARGV or (not _IS_COLAB_LINUX and not _ALLOW_LOCAL_CUDA):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
else:
    _SAVED_CUDA_VIS = os.environ.get("CUDA_VISIBLE_DEVICES")

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

if not _IS_DRY_RUN_ARGV and _IS_COLAB_LINUX and "--device" in sys.argv:
    _didx = sys.argv.index("--device")
    if _didx + 1 < len(sys.argv) and sys.argv[_didx + 1] == "cuda":
        assert torch.cuda.is_available(), "[X-P0-7] Colab CUDA requested but torch.cuda.is_available() is False!"

HERE = Path(__file__).resolve().parent
_OXME_CAND = HERE.parents[2] if len(HERE.parents) > 2 else HERE
if (_OXME_CAND / "paths.py").is_file() and str(_OXME_CAND) not in sys.path:
    sys.path.insert(0, str(_OXME_CAND))
try:
    import paths as _P  # type: ignore
    LAYOUT_LAB = _P.CORE_MICRO_DIR
    DEFAULT_DATA_DIR = _P.DS_MICRO_DIR
    AD_MICRO_DEFAULT = _P.DS_MICRO_DIR / "ad_micro_train_v22_5gate.pkl"
    JLC_TRAIN_DEFAULT = _P.DS_MICRO_DIR / "jlc_micro_train_v2.pkl"
    JLC_VAL_DEFAULT = _P.DS_MICRO_DIR / "jlc_micro_val_v2.pkl"
    CODEX_AUDIT_DEFAULT = _P.DS_RAG_V3_OUT_DIR / "codex_visual_audit_boards.json"
    BLIND200_DEFAULT = _P.DS_MICRO_BENCHMARKS_DIR / "blind_200_v2test_pack.pkl"
    GRPO_DIR_DEFAULT = _P.DS_MICRO_GRPO_DIR
    DAGGER2_DEFAULT = _P.DS_MICRO_DAGGER_HIST_DIR / "v3_phase3_dagger_train.pkl"
    DAGGER3_DEFAULT = _P.DS_MICRO_DAGGER_HIST_DIR / "dagger_r3_grpo_train.pkl"
    DEFAULT_EDA_CLI = _P.APP_EDA_CLI_EXE
except Exception:
    LAYOUT_LAB = Path.cwd() / "pcb-layout-gen-lab"
    DEFAULT_DATA_DIR = Path("data_micro")
    AD_MICRO_DEFAULT = Path("data_micro/ad_micro_train_v22_5gate.pkl")
    JLC_TRAIN_DEFAULT = Path("data_micro/jlc_micro_train_v2.pkl")
    JLC_VAL_DEFAULT = Path("data_micro/jlc_micro_val_v2.pkl")
    CODEX_AUDIT_DEFAULT = Path("data_micro/codex_visual_audit_boards.json")
    BLIND200_DEFAULT = Path("data_micro/blind_200_v2test_pack.pkl")
    GRPO_DIR_DEFAULT = Path("data_micro/grpo")
    DAGGER2_DEFAULT = Path("data_micro/v3_phase3_dagger_train.pkl")
    DAGGER3_DEFAULT = Path("data_micro/dagger_r3_grpo_train.pkl")
    DEFAULT_EDA_CLI = Path(r"E:\rwkk\packages\eda-core\target\release\eda-core-cli.exe")

SPLIT_SEED = 261221


def _bootstrap_sys_path(lab_root_override: Optional[Path] = None) -> Path:
    candidates = []
    if lab_root_override is not None:
        candidates.append(lab_root_override)
    candidates.extend([Path.cwd() / "pcb-layout-gen-lab", LAYOUT_LAB])
    lab_root = LAYOUT_LAB
    for c in candidates:
        if (c / "src" / "model_flow_v3.py").is_file():
            lab_root = c
            break
    for p in (str(HERE), str(lab_root), str(lab_root / "artifacts" / "v3_phase35")):
        if p not in sys.path and Path(p).exists():
            sys.path.insert(0, p)
    return lab_root


ACTIVE_LAB_ROOT = _bootstrap_sys_path()

# Import lab modules safely without allowing any module to clobber Colab GPU visibility
_pre_import_cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
from src.flow_v3_math import compute_loo_advantages, sde_kernel_step  # noqa: E402
from src.layout_tensors import FLOW_COND_DIM, NUM_RELATIONS_GEN, build_flow_cond_and_adj  # noqa: E402
from src.model_flow_v3 import (  # noqa: E402
    MASK_POSE_TOKEN,
    NUM_POSE_TOKENS,
    SIGMA_XY,
    SubcircuitFlowPlacerV3,
    T_EMBED_DIM,
    make_flow_v3_x0_mean_torch,
    make_ts_embedding_torch,
    y5_to_xy_and_zrel_np,
    zrel_to_cs_lay_np,
)
from src.train_flow_v3 import (  # noqa: E402
    PURE_RUST_SAFE_OPS,
    evaluate_v3_ctmc_validation,
    sample_v3_x0_like,
)
from train_flow_v35_grpo_joint import (  # noqa: E402
    _select_balanced_val,
    build_strict_v2_clean_spec,
    collate_grpo_conditions,
    compute_step_xy_logratio_and_kl,
    masked_categorical_probs_and_logp,
)
from micro_v40_utils import (  # noqa: E402
    VerifiedPersistentRustPool,
    apply_c4_sample_s5_fixed,
    check_onnx_zero_competitor_strings,
    compute_s5_clean_state_physics_losses,
    snap_flow_output_checked_p0c,
    verify_z_rel_bottom_anchor_convention,
)

if not _IS_DRY_RUN_ARGV and _IS_COLAB_LINUX:
    if _pre_import_cuda_vis is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = _pre_import_cuda_vis

# Exact verified 22-op production contract from `subcircuit_flow_v35_grpo_full120.onnx` & `flow_v36_grpo_domino.onnx`
PROD_MICRO_22_OPS = frozenset({
    "Add", "Concat", "Constant", "Div", "Gather", "Gemm", "Identity",
    "MatMul", "Mul", "Pow", "ReduceMean", "ReduceSum", "Relu", "Reshape",
    "Shape", "Sigmoid", "Slice", "Softmax", "Sqrt", "Sub", "Transpose",
    "Unsqueeze",
})
EXPECTED_INPUT_SPECS = [
    ("cond_feats", ["num_nodes", 72]),
    ("fixed_pose", ["num_nodes", 5]),
    ("mov_xy_t", ["batch_k", "num_nodes", 2]),
    ("mov_z_oh", ["batch_k", "num_nodes", 9]),
    ("ts_embed", [1, 32]),
    ("adj", [6, "num_nodes", "num_nodes"]),
]
EXPECTED_OUTPUT_SPECS = [
    ("vel_xy", ["batch_k", "num_nodes", 2]),
    ("pose_logits", ["batch_k", "num_nodes", 8]),
]


# =============================================================================
# Common Utilities, Anti-Leakage, EMA, S5 Collation, Strict 22-Op ONNX Gate
# =============================================================================

def norm_repo(r: Any) -> str:
    return str(r or "").strip().lower().rstrip("/").removesuffix(".git")


def norm_board_id(b: Any) -> str:
    s = str(b or "").strip().lower()
    return s[3:] if s.startswith("ad_") else s


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda v: v.item() if isinstance(v, np.generic) else str(v),
        ),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def seed_all(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return np.random.default_rng(seed)


def resolve_device(device_arg: str, dry_run_cpu: bool) -> torch.device:
    if dry_run_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        return torch.device("cpu")
    is_colab_linux = Path("/content").is_dir() and sys.platform == "linux"
    allow_local_cuda = os.environ.get("OXME_ALLOW_LOCAL_CUDA") == "1"
    if device_arg == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        return torch.device("cpu")
    if device_arg == "cuda" or (device_arg == "auto" and (is_colab_linux or allow_local_cuda)):
        if not ((is_colab_linux or allow_local_cuda) and torch.cuda.is_available()):
            raise RuntimeError("[X-P0-7] CUDA training requires Colab Linux CUDA VM or explicit OXME_ALLOW_LOCAL_CUDA=1!")
        return torch.device("cuda")
    return torch.device("cpu")


def repo_disjoint_split(
    items: List[Dict[str, Any]],
    val_frac: float = 0.15,
    seed: int = SPLIT_SEED,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    repos = sorted({str(x.get("repo") or "").strip().lower() for x in items})
    rng = random.Random(seed)
    rng.shuffle(repos)
    n_val = max(1, int(round(len(repos) * val_frac)))
    val_repos = set(repos[:n_val])
    tr = [x for x in items if str(x.get("repo") or "").strip().lower() not in val_repos]
    va = [x for x in items if str(x.get("repo") or "").strip().lower() in val_repos]
    return tr, va, sorted(val_repos)


def collate_v40_sft_batch(
    samples: List[Dict[str, Any]],
    rng: Optional[np.random.Generator] = None,
    augment_c4: bool = False,
) -> Dict[str, torch.Tensor]:
    """[U-P0-2] S5-fixed batch collation using `apply_c4_sample_s5_fixed` (no fixed-obstacle double-swap!)."""
    bsz = len(samples)
    n_max = max(int(s["n_total"]) for s in samples)

    cond_b = np.zeros((bsz, n_max, FLOW_COND_DIM), dtype=np.float32)
    adj_b = np.zeros((bsz, NUM_RELATIONS_GEN, n_max, n_max), dtype=np.float32)
    fixed_b = np.zeros((bsz, n_max, 5), dtype=np.float32)
    xy1_b = np.zeros((bsz, n_max, 2), dtype=np.float32)
    z1_b = np.zeros((bsz, n_max), dtype=np.int64)
    y1_b = np.zeros((bsz, n_max, 5), dtype=np.float32)
    node_mask_b = np.zeros((bsz, n_max), dtype=np.float32)
    mov_mask_b = np.zeros((bsz, n_max), dtype=np.float32)
    pol_mask_b = np.zeros((bsz, n_max), dtype=np.float32)

    pair_edges: List[Tuple[int, int, int]] = []
    chain_links: List[Tuple[int, int, int]] = []

    for b, s in enumerate(samples):
        if augment_c4 and rng is not None:
            rot_k = int(rng.integers(4))
            if rot_k != 0:
                s = apply_c4_sample_s5_fixed(s, rot_k)

        nt = int(s["n_total"])
        np_mov = int(s["n_mov"])
        cond, adj = build_flow_cond_and_adj(s)
        cond_b[b, :nt] = cond
        adj_b[b, :, :nt, :nt] = adj
        fixed_b[b, :nt] = s["fixed_pose"]

        y_gt = s["y_gt"]
        xy_gt, z_gt = y5_to_xy_and_zrel_np(y_gt)
        xy1_b[b, 1 : 1 + np_mov] = xy_gt
        z1_b[b, 1 : 1 + np_mov] = z_gt
        y1_b[b, 1 : 1 + np_mov] = y_gt
        node_mask_b[b, :nt] = 1.0
        mov_mask_b[b, 1 : 1 + np_mov] = 1.0
        pv = s.get("polarity_valid")
        if pv is not None:
            pol_mask_b[b, 1 : 1 + np_mov] = np.asarray(pv, dtype=np.float32)[:np_mov]
        else:
            pol_mask_b[b, 1 : 1 + np_mov] = 1.0

        for a_i, b_i in s.get("pairs", []):
            pair_edges.append((b, 1 + a_i, 1 + b_i))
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
        "xy1": torch.from_numpy(xy1_b),
        "z1": torch.from_numpy(z1_b),
        "y1": torch.from_numpy(y1_b),
        "node_mask": torch.from_numpy(node_mask_b),
        "mov_mask": torch.from_numpy(mov_mask_b),
        "polarity_mask": torch.from_numpy(pol_mask_b),
        "pair_edges": torch.tensor(pair_edges, dtype=torch.long) if pair_edges else torch.zeros((0, 3), dtype=torch.long),
        "chain_links": torch.tensor(chain_links, dtype=torch.long) if chain_links else torch.zeros((0, 3), dtype=torch.long),
    }


class ModelEMA:
    """FP32 exponential moving average wrapper with step-warmed effective decay."""

    def __init__(self, model: nn.Module, decay: float = 0.997) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, float(1 + self.num_updates) / float(10 + self.num_updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.to(dtype=v.dtype), alpha=1.0 - d)
            else:
                v.copy_(src)

    def state_dict_cpu(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.ema.state_dict().items()}


def export_and_verify_micro_v40_onnx_strict(
    model: SubcircuitFlowPlacerV3,
    test_samples: List[Dict[str, Any]],
    onnx_path: Path,
    max_diff_gate: float = 2e-5,
    num_verify_samples: int = 24,
) -> Dict[str, Any]:
    """[X-P0-7] Strict 100% production ONNX contract gate: Opset-17, exact 6 inputs/2 outputs,
    exact 22 PURE_RUST_SAFE_OPS, PT/ORT CPU (and CUDA if present) parity < 2e-5, and 0 competitor strings!
    """
    model_cpu = copy.deepcopy(model).to("cpu").eval()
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

    opset_versions = [int(x.version) for x in om.opset_import]
    if opset_versions != [17]:
        raise RuntimeError(f"ONNX gate rejected opset={opset_versions}, expected [17]")

    actual_inputs = [
        (i.name, [d.dim_param if d.dim_param else int(d.dim_value) for d in i.type.tensor_type.shape.dim])
        for i in om.graph.input
    ]
    actual_outputs = [
        (o.name, [d.dim_param if d.dim_param else int(d.dim_value) for d in o.type.tensor_type.shape.dim])
        for o in om.graph.output
    ]
    if actual_inputs != EXPECTED_INPUT_SPECS:
        raise RuntimeError(f"ONNX input contract mismatch: got {actual_inputs}, expected {EXPECTED_INPUT_SPECS}")
    if actual_outputs != EXPECTED_OUTPUT_SPECS:
        raise RuntimeError(f"ONNX output contract mismatch: got {actual_outputs}, expected {EXPECTED_OUTPUT_SPECS}")

    op_types = sorted({n.op_type for n in om.graph.node})
    non_safe = sorted(set(op_types) - PURE_RUST_SAFE_OPS)
    extra_vs_prod22 = sorted(set(op_types) - PROD_MICRO_22_OPS)
    if non_safe or extra_vs_prod22:
        raise RuntimeError(f"ONNX gate rejected ops: non_safe={non_safe}, extra_vs_prod22={extra_vs_prod22}")

    competitor_hits = check_onnx_zero_competitor_strings(om)
    if competitor_hits:
        raise RuntimeError(f"ONNX gate rejected competitor strings: {competitor_hits}")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess_cpu = ort.InferenceSession(str(tmp), sess_options=so, providers=["CPUExecutionProvider"])

    # Optionally check CUDAExecutionProvider parity when on Colab CUDA VM
    sess_cuda = None
    if _IS_COLAB_LINUX and not _IS_DRY_RUN_ARGV and "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            sess_cuda = ort.InferenceSession(str(tmp), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            if "CUDAExecutionProvider" not in sess_cuda.get_providers():
                sess_cuda = None
        except Exception:
            sess_cuda = None

    rng = np.random.default_rng(202640)
    max_dv, max_dz = 0.0, 0.0
    max_cuda_diff = 0.0
    checked = 0
    for idx_s, s in enumerate(test_samples[:num_verify_samples]):
        cn, an = build_flow_cond_and_adj(s)
        fpn = s["fixed_pose"]
        nt_s, nm_s = int(s["n_total"]), int(s["n_mov"])
        kb = (1, 4, 8, 12)[idx_s % 4]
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
                torch.from_numpy(cn),
                torch.from_numpy(fpn),
                torch.from_numpy(xyn),
                torch.from_numpy(zn),
                torch.from_numpy(tsn),
                torch.from_numpy(an),
            )
        feed = {"cond_feats": cn, "fixed_pose": fpn, "mov_xy_t": xyn, "mov_z_oh": zn, "ts_embed": tsn, "adj": an}
        ort_v, ort_z = sess_cpu.run(None, feed)
        if not (np.all(np.isfinite(ort_v)) and np.all(np.isfinite(ort_z))):
            raise RuntimeError("ONNX CPU gate rejected non-finite outputs!")
        max_dv = max(max_dv, float(np.max(np.abs(pt_v.numpy() - ort_v))))
        max_dz = max(max_dz, float(np.max(np.abs(pt_z.numpy() - ort_z))))
        if sess_cuda is not None:
            cv, cz = sess_cuda.run(None, feed)
            if not (np.all(np.isfinite(cv)) and np.all(np.isfinite(cz))):
                raise RuntimeError("ONNX CUDA gate rejected non-finite outputs!")
            max_cuda_diff = max(
                max_cuda_diff,
                float(np.max(np.abs(pt_v.numpy() - cv))),
                float(np.max(np.abs(pt_z.numpy() - cz))),
            )
        checked += 1

    max_all = max(max_dv, max_dz)
    if not np.isfinite(max_all) or max_all >= max_diff_gate:
        raise RuntimeError(f"ONNX CPU gate rejected max_diff={max_all:.2e} >= {max_diff_gate:.2e}")
    if sess_cuda is not None and (not np.isfinite(max_cuda_diff) or max_cuda_diff >= max_diff_gate):
        raise RuntimeError(f"ONNX CUDA gate rejected max_diff={max_cuda_diff:.2e} >= {max_diff_gate:.2e}")

    os.replace(tmp, onnx_path)
    sz = onnx_path.stat().st_size
    return {
        "onnx_path": str(onnx_path),
        "onnx_sha256": sha256_file(onnx_path),
        "size_bytes": int(sz),
        "size_mb": round(sz / (1024.0 * 1024.0), 3),
        "opset": 17,
        "num_op_types": len(op_types),
        "op_types": op_types,
        "non_safe_ops": non_safe,
        "extra_vs_prod22": extra_vs_prod22,
        "exact_22op_contract": (set(op_types) == PROD_MICRO_22_OPS),
        "competitor_string_hits": len(competitor_hits),
        "inputs": actual_inputs,
        "outputs": actual_outputs,
        "samples_checked": checked,
        "max_abs_diff_v": max_dv,
        "max_abs_diff_z": max_dz,
        "max_abs_diff_all": max_all,
        "cuda_ort_verified": sess_cuda is not None,
        "cuda_max_abs_diff": max_cuda_diff if sess_cuda is not None else None,
    }


# =============================================================================
# Rust Validation Evaluator with `damped_alpha = 0.15` ([U-P0-5] & [U-P0-6])
# =============================================================================

@torch.no_grad()
def evaluate_v40_val_rust(
    model: SubcircuitFlowPlacerV3,
    val_fx_items: List[Dict[str, Any]],
    rust_pool: Any,
    device: torch.device,
    k_eval: int = 4,
    k_steps: int = 16,
    unmask_steps: int = 12,
    damped_alpha: float = 0.15,
    seed: int = 999,
    return_dagger_records: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate policy on held-out 3-CAD val fixtures via real Rust ROUTE3D (`VERIFY_V1` + `damped_alpha=0.15`)."""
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
        fx = it["fx"]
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
        # [U-P0-1] Exact unbounded Gaussian initial state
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

            xy_next = (xy + h * v_xy) * mm_e

            # [U-P0-5] Late-stage damped projection (`damped_alpha = 0.15`) once all poses are revealed
            if (
                damped_alpha > 0.0
                and step in (unmask_steps, k_steps - 2)
                and not bool(((z_cur == MASK_POSE_TOKEN) & (mm_b > 0.5)).any().item())
            ):
                u_clean = (xy[:, 1 : 1 + n_mov, :] + float(1.0 - t_k) * v_xy[:, 1 : 1 + n_mov, :]).cpu().numpy()
                z_np_s = z_cur[:, 1 : 1 + n_mov].cpu().numpy()
                denom = max(float(h), 1.0 - float(t_k))
                damp_scale = float(damped_alpha) * float(h) / denom
                delta_buf = np.zeros((k_eval, n_mov, 2), dtype=np.float32)
                for ki in range(k_eval):
                    ck, sk_v, lk = zrel_to_cs_lay_np(z_np_s[ki])
                    y5_u = np.stack([u_clean[ki, :, 0], u_clean[ki, :, 1], ck, sk_v, lk], axis=-1).astype(np.float32)
                    _, y_leg, leg_info = snap_flow_output_checked_p0c(
                        fx, y5_u, legalize=True, enforce_polarity=False, force_anchor_layer=(ki < same_q), enforce_chains=False
                    )
                    if leg_info["status"] == "ok":
                        delta_buf[ki] = np.clip(y_leg[:, 0:2] - u_clean[ki], -0.4, 0.4) * damp_scale
                xy_next[:, 1 : 1 + n_mov, :] = xy_next[:, 1 : 1 + n_mov, :] + torch.from_numpy(delta_buf).to(device)

            xy = xy_next

        xy_np = xy.cpu().numpy()
        z_np = z_cur.cpu().numpy()
        for ki in range(k_eval):
            z_row = z_np[ki, 1 : 1 + n_mov]
            assert int(z_row.max()) <= (3 if ki < same_q else 7)
            cr, sr, lr = zrel_to_cs_lay_np(z_row)
            y5 = np.stack([xy_np[ki, 1 : 1 + n_mov, 0], xy_np[ki, 1 : 1 + n_mov, 1], cr, sr, lr], axis=-1).astype(np.float32)
            tasks.append((fx, it["strict_spec_v2"], y5, (ki < same_q)))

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
                rr = float(ev["resolved_conns"]) / max(1, int(ev["total_conns"]))
                cands.append(
                    {
                        "source": f"v40_val_k{ki}",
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
                )
            dagger_rows.append(
                {
                    "fixture_id": it["fx"]["fixture_id"],
                    "cad_source": it.get("cad_source", "kicad"),
                    "sample": it["sample"],
                    "candidates": cands,
                }
            )

    return {"k1": _agg(k1_evals), "mean_all": _agg(evals), "oracle_k": _agg(orc_evals)}, dagger_rows


# =============================================================================
# Stage 1 (Track B): Random-Init 3-CAD SFT Foundation Base (`sft_scratch`)
# =============================================================================

def run_stage_sft_scratch(args: argparse.Namespace, device: torch.device) -> None:
    print("\n========== MICRO v4.0 STAGE 1: TRACK B SFT SCRATCH (S5-Fixed 3-CAD 5-Gate) ==========", flush=True)
    rng = seed_all(args.seed)
    t0 = time.perf_counter()

    k_tr = pickle.load((args.data_dir / "v3_layout_train.pkl").open("rb"))
    k_va = pickle.load((args.data_dir / "v3_layout_val.pkl").open("rb"))
    k_te = pickle.load((args.data_dir / "v3_layout_test.pkl").open("rb"))
    ad_all = pickle.load(args.ad_micro_pkl.open("rb"))
    ad_tr, ad_va, ad_val_repos = repo_disjoint_split(ad_all, val_frac=0.15, seed=SPLIT_SEED)
    jlc_tr = pickle.load(args.jlc_train_pkl.open("rb"))
    jlc_va = pickle.load(args.jlc_val_pkl.open("rb"))
    jlc_val_repos = sorted({norm_repo(r.get("repo", "")) for r in jlc_va if r.get("repo")})

    # Hard zero-leakage assertions + bottom-anchor z_rel convention verification
    assert not ({norm_repo(r.get("repo", "")) for r in ad_tr} & {norm_repo(r.get("repo", "")) for r in ad_va}), "AD train/val leakage!"
    assert not ({norm_repo(r.get("repo", "")) for r in jlc_tr} & {norm_repo(r.get("repo", "")) for r in jlc_va}), "JLC train/val leakage!"
    k_tr_repos = {norm_repo(r.get("repo", "")) for r in k_tr if r.get("repo")}
    k_te_repos = {norm_repo(r.get("repo", "")) for r in k_te if r.get("repo")}
    k_va_repos = {norm_repo(r.get("repo", "")) for r in k_va if r.get("repo")}
    assert not (k_tr_repos & k_te_repos), "KiCad train/test leakage!"
    assert not (k_tr_repos & k_va_repos), "KiCad train/val leakage!"
    if args.blind200_pkl.is_file():
        b200_repos = {norm_repo(it["fx"].get("repo", "")) for it in pickle.load(args.blind200_pkl.open("rb")) if it["fx"].get("repo")}
        all_tr_repos = (
            k_tr_repos
            | {norm_repo(r.get("repo", "")) for r in ad_tr if r.get("repo")}
            | {norm_repo(r.get("repo", "")) for r in jlc_tr if r.get("repo")}
        )
        assert not (all_tr_repos & b200_repos), "Train vs blind_200 repo leakage!"

    zrel_check = verify_z_rel_bottom_anchor_convention(ad_tr[:100] + jlc_tr[:100] + k_tr[:100])
    print(f"[SFT-Scratch] z_rel bottom-anchor check passed: {zrel_check}", flush=True)

    # Codex visual audit: exclude flawed boards, add +1x gold bonus
    gold_bids: set = set()
    flawed_bids: set = set()
    if args.codex_audit.is_file():
        aud = json.loads(args.codex_audit.read_text(encoding="utf-8"))
        gold_bids = {norm_board_id(k) for k in aud.get("gold_boards", {})}
        flawed_bids = {norm_board_id(k) for k in aud.get("flawed_boards", {})}

    def _drop_flawed(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
        kept = [r for r in rows if norm_board_id(r.get("board_id", "")) not in flawed_bids]
        return kept, len(rows) - len(kept)

    k_tr_c, k_drop = _drop_flawed(k_tr)
    ad_tr_c, ad_drop = _drop_flawed(ad_tr)
    jlc_tr_c, jlc_drop = _drop_flawed(jlc_tr)
    gold_extra = [r for r in (k_tr_c + ad_tr_c + jlc_tr_c) if norm_board_id(r.get("board_id", "")) in gold_bids]

    if args.dry_run_cpu:
        k_tr_c, ad_tr_c, jlc_tr_c = k_tr_c[:16], ad_tr_c[:16], jlc_tr_c[:8]
        gold_extra = gold_extra[:4]
        k_va_ev, ad_va_ev, jlc_va_ev, k_te_ev = k_va[:8], ad_va[:8], jlc_va[:8], k_te[:8]
        epochs = 1
        batch_size = 8
        warmup_epochs = 1
        milestone_epochs = {1}
    else:
        # [U-P0-2] Full un-truncated 3-CAD validation (NEVER val[:500]!)
        k_va_ev, ad_va_ev, jlc_va_ev, k_te_ev = k_va, ad_va, jlc_va, k_te
        epochs = int(args.sft_epochs)
        batch_size = int(args.batch_size)
        warmup_epochs = int(args.warmup_epochs)
        milestone_epochs = {60, 75, epochs}

    train_pool = list(k_tr_c) + list(ad_tr_c) + list(jlc_tr_c) * int(args.jlc_upsample) + list(gold_extra)
    print(
        f"[SFT-Scratch] device={device} dry_run={args.dry_run_cpu} epochs={epochs} bs={batch_size} lr={args.sft_lr:.1e} "
        f"ema={args.ema_decay} prior=UNBOUNDED_GAUSSIAN(0.22,0.16) jlc_upsample={args.jlc_upsample} | "
        f"k_tr={len(k_tr_c)} (-{k_drop} flaw) ad_tr={len(ad_tr_c)} (-{ad_drop} flaw) "
        f"jlc_tr={len(jlc_tr_c)}x{args.jlc_upsample} (-{jlc_drop} flaw) gold=+{len(gold_extra)} -> pool={len(train_pool)}",
        flush=True,
    )

    model = SubcircuitFlowPlacerV3(
        cond_dim=FLOW_COND_DIM,
        hidden_dim=128,
        num_layers=7,
        dropout=0.08,
    ).to(device)
    ema = ModelEMA(model, decay=args.ema_decay)

    opt = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, weight_decay=2e-4)
    eta_min = float(args.sft_eta_min)

    def _lr_for_epoch(ep_idx: int) -> float:
        if ep_idx <= warmup_epochs:
            return float(args.sft_lr) * float(ep_idx) / float(max(1, warmup_epochs))
        prog = float(ep_idx - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return eta_min + 0.5 * (float(args.sft_lr) - eta_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    def _eval_3cad(m: SubcircuitFlowPlacerV3) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], float]:
        m.eval()
        eval_steps = 4 if args.dry_run_cpu else 16
        eval_bs = 8 if args.dry_run_cpu else 64
        kv = evaluate_v3_ctmc_validation(m, k_va_ev, device, steps=eval_steps, temp_xy=0.15, batch_size=eval_bs)
        av = evaluate_v3_ctmc_validation(m, ad_va_ev, device, steps=eval_steps, temp_xy=0.15, batch_size=eval_bs)
        jv = evaluate_v3_ctmc_validation(m, jlc_va_ev, device, steps=eval_steps, temp_xy=0.15, batch_size=eval_bs)
        sc = -(0.45 * float(kv["ckpt_composite_score"]) + 0.30 * float(av["ckpt_composite_score"]) + 0.25 * float(jv["ckpt_composite_score"]))
        return kv, av, jv, sc

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / "micro_v40_base_scratch.pt"
    onnx_path = out_dir / "micro_v40_base_scratch.onnx"

    def _make_ckpt_dict(ep_i: int, kv: Dict[str, Any], av: Dict[str, Any], jv: Dict[str, Any], sc: float) -> Dict[str, Any]:
        return {
            "model_type": "SubcircuitFlowPlacerV3",
            "cond_dim": FLOW_COND_DIM,
            "hidden_dim": 128,
            "num_layers": 7,
            "state_dict": ema.state_dict_cpu(),
            "raw_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "epoch": ep_i,
            "seed": args.seed,
            "version": "micro_v40_base_scratch",
            "jlc_upsample": int(args.jlc_upsample),
            "source_prior": "unbounded_pin_local_gaussian",
            "ema_decay": float(args.ema_decay),
            "ad_val_repos": ad_val_repos,
            "jlc_val_repos": jlc_val_repos,
            "val_metrics": {"k_val": kv, "ad_val": av, "jlc_val": jv, "score": sc},
        }

    best_score = -float("inf")
    best_ep = 0
    # Track top-3 candidate checkpoints + milestone epochs (60, 75, 90) for post-SFT real-Rust ROUTE3D selection
    candidate_ckpts: Dict[int, Tuple[float, Path]] = {}
    history: List[Dict[str, Any]] = []
    grad_norms: List[float] = []
    last_onnx_info: Optional[Dict[str, Any]] = None

    try:
        for ep in range(1, epochs + 1):
            cur_lr = _lr_for_epoch(ep)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            model.train()
            order = rng.permutation(len(train_pool))
            ep_losses, ep_vel, ep_ce, ep_fb, ep_rep = [], [], [], [], []

            for start in range(0, len(order), batch_size):
                rows = [train_pool[int(i)] for i in order[start : start + batch_size]]
                b = {k: v.to(device) for k, v in collate_v40_sft_batch(rows, rng=rng, augment_c4=True).items()}
                c, fp, xy, z = b["cond"], b["fixed_pose"], b["xy1"], b["z1"]
                mm, nm, pm = b["mov_mask"], b["node_mask"], b["polarity_mask"]
                bsz, n_nodes = mm.shape

                t = torch.rand(bsz, 1, device=device)
                t = torch.where(torch.rand_like(t) < 0.25, 1.0 - t * t, t)
                s_raw = torch.rand_like(t)
                s_mode = torch.rand_like(t)
                s = torch.where(s_mode < 0.15, torch.zeros_like(s_raw), torch.where(s_mode < 0.30, torch.ones_like(s_raw), s_raw))

                u = t.unsqueeze(-1)
                w = mm.unsqueeze(-1)

                # [U-P0-1] Exact unbounded pin-local Gaussian source prior (0.22*n + 0.16*randn) — NO clamping!
                x0 = sample_v3_x0_like(c, temp=1.0) * w
                xt = x0 * (1.0 - u) + u * xy

                # [U-P0-2 Bug 4] Always keep `pm == 0` fallback nodes masked in `z_in` so arbitrary 180-deg
                # orientation NEVER leaks into the input!
                hidden = (mm > 0.5) & ((torch.rand(bsz, n_nodes, device=device) >= s) | (pm < 0.5))
                z_in = torch.where(hidden, torch.full_like(z, MASK_POSE_TOKEN), z)
                oh = F.one_hot(z_in, num_classes=9).float() * w

                v, logits = model.forward_batch(
                    c, fp, xt, oh, make_ts_embedding_torch(t, s, T_EMBED_DIM), b["adj"], node_mask=nm
                )
                target = (xy - x0) * w
                pred = (xt + (1.0 - u) * v) * w
                denom = 2.0 * mm.sum().clamp_min(1.0)
                vel = (
                    6.0 * ((v * w - target) ** 2).sum()
                    + F.smooth_l1_loss(v * w, target, beta=0.02, reduction="sum")
                    + 1.5 * F.smooth_l1_loss(pred, xy * w, beta=0.02, reduction="sum")
                ) / denom

                # [U-P0-2 Bug 2] Hidden-only CE normalized by fixed `free_z` (vis_w=0.0, zero s=1 cancel-out!)
                # + exact `logsumexp` marginal fallback layer CE for `pm == 0`
                hid_f = hidden.float()
                log_p8 = F.log_softmax(logits.float(), dim=-1)
                ce_node = -log_p8.gather(-1, z.clamp(0, 7).unsqueeze(-1)).squeeze(-1)
                pol_hid = mm * pm * hid_f
                free_z_g = (mm * pm).sum(dim=1)
                has_pol_g = free_z_g > 0.5
                if bool(has_pol_g.any().item()):
                    ce = ((ce_node * pol_hid).sum(dim=1) / free_z_g.clamp_min(1.0))[has_pol_g].mean()
                else:
                    ce = torch.zeros((), device=device)

                fb_hid = mm * (1.0 - pm) * hid_f
                free_fb_g = (mm * (1.0 - pm)).sum(dim=1)
                has_fb_g = free_fb_g > 0.5
                if bool(has_fb_g.any().item()):
                    log_p_same = torch.logsumexp(log_p8[..., 0:4], dim=-1)
                    log_p_opp = torch.logsumexp(log_p8[..., 4:8], dim=-1)
                    fb_nll = -torch.where(z < 4, log_p_same, log_p_opp)
                    layer = ((fb_nll * fb_hid).sum(dim=1) / free_fb_g.clamp_min(1.0))[has_fb_g].mean()
                else:
                    layer = torch.zeros((), device=device)

                # [U-P0-2 Bugs 3 & 4] Exact discrete-marginal rotated-AABB repulsion + smooth t ramp + pm==0 sym mask
                rep, sym, chain = compute_s5_clean_state_physics_losses(
                    cond=c,
                    fixed_pose=fp,
                    xy_hat_1=pred,
                    z_logits=logits,
                    y1=b["y1"],
                    node_mask=nm,
                    mov_mask=mm,
                    polarity_mask=pm,
                    pair_edges=b["pair_edges"],
                    chain_links=b["chain_links"],
                    t=t,
                )
                loss = vel + 0.45 * ce + 0.20 * layer + 0.35 * rep + 0.30 * sym + 0.40 * chain

                if not bool(torch.isfinite(loss).item()):
                    raise RuntimeError(f"Non-finite SFT loss at ep={ep}: {loss.item()}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True).item())
                opt.step()
                ema.update(model)

                ep_losses.append(float(loss.item()))
                ep_vel.append(float(vel.item()))
                ep_ce.append(float(ce.item()))
                ep_fb.append(float(layer.item()))
                ep_rep.append(float(rep.item()))
                grad_norms.append(gnorm)

            do_eval = args.dry_run_cpu or ep == 1 or ep in milestone_epochs or (ep % 5 == 0) or (ep >= epochs - 15)
            rec: Dict[str, Any] = {
                "epoch": ep,
                "lr": round(cur_lr, 6),
                "loss": round(float(np.mean(ep_losses)), 5),
                "vel_loss": round(float(np.mean(ep_vel)), 5),
                "ce_loss": round(float(np.mean(ep_ce)), 5),
                "fb_layer_loss": round(float(np.mean(ep_fb)), 5),
                "rep_loss": round(float(np.mean(ep_rep)), 5),
                "mean_grad_norm": round(float(np.mean(grad_norms[-len(ep_losses) :])), 4),
            }
            if do_eval:
                kv, av, jv, sc = _eval_3cad(ema.ema)
                rec.update(k_val=kv, ad_val=av, jlc_val=jv, score=round(sc, 5))
                star = ""
                ck_payload = _make_ckpt_dict(ep, kv, av, jv, sc)

                # Save milestone checkpoints (e.g. ep 60/75/90) & top-3 candidates for Rust ROUTE3D selection
                if ep in milestone_epochs or sc > best_score:
                    ep_ckpt = out_dir / f"micro_v40_base_scratch_ep{ep:03d}.pt"
                    torch.save(ck_payload, ep_ckpt)
                    candidate_ckpts[ep] = (sc, ep_ckpt)

                if sc > best_score:
                    best_score = sc
                    best_ep = ep
                    star = " *BEST*"
                    # [X-P0-7] Persist best .pt AND .onnx immediately on every val peak!
                    torch.save(ck_payload, pt_path)
                    last_onnx_info = export_and_verify_micro_v40_onnx_strict(
                        ema.ema,
                        k_va_ev,
                        onnx_path,
                        max_diff_gate=float(args.onnx_max_diff),
                        num_verify_samples=(4 if args.dry_run_cpu else 16),
                    )
                print(
                    f"  [SFT-Scratch ep {ep:2d}/{epochs}] lr={cur_lr:.2e} loss={rec['loss']:.4f} "
                    f"(vel={rec['vel_loss']:.4f} ce={rec['ce_loss']:.4f} fb={rec['fb_layer_loss']:.4f} rep={rec['rep_loss']:.4f}) "
                    f"g={rec['mean_grad_norm']:.2f} | k={kv['ckpt_composite_score']:.4f} "
                    f"ad={av['ckpt_composite_score']:.4f} jlc={jv['ckpt_composite_score']:.4f} sc={sc:.4f}{star}",
                    flush=True,
                )
            else:
                print(
                    f"  [SFT-Scratch ep {ep:2d}/{epochs}] lr={cur_lr:.2e} loss={rec['loss']:.4f} "
                    f"(vel={rec['vel_loss']:.4f} ce={rec['ce_loss']:.4f} rep={rec['rep_loss']:.4f}) g={rec['mean_grad_norm']:.2f}",
                    flush=True,
                )
            history.append(rec)
            dump_json_atomic(out_dir / "metrics_progress.json", {"stage": "sft_scratch", "epoch": ep, "best_epoch": best_ep, "history": history})

        # [U-P0-2] Real-Rust ROUTE3D validation on top-3 candidate SFT checkpoints to pick the winning RL base!
        rust_sft_selection: List[Dict[str, Any]] = []
        if args.rust_val_sft and args.eda_cli.is_file() and (args.grpo_dir / "v40_grpo_fixtures_3cad_val.pkl").is_file():
            _, raw_val_fxs, _ = _load_grpo_fixture_pack(args.grpo_dir)
            val_fxs = _select_balanced_val(
                [it for it in raw_val_fxs if it.get("strict_spec_v2", {}).get("connections_spec")],
                2 if args.dry_run_cpu else min(24, int(args.val_fx_cap)),
            )
            if val_fxs:
                top_cands = sorted(candidate_ckpts.items(), key=lambda kv_i: -kv_i[1][0])[:3]
                rust_pool = VerifiedPersistentRustPool(args.eda_cli, num_workers=(2 if args.dry_run_cpu else min(6, args.rust_workers)))
                try:
                    best_rust_sc = -float("inf")
                    winner_path = pt_path
                    winner_ep = best_ep
                    for ep_c, (geom_sc, p_c) in top_cands:
                        ck_c = torch.load(p_c, map_location="cpu", weights_only=False)
                        m_c = SubcircuitFlowPlacerV3(cond_dim=FLOW_COND_DIM, hidden_dim=128, num_layers=7, dropout=0.0).to(device)
                        m_c.load_state_dict(ck_c["state_dict"], strict=True)
                        vr, _ = evaluate_v40_val_rust(
                            m_c,
                            val_fxs,
                            rust_pool,
                            device,
                            k_eval=(2 if args.dry_run_cpu else 4),
                            k_steps=(6 if args.dry_run_cpu else 16),
                            unmask_steps=(4 if args.dry_run_cpu else 12),
                            damped_alpha=float(args.damped_alpha),
                        )
                        rsc = (
                            float(vr["mean_all"]["mean_reward_strict"])
                            + 0.5 * float(vr["k1"]["mean_reward_strict"])
                            + 0.5 * float(vr["oracle_k"]["mean_reward_strict"])
                        )
                        rust_sft_selection.append({"epoch": ep_c, "geom_score": round(geom_sc, 5), "rust_val_score": round(rsc, 5), "val_rust": vr})
                        print(
                            f"  [SFT-Rust-Gate ep {ep_c:3d}] rust_score={rsc:+.4f} "
                            f"K1_Cu={100*vr['k1']['copper_micro']:.2f}% All_Cu={100*vr['mean_all']['copper_micro']:.2f}%",
                            flush=True,
                        )
                        if rsc > best_rust_sc:
                            best_rust_sc = rsc
                            winner_path = p_c
                            winner_ep = ep_c
                    if winner_path != pt_path:
                        win_ck = torch.load(winner_path, map_location="cpu", weights_only=False)
                        win_ck["rust_selected_winner"] = True
                        torch.save(win_ck, pt_path)
                        best_ep = winner_ep
                finally:
                    rust_pool.close()
    finally:
        # [X-P0-7] Always guarantee final best .pt + .onnx + metrics flush even if interrupted!
        if pt_path.is_file():
            best_ck = torch.load(pt_path, map_location="cpu", weights_only=False)
            best_model = SubcircuitFlowPlacerV3(cond_dim=FLOW_COND_DIM, hidden_dim=128, num_layers=7, dropout=0.0).to(device)
            best_model.load_state_dict(best_ck["state_dict"], strict=True)
            best_model.eval()
            k_test_metrics = evaluate_v3_ctmc_validation(
                best_model, k_te_ev, device, steps=(4 if args.dry_run_cpu else 16), temp_xy=0.15, batch_size=(8 if args.dry_run_cpu else 64)
            )
            onnx_info = export_and_verify_micro_v40_onnx_strict(
                best_model,
                k_va_ev,
                onnx_path,
                max_diff_gate=float(args.onnx_max_diff),
                num_verify_samples=(4 if args.dry_run_cpu else 24),
            )
            summary = {
                "stage": "sft_scratch",
                "version": "micro_v40_base_scratch",
                "dry_run_cpu": bool(args.dry_run_cpu),
                "device": str(device),
                "seed": int(args.seed),
                "jlc_upsample": int(args.jlc_upsample),
                "source_prior": "unbounded_pin_local_gaussian",
                "s5_sft_fixes_enabled": True,
                "ema_decay": float(args.ema_decay),
                "epochs": epochs,
                "best_epoch": best_ep,
                "best_score": round(best_score, 5),
                "z_rel_check": zrel_check,
                "rust_sft_selection": rust_sft_selection,
                "splits": {
                    "k_tr": len(k_tr_c),
                    "ad_tr": len(ad_tr_c),
                    "jlc_tr": len(jlc_tr_c),
                    "gold_extra": len(gold_extra),
                    "flawed_dropped": {"kicad": k_drop, "ad26": ad_drop, "jlc": jlc_drop},
                    "pool": len(train_pool),
                    "k_va": len(k_va_ev),
                    "ad_va": len(ad_va_ev),
                    "jlc_va": len(jlc_va_ev),
                    "k_te": len(k_te_ev),
                },
                "pt_path": str(pt_path),
                "pt_sha256": sha256_file(pt_path),
                "k_test_metrics": k_test_metrics,
                "onnx_verification": onnx_info,
                "all_losses_finite": True,
                "all_grads_finite": True,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "history": history,
            }
            dump_json_atomic(out_dir / "metrics.json", summary)
            print(
                f"[SFT-Scratch DONE in {summary['elapsed_sec']}s] best_ep={best_ep} k_te_med={k_test_metrics['median_centroid_err_mm']:.3f}mm | "
                f"ONNX={onnx_info['size_mb']}MB ops={onnx_info['num_op_types']} exact22={onnx_info['exact_22op_contract']} "
                f"diff={onnx_info['max_abs_diff_all']:.2e}",
                flush=True,
            )


# =============================================================================
# Stage 2: MixGRPO + dFlowGRPO Real-Rust 3-CAD RL (`grpo`) — P0-Hardened
# =============================================================================

def compute_mixgrpo_tau(l_idx: int, tau0: int) -> int:
    """MixGRPO Eq. 11 exponential-decay window dwell schedule: tau(l) = max(6, floor(tau0 * exp(-0.25 * ReLU(l-2))))."""
    return max(6, int(math.floor(float(tau0) * math.exp(-0.25 * max(0, int(l_idx) - 2)))))


def compute_dflow_step_z_logratio_and_exact_regs(
    z_logits_th: torch.Tensor,
    z_k: torch.Tensor,
    z_next: torch.Tensor,
    probs_old_full: torch.Tensor,
    lp_old_full: torch.Tensor,
    lp_ref_full: torch.Tensor,
    mov_mask: torch.Tensor,
    forbid_bottom_row: torch.Tensor,
    temp_z: float,
    g_q: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, int]]:
    """[U-P0-4] & [U-P0-5] Exact FP64 dFlowGRPO rate-aware CTMC step log-ratio + EXACT Analytical Legal-Support KL & DoMinO CE.

    - Default `rev_rate_h = 0.0` (`g_q = 1.0`): exact absorbing Case A matching 22-op ONNX inference
      (already-unmasked Case B stay term evaluates identically to log(1.0) - log(1.0) = 0.0!).
    - Optional ablation `rev_rate_h > 0.0` (`g_q < 1.0`): exact Theorem 1 Appendix B closed-form rate-aware ratio!
    - Variance-stabilized `1 / sqrt(N_i)` scaling for per-step PPO clipping (`[U-P0-5]`).
    - Exact analytical 8-class legal-support `KL(p_theta || p_ref)` (`>= 0`, zero MC variance, zero inverted `1/p_ref` explosion!)
      plus DoMinO legal-support `CE(p_ref, p_theta)` (`[U-P0-4]`).
    """
    mov_b = mov_mask > 0.5
    mov_cnt = mov_mask.sum(dim=-1).clamp_min(1.0)
    probs_th, lp_th_full, legal_mask = masked_categorical_probs_and_logp(z_logits_th, temp_z, forbid_bottom_row)

    lp_old_d = lp_old_full.double()
    p_old_d = probs_old_full.double()
    lp_ref_d = lp_ref_full.double()
    p_ref_d = torch.where(legal_mask, lp_ref_d.exp(), torch.zeros_like(lp_ref_d))

    # Sanitize -inf on illegal classes BEFORE any subtraction/multiplication so PyTorch autograd NEVER forms 0*inf or inf-inf NaNs!
    lp_th_safe = torch.where(legal_mask, lp_th_full, torch.zeros_like(lp_th_full))
    lp_old_safe = torch.where(legal_mask, lp_old_d, torch.zeros_like(lp_old_d))
    lp_ref_safe = torch.where(legal_mask, lp_ref_d, torch.zeros_like(lp_ref_d))

    # Map masked/padding tokens (8) to class 0 (ALWAYS legal even under forbid_bottom) before gather!
    z_k_idx = torch.where(z_k < NUM_POSE_TOKENS, z_k, torch.zeros_like(z_k)).clamp(0, NUM_POSE_TOKENS - 1).unsqueeze(-1)
    z_next_idx = torch.where(z_next < NUM_POSE_TOKENS, z_next, torch.zeros_like(z_next)).clamp(0, NUM_POSE_TOKENS - 1).unsqueeze(-1)

    lp_th_next = lp_th_safe.gather(-1, z_next_idx).squeeze(-1)
    lp_old_next = lp_old_safe.gather(-1, z_next_idx).squeeze(-1)

    is_masked_k = (z_k == MASK_POSE_TOKEN) & mov_b
    is_unmasked_k = (z_k < NUM_POSE_TOKENS) & mov_b
    case_a_reveal = is_masked_k & (z_next < NUM_POSE_TOKENS)
    case_b_revise = is_unmasked_k & (z_next != z_k) & (z_next < NUM_POSE_TOKENS)
    case_b_stay = is_unmasked_k & (z_next == z_k)

    jump_mask = case_a_reveal | case_b_revise
    lr_old_node = torch.where(jump_mask, lp_th_next - lp_old_next, torch.zeros_like(lp_th_next, dtype=torch.float64))

    gq = float(g_q)
    if gq < 1.0 - 1e-12:
        p_th_cur = probs_th.gather(-1, z_k_idx).squeeze(-1)
        p_old_cur = p_old_d.gather(-1, z_k_idx).squeeze(-1)
        stay_th = (p_th_cur + (1.0 - p_th_cur) * gq).clamp_min(1e-12)
        stay_old = (p_old_cur + (1.0 - p_old_cur) * gq).clamp_min(1e-12)
        lr_old_node = torch.where(case_b_stay, stay_th.log() - stay_old.log(), lr_old_node)

    lr_old_node = lr_old_node.masked_fill(~mov_b, 0.0)
    # [U-P0-5] Variance-stabilized 1 / sqrt(N_i) normalization for per-step PPO clipping
    lr_z_norm = lr_old_node.sum(dim=-1) / torch.sqrt(mov_cnt.double())

    # [U-P0-4] Exact analytical FP64 8-class legal-support KL(p_theta || p_ref) >= 0 (ZERO MC variance, ZERO NaN backward!)
    kl_tok = (probs_th * (lp_th_safe - lp_ref_safe)).sum(dim=-1).clamp_min(0.0)
    kl_z_exact_row = kl_tok.masked_fill(~mov_b, 0.0).sum(dim=-1).float() / mov_cnt

    # Exact DoMinO legal-support posterior cross-entropy CE(p_ref, p_theta)
    ce_tok = (-p_ref_d * lp_th_safe).sum(dim=-1)
    ce_z_row = ce_tok.masked_fill(~mov_b, 0.0).sum(dim=-1).float() / mov_cnt

    counts = {
        "case_a_reveal": int(case_a_reveal.sum().item()),
        "case_b_revise": int(case_b_revise.sum().item()),
        "case_b_stay": int(case_b_stay.sum().item()),
    }
    return lr_z_norm, kl_z_exact_row, ce_z_row, counts


def compute_v40_pure_rust_rewards(
    evals: List[Dict[str, Any]],
    b_cond: int,
    group_size: int,
    alpha_wl: float,
    alpha_div: float,
) -> Tuple[torch.Tensor, np.ndarray, Dict[str, float]]:
    """[U-P0-6] 100% Pure Real-Rust Physical Reward (ZERO neural Critic!) + Bounded HF-Chain Bonus.

    For feasible 300 um layouts (`-1.0` if infeasible):
      R_i = (1.60*c_i - 0.28*p_v - alpha_wl*p_l - 0.05*p_d) / n_i
            + min(0.04, 0.40 / n_i) * hf_chain_rate_i * 1[n_hf > 0]
            + alpha_div * 1[c_i == c_max] * tanh(d_min / 0.20)
    Guarantees HF-chain bonus can NEVER outweigh 1 real copper connection (`1.60 / n_i`) for ANY `n_i`!
    """
    r_mat = np.zeros((b_cond, group_size), dtype=np.float32)
    r_strict_mat = np.zeros((b_cond, group_size), dtype=np.float32)
    zero_var_copper_groups = 0
    zero_var_reward_groups = 0
    unique_ratios: List[float] = []

    for bi in range(b_cond):
        grp = evals[bi * group_size : (bi + 1) * group_size]
        feas = [bool(e.get("strict_feasible_300um", e.get("zero_collision_300um", False))) for e in grp]
        cus = [int(grp[gi]["resolved_conns"]) if feas[gi] else -1 for gi in range(group_size)]
        max_cu = max(cus)
        if max(cus) == min(cus):
            zero_var_copper_groups += 1
        ys = [np.asarray(e["y_leg"], dtype=np.float32)[:, :2] for e in grp]

        # Unique layout diversity metric (>= 0.5 mm mean L2 separation)
        uniq_cnt = 0
        for gi in range(group_size):
            peers = [j for j in range(group_size) if j != gi]
            if not peers or min(float(np.mean(np.linalg.norm(ys[gi] - ys[j], axis=-1))) for j in peers) >= 0.05:
                uniq_cnt += 1
        unique_ratios.append(float(uniq_cnt) / float(max(1, group_size)))

        for gi, ev in enumerate(grp):
            r_strict_mat[bi, gi] = float(ev["reward_strict"])
            if not feas[gi]:
                r_mat[bi, gi] = -1.0
                continue
            n = max(1, int(ev["total_conns"]))
            c = float(ev["resolved_conns"])
            vias = float(max(0, int(ev["num_vias"])))
            p_v = vias / (1.0 + vias / 2.0)
            ref_l = max(5.0, float(n) * 3.5)
            l_mm = float(ev.get("wirelength_mm", 0.0))
            p_l = l_mm / (ref_l + l_mm)
            disp = float(ev.get("proj_disp_mm", 0.0))
            p_d = disp / (2.0 + disp)
            base_r = (1.60 * c - 0.28 * p_v - float(alpha_wl) * p_l - 0.05 * p_d) / float(n)

            # [U-P0-6] Strictly bounded HF bonus: <= 0.40/n_i < 1.60/n_i (NEVER beats 1 copper connection!)
            ch_tot = int(ev.get("chain_total", 0))
            ch_ok = int(ev.get("chain_ok", 0))
            if ch_tot > 0:
                hf_w = min(0.04, 0.40 / float(n))
                hf_bonus = hf_w * (float(ch_ok) / float(ch_tot))
            else:
                hf_bonus = 0.0

            div_bonus = 0.0
            if cus[gi] == max_cu and max_cu > 0:
                peers = [j for j in range(group_size) if j != gi and cus[j] == max_cu]
                if peers:
                    min_dist = min(float(np.mean(np.linalg.norm(ys[gi] - ys[j], axis=-1))) for j in peers)
                    div_bonus = float(alpha_div) * math.tanh(min_dist / 0.20)
                else:
                    div_bonus = float(alpha_div)
            r_mat[bi, gi] = float(base_r + hf_bonus + div_bonus)

        if float(np.std(r_mat[bi])) < 1e-5:
            zero_var_reward_groups += 1

    return torch.from_numpy(r_mat), r_strict_mat, {
        "zero_var_copper_frac": float(zero_var_copper_groups) / float(max(1, b_cond)),
        "zero_var_reward_frac": float(zero_var_reward_groups) / float(max(1, b_cond)),
        "unique_layout_ratio": float(np.mean(unique_ratios)) if unique_ratios else 0.0,
    }


def compute_ema_normalized_loo_advantages(rewards: torch.Tensor, sigma_ema: float) -> Tuple[torch.Tensor, float]:
    loo_adv = compute_loo_advantages(rewards)
    row_std = rewards.std(dim=1, unbiased=False, keepdim=True)
    mean_std = float(row_std.mean().item())
    new_sigma_ema = 0.95 * float(sigma_ema) + 0.05 * mean_std
    denom = torch.clamp(row_std, min=max(0.5 * new_sigma_ema, 0.015))
    adv_norm = torch.clamp(loo_adv / denom, -3.0, 3.0)
    adv_norm = torch.where(row_std < 1e-6, torch.zeros_like(adv_norm), adv_norm)
    return adv_norm, new_sigma_ema


def pid_update_beta_xy(
    beta_xy: float,
    mean_kl_xy: float,
    kl_target: float = 0.010,
    beta_min: float = 0.004,
    beta_max: float = 0.040,
) -> float:
    err = max(-1.0, min(1.0, (float(mean_kl_xy) - float(kl_target)) / max(1e-6, float(kl_target))))
    new_beta = float(beta_xy) * math.exp(0.15 * err)
    return max(float(beta_min), min(float(beta_max), new_beta))


def configure_v40_param_groups(
    model: SubcircuitFlowPlacerV3,
    lr_vel: float,
    lr_pose: float,
    unfreeze_last_layers: int = 3,
) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter], List[Dict[str, Any]]]:
    """[U-P0-5] Unfreeze last 3 GPS blocks + vel head + pose head with decoupled LR & independent grad clip."""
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
    for idx in range(max(0, n_l - int(unfreeze_last_layers)), n_l):
        for p in model.layers[idx].parameters():
            p.requires_grad = True
            vel_bb_params.append(p)
        for p in model.layer_ts_projs[idx].parameters():
            p.requires_grad = True
            vel_bb_params.append(p)

    param_groups = [
        {"params": vel_bb_params, "lr": float(lr_vel), "weight_decay": 1e-4},
        {"params": pose_params, "lr": float(lr_pose), "weight_decay": 1e-4},
    ]
    return vel_bb_params, pose_params, param_groups


class MockRustPoolDryRunOnly:
    """Deterministic geometric mock evaluator strictly for `--dry-run-cpu --mock-reward` fallback."""

    def eval_batch(self, tasks: List[Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, bool]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for fx, spec, y5_mov, force_same_layer in tasks:
            _, y_leg, leg_info = snap_flow_output_checked_p0c(
                fx, y5_mov, legalize=True, enforce_polarity=True, force_anchor_layer=force_same_layer, enforce_chains=True
            )
            n_c = max(1, len(spec["connections_spec"]))
            xy_mm = np.asarray(y_leg, dtype=np.float32)[:, :2] * 10.0
            wl_mm = float(np.sum(np.linalg.norm(xy_mm, axis=-1)) * 1.4 + 2.0)
            disp = float(leg_info.get("proj_disp_mm", 0.0))
            feas = leg_info.get("status") == "ok"
            res_c = max(1, min(n_c, int(round(n_c * max(0.5, min(1.0, 1.08 - 0.012 * (wl_mm / n_c))))))) if feas else 0
            vias = int(np.sum(np.asarray(y_leg, dtype=np.float32)[:, 4] < 0.0))
            r_str = (float(res_c) / float(n_c) - 0.05 * vias / float(n_c) - 0.02 * (wl_mm / max(5.0, n_c * 3.5))) if feas else -1.0
            ch_tot = len([ch for ch in fx.get("chains", []) if len(ch) >= 2])
            out.append(
                {
                    "fixture_id": fx["fixture_id"],
                    "board_id": fx.get("board_id", fx["fixture_id"]),
                    "family": fx["family"],
                    "zero_collision_300um": feas,
                    "zero_collision_0mm": feas,
                    "strict_feasible_300um": feas,
                    "resolved_conns": res_c,
                    "total_conns": n_c,
                    "resolved_ratio": float(res_c) / float(n_c),
                    "num_vias": vias,
                    "wirelength_mm": wl_mm,
                    "proj_disp_mm": disp,
                    "chain_ok": ch_tot,
                    "chain_total": ch_tot,
                    "reward_strict": float(r_str),
                    "legalize_status": leg_info["status"],
                    "y_leg": np.asarray(y_leg, dtype=np.float32),
                }
            )
        return out

    def close(self) -> None:
        pass


@torch.no_grad()
def collect_mix_dflow_rollout(
    model_old: SubcircuitFlowPlacerV3,
    model_ref: SubcircuitFlowPlacerV3,
    fx_items: List[Dict[str, Any]],
    rust_pool: Any,
    device: torch.device,
    mode: str,
    window_l: int,
    window_w: int,
    group_size: int = 8,
    k_steps: int = 10,
    unmask_steps: int = 7,
    sde_amp: float = 0.45,
    temp_z: float = 1.05,
    rev_rate_h: float = 0.0,
    same_layer_per_group: int = 6,
    sigma_ema: float = 0.025,
    alpha_wl: float = 0.12,
    alpha_div: float = 0.010,
    damped_alpha: float = 0.15,
    force_independent_x0: bool = False,
) -> Dict[str, Any]:
    """[U-P0-1,3,4,5,6] Collect MixGRPO + dFlowGRPO rollout with:
      - Unbounded pin-local Gaussian `x_0` (`[U-P0-1]`);
      - Multi-seed stratified `x_0`: >=4 independent seeds x 2 forks (Fast) or all `G` independent (Turbo / circuit breaker) (`[U-P0-3]`);
      - Window capped at `l <= 4` (`W(l) subset {0..7}`) (`[U-P0-3]`);
      - Exact absorbing Case A CTMC (`rev_rate_h=0.0` default) strictly honoring `forbid_bottom` (`[U-P0-4]`);
      - Post-window `damped_alpha=0.15` projection strictly after `W(l)` (`[U-P0-5]`);
      - Pure real-Rust physical rewards with bounded HF bonus (`[U-P0-6]`).
    """
    assert 1 <= unmask_steps <= k_steps
    assert 0 <= window_l <= min(4, k_steps - window_w), f"window_l={window_l} exceeds cap l_max={min(4, k_steps - window_w)}"
    window_set = set(range(window_l, window_l + window_w))
    window_end = window_l + window_w - 1
    g_q = math.exp(-float(rev_rate_h))

    model_old.eval()
    model_ref.eval()

    b_cond = len(fx_items)
    total_m = b_cond * group_size
    rep_samples = [it["sample"] for it in fx_items for _ in range(group_size)]

    forbid_bottom_list = [(gi < same_layer_per_group) for _ in range(b_cond) for gi in range(group_size)]
    forbid_bottom = torch.tensor(forbid_bottom_list, device=device, dtype=torch.bool)

    batch = collate_grpo_conditions(rep_samples, device)
    cond, adj, fixed_p = batch["cond"], batch["adj"], batch["fixed_pose"]
    nm, mm = batch["node_mask"], batch["mov_mask"]
    mm_e = mm.unsqueeze(-1)
    n_max = cond.shape[1]

    mu_0 = make_flow_v3_x0_mean_torch(cond)
    scale_xy = torch.tensor([SIGMA_XY, SIGMA_XY], device=device, dtype=torch.float32)

    # [U-P0-1] & [U-P0-3] Unbounded multi-seed stratified x_0 (NEVER single shared x_0!)
    fast_temps = [0.35, 0.55, 0.70, 0.85]
    turbo_temps = [0.35, 0.45, 0.55, 0.65, 0.70, 0.78, 0.85, 0.95]
    xy_init = torch.zeros_like(mu_0)
    use_all_indep = (mode == "turbo") or force_independent_x0 or (group_size <= 4)

    for bi in range(b_cond):
        row0 = bi * group_size
        mu0_c = mu_0[row0 : row0 + 1]  # [1, N, 2]
        if use_all_indep:
            # All G independent stratified x_0 (Turbo default or Fast circuit breaker!)
            t_list = [turbo_temps[gi % len(turbo_temps)] if group_size > 4 else fast_temps[gi % len(fast_temps)] for gi in range(group_size)]
            for gi, t_init in enumerate(t_list):
                eps_i = torch.randn((1, n_max, 2), device=device)
                xy_init[row0 + gi : row0 + gi + 1] = mu0_c + float(t_init) * SIGMA_XY * eps_i
        else:
            # Fast: 4 stratified independent x_0 ([0.35, 0.55, 0.70, 0.85]) x 2 window forks
            n_seeds = 4
            forks_per = max(1, group_size // n_seeds)
            for si in range(n_seeds):
                eps_s = torch.randn((1, n_max, 2), device=device)
                x0_s = mu0_c + float(fast_temps[si]) * SIGMA_XY * eps_s
                a_i = row0 + si * forks_per
                b_i = row0 + group_size if si == n_seeds - 1 else row0 + (si + 1) * forks_per
                xy_init[a_i:b_i] = x0_s
    xy = xy_init * mm_e

    z_cur = torch.full((total_m, n_max), MASK_POSE_TOKEN, device=device, dtype=torch.long)
    h = 1.0 / float(k_steps)

    step_records: List[Dict[str, Any]] = []
    illegal_bottom_draws = 0
    total_forbid_bottom_draws = 0
    ctmc_event_counts = {"case_a_reveal": 0, "case_b_revise": 0, "case_b_stay": 0}

    for k in range(k_steps):
        t_k = k / float(k_steps)
        s_k = min(1.0, k / float(unmask_steps))
        s_next = min(1.0, (k + 1) / float(unmask_steps))
        rho_k = 1.0 if s_next >= 1.0 - 1e-9 else (s_next - s_k) / max(1e-6, 1.0 - s_k)
        in_window = k in window_set

        z_oh = F.one_hot(z_cur, num_classes=9).float() * mm_e
        ts_emb = make_ts_embedding_torch(
            torch.full((total_m, 1), t_k, device=device, dtype=torch.float32),
            torch.full((total_m, 1), s_k, device=device, dtype=torch.float32),
            T_EMBED_DIM,
        )
        v_old, z_logits_old = model_old.forward_batch(cond, fixed_p, xy, z_oh, ts_emb, adj, node_mask=nm)

        if in_window:
            v_ref, z_logits_ref = model_ref.forward_batch(cond, fixed_p, xy, z_oh, ts_emb, adj, node_mask=nm)
            mu_old, d_var = sde_kernel_step(xy, v_old, mu_0, scale_xy, s=t_k, h=h, amp=sde_amp)
            mu_ref, _ = sde_kernel_step(xy, v_ref, mu_0, scale_xy, s=t_k, h=h, amp=sde_amp)
            raw_xy = (mu_old + torch.sqrt(d_var) * torch.randn_like(mu_old)) * mm_e
            xy_next = raw_xy
        else:
            v_ref, z_logits_ref = None, None
            mu_old, mu_ref, d_var, raw_xy = None, None, None, None
            xy_next = (xy + h * v_old) * mm_e

        probs_old, lp_old_full, _ = masked_categorical_probs_and_logp(z_logits_old, temp_z, forbid_bottom)
        mov_b = mm > 0.5
        is_hid = (z_cur == MASK_POSE_TOKEN) & mov_b
        is_unmasked = (z_cur < NUM_POSE_TOKENS) & mov_b
        z_next = z_cur.clone()

        # Case A: unmask masked pose tokens (absorbing CTMC)
        if s_k < 1.0 and bool(is_hid.any().item()):
            if s_next >= 1.0 - 1e-9:
                rev_mask = is_hid
            else:
                rev_mask = is_hid & (torch.rand((total_m, n_max), device=device) < rho_k)

            if bool(rev_mask.any().item()):
                if in_window:
                    c_draw = torch.multinomial(probs_old.reshape(-1, NUM_POSE_TOKENS), 1).reshape(total_m, n_max)
                else:
                    c_draw = lp_old_full.argmax(dim=-1)
                z_next = torch.where(rev_mask, c_draw, z_next)
                if in_window:
                    ctmc_event_counts["case_a_reveal"] += int(rev_mask.sum().item())

        # Case B: strictly disabled by default (`rev_rate_h = 0.0`, `g_q = 1.0`) per [U-P0-4]
        if in_window and bool(is_unmasked.any().item()):
            if g_q < 1.0 - 1e-12:
                jump_ev = is_unmasked & (torch.rand((total_m, n_max), device=device) < (1.0 - g_q))
                if bool(jump_ev.any().item()):
                    c_rev = torch.multinomial(probs_old.reshape(-1, NUM_POSE_TOKENS), 1).reshape(total_m, n_max)
                    z_next = torch.where(jump_ev, c_rev, z_next)
                ctmc_event_counts["case_b_revise"] += int((is_unmasked & (z_next != z_cur)).sum().item())
            ctmc_event_counts["case_b_stay"] += int((is_unmasked & (z_next == z_cur)).sum().item())

        # Hard zero-illegal-bottom invariant verification at EVERY step!
        fb_active = forbid_bottom.unsqueeze(-1) & mov_b & (z_next < NUM_POSE_TOKENS)
        total_forbid_bottom_draws += int(fb_active.sum().item())
        bad_mask = fb_active & (z_next >= 4)
        n_bad = int(bad_mask.sum().item())
        illegal_bottom_draws += n_bad
        if n_bad > 0:
            raise AssertionError(f"Illegal bottom-layer pose drawn in forbid_bottom slot at k={k} (count={n_bad})!")

        # [U-P0-5] Late-stage damped projection (`damped_alpha=0.15`) strictly POST-window (`k > window_end`)
        # so pre-projection Gaussian SDE log-ratios inside `W(l)` remain 100% exact!
        if (
            not in_window
            and k > window_end
            and damped_alpha > 0.0
            and k in (unmask_steps, k_steps - 2)
            and not bool(((z_next == MASK_POSE_TOKEN) & mov_b).any().item())
        ):
            u_clean_all = (xy + float(1.0 - t_k) * v_old).cpu().numpy()
            z_np_s = z_next.cpu().numpy()
            denom = max(float(h), 1.0 - float(t_k))
            damp_scale = float(damped_alpha) * float(h) / denom
            delta_all = np.zeros_like(u_clean_all)
            for bi, it in enumerate(fx_items):
                fx = it["fx"]
                n_mov = int(it["sample"]["n_mov"])
                for gi in range(group_size):
                    row = bi * group_size + gi
                    ck, sk_v, lk = zrel_to_cs_lay_np(z_np_s[row, 1 : 1 + n_mov])
                    u_row = u_clean_all[row, 1 : 1 + n_mov]
                    y5_u = np.stack([u_row[:, 0], u_row[:, 1], ck, sk_v, lk], axis=-1).astype(np.float32)
                    _, y_leg, leg_info = snap_flow_output_checked_p0c(
                        fx, y5_u, legalize=True, enforce_polarity=False, force_anchor_layer=(gi < same_layer_per_group), enforce_chains=False
                    )
                    if leg_info["status"] == "ok":
                        delta_all[row, 1 : 1 + n_mov] = np.clip(y_leg[:, 0:2] - u_row, -0.4, 0.4) * damp_scale
            xy_next = (xy_next + torch.from_numpy(delta_all).to(device)) * mm_e

        if in_window:
            assert z_logits_ref is not None and mu_old is not None and mu_ref is not None and d_var is not None and raw_xy is not None
            _, lp_ref_full, _ = masked_categorical_probs_and_logp(z_logits_ref, temp_z, forbid_bottom)
            step_records.append(
                {
                    "k": k,
                    "t_k": t_k,
                    "s_k": s_k,
                    "xy_k": xy.detach().cpu(),
                    "z_k": z_cur.detach().cpu(),
                    "z_next": z_next.detach().cpu(),
                    "raw_xy": raw_xy.detach().cpu(),
                    "mu_old": mu_old.detach().cpu(),
                    "mu_ref": mu_ref.detach().cpu(),
                    "d_var": d_var.detach().cpu(),
                    "probs_old_full": probs_old.detach().cpu(),
                    "lp_old_full": lp_old_full.detach().cpu(),
                    "lp_ref_full": lp_ref_full.detach().cpu(),
                }
            )

        xy = xy_next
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
    r_train, r_strict_np, var_stats = compute_v40_pure_rust_rewards(
        evals=evals,
        b_cond=b_cond,
        group_size=group_size,
        alpha_wl=alpha_wl,
        alpha_div=alpha_div,
    )
    adv_mat, new_sigma_ema = compute_ema_normalized_loo_advantages(r_train, sigma_ema)

    return {
        "batch_cpu": {k: v.cpu() for k, v in batch.items()},
        "mu_0_cpu": mu_0.cpu(),
        "forbid_bottom_cpu": forbid_bottom.cpu(),
        "step_records": step_records,
        "window_l": window_l,
        "window_w": window_w,
        "used_all_indep_x0": use_all_indep,
        "rewards_train": r_train,
        "rewards_strict": r_strict_np,
        "advantages": adv_mat,
        "sigma_ema": new_sigma_ema,
        "evals": evals,
        "illegal_bottom_draws": illegal_bottom_draws,
        "total_forbid_bottom_draws": total_forbid_bottom_draws,
        "ctmc_event_counts": ctmc_event_counts,
        "var_stats": var_stats,
    }


def accumulate_mix_dflow_per_step_grads(
    model: SubcircuitFlowPlacerV3,
    roll: Dict[str, Any],
    sl_a: int,
    sl_b: int,
    device: torch.device,
    k_steps: int,
    sde_amp: float,
    temp_z: float,
    rev_rate_h: float,
    beta_xy: float,
    beta_z: float = 0.008,
    lambda_ce: float = 0.015,
    clip_eps: float = 0.10,
    assert_zero_init_ratio: bool = False,
) -> Dict[str, float]:
    """[U-P0-4] & [U-P0-5] Single-pass O(1)-VRAM per-step `k in W(l)` PPO clipping with:
      - Variance-stabilized per-step log-ratio `lr_x / sqrt(2*N_i) + lr_z / sqrt(N_i)` clipped at `1 +/- clip_eps`
        PER STEP `k` (fixes `r^{1/(2*N*|W|)}` clipping disablement!);
      - Exact analytical FP64 8-class legal-support `KL(p_theta || p_ref)` (`beta_z=0.008`) +
        DoMinO legal-support `CE(p_ref, p_theta)` (`lambda_ce=0.015`).
    """
    cond_m = roll["batch_cpu"]["cond"][sl_a:sl_b].to(device)
    adj_m = roll["batch_cpu"]["adj"][sl_a:sl_b].to(device)
    fp_m = roll["batch_cpu"]["fixed_pose"][sl_a:sl_b].to(device)
    nm_m = roll["batch_cpu"]["node_mask"][sl_a:sl_b].to(device)
    mm_m = roll["batch_cpu"]["mov_mask"][sl_a:sl_b].to(device)
    mm_e = mm_m.unsqueeze(-1)
    mov_b = mm_m > 0.5
    mov_cnt_d = mm_m.sum(dim=-1).clamp_min(1.0).double()
    mu0_m = roll["mu_0_cpu"][sl_a:sl_b].to(device)
    fb_m = roll["forbid_bottom_cpu"][sl_a:sl_b].to(device)
    adv_m = roll["advantages"].reshape(-1)[sl_a:sl_b].to(device).float()
    m_cnt = sl_b - sl_a
    scale_xy = torch.tensor([SIGMA_XY, SIGMA_XY], device=device, dtype=torch.float32)
    h = 1.0 / float(k_steps)
    g_q = math.exp(-float(rev_rate_h))
    step_recs = roll["step_records"]
    win_len = float(max(1, len(step_recs)))

    loss_total_val = 0.0
    kl_xy_sum = 0.0
    kl_z_sum = 0.0
    ce_z_sum = 0.0
    max_abs_lr = 0.0
    clip_frac_sum = 0.0

    for sr in step_recs:
        t_k, s_k = sr["t_k"], sr["s_k"]
        xy_k = sr["xy_k"][sl_a:sl_b].to(device)
        z_k = sr["z_k"][sl_a:sl_b].to(device)
        z_next = sr["z_next"][sl_a:sl_b].to(device)
        raw_xy = sr["raw_xy"][sl_a:sl_b].to(device)
        mu_old = sr["mu_old"][sl_a:sl_b].to(device)
        mu_ref = sr["mu_ref"][sl_a:sl_b].to(device)
        d_var = sr["d_var"].to(device)
        probs_old_full = sr["probs_old_full"][sl_a:sl_b].to(device)
        lp_old_full = sr["lp_old_full"][sl_a:sl_b].to(device)
        lp_ref_full = sr["lp_ref_full"][sl_a:sl_b].to(device)

        z_oh = F.one_hot(z_k, num_classes=9).float() * mm_e
        ts_emb = make_ts_embedding_torch(
            torch.full((m_cnt, 1), t_k, device=device),
            torch.full((m_cnt, 1), s_k, device=device),
            T_EMBED_DIM,
        )
        v_th, z_logits_th = model.forward_batch(cond_m, fp_m, xy_k, z_oh, ts_emb, adj_m, node_mask=nm_m)
        mu_th, _ = sde_kernel_step(xy_k, v_th, mu0_m, scale_xy, s=t_k, h=h, amp=sde_amp)
        lr_x_sum, kl_xy_row = compute_step_xy_logratio_and_kl(mu_th, d_var, raw_xy, mu_old, mu_ref, mov_b)
        # [U-P0-5] Variance-stabilized 1 / sqrt(2 * N_i) normalization per step k
        lr_x_norm = lr_x_sum / torch.sqrt(2.0 * mov_cnt_d)

        lr_z_norm, kl_z_row, ce_z_row, _ = compute_dflow_step_z_logratio_and_exact_regs(
            z_logits_th=z_logits_th,
            z_k=z_k,
            z_next=z_next,
            probs_old_full=probs_old_full,
            lp_old_full=lp_old_full,
            lp_ref_full=lp_ref_full,
            mov_mask=mm_m,
            forbid_bottom_row=fb_m,
            temp_z=temp_z,
            g_q=g_q,
        )

        log_r_k = lr_x_norm + lr_z_norm  # FP64 [M]
        step_max_lr = float(log_r_k.abs().max().item())
        max_abs_lr = max(max_abs_lr, step_max_lr)
        if not bool(log_r_k.isfinite().all().item()) or step_max_lr > 15.0:
            raise RuntimeError(f"Unstable per-step log-ratio at k={sr['k']} (max_abs={step_max_lr:.3f})")
        if assert_zero_init_ratio and step_max_lr > 1e-6:
            raise AssertionError(f"Exact behavior-policy parity failed at theta==theta_old (k={sr['k']}): max_abs_lr={step_max_lr:.3e}")

        r_k = log_r_k.exp().float()
        u_surr = r_k * adv_m
        c_surr = r_k.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_m
        pg_k = torch.minimum(u_surr, c_surr).mean()
        clipped_k = float(((r_k - 1.0).abs() > clip_eps).float().mean().item())

        reg_k = float(beta_xy) * kl_xy_row.mean() + float(beta_z) * kl_z_row.mean() + float(lambda_ce) * ce_z_row.mean()
        step_loss = (-pg_k + reg_k) / win_len
        if not bool(torch.isfinite(step_loss).item()):
            raise RuntimeError(f"Non-finite MixGRPO+dFlowGRPO step loss at k={sr['k']}")
        step_loss.backward()

        loss_total_val += float(step_loss.item())
        kl_xy_sum += float(kl_xy_row.mean().item())
        kl_z_sum += float(kl_z_row.mean().item())
        ce_z_sum += float(ce_z_row.mean().item())
        clip_frac_sum += clipped_k

    return {
        "loss": loss_total_val,
        "max_abs_log_ratio": max_abs_lr,
        "clip_frac": clip_frac_sum / win_len,
        "mean_kl_xy": kl_xy_sum / win_len,
        "mean_kl_z": kl_z_sum / win_len,
        "mean_ce_z": ce_z_sum / win_len,
    }


def _init_3cad_curriculum(
    train_fxs: List[Dict[str, Any]],
    jlc_upsample: int,
    dagger_hist_paths: Sequence[Optional[Path]] = (),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    hist_cu_var: Dict[str, Tuple[float, bool, float]] = {}
    for p in dagger_hist_paths:
        if p is not None and p.is_file():
            for row in pickle.load(p.open("rb")):
                fid = str(row.get("fixture_id", ""))
                cands = row.get("candidates", [])
                if len(cands) >= 2:
                    cus = [int(c.get("resolved_conns", 0)) for c in cands]
                    tots = [max(1, int(c.get("total_conns", 1))) for c in cands]
                    vias = [int(c.get("num_vias", 0)) for c in cands]
                    mc = float(np.mean([c / t for c, t in zip(cus, tots)]))
                    hv = max(cus) > min(cus)
                    mv = float(np.mean(vias))
                    prev = hist_cu_var.get(fid)
                    if prev is None or hv:
                        hist_cu_var[fid] = (mc, hv or (prev[1] if prev else False), mv)

    n = len(train_fxs)
    diff = np.zeros(n, dtype=np.float64)
    is_hard = np.zeros(n, dtype=bool)
    cad_w = np.ones(n, dtype=np.float64)
    for i, it in enumerate(train_fxs):
        fid = str(it["fx"]["fixture_id"])
        cad = str(it.get("cad_source", "kicad"))
        cad_w[i] = float(jlc_upsample) if cad == "jlc" else 1.0
        if fid in hist_cu_var:
            mc, hv, mv = hist_cu_var[fid]
            diff[i] = 0.25 + 1.5 * (1.0 - mc) + (2.0 if hv else 0.0) + 0.3 * min(1.0, mv / 4.0)
            is_hard[i] = hv or (mc < 0.99)
        else:
            diff[i] = 0.60 + 0.05 * len(it["fx"]["parts"])
            is_hard[i] = False
    return diff, is_hard, cad_w


def _compute_3cad_curriculum_probs(diff: np.ndarray, is_hard: np.ndarray, cad_w: np.ndarray) -> np.ndarray:
    w = np.maximum(diff * cad_w, 1e-8)
    if not np.any(is_hard) or np.all(is_hard):
        return w / np.sum(w)
    p = np.zeros_like(w)
    p[is_hard] = 0.70 * (w[is_hard] / np.sum(w[is_hard]))
    p[~is_hard] = 0.30 * (w[~is_hard] / np.sum(w[~is_hard]))
    return p / np.sum(p)


def _load_grpo_fixture_pack(grpo_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    tr_3cad = grpo_dir / "v40_grpo_fixtures_3cad_train.pkl"
    va_3cad = grpo_dir / "v40_grpo_fixtures_3cad_val.pkl"
    if tr_3cad.is_file() and va_3cad.is_file():
        return pickle.load(tr_3cad.open("rb")), pickle.load(va_3cad.open("rb")), "3cad_v40"
    tr_leg = grpo_dir / "v3_grpo_fixtures_train.pkl"
    va_leg = grpo_dir / "v3_grpo_fixtures_val.pkl"
    if tr_leg.is_file() and va_leg.is_file():
        return pickle.load(tr_leg.open("rb")), pickle.load(va_leg.open("rb")), "kicad_v3_fallback"
    raise FileNotFoundError(f"Could not find GRPO fixture pack under {grpo_dir}")


def _resolve_mode_defaults(args: argparse.Namespace) -> Dict[str, Any]:
    """[U-P0-3,4,5] Resolve Fast vs Turbo exact P0-audited hyperparameters."""
    is_fast = args.mode == "fast"
    cfg = {
        "outer_steps": args.outer_steps if args.outer_steps is not None else (100 if is_fast else 120),
        "window_w": args.window_w if args.window_w is not None else (3 if is_fast else 4),
        "window_tau0": args.window_tau0 if args.window_tau0 is not None else (18 if is_fast else 22),
        "window_l_max": min(int(args.window_l_max), max(0, int(args.k_steps) - (args.window_w if args.window_w is not None else (3 if is_fast else 4)))),
        "lr_vel": args.lr_vel if args.lr_vel is not None else (3.0e-5 if is_fast else 3.5e-5),
        "lr_pose": args.lr_pose if args.lr_pose is not None else (6.0e-5 if is_fast else 7.0e-5),
        "sde_amp_start": args.sde_amp_start if args.sde_amp_start is not None else (0.45 if is_fast else 0.55),
        "sde_amp_end": args.sde_amp_end if args.sde_amp_end is not None else (0.30 if is_fast else 0.35),
        "temp_z": args.temp_z if args.temp_z is not None else (1.05 if is_fast else 1.15),
        "same_layer_per_group": args.same_layer_per_group if args.same_layer_per_group is not None else (6 if is_fast else 5),
        "alpha_wl": args.alpha_wl if args.alpha_wl is not None else (0.12 if is_fast else 0.09),
        "alpha_div": args.alpha_div if args.alpha_div is not None else (0.010 if is_fast else 0.030),
        "clip_eps": float(args.clip_eps),
        "ppo_epochs": int(args.ppo_epochs),
        "rev_rate_h": float(args.rev_rate_h),
        "beta_z": float(args.beta_z),
        "lambda_ce": float(args.lambda_ce),
        "unfreeze_last_layers": int(args.unfreeze_last_layers),
        "damped_alpha": float(args.damped_alpha),
    }
    if args.dry_run_cpu:
        cfg["outer_steps"] = min(cfg["outer_steps"], 2)
    return cfg


def run_stage_grpo(args: argparse.Namespace, device: torch.device) -> None:
    if args.mock_reward and not args.dry_run_cpu:
        raise RuntimeError("--mock-reward is strictly forbidden outside --dry-run-cpu! Real Rust ROUTE3D is required.")

    cfg = _resolve_mode_defaults(args)
    run_name = f"micro_v40_{args.mode}_{args.track}_3cad"
    print(f"\n========== MICRO v4.0 STAGE 2: {run_name} (P0-Hardened MixGRPO + dFlowGRPO) ==========", flush=True)
    rng = seed_all(args.seed + (10 if args.mode == "turbo" else 0) + (100 if args.track == "scratch" else 0))
    t0 = time.perf_counter()

    if args.init_ckpt is not None:
        init_ckpt = args.init_ckpt
    elif args.track == "ft":
        init_ckpt = NEXT4_OUT / f"micro_v39_{args.mode}_3cad" / f"micro_v39_{args.mode}_3cad.pt"
    else:
        init_ckpt = HERE / "out_sft_scratch" / "micro_v40_base_scratch.pt"
    ref_ckpt = args.ref_ckpt if args.ref_ckpt is not None else init_ckpt
    assert init_ckpt.is_file(), f"Missing --init-ckpt: {init_ckpt}"
    assert ref_ckpt.is_file(), f"Missing --ref-ckpt: {ref_ckpt}"

    raw_train_fxs, raw_val_fxs, pack_tag = _load_grpo_fixture_pack(args.grpo_dir)
    train_fxs: List[Dict[str, Any]] = []
    for it in raw_train_fxs:
        it2 = dict(it)
        if "strict_spec_v2" not in it2:
            sp2, _ = build_strict_v2_clean_spec(it2["fx"], it2.get("strict_spec"))
            it2["strict_spec_v2"] = sp2
        if it2["strict_spec_v2"]["connections_spec"]:
            it2.setdefault("cad_source", "kicad")
            train_fxs.append(it2)

    val_fxs_all: List[Dict[str, Any]] = []
    for it in raw_val_fxs:
        it2 = dict(it)
        if "strict_spec_v2" not in it2:
            sp2, _ = build_strict_v2_clean_spec(it2["fx"], it2.get("strict_spec"))
            it2["strict_spec_v2"] = sp2
        if it2["strict_spec_v2"]["connections_spec"]:
            it2.setdefault("cad_source", "kicad")
            val_fxs_all.append(it2)

    # Hard zero-leakage check against blind_200 if present
    if args.blind200_pkl.is_file():
        b200 = pickle.load(args.blind200_pkl.open("rb"))
        b200_r = {norm_repo(x["fx"].get("repo", "")) for x in b200 if x["fx"].get("repo")}
        b200_b = {norm_board_id(x["fx"].get("board_id", "")) for x in b200 if x["fx"].get("board_id")}
        tr_r = {norm_repo(x["fx"].get("repo", "")) for x in train_fxs if x["fx"].get("repo")}
        tr_b = {norm_board_id(x["fx"].get("board_id", "")) for x in train_fxs if x["fx"].get("board_id")}
        assert not (tr_r & b200_r) and not (tr_b & b200_b), "GRPO train fixtures overlap blind_200!"

    val_cap = 2 if args.dry_run_cpu else int(args.val_fx_cap)
    val_fxs = _select_balanced_val(val_fxs_all, val_cap)

    val_layout = pickle.load((args.data_dir / "v3_layout_val.pkl").open("rb"))[: (4 if args.dry_run_cpu else 300)]
    test_layout_full = pickle.load((args.data_dir / "v3_layout_test.pkl").open("rb"))
    test_layout = test_layout_full[: (4 if args.dry_run_cpu else (args.test_geom_cap or len(test_layout_full)))]

    diff_scores, is_hard, cad_weights = _init_3cad_curriculum(
        train_fxs=train_fxs,
        jlc_upsample=int(args.jlc_upsample),
        dagger_hist_paths=(args.dagger2_pkl, args.dagger3_pkl),
    )

    ck_init = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    ck_ref = torch.load(ref_ckpt, map_location="cpu", weights_only=False)
    model = SubcircuitFlowPlacerV3(
        cond_dim=int(ck_init.get("cond_dim", FLOW_COND_DIM)),
        hidden_dim=int(ck_init.get("hidden_dim", 128)),
        num_layers=int(ck_init.get("num_layers", 7)),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ck_init["state_dict"], strict=True)

    model_ref = SubcircuitFlowPlacerV3(
        cond_dim=int(ck_ref.get("cond_dim", FLOW_COND_DIM)),
        hidden_dim=int(ck_ref.get("hidden_dim", 128)),
        num_layers=int(ck_ref.get("num_layers", 7)),
        dropout=0.0,
    ).to(device)
    model_ref.load_state_dict(ck_ref["state_dict"], strict=True)
    model_ref.eval()
    for p in model_ref.parameters():
        p.requires_grad = False

    vel_bb_params, pose_params, param_groups = configure_v40_param_groups(
        model,
        lr_vel=cfg["lr_vel"],
        lr_pose=cfg["lr_pose"],
        unfreeze_last_layers=cfg["unfreeze_last_layers"],
    )
    opt = torch.optim.AdamW(param_groups)

    conds_per_step = 2 if args.dry_run_cpu else int(args.conds_per_step)
    group_size = 4 if args.dry_run_cpu else int(args.group_size)
    same_layer_per_group = min(
        group_size - 1,
        3 if (args.dry_run_cpu and args.mode == "fast") else (2 if args.dry_run_cpu else cfg["same_layer_per_group"]),
    )
    k_eval_val = 2 if args.dry_run_cpu else 4

    use_real_rust = not args.mock_reward
    if use_real_rust:
        assert args.eda_cli.is_file(), f"Missing --eda-cli binary: {args.eda_cli}"
        n_rw = max(1, min((2 if args.dry_run_cpu else int(args.rust_workers)), (os.cpu_count() or 4)))
        rust_pool: Any = VerifiedPersistentRustPool(args.eda_cli, num_workers=n_rw, frame_timeout_sec=float(args.rust_timeout_sec))
    else:
        n_rw = 0
        rust_pool = MockRustPoolDryRunOnly()

    cad_cnt = dict(collections.Counter(it.get("cad_source", "kicad") for it in train_fxs))
    print(
        f"[{run_name}] device={device} dry_run={args.dry_run_cpu} rust={'REAL_VERIFY_V1:' + args.eda_cli.name if use_real_rust else 'MOCK'} "
        f"(workers={n_rw}) pack={pack_tag} train_fxs={len(train_fxs)} {cad_cnt} val_fxs={len(val_fxs)} | "
        f"steps={cfg['outer_steps']} conds={conds_per_step} G={group_size} K={args.k_steps} w={cfg['window_w']} l_max={cfg['window_l_max']} "
        f"rev_rate_h={cfg['rev_rate_h']} (absorbing={cfg['rev_rate_h']==0.0}) temp_z={cfg['temp_z']} "
        f"lr=(v:{cfg['lr_vel']:.1e},p:{cfg['lr_pose']:.1e}) unfreeze_gps={cfg['unfreeze_last_layers']} "
        f"damped_a={cfg['damped_alpha']} ppo_ep={cfg['ppo_epochs']} clip={cfg['clip_eps']} critic_in_rl=DISABLED | "
        f"vel_params={sum(p.numel() for p in vel_bb_params):,} pose_params={sum(p.numel() for p in pose_params):,}",
        flush=True,
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{run_name}.pt"
    onnx_path = out_dir / f"{run_name}.onnx"

    dagger_r5_buf: Dict[str, Dict[str, Any]] = {}
    actual_routed = 0
    total_illegal_bottom = 0
    total_fb_draws = 0
    window_l = 0
    steps_at_l = 0
    l_max = cfg["window_l_max"]
    eval_steps = {1, cfg["outer_steps"]} if args.dry_run_cpu else {20, 40, 60, 80, 100, cfg["outer_steps"]}
    step_snapshots: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    consec_high_zero_var = 0
    force_indep_x0 = False
    sde_bump = 0.0
    circuit_breaker_trips = 0

    val_k_steps = 6 if args.dry_run_cpu else 16
    val_unmask = 4 if args.dry_run_cpu else 12
    val0_rust: Dict[str, Any] = {}
    val0_geom: Dict[str, Any] = {}
    rollbacks = 0
    completed_steps = 0
    parity_checked = False

    def _save_best_peak(step_i: int, vr: Dict[str, Any], vg: Dict[str, Any]) -> None:
        torch.save(
            {
                "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "model_type": "SubcircuitFlowPlacerV3",
                "version": run_name,
                "mode": args.mode,
                "track": args.track,
                "cond_dim": FLOW_COND_DIM,
                "hidden_dim": 128,
                "num_layers": 7,
                "grpo_step": step_i,
                "jlc_upsample": int(args.jlc_upsample),
                "damped_alpha": float(cfg["damped_alpha"]),
                "val_rust": vr,
                "val_geom": vg,
            },
            ckpt_path,
        )
        # [X-P0-7] Immediately flush ONNX on every val peak!
        export_and_verify_micro_v40_onnx_strict(
            model,
            test_layout,
            onnx_path,
            max_diff_gate=float(args.onnx_max_diff),
            num_verify_samples=(4 if args.dry_run_cpu else 12),
        )

    try:
        val0_rust, _ = evaluate_v40_val_rust(
            model, val_fxs, rust_pool, device, k_eval=k_eval_val, k_steps=val_k_steps, unmask_steps=val_unmask, damped_alpha=cfg["damped_alpha"]
        )
        val0_geom = evaluate_v3_ctmc_validation(model, val_layout, device, steps=val_k_steps, temp_xy=0.15, batch_size=8 if args.dry_run_cpu else 64)
        ref_med_err = float(val0_geom["median_centroid_err_mm"])
        ref_pol = float(val0_geom["polarity_facing_rate"])
        ref_lay = float(val0_geom["layer_acc"])
        ref_wl = float(val0_rust["mean_all"]["mean_wire_mm"])
        best_val_score = (
            float(val0_rust["mean_all"]["mean_reward_strict"])
            + 0.5 * float(val0_rust["k1"]["mean_reward_strict"])
            + 0.5 * float(val0_rust["oracle_k"]["mean_reward_strict"])
        )
        _save_best_peak(0, val0_rust, val0_geom)
        print(
            f"  [Step  0/{cfg['outer_steps']} REF] K1 Cu={100*val0_rust['k1']['copper_micro']:.2f}% | "
            f"All Cu={100*val0_rust['mean_all']['copper_micro']:.2f}% (wl={ref_wl:.1f}mm R={val0_rust['mean_all']['mean_reward_strict']:+.4f}) | "
            f"Orc Cu={100*val0_rust['oracle_k']['copper_micro']:.2f}% | geom={ref_med_err:.3f}mm pol={100*ref_pol:.1f}% lay={100*ref_lay:.1f}%",
            flush=True,
        )

        beta_xy = 0.012
        sigma_ema = 0.025

        for step in range(1, cfg["outer_steps"] + 1):
            if args.max_wall_sec > 0 and (time.perf_counter() - t0) >= args.max_wall_sec:
                print(f"  [{run_name}] Hit max_wall_sec={args.max_wall_sec:.0f}s before step {step}; stopping cleanly.", flush=True)
                break
            ts = time.perf_counter()

            prog = (step - 1) / max(1, cfg["outer_steps"] - 1)
            base_sde = cfg["sde_amp_end"] + 0.5 * (cfg["sde_amp_start"] - cfg["sde_amp_end"]) * (1.0 + math.cos(math.pi * prog))
            sde_amp = min(0.60, base_sde + sde_bump)

            probs_cur = _compute_3cad_curriculum_probs(diff_scores, is_hard, cad_weights)
            chosen_idxs = rng.choice(len(train_fxs), size=min(conds_per_step, len(train_fxs)), replace=False, p=probs_cur)
            chosen_fxs = [train_fxs[int(i)] for i in chosen_idxs]

            model_old = copy.deepcopy(model).to(device)
            model_old.eval()
            for p in model_old.parameters():
                p.requires_grad = False

            roll = collect_mix_dflow_rollout(
                model_old=model_old,
                model_ref=model_ref,
                fx_items=chosen_fxs,
                rust_pool=rust_pool,
                device=device,
                mode=args.mode,
                window_l=window_l,
                window_w=cfg["window_w"],
                group_size=group_size,
                k_steps=args.k_steps,
                unmask_steps=args.unmask_steps,
                sde_amp=sde_amp,
                temp_z=cfg["temp_z"],
                rev_rate_h=cfg["rev_rate_h"],
                same_layer_per_group=same_layer_per_group,
                sigma_ema=sigma_ema,
                alpha_wl=cfg["alpha_wl"],
                alpha_div=cfg["alpha_div"],
                damped_alpha=cfg["damped_alpha"],
                force_independent_x0=force_indep_x0,
            )
            evals = roll["evals"]
            sigma_ema = float(roll["sigma_ema"])
            actual_routed += len(evals)
            total_illegal_bottom += int(roll["illegal_bottom_draws"])
            total_fb_draws += int(roll["total_forbid_bottom_draws"])
            completed_steps = step

            # [U-P0-3] Zero-variance copper circuit breaker
            zv_cu = float(roll["var_stats"]["zero_var_copper_frac"])
            if zv_cu > 0.50:
                consec_high_zero_var += 1
                if consec_high_zero_var >= 2:
                    if not force_indep_x0 or sde_bump < 0.05:
                        circuit_breaker_trips += 1
                        force_indep_x0 = True
                        sde_bump = min(0.10, sde_bump + 0.05)
                        print(
                            f"  [CIRCUIT-BREAKER Step {step:3d}] zero_var_copper_frac={zv_cu:.2f} > 0.50 for {consec_high_zero_var} steps -> "
                            f"force_independent_x0=True, sde_bump=+{sde_bump:.2f}",
                            flush=True,
                        )
            else:
                consec_high_zero_var = 0

            # Update 3-CAD online hard-fixture curriculum + DAgger R5 buffer
            for bi, idx_fx in enumerate(chosen_idxs):
                grp = evals[bi * group_size : (bi + 1) * group_size]
                cus = [int(e["resolved_conns"]) for e in grp]
                tots = [max(1, int(e["total_conns"])) for e in grp]
                vias = [int(e["num_vias"]) for e in grp]
                mc = float(np.mean([c / t for c, t in zip(cus, tots)]))
                hv = max(cus) > min(cus)
                mv = float(np.mean(vias))
                new_d = 0.25 + 1.5 * (1.0 - mc) + (2.0 if hv else 0.0) + 0.3 * min(1.0, mv / 4.0)
                diff_scores[int(idx_fx)] = 0.5 * diff_scores[int(idx_fx)] + 0.5 * new_d
                is_hard[int(idx_fx)] = bool(hv or (mc < 0.99))

                if step >= args.dagger_min_step or args.dry_run_cpu:
                    it = train_fxs[int(idx_fx)]
                    fid = str(it["fx"]["fixture_id"])
                    if fid not in dagger_r5_buf:
                        dagger_r5_buf[fid] = {
                            "fixture_id": fid,
                            "cad_source": it.get("cad_source", "kicad"),
                            "sample": it["sample"],
                            "candidates": [],
                        }
                    buf_c = dagger_r5_buf[fid]["candidates"]
                    for gi, ev in enumerate(grp):
                        rr = float(ev["resolved_conns"]) / max(1, int(ev["total_conns"]))
                        row_c = {
                            "source": f"{run_name}_s{step}_g{gi}",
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
                        if len(buf_c) >= args.dagger_max_per_fx:
                            buf_c.pop(0)
                        buf_c.append(row_c)

            adv_all = roll["advantages"].reshape(-1)
            roll_cu = sum(e["resolved_conns"] for e in evals) / max(1, sum(e["total_conns"] for e in evals))
            roll_vias = float(np.mean([e["num_vias"] for e in evals]))
            roll_wl = float(np.mean([e["wirelength_mm"] for e in evals]))
            roll_r_str = float(roll["rewards_strict"].mean())
            roll_r_std = float(roll["rewards_train"].numpy().std(axis=1).mean())

            rolled_back = False
            mean_loss, mean_kl_xy, mean_kl_z, mean_ce_z, max_lr, mean_clip = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            vel_gnorm, pose_gnorm = 0.0, 0.0

            if float(adv_all.abs().max().item()) >= 1e-6 or args.dry_run_cpu:
                snap_m = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                snap_o = copy.deepcopy(opt.state_dict())

                b_cond = len(chosen_fxs)
                half_c = max(1, b_cond // 2)
                mini_slices = [(0, half_c * group_size)]
                if half_c < b_cond:
                    mini_slices.append((half_c * group_size, b_cond * group_size))

                loss_l, kl_xy_l, kl_z_l, ce_z_l, lr_l, cf_l, vg_l, pg_l = [], [], [], [], [], [], [], []
                model.eval()
                try:
                    for ppo_ep in range(cfg["ppo_epochs"]):
                        for idx_sl, (sl_a, sl_b) in enumerate(mini_slices):
                            opt.zero_grad(set_to_none=True)
                            st = accumulate_mix_dflow_per_step_grads(
                                model=model,
                                roll=roll,
                                sl_a=sl_a,
                                sl_b=sl_b,
                                device=device,
                                k_steps=args.k_steps,
                                sde_amp=sde_amp,
                                temp_z=cfg["temp_z"],
                                rev_rate_h=cfg["rev_rate_h"],
                                beta_xy=beta_xy,
                                beta_z=cfg["beta_z"],
                                lambda_ce=cfg["lambda_ce"],
                                clip_eps=cfg["clip_eps"],
                                assert_zero_init_ratio=(not parity_checked and ppo_ep == 0 and idx_sl == 0),
                            )
                            parity_checked = True
                            for p in vel_bb_params + pose_params:
                                if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                                    raise RuntimeError("Non-finite gradient detected before optimizer step!")
                            # [U-P0-5] MANDATORY TWO SEPARATE `clip_grad_norm_(..., 1.0)` (vel vs pose)!
                            vg_n = float(torch.nn.utils.clip_grad_norm_(vel_bb_params, 1.0).item())
                            pg_n = float(torch.nn.utils.clip_grad_norm_(pose_params, 1.0).item())
                            if st["mean_kl_xy"] > 0.10 or st["clip_frac"] > 0.25:
                                raise RuntimeError(
                                    f"Rollback gate tripped: mean_kl_xy={st['mean_kl_xy']:.4f} (>0.10) "
                                    f"or clip_frac={st['clip_frac']:.3f} (>0.25)"
                                )
                            opt.step()
                            loss_l.append(st["loss"])
                            kl_xy_l.append(st["mean_kl_xy"])
                            kl_z_l.append(st["mean_kl_z"])
                            ce_z_l.append(st["mean_ce_z"])
                            lr_l.append(st["max_abs_log_ratio"])
                            cf_l.append(st["clip_frac"])
                            vg_l.append(vg_n)
                            pg_l.append(pg_n)
                except RuntimeError as exc:
                    print(f"  [Step {step:3d}] FULL MODEL+ADAMW ROLLBACK: {exc}", flush=True)
                    model.load_state_dict({k: v.to(device) for k, v in snap_m.items()})
                    opt.load_state_dict(snap_o)
                    rollbacks += 1
                    rolled_back = True
                    beta_xy = min(0.040, beta_xy * 1.35)

                mean_loss = float(np.mean(loss_l)) if loss_l else 0.0
                mean_kl_xy = float(np.mean(kl_xy_l)) if kl_xy_l else 0.0
                mean_kl_z = float(np.mean(kl_z_l)) if kl_z_l else 0.0
                mean_ce_z = float(np.mean(ce_z_l)) if ce_z_l else 0.0
                max_lr = float(max(lr_l)) if lr_l else 0.0
                mean_clip = float(np.mean(cf_l)) if cf_l else 0.0
                vel_gnorm = float(np.mean(vg_l)) if vg_l else 0.0
                pose_gnorm = float(np.mean(pg_l)) if pg_l else 0.0

                if not rolled_back:
                    beta_xy = pid_update_beta_xy(beta_xy, mean_kl_xy, kl_target=0.010, beta_min=0.004, beta_max=0.040)

            cur_tau = compute_mixgrpo_tau(window_l, cfg["window_tau0"])
            history.append(
                {
                    "step": step,
                    "window_l": window_l,
                    "window_w": cfg["window_w"],
                    "tau_l": cur_tau,
                    "sde_amp": round(sde_amp, 3),
                    "loss": round(mean_loss, 5),
                    "roll_cu": round(roll_cu, 4),
                    "roll_vias": round(roll_vias, 3),
                    "roll_wl_mm": round(roll_wl, 2),
                    "roll_r_strict": round(roll_r_str, 4),
                    "roll_r_std": round(roll_r_std, 4),
                    "sigma_ema": round(sigma_ema, 4),
                    "kl_xy": round(mean_kl_xy, 5),
                    "kl_z_exact": round(mean_kl_z, 5),
                    "ce_z": round(mean_ce_z, 5),
                    "beta_xy": round(beta_xy, 5),
                    "max_abs_log_r_step": round(max_lr, 5),
                    "clip_frac": round(mean_clip, 3),
                    "vel_grad_norm": round(vel_gnorm, 4),
                    "pose_grad_norm": round(pose_gnorm, 4),
                    "ctmc_events": roll["ctmc_event_counts"],
                    "var_stats": roll["var_stats"],
                    "used_all_indep_x0": bool(roll["used_all_indep_x0"]),
                    "illegal_bottom_draws": int(roll["illegal_bottom_draws"]),
                    "rolled_back": rolled_back,
                }
            )
            print(
                f"  [Step {step:3d}/{cfg['outer_steps']}] ({time.perf_counter()-ts:.1f}s) W=[{window_l}..{window_l+cfg['window_w']-1}] "
                f"a={sde_amp:.2f} Cu={100*roll_cu:.1f}% wl={roll_wl:.1f}mm R={roll_r_str:+.4f} "
                f"loss={mean_loss:+.4f} kl_xy={mean_kl_xy:.4f} kl_z={mean_kl_z:.4f} beta={beta_xy:.4f} "
                f"clip={100*mean_clip:.1f}% g=(v:{vel_gnorm:.2f},p:{pose_gnorm:.2f}) zvCu={zv_cu:.2f} "
                f"ctmc={roll['ctmc_event_counts']}",
                flush=True,
            )

            # Advance MixGRPO sliding window strictly capped at l_max = 4 ([U-P0-3])
            steps_at_l += 1
            if args.dry_run_cpu and window_l < l_max:
                window_l += 1
                steps_at_l = 0
            elif steps_at_l >= cur_tau and window_l < l_max:
                window_l += 1
                steps_at_l = 0

            if step in eval_steps:
                vr, _ = evaluate_v40_val_rust(
                    model, val_fxs, rust_pool, device, k_eval=k_eval_val, k_steps=val_k_steps, unmask_steps=val_unmask, damped_alpha=cfg["damped_alpha"]
                )
                vg = evaluate_v3_ctmc_validation(model, val_layout, device, steps=val_k_steps, temp_xy=0.15, batch_size=8 if args.dry_run_cpu else 64)
                # [P1-U5] Anti-drift validation gates (scratch pure-SFT starts ~0.5mm tighter than RL-warmed FT!)
                wl_limit = max(46.8, ref_wl + 3.5) if args.track == "scratch" else max(42.5, ref_wl + 1.5)
                med_limit = max(3.15, ref_med_err + 0.45) if args.track == "scratch" else (ref_med_err + 0.25)
                gates = {
                    "wl_ok": float(vr["mean_all"]["mean_wire_mm"]) <= wl_limit,
                    "pol_ok": float(vg["polarity_facing_rate"]) >= min(0.945, ref_pol - 0.018),
                    "lay_ok": float(vg["layer_acc"]) >= ref_lay - 0.012,
                    "med_ok": float(vg["median_centroid_err_mm"]) <= med_limit,
                }
                geom_ok = all(gates.values()) or args.dry_run_cpu
                val_score = (
                    float(vr["mean_all"]["mean_reward_strict"])
                    + 0.5 * float(vr["k1"]["mean_reward_strict"])
                    + 0.5 * float(vr["oracle_k"]["mean_reward_strict"])
                )
                step_snapshots[str(step)] = {
                    "step": step,
                    "window_l": window_l,
                    "beta_xy": round(beta_xy, 5),
                    "kl_xy": round(mean_kl_xy, 5),
                    "kl_z_exact": round(mean_kl_z, 5),
                    "val_score": round(val_score, 5),
                    "val_rust": vr,
                    "val_geom_med_mm": vg["median_centroid_err_mm"],
                    "val_geom_pol": vg["polarity_facing_rate"],
                    "val_geom_lay": vg["layer_acc"],
                    "anti_drift_gates": gates,
                }
                saved = ""
                if geom_ok and val_score > best_val_score:
                    best_val_score = val_score
                    saved = " *BEST*"
                    _save_best_peak(step, vr, vg)
                print(
                    f"    [VAL Step {step:3d}] score={val_score:+.4f} K1_Cu={100*vr['k1']['copper_micro']:.2f}% "
                    f"All_Cu={100*vr['mean_all']['copper_micro']:.2f}% wl={vr['mean_all']['mean_wire_mm']:.1f}mm "
                    f"geom={vg['median_centroid_err_mm']:.3f}mm gates={gates}{saved}",
                    flush=True,
                )

        assert total_illegal_bottom == 0, f"FATAL: {total_illegal_bottom} illegal bottom-layer pose draws occurred!"
    finally:
        # [X-P0-7] Guaranteed best-checkpoint export, DAgger R5 dump, metrics flush & clean Rust shutdown
        try:
            if ckpt_path.is_file():
                best_ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                best_model = SubcircuitFlowPlacerV3(
                    cond_dim=int(best_ck["cond_dim"]),
                    hidden_dim=int(best_ck["hidden_dim"]),
                    num_layers=int(best_ck["num_layers"]),
                    dropout=0.0,
                ).to(device)
                best_model.load_state_dict(best_ck["state_dict"], strict=True)
                best_model.eval()

                _, dagger_r5_val = evaluate_v40_val_rust(
                    best_model,
                    val_fxs,
                    rust_pool,
                    device,
                    k_eval=(2 if args.dry_run_cpu else 8),
                    k_steps=val_k_steps,
                    unmask_steps=val_unmask,
                    damped_alpha=cfg["damped_alpha"],
                    return_dagger_records=True,
                )
                dagger_r5_train = [v for v in dagger_r5_buf.values() if len(v["candidates"]) >= (2 if args.dry_run_cpu else 4)]
                with (out_dir / f"dagger_r5_{args.mode}_{args.track}_train.pkl").open("wb") as f:
                    pickle.dump(dagger_r5_train, f, protocol=pickle.HIGHEST_PROTOCOL)
                with (out_dir / f"dagger_r5_{args.mode}_{args.track}_val.pkl").open("wb") as f:
                    pickle.dump(dagger_r5_val, f, protocol=pickle.HIGHEST_PROTOCOL)

                test_geom = evaluate_v3_ctmc_validation(best_model, test_layout, device, steps=val_k_steps, temp_xy=0.15, batch_size=8 if args.dry_run_cpu else 64)
                ref_test_geom = evaluate_v3_ctmc_validation(model_ref, test_layout, device, steps=val_k_steps, temp_xy=0.15, batch_size=8 if args.dry_run_cpu else 64)
                onnx_info = export_and_verify_micro_v40_onnx_strict(
                    best_model,
                    test_layout,
                    onnx_path,
                    max_diff_gate=float(args.onnx_max_diff),
                    num_verify_samples=(4 if args.dry_run_cpu else 24),
                )

                summary = {
                    "stage": "grpo",
                    "version": run_name,
                    "mode": args.mode,
                    "track": args.track,
                    "dry_run_cpu": bool(args.dry_run_cpu),
                    "device": str(device),
                    "rust_mode": "real_eda_core_cli_verify_v1" if use_real_rust else "mock_dry_run_only",
                    "verify_v1_checks": getattr(rust_pool, "verify_v1_checks", 0),
                    "rust_timeouts": getattr(rust_pool, "timeouts", 0),
                    "critic_in_rl_reward": False,
                    "pack_tag": pack_tag,
                    "init_ckpt": str(init_ckpt),
                    "ref_ckpt": str(ref_ckpt),
                    "jlc_upsample": int(args.jlc_upsample),
                    "hyperparams": cfg,
                    "train_cad_counts": cad_cnt,
                    "planned_outer_steps": cfg["outer_steps"],
                    "completed_outer_steps": completed_steps,
                    "actual_routed_trajectories": actual_routed,
                    "best_grpo_step": int(best_ck["grpo_step"]),
                    "rollbacks": rollbacks,
                    "circuit_breaker_trips": circuit_breaker_trips,
                    "behavior_policy_parity_verified": bool(parity_checked),
                    "total_forbid_bottom_draws": total_fb_draws,
                    "illegal_bottom_draws": total_illegal_bottom,
                    "dagger_r5_train_fixtures": len(dagger_r5_train),
                    "dagger_r5_val_fixtures": len(dagger_r5_val),
                    "val_rust_ref": val0_rust,
                    "val_rust_best": best_ck["val_rust"],
                    "test_geom_ref": ref_test_geom,
                    "test_geom_grpo": test_geom,
                    "pt_path": str(ckpt_path),
                    "pt_sha256": sha256_file(ckpt_path),
                    "onnx_verification": onnx_info,
                    "step_snapshots": step_snapshots,
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    "history": history,
                }
                dump_json_atomic(out_dir / "metrics.json", summary)
                print(
                    f"[{run_name} DONE in {summary['elapsed_sec']}s] best_step={summary['best_grpo_step']}/{completed_steps} "
                    f"routed={actual_routed} verify_v1={summary['verify_v1_checks']} illegal_bottom={total_illegal_bottom}/{total_fb_draws} | "
                    f"ONNX={onnx_info['size_mb']}MB ops={onnx_info['num_op_types']} exact22={onnx_info['exact_22op_contract']} "
                    f"diff={onnx_info['max_abs_diff_all']:.2e}",
                    flush=True,
                )
        finally:
            rust_pool.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Micro v4.0 Dual-Track Trainer (P0-Hardened Track B SFT Scratch + Real-Rust 3-CAD MixGRPO + dFlowGRPO).")
    p.add_argument("--stage", type=str, required=True, choices=["sft_scratch", "grpo"])
    p.add_argument("--mode", type=str, default="fast", choices=["fast", "turbo"])
    p.add_argument("--track", type=str, default="ft", choices=["ft", "scratch"])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seed", type=int, default=202640)
    p.add_argument("--jlc-upsample", type=int, default=2, help="Locked default JLC upsampling factor (default=2).")
    p.add_argument("--dry-run-cpu", action="store_true", help="Fast CPU-only verification mode.")
    p.add_argument("--mock-reward", action="store_true", help="Mock reward fallback (strictly allowed ONLY with --dry-run-cpu).")
    p.add_argument("--onnx-max-diff", type=float, default=2e-5)

    # Data & Checkpoint Paths
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--ad-micro-pkl", type=Path, default=AD_MICRO_DEFAULT)
    p.add_argument("--jlc-train-pkl", type=Path, default=JLC_TRAIN_DEFAULT)
    p.add_argument("--jlc-val-pkl", type=Path, default=JLC_VAL_DEFAULT)
    p.add_argument("--codex-audit", type=Path, default=CODEX_AUDIT_DEFAULT)
    p.add_argument("--blind200-pkl", type=Path, default=BLIND200_DEFAULT)
    p.add_argument("--grpo-dir", type=Path, default=GRPO_DIR_DEFAULT)
    p.add_argument("--dagger2-pkl", type=Path, default=DAGGER2_DEFAULT)
    p.add_argument("--dagger3-pkl", type=Path, default=DAGGER3_DEFAULT)
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--ref-ckpt", type=Path, default=None)
    p.add_argument("--eda-cli", type=Path, default=DEFAULT_EDA_CLI)

    # SFT Scratch Hyperparameters (Track B)
    p.add_argument("--sft-epochs", type=int, default=90)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--sft-lr", type=float, default=8e-4)
    p.add_argument("--sft-eta-min", type=float, default=4e-5)
    p.add_argument("--warmup-epochs", type=int, default=4)
    p.add_argument("--ema-decay", type=float, default=0.997)
    p.add_argument("--rust-val-sft", action="store_true", default=True, help="Run real-Rust ROUTE3D selection on top-3 SFT checkpoints when GRPO pack & eda-core-cli exist.")
    p.add_argument("--no-rust-val-sft", dest="rust_val_sft", action="store_false")

    # MixGRPO + dFlowGRPO Hyperparameters (P0-audited defaults auto-resolved per --mode when None)
    p.add_argument("--rust-workers", type=int, default=10)
    p.add_argument("--rust-timeout-sec", type=float, default=20.0)
    p.add_argument("--outer-steps", type=int, default=None)
    p.add_argument("--conds-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--k-steps", type=int, default=10)
    p.add_argument("--unmask-steps", type=int, default=7)
    p.add_argument("--window-w", type=int, default=None)
    p.add_argument("--window-tau0", type=int, default=None)
    p.add_argument("--window-l-max", type=int, default=4, help="[U-P0-3] Hard cap on window start l (default=4 so W(l) overlaps unmask_steps=7).")
    p.add_argument("--lr-vel", type=float, default=None)
    p.add_argument("--lr-pose", type=float, default=None)
    p.add_argument("--sde-amp-start", type=float, default=None)
    p.add_argument("--sde-amp-end", type=float, default=None)
    p.add_argument("--temp-z", type=float, default=None)
    p.add_argument("--same-layer-per-group", type=int, default=None)
    p.add_argument("--alpha-wl", type=float, default=None)
    p.add_argument("--alpha-div", type=float, default=None)
    p.add_argument("--rev-rate-h", type=float, default=0.0, help="[U-P0-4] Default 0.0 = exact absorbing CTMC matching 22-op ONNX inference.")
    p.add_argument("--beta-z", type=float, default=0.016, help="[U-P0-4] Analytical FP64 legal-support KL(p_theta || p_ref) weight.")
    p.add_argument("--lambda-ce", type=float, default=0.028, help="[U-P0-4] Legal-support DoMinO posterior CE weight.")
    p.add_argument("--clip-eps", type=float, default=0.10, help="[U-P0-5] Per-step variance-stabilized PPO clip epsilon.")
    p.add_argument("--ppo-epochs", type=int, default=2, help="[U-P0-5] Inner PPO epochs per rollout.")
    p.add_argument("--unfreeze-last-layers", type=int, default=3, help="[U-P0-5] Proven last 3 GPS blocks + heads.")
    p.add_argument("--damped-alpha", type=float, default=0.15, help="[U-P0-5] Late-stage damped projection alpha.")
    p.add_argument("--val-fx-cap", type=int, default=48)
    p.add_argument("--test-geom-cap", type=int, default=0)
    p.add_argument("--max-wall-sec", type=float, default=1500.0)
    p.add_argument("--dagger-min-step", type=int, default=20)
    p.add_argument("--dagger-max-per-fx", type=int, default=12)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.jlc_upsample < 1:
        raise ValueError(f"--jlc-upsample must be >= 1, got {args.jlc_upsample}")
    device = resolve_device(args.device, args.dry_run_cpu)
    if args.stage == "sft_scratch":
        run_stage_sft_scratch(args, device)
    elif args.stage == "grpo":
        run_stage_grpo(args, device)
    else:
        raise ValueError(f"Unknown stage: {args.stage}")


if __name__ == "__main__":
    main()
