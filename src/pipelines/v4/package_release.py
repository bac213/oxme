# -*- coding: utf-8 -*-
r"""OXME Unified Release Packager & Strict Contract/License Verifier (`oxme.model-manifest.v2`).

Packages verified OXME models into the two top-level strictly isolated license zones:
  - `apache2/` (`zone="apache2"`, `edition="apache2-permissive"`, `Apache-2.0`, From-Scratch clean-room ONLY)
  - `gpl3/`    (`zone="gpl3"`, `edition="gpl3-extended"`, `GPL-3.0-only`, optional extended pack)

For EVERY packaged ONNX model, this tool enforces:
  1. Hard license firewall: `apache2/` strictly rejects any non-`from_scratch_clean_room` / FT / legacy-tainted source!
  2. Strict ONNX ABI contract check (`opset == 17`, allowed ops allowlist, exact input/output tensor names, ranks, fixed dims, dtypes, zero competitor strings).
  3. Zero-diff ONNX `metadata_props` stamping (`oxme.suite_version`, `oxme.edition`, `oxme.license_spdx`, `oxme.model_id`, `oxme.contract`, `oxme.training_lineage`, `oxme.research_ref`, `oxme.git_commit`, `oxme.built_at`).
  4. Real `onnxruntime` CPU session load verification on every stamped output `.onnx`.
  5. Canonical `manifest.json` (`oxme.model-manifest.v2`) generation with SHA-256 + byte lengths + contract map.

Usage:
  python package_release.py --suite-version 4.0.0 --zone both --partial
  python package_release.py --suite-version 4.0.0 --zone apache2 --strict-complete
  python package_release.py --verify-only --zone both
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import onnx
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
if str(OXME_ROOT) not in sys.path:
    sys.path.insert(0, str(OXME_ROOT))
import paths as P  # noqa: E402

SCHEMA_ID = "oxme.model-manifest.v2"

DTYPE_MAP = {
    1: "float32",
    2: "uint8",
    3: "int8",
    6: "int32",
    7: "int64",
    9: "bool",
    10: "float16",
}

FORBIDDEN_STRINGS = ("kicad", "ngspice")


@dataclass(frozen=True)
class TensorSpec:
    dtype: str
    shape: Tuple[Any, ...]  # int for fixed dim, str for symbolic dim


@dataclass(frozen=True)
class ModelContract:
    model_id: str
    role: str
    contract_id: str
    runtime: str
    canonical_rel_path: str
    legacy_path: str
    opset: int
    allowed_ops: Set[str]
    inputs: Dict[str, TensorSpec]
    outputs: Dict[str, TensorSpec]
    legacy_ids: Tuple[str, ...] = ()
    tiers: Optional[Dict[str, Dict[str, int]]] = None


CONTRACTS: Dict[str, ModelContract] = {
    "sense": ModelContract(
        model_id="sense",
        role="Sense",
        contract_id="oxme.sense.v1",
        runtime="rust_zero_dep",
        canonical_rel_path="models/sense/sense.onnx",
        legacy_path="pcb-gnn/subcircuit_gnn.onnx",
        opset=17,
        allowed_ops={
            "Add", "Concat", "Constant", "Div", "Gather", "Gemm", "Identity",
            "MatMul", "Mul", "ReduceMean", "ReduceSum", "Reshape", "Shape",
            "Sigmoid", "Softmax", "Sqrt", "Squeeze", "Sub", "Transpose", "Unsqueeze",
        },
        inputs={
            "node_feats": TensorSpec("float32", ("num_nodes", 32)),
            "adj": TensorSpec("float32", (4, "num_nodes", "num_nodes")),
            "pair_indices": TensorSpec("int64", ("num_pairs", 3)),
            "pair_feats": TensorSpec("float32", ("num_pairs", 20)),
        },
        outputs={
            "role_logits": TensorSpec("float32", ("num_nodes", 10)),
            "ownership_logits": TensorSpec("float32", ("num_pairs",)),
            "graph_embedding": TensorSpec("float32", (64,)),
            "placement_prior": TensorSpec("float32", ("num_nodes", 6)),
        },
    ),
    "draft": ModelContract(
        model_id="draft",
        role="Draft",
        contract_id="oxme.draft.v2",
        runtime="onnxruntime",
        canonical_rel_path="models/draft/draft.onnx",
        legacy_path="sch/sch_layout_gps_v3.onnx",
        opset=17,
        allowed_ops={
            "Add", "Clip", "Concat", "Constant", "Div", "Gather", "Gemm", "Identity",
            "MatMul", "Mul", "ReduceMean", "ReduceSum", "Reshape", "Shape",
            "Sigmoid", "Slice", "Softmax", "Sqrt", "Sub", "Tanh", "Transpose", "Unsqueeze",
        },
        inputs={
            "node_feats": TensorSpec("float32", ("N", 52)),
            "adj": TensorSpec("float32", (8, "N", "N")),
            "pin_side_feats": TensorSpec("float32", ("N", 12)),
        },
        outputs={
            "block_pair_logits": TensorSpec("float32", ("N", "N")),
            "flow_coords": TensorSpec("float32", ("N", 2)),
            "pin_axis_logits": TensorSpec("float32", ("N", 8)),
            "net_policy_logits": TensorSpec("float32", ("N", 3)),
            "slot_prior": TensorSpec("float32", ("N", 8)),
        },
    ),
    "draft_judge": ModelContract(
        model_id="draft_judge",
        role="Draft-Judge",
        contract_id="oxme.draft_judge.v1",
        runtime="onnxruntime",
        canonical_rel_path="models/draft/draft_judge.onnx",
        legacy_path="sch/sch_critic_gnn_v3.onnx",
        opset=17,
        allowed_ops={
            "Add", "Concat", "Constant", "Div", "Gather", "Gemm", "Identity",
            "MatMul", "Mul", "ReduceMean", "ReduceSum", "Reshape", "Shape",
            "Sigmoid", "Softmax", "Sqrt", "Sub", "Transpose", "Unsqueeze",
        },
        inputs={
            "geom_node_feats": TensorSpec("float32", ("N", 36)),
            "geom_adj": TensorSpec("float32", (5, "N", "N")),
        },
        outputs={
            "readability_score": TensorSpec("float32", (1,)),
            "node_defect_logits": TensorSpec("float32", ("N", 6)),
        },
    ),
    "macro": ModelContract(
        model_id="macro",
        role="Macro",
        contract_id="oxme.macro.v1",
        runtime="onnxruntime",
        canonical_rel_path="models/macro/macro.onnx",
        legacy_path="macro/boardflow_hg_v21_sch_compact.onnx",
        opset=17,
        allowed_ops={
            "Add", "And", "Cast", "Clip", "Concat", "Constant", "ConstantOfShape", "Div",
            "Equal", "Expand", "Gather", "Gemm", "Greater", "GreaterOrEqual", "IsInf",
            "IsNaN", "LayerNormalization", "Less", "LessOrEqual", "Log", "MatMul", "Mul",
            "Not", "OneHot", "Or", "Reciprocal", "ReduceMean", "ReduceSum", "Reshape",
            "ScatterElements", "Shape", "Sigmoid", "Slice", "Softplus", "Sqrt", "Squeeze",
            "Sub", "Tanh", "Unsqueeze", "Where",
        },
        inputs={
            "Xv": TensorSpec("float32", ("V", 32)),
            "Xu": TensorSpec("float32", ("U", 16)),
            "Xp": TensorSpec("float32", ("P", 16)),
            "b": TensorSpec("float32", ("B", 72)),
            "pad_comp": TensorSpec("int64", ("P",)),
            "pad_role": TensorSpec("float32", ("P", 3)),
            "pad_to_nc": TensorSpec("int64", ("P",)),
            "nc_comp": TensorSpec("int64", ("M_nc",)),
            "nc_net": TensorSpec("int64", ("M_nc",)),
            "nc_to_nm": TensorSpec("int64", ("M_nc",)),
            "nm_net": TensorSpec("int64", ("M_nm",)),
            "nc_same_mod_cnt": TensorSpec("float32", ("M_nc",)),
            "net_type": TensorSpec("int64", ("U",)),
            "net_deg_pad": TensorSpec("float32", ("U",)),
            "net_deg_comp": TensorSpec("float32", ("U",)),
            "net_deg_mod": TensorSpec("float32", ("U",)),
            "group": TensorSpec("int64", ("V",)),
            "mod_board_id": TensorSpec("int64", ("K",)),
            "node_board_id": TensorSpec("int64", ("V",)),
            "lock_mask": TensorSpec("float32", ("V",)),
            "q_lock": TensorSpec("float32", ("V", 2)),
            "pose_lock": TensorSpec("int64", ("V",)),
            "Xs": TensorSpec("float32", ("V", 12)),
            "sch_valid": TensorSpec("float32", ("V", 1)),
            "sch_q": TensorSpec("float32", ("V", 1)),
            "sch_edge_index": TensorSpec("int64", (2, "E")),
            "sch_edge_attr": TensorSpec("float32", ("E", 6)),
            "has_sch": TensorSpec("float32", ("B", 1)),
        },
        outputs={
            "q_pred": TensorSpec("float32", ("V", 2)),
            "pose_logits": TensorSpec("float32", ("V", 8)),
            "halo_log_pred": TensorSpec("float32", ("V", "halo_dim")),
        },
    ),
    "micro": ModelContract(
        model_id="micro",
        role="Micro",
        contract_id="oxme.micro.v1",
        runtime="onnxruntime",
        canonical_rel_path="models/micro/micro.onnx",
        legacy_path="micro/flow_v40_3cad_scratch.onnx",
        legacy_ids=("micro_fast", "micro_turbo"),
        tiers={
            "fast": {"k": 12, "nms_top": 2},
            "turbo": {"k": 12, "nms_top": 4},
        },
        opset=17,
        allowed_ops={
            "Add", "Concat", "Constant", "Div", "Gather", "Gemm", "Identity",
            "MatMul", "Mul", "Pow", "ReduceMean", "ReduceSum", "Relu", "Reshape",
            "Shape", "Sigmoid", "Slice", "Softmax", "Sqrt", "Sub", "Transpose", "Unsqueeze",
        },
        inputs={
            "cond_feats": TensorSpec("float32", ("num_nodes", 72)),
            "fixed_pose": TensorSpec("float32", ("num_nodes", 5)),
            "mov_xy_t": TensorSpec("float32", ("batch_k", "num_nodes", 2)),
            "mov_z_oh": TensorSpec("float32", ("batch_k", "num_nodes", 9)),
            "ts_embed": TensorSpec("float32", (1, 32)),
            "adj": TensorSpec("float32", (6, "num_nodes", "num_nodes")),
        },
        outputs={
            "vel_xy": TensorSpec("float32", ("batch_k", "num_nodes", 2)),
            "pose_logits": TensorSpec("float32", ("batch_k", "num_nodes", 8)),
        },
    ),
    "micro_judge_balanced": ModelContract(
        model_id="micro_judge_balanced",
        role="Micro-Judge (Balanced)",
        contract_id="oxme.micro_judge.v1",
        runtime="onnxruntime",
        canonical_rel_path="models/micro/micro_judge_balanced.onnx",
        legacy_path="micro/critic_v31_verihgn_bal.onnx",
        opset=17,
        allowed_ops={
            "Add", "Concat", "Constant", "Div", "Gather", "Gemm", "Identity",
            "MatMul", "Mul", "Pow", "ReduceMean", "ReduceSum", "Relu", "Reshape",
            "Shape", "Sigmoid", "Slice", "Softmax", "Sqrt", "Squeeze", "Sub",
            "Transpose", "Unsqueeze",
        },
        inputs={
            "cond_feats": TensorSpec("float32", ("num_nodes", 66)),
            "pose": TensorSpec("float32", ("num_nodes", 5)),
            "adj": TensorSpec("float32", (6, "num_nodes", "num_nodes")),
        },
        outputs={
            "layout_score": TensorSpec("float32", (1,)),
            "node_defect_logits": TensorSpec("float32", ("num_nodes", 8)),
            "phys_aux": TensorSpec("float32", (2,)),
            "pref_score": TensorSpec("float32", (1,)),
        },
    ),
    "micro_judge_copper": ModelContract(
        model_id="micro_judge_copper",
        role="Micro-Judge (Copper)",
        contract_id="oxme.micro_judge.v1",
        runtime="onnxruntime",
        canonical_rel_path="models/micro/micro_judge_copper.onnx",
        legacy_path="micro/critic_v31_verihgn_cu.onnx",
        opset=17,
        allowed_ops={
            "Add", "Concat", "Constant", "Div", "Gather", "Gemm", "Identity",
            "MatMul", "Mul", "Pow", "ReduceMean", "ReduceSum", "Relu", "Reshape",
            "Shape", "Sigmoid", "Slice", "Softmax", "Sqrt", "Squeeze", "Sub",
            "Transpose", "Unsqueeze",
        },
        inputs={
            "cond_feats": TensorSpec("float32", ("num_nodes", 66)),
            "pose": TensorSpec("float32", ("num_nodes", 5)),
            "adj": TensorSpec("float32", (6, "num_nodes", "num_nodes")),
        },
        outputs={
            "layout_score": TensorSpec("float32", (1,)),
            "node_defect_logits": TensorSpec("float32", ("num_nodes", 8)),
            "phys_aux": TensorSpec("float32", (2,)),
            "pref_score": TensorSpec("float32", (1,)),
        },
    ),
}

MODEL_ORDER = (
    "sense",
    "draft",
    "draft_judge",
    "macro",
    "micro",
    "micro_judge_balanced",
    "micro_judge_copper",
)


@dataclass(frozen=True)
class CandidateSource:
    model_id: str
    research_ref: str
    training_lineage: str
    onnx_candidates: Tuple[Path, ...]


def _pick_best_micro_clean(zone_out: Path) -> Tuple[str, Tuple[Path, ...]]:
    """Compare micro_v1_guard_scratch vs micro_v1_nft_scratch metrics.json and order winner first."""
    cands = [
        ("micro_v1_guard_scratch", zone_out / "micro_v1_guard_scratch" / "micro_v1_guard_scratch.onnx"),
        ("micro_v1_nft_scratch", zone_out / "micro_v1_nft_scratch" / "micro_v1_nft_scratch.onnx"),
    ]
    scored = []
    for ref, onnx_p in cands:
        m_p = onnx_p.parent / "metrics.json"
        sc = -1e9
        if onnx_p.is_file() and m_p.is_file():
            try:
                sc = float(json.loads(m_p.read_text(encoding="utf-8")).get("best_score", -1e9))
            except Exception:
                sc = -1e8
        scored.append((sc, ref, onnx_p))
    scored.sort(key=lambda x: x[0], reverse=True)
    best_ref = scored[0][1] if scored[0][0] > -1e8 else "micro_v1_rl_scratch"
    return best_ref, tuple(x[2] for x in scored)


def get_zone_sources(zone: str, suite_version: str = "1.0.0") -> Dict[str, CandidateSource]:
    if str(suite_version).startswith(("1.", "5.")):
        if zone == "apache2":
            out_z = P.V1_APACHE2_OUT_DIR
            lineage = "from_scratch_clean_room"
        elif zone == "gpl3":
            out_z = P.V1_GPL3_OUT_DIR
            lineage = "from_scratch_gpl3_clean"
        else:
            raise ValueError(f"Unsupported zone: {zone}")
        micro_ref, micro_cands = _pick_best_micro_clean(out_z)
        return {
            "sense": CandidateSource(
                model_id="sense",
                research_ref=f"sense_v1_{zone}_scratch",
                training_lineage=lineage,
                onnx_candidates=(out_z / "sense_v1_scratch" / "subcircuit_gnn.onnx",),
            ),
            "draft": CandidateSource(
                model_id="draft",
                research_ref=f"draft_v1_{zone}_scratch",
                training_lineage=lineage,
                onnx_candidates=(out_z / "draft_v1_scratch" / "sch_layout_gps_v35.onnx",),
            ),
            "draft_judge": CandidateSource(
                model_id="draft_judge",
                research_ref=f"draft_judge_v1_{zone}_scratch",
                training_lineage=lineage,
                onnx_candidates=(out_z / "draft_judge_v1_scratch" / "sch_critic_gnn_v4.onnx",),
            ),
            "macro": CandidateSource(
                model_id="macro",
                research_ref=f"macro_v1_{zone}_scratch",
                training_lineage=lineage,
                onnx_candidates=(out_z / "macro_v1_scratch" / "boardflow_hg_v21_sch_compact.onnx",),
            ),
            "micro": CandidateSource(
                model_id="micro",
                research_ref=f"{micro_ref}_{zone}",
                training_lineage=lineage,
                onnx_candidates=micro_cands,
            ),
            "micro_judge_balanced": CandidateSource(
                model_id="micro_judge_balanced",
                research_ref=f"mj_v1_bal_{zone}_scratch",
                training_lineage=lineage,
                onnx_candidates=(out_z / "mj_v1_bal_scratch" / "mj_v1_bal_scratch.onnx",),
            ),
            "micro_judge_copper": CandidateSource(
                model_id="micro_judge_copper",
                research_ref=f"mj_v1_cu_{zone}_scratch",
                training_lineage=lineage,
                onnx_candidates=(out_z / "mj_v1_cu_scratch" / "mj_v1_cu_scratch.onnx",),
            ),
        }

    out_v4 = P.V4_OUT_DIR
    out_perm_pcb = P.V4_RUNS_DIR / "out_apache2_pcb"

    if zone == "apache2":
        # STRICT FIREWALL: ONLY pure-permissive From-Scratch clean-room outputs may ever be listed here!
        return {
            "sense": CandidateSource(
                model_id="sense",
                research_ref="sense_v3_scratch_full17k",
                training_lineage="from_scratch_clean_room",
                onnx_candidates=(out_v4 / "sense_v3_scratch_full17k" / "subcircuit_gnn.onnx",),
            ),
            "draft": CandidateSource(
                model_id="draft",
                research_ref="draft_v35_scratch_normuon",
                training_lineage="from_scratch_clean_room",
                onnx_candidates=(out_v4 / "draft_v35_scratch_normuon" / "sch_layout_gps_v35.onnx",),
            ),
            "draft_judge": CandidateSource(
                model_id="draft_judge",
                research_ref="draft_judge_v4_scratch_warm",
                training_lineage="from_scratch_clean_room",
                onnx_candidates=(out_v4 / "draft_judge_v4_scratch_warm" / "sch_critic_gnn_v4.onnx",),
            ),
            "macro": CandidateSource(
                model_id="macro",
                research_ref="macro_v25_perm_scratch",
                training_lineage="from_scratch_clean_room",
                onnx_candidates=(out_perm_pcb / "macro_v25_perm_scratch" / "boardflow_hg_v21_sch_compact.onnx",),
            ),
            "micro": CandidateSource(
                model_id="micro",
                research_ref="micro_v42_perm_rl_scratch",
                training_lineage="from_scratch_clean_room",
                onnx_candidates=(
                    out_perm_pcb / "micro_v42_perm_guard_scratch" / "micro_v42_perm_guard_scratch.onnx",
                    out_perm_pcb / "micro_v42_perm_nft_scratch" / "micro_v42_perm_nft_scratch.onnx",
                ),
            ),
            "micro_judge_balanced": CandidateSource(
                model_id="micro_judge_balanced",
                research_ref="mj_v4_perm_bal_scratch",
                training_lineage="from_scratch_clean_room",
                onnx_candidates=(out_perm_pcb / "mj_v4_perm_bal_scratch" / "mj_v4_perm_bal_scratch.onnx",),
            ),
            "micro_judge_copper": CandidateSource(
                model_id="micro_judge_copper",
                research_ref="mj_v4_perm_cu_scratch",
                training_lineage="from_scratch_clean_room",
                onnx_candidates=(out_perm_pcb / "mj_v4_perm_cu_scratch" / "mj_v4_perm_cu_scratch.onnx",),
            ),
        }
    elif zone == "gpl3":
        # STRICT FIREWALL: GPL-3.0 zone MUST ONLY accept models trained on Permissive + GPL-3.0/LGPL/CC-BY-SA-4.0
        # (NEVER legacy CERN-OHL-S-2.0 / CERN-OHL-W-2.0 / CERN-OHL-1.2 / CC-BY-SA-3.0 tainted runs!).
        out_gpl3_clean = P.V4_RUNS_DIR / "out_gpl3_clean"
        return {
            "sense": CandidateSource(
                model_id="sense",
                research_ref="sense_v4_gpl3_clean",
                training_lineage="extended_3cad",
                onnx_candidates=(out_gpl3_clean / "sense" / "sense.onnx",),
            ),
            "draft": CandidateSource(
                model_id="draft",
                research_ref="draft_v4_gpl3_clean",
                training_lineage="extended_3cad",
                onnx_candidates=(out_gpl3_clean / "draft" / "draft.onnx",),
            ),
            "draft_judge": CandidateSource(
                model_id="draft_judge",
                research_ref="draft_judge_v4_gpl3_clean",
                training_lineage="extended_3cad",
                onnx_candidates=(out_gpl3_clean / "draft_judge" / "draft_judge.onnx",),
            ),
            "macro": CandidateSource(
                model_id="macro",
                research_ref="macro_v4_gpl3_clean",
                training_lineage="extended_3cad",
                onnx_candidates=(out_gpl3_clean / "macro" / "macro.onnx",),
            ),
            "micro": CandidateSource(
                model_id="micro",
                research_ref="micro_v4_gpl3_clean",
                training_lineage="extended_3cad",
                onnx_candidates=(out_gpl3_clean / "micro" / "micro.onnx",),
            ),
            "micro_judge_balanced": CandidateSource(
                model_id="micro_judge_balanced",
                research_ref="mj_v4_gpl3_clean_bal",
                training_lineage="extended_3cad",
                onnx_candidates=(out_gpl3_clean / "micro_judge_balanced" / "micro_judge_balanced.onnx",),
            ),
            "micro_judge_copper": CandidateSource(
                model_id="micro_judge_copper",
                research_ref="mj_v4_gpl3_clean_cu",
                training_lineage="extended_3cad",
                onnx_candidates=(out_gpl3_clean / "micro_judge_copper" / "micro_judge_copper.onnx",),
            ),
        }
    raise ValueError(f"Unsupported zone: {zone}")


ZONE_META = {
    "apache2": {
        "dir": P.RELEASE_APACHE2_DIR,
        "edition": "apache2-permissive",
        "license_spdx": "Apache-2.0",
        "target_distribution": "default_bundled_fallback",
        "permissive_only": True,
        "training_lineage": "from_scratch_clean_room",
        "allowed_upstream_spdx": [
            "MIT", "MIT License", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause",
            "BSD License", "0BSD", "ISC", "CC0-1.0", "Unlicense", "Public Domain",
            "CERN-OHL-P-2.0", "CC-BY-4.0", "CC-BY-3.0", "CC BY 3.0", "Zlib", "BSL-1.0", "WTFPL",
        ],
        "forbidden_upstream_spdx": [
            "GPL-2.0", "GPL-3.0", "AGPL-3.0", "LGPL-2.1", "LGPL-3.0",
            "CC-BY-SA-4.0", "CC-BY-SA-3.0", "CC-BY-NC-4.0", "CC-BY-NC-SA-4.0",
            "CERN-OHL-S-2.0", "CERN-OHL-W-2.0", "CERN-OHL-1.2",
        ],
    },
    "gpl3": {
        "dir": P.RELEASE_GPL3_DIR,
        "edition": "gpl3-extended",
        "license_spdx": "GPL-3.0-only",
        "target_distribution": "optional_standalone_download",
        "permissive_only": False,
        "training_lineage": "extended_3cad",
        "allowed_upstream_spdx": [
            "MIT", "MIT License", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause",
            "BSD License", "0BSD", "ISC", "CC0-1.0", "Unlicense", "Public Domain",
            "CERN-OHL-P-2.0", "CC-BY-4.0", "CC-BY-3.0", "CC BY 3.0", "Zlib", "BSL-1.0", "WTFPL",
            "GPL-3.0", "GPL-3.0-only", "GPL-3.0-or-later", "LGPL-3.0", "LGPL-2.1", "CC-BY-SA-4.0",
        ],
        "forbidden_upstream_spdx": [
            "CERN-OHL-S-2.0", "CERN-OHL-W-2.0", "CERN-OHL-1.2",
            "CC-BY-SA-3.0", "CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "AGPL-3.0",
        ],
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        cp = subprocess.run(
            ["git", "-C", str(OXME_ROOT), "rev-parse", "--short", "HEAD"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=10,
        )
        return cp.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _extract_io_spec(vi: onnx.ValueInfoProto) -> Tuple[str, List[Any]]:
    t = vi.type.tensor_type
    dtype = DTYPE_MAP.get(t.elem_type, str(t.elem_type))
    shape: List[Any] = [d.dim_param if d.dim_param else int(d.dim_value) for d in t.shape.dim]
    return dtype, shape


def _check_tensor_map(
    label: str,
    actual: Dict[str, Tuple[str, List[Any]]],
    expected: Dict[str, TensorSpec],
) -> None:
    if set(actual.keys()) != set(expected.keys()):
        raise AssertionError(
            f"{label} tensor name mismatch: actual={sorted(actual.keys())} vs expected={sorted(expected.keys())}"
        )
    for name, exp in expected.items():
        act_dt, act_sh = actual[name]
        if act_dt != exp.dtype:
            raise AssertionError(f"{label}.{name} dtype mismatch: {act_dt} != {exp.dtype}")
        if len(act_sh) != len(exp.shape):
            raise AssertionError(f"{label}.{name} rank mismatch: {act_sh} vs {exp.shape}")
        for idx, (a_dim, e_dim) in enumerate(zip(act_sh, exp.shape)):
            if isinstance(e_dim, int):
                if a_dim != e_dim:
                    raise AssertionError(f"{label}.{name}[{idx}] dim mismatch: {a_dim} != {e_dim}")


def verify_onnx_against_contract(onnx_path: Path, contract: ModelContract) -> Dict[str, Any]:
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    opsets = [int(o.version) for o in model.opset_import if o.domain in ("", "ai.onnx")]
    if contract.opset not in opsets:
        raise AssertionError(f"{onnx_path.name}: opset={opsets}, expected {contract.opset}")

    ops = sorted({n.op_type for n in model.graph.node})
    disallowed = sorted(set(ops) - contract.allowed_ops)
    if disallowed:
        raise AssertionError(f"{onnx_path.name}: disallowed ONNX ops {disallowed}")

    # Check zero competitor strings across graph names/metadata
    text_blob = " ".join(
        [model.graph.name, model.doc_string]
        + [n.name for n in model.graph.node]
        + [i.name for i in model.graph.input]
        + [o.name for o in model.graph.output]
    ).lower()
    for bad in FORBIDDEN_STRINGS:
        if bad in text_blob:
            raise AssertionError(f"{onnx_path.name}: forbidden string {bad!r} found in ONNX graph!")

    actual_in = {i.name: _extract_io_spec(i) for i in model.graph.input}
    actual_out = {o.name: _extract_io_spec(o) for o in model.graph.output}
    _check_tensor_map(f"{contract.model_id}.inputs", actual_in, contract.inputs)
    _check_tensor_map(f"{contract.model_id}.outputs", actual_out, contract.outputs)

    # Verify real CPU onnxruntime session creation
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert len(sess.get_inputs()) == len(contract.inputs)
    assert len(sess.get_outputs()) == len(contract.outputs)

    return {
        "opset": contract.opset,
        "op_count": len(ops),
        "inputs": {k: {"dtype": v[0], "shape": v[1]} for k, v in actual_in.items()},
        "outputs": {k: {"dtype": v[0], "shape": v[1]} for k, v in actual_out.items()},
    }


def stamp_and_write_onnx(src: Path, dst: Path, meta_props: Dict[str, str]) -> None:
    model = onnx.load(str(src))
    existing = {p.key: p for p in model.metadata_props}
    for k, v in meta_props.items():
        if k in existing:
            existing[k].value = str(v)
        else:
            p = model.metadata_props.add()
            p.key = str(k)
            p.value = str(v)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".onnx.tmp")
    onnx.save(model, str(tmp))
    os.replace(tmp, dst)


def _enforce_apache2_firewall(zone: str, cand: CandidateSource, src_path: Path, suite_version: str = "1.0.0") -> None:
    low = str(src_path).lower().replace("/", "\\")
    if any(bad in low for bad in ("_ft_", "from_n6", "next5_runs", "next6_runs", "models\\production", "legacy_weights")):
        raise PermissionError(f"LICENSE FIREWALL: {src_path} is legacy/FT tainted!")
    if zone == "apache2":
        if cand.training_lineage != "from_scratch_clean_room":
            raise PermissionError(f"LICENSE FIREWALL: {cand.model_id} lineage={cand.training_lineage!r} forbidden in apache2!")
        if str(suite_version).startswith(("1.", "5.")):
            if "v1_runs\\apache2" not in low:
                raise PermissionError(f"LICENSE FIREWALL: v1 apache2 model {cand.model_id} MUST come from models/v1_runs/apache2/, got {src_path}")
        else:
            if cand.model_id in ("macro", "micro", "micro_judge_balanced", "micro_judge_copper") and "out_apache2_pcb" not in low:
                raise PermissionError(f"LICENSE FIREWALL: PCB model {cand.model_id} MUST come from out_apache2_pcb/, got {src_path}")
    elif zone == "gpl3" and str(suite_version).startswith(("1.", "5.")):
        if "v1_runs\\gpl3" not in low:
            raise PermissionError(f"LICENSE FIREWALL: v1 gpl3 model {cand.model_id} MUST come from models/v1_runs/gpl3/, got {src_path}")


def package_zone(
    zone: str,
    suite_version: str,
    partial: bool,
    verify_only: bool,
) -> Dict[str, Any]:
    zmeta = ZONE_META[zone]
    zdir = Path(zmeta["dir"])
    git_rev = _git_commit()
    built_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if verify_only:
        man_p = zdir / "manifest.json"
        if not man_p.is_file():
            raise FileNotFoundError(f"Missing manifest: {man_p}")
        man = json.loads(man_p.read_text(encoding="utf-8"))
        assert man.get("schema") == SCHEMA_ID, f"{zone}: manifest schema={man.get('schema')} != {SCHEMA_ID}"
        verified = 0
        for entry in man.get("models") or []:
            mid = entry["id"]
            c = CONTRACTS[mid]
            assert entry["contract"] == c.contract_id, f"{zone}/{mid}: contract mismatch"
            fp = zdir / entry["path"]
            assert fp.is_file(), f"{zone}/{mid}: missing file {fp}"
            assert fp.stat().st_size == entry["bytes"], f"{zone}/{mid}: byte size mismatch"
            assert _sha256(fp) == entry["sha256"], f"{zone}/{mid}: SHA-256 mismatch"
            verify_onnx_against_contract(fp, c)
            # Verify embedded metadata_props match manifest
            m = onnx.load(str(fp))
            props = {p.key: p.value for p in m.metadata_props}
            for k, exp_v in (
                ("oxme.schema", SCHEMA_ID),
                ("oxme.suite_version", man["suite_version"]),
                ("oxme.edition", man["edition"]),
                ("oxme.license_spdx", man["license_spdx"]),
                ("oxme.model_id", mid),
                ("oxme.contract", c.contract_id),
            ):
                assert props.get(k) == exp_v, f"{zone}/{mid}: ONNX metadata {k}={props.get(k)!r} != {exp_v!r}"
            verified += 1
        print(f"[VERIFY OK] {zone} ({man['suite_version']} | status={man['status']}): {verified}/{len(MODEL_ORDER)} models verified 100%!", flush=True)
        return man

    sources = get_zone_sources(zone, suite_version=suite_version)
    entries: List[Dict[str, Any]] = []
    pending: List[str] = []
    contracts_map: Dict[str, str] = {}

    for mid in MODEL_ORDER:
        c = CONTRACTS[mid]
        contracts_map[mid] = c.contract_id
        cand = sources[mid]
        src_onnx: Optional[Path] = None
        for p in cand.onnx_candidates:
            if p.is_file():
                src_onnx = p
                break
        if src_onnx is None:
            if not partial:
                raise FileNotFoundError(f"[{zone}] Missing required model {mid!r} (looked in {cand.onnx_candidates})")
            pending.append(mid)
            print(f"  [{zone}] PENDING {mid:22s} ({c.contract_id}) -> waiting for {cand.onnx_candidates[0].name}", flush=True)
            continue

        _enforce_apache2_firewall(zone, cand, src_onnx, suite_version=suite_version)
        verify_onnx_against_contract(src_onnx, c)

        dst_onnx = zdir / c.canonical_rel_path
        stamp_props = {
            "oxme.schema": SCHEMA_ID,
            "oxme.suite_version": suite_version,
            "oxme.edition": zmeta["edition"],
            "oxme.license_spdx": zmeta["license_spdx"],
            "oxme.model_id": mid,
            "oxme.contract": c.contract_id,
            "oxme.training_lineage": cand.training_lineage,
            "oxme.research_ref": cand.research_ref,
            "oxme.git_commit": git_rev,
            "oxme.built_at": built_at,
        }
        stamp_and_write_onnx(src_onnx, dst_onnx, stamp_props)
        info = verify_onnx_against_contract(dst_onnx, c)

        entry: Dict[str, Any] = {
            "id": mid,
            "role": c.role,
            "contract": c.contract_id,
            "suite_version": suite_version,
            "edition": zmeta["edition"],
            "license_spdx": zmeta["license_spdx"],
            "training_lineage": cand.training_lineage,
            "research_ref": cand.research_ref,
            "runtime": c.runtime,
            "legacy_path": c.legacy_path,
            "path": c.canonical_rel_path,
            "bytes": dst_onnx.stat().st_size,
            "sha256": _sha256(dst_onnx),
            "opset": info["opset"],
            "op_count": info["op_count"],
            "inputs": info["inputs"],
            "outputs": info["outputs"],
        }
        if c.legacy_ids:
            entry["legacy_ids"] = list(c.legacy_ids)
        if c.tiers:
            entry["tiers"] = c.tiers
        entries.append(entry)
        print(
            f"  [{zone}] PACKED  {mid:22s} -> {c.canonical_rel_path:38s} | "
            f"{c.contract_id:20s} | {entry['bytes']/(1024*1024):5.2f} MB | sha={entry['sha256'][:12]}",
            flush=True,
        )

    manifest: Dict[str, Any] = {
        "schema": SCHEMA_ID,
        "suite_version": suite_version,
        "edition": zmeta["edition"],
        "zone": zone,
        "license_spdx": zmeta["license_spdx"],
        "target_distribution": zmeta["target_distribution"],
        "permissive_only": zmeta["permissive_only"],
        "training_lineage": ("from_scratch_gpl3_clean" if (zone == "gpl3" and str(suite_version).startswith(("1.", "5."))) else zmeta["training_lineage"]),
        "status": "complete" if not pending else "partial_staging",
        "generated_at": built_at,
        "git_commit": git_rev,
        "contracts": contracts_map,
        "allowed_upstream_spdx": zmeta["allowed_upstream_spdx"],
        "forbidden_upstream_spdx": zmeta["forbidden_upstream_spdx"],
        "models": entries,
        "companion_assets": {},
        "pending_models": pending,
    }
    man_out = zdir / "manifest.json"
    tmp_m = man_out.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_m, man_out)
    print(f"[MANIFEST WRITTEN] {man_out} (status={manifest['status']}, packed={len(entries)}/{len(MODEL_ORDER)}, pending={pending})", flush=True)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="OXME Unified Release Packager & Contract Verifier (oxme.model-manifest.v2).")
    ap.add_argument("--suite-version", type=str, default="1.0.0")
    ap.add_argument("--zone", type=str, choices=("apache2", "gpl3", "both"), default="both")
    ap.add_argument("--partial", action="store_true", help="Allow staging currently-available models while marking pending_models")
    ap.add_argument("--strict-complete", action="store_true", help="Require all 7 canonical models to be present & verified")
    ap.add_argument("--verify-only", action="store_true", help="Verify existing staged releases & ONNX metadata/contracts without copying")
    args = ap.parse_args()

    partial = bool(args.partial) and not bool(args.strict_complete)
    zones = ("apache2", "gpl3") if args.zone == "both" else (args.zone,)
    for z in zones:
        package_zone(z, suite_version=args.suite_version, partial=partial, verify_only=args.verify_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
