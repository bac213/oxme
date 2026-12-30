# OXME Unified Versioning & Model Contract Specification (`v1.0.0` / `oxme.model-manifest.v2`)

> **Effective Release**: `v1.0.0`  
> **Manifest Schema**: `oxme.model-manifest.v2` ([schemas/oxme.model-manifest.v2.schema.json](./schemas/oxme.model-manifest.v2.schema.json))  
> **Automated Packager & Verifier**: [src/pipelines/v4/package_release.py](./src/pipelines/v4/package_release.py) · [src/pipelines/v4/check_license_zones.py](./src/pipelines/v4/check_license_zones.py)  
> **Licensing Boundaries**: [LICENSING.md](./LICENSING.md) · [REUSE.toml](./REUSE.toml)

Starting with **`v1.0.0`**, all OXME neural models, PGIX template indices, and distilled RAG packs adopt a **single unified SemVer release number**, **version-free canonical filenames**, and **machine-checked ONNX tensor ABI contracts** shared identically across the `Apache-2.0` default suite and the optional `GPL-3.0` extended suite.

---

## 1. Three Orthogonal Layers (Never Conflate)

| Layer | Field | Format | Change Trigger |
| :--- | :--- | :--- | :--- |
| **1. Suite Release Version** | `suite_version` | SemVer `MAJOR.MINOR.PATCH` (starts at **`1.0.0`**) | `MAJOR`: any `contract` ABI break requiring host runtime update.<br>`MINOR`: improved weights / expanded corpus with **100% drop-in ABI compatibility**.<br>`PATCH`: calibration, PGIX rebuild, or manifest/notice fix without weight retraining. |
| **2. Model Tensor Contract (ABI)** | `contract` | `oxme.<role>.v<N>` (e.g. `oxme.draft.v2`) | Incremented **only** when ONNX input/output tensor names, shapes, dtypes, feature semantics, or coordinate conventions change. Checked by the host runtime **before** loading a model. |
| **3. License Edition** | `edition` | `apache2-permissive` \| `gpl3-extended` | Orthogonal to both version and ABI. Both editions ship **identical filenames and identical `contract` IDs** for zero-code hot-swap. |

### Public Git / Registry Tag Convention

- Factory / source repo release tag: `v1.0.0`
- Pure-permissive `Apache-2.0` bundled pack: `v1.0.0-apache2` (`apache2/`)
- Optional `GPL-3.0-only` extended pack: `v1.0.0-gpl3` (`gpl3/`, optionally mirrored to a dedicated `*-gpl3` remote)

---

## 2. Canonical Version-Free Directory Layout

Both top-level license zones (`apache2/` and `gpl3/`) strictly share this exact internal tree:

```text
<release-root>/
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── README.md
├── manifest.json                         # schema = "oxme.model-manifest.v2"
├── models/
│   ├── sense/
│   │   ├── sense.onnx                    # oxme.sense.v1
│   │   ├── template_index.bin            # oxme.pgix.v2 (optional companion)
│   │   └── templates.jsonl               # oxme.pgix.v2 (optional companion)
│   ├── draft/
│   │   ├── draft.onnx                    # oxme.draft.v2  (52-dim Train-Serve aligned!)
│   │   └── draft_judge.onnx              # oxme.draft_judge.v1
│   ├── macro/
│   │   └── macro.onnx                    # oxme.macro.v1
│   └── micro/
│       ├── micro.onnx                    # oxme.micro.v1  (unified fast/turbo tiers)
│       ├── micro_judge_balanced.onnx     # oxme.micro_judge.v1
│       └── micro_judge_copper.onnx       # oxme.micro_judge.v1
└── rag/
    ├── manifest.json                     # oxme.rag-manifest.v1
    ├── distilled-rag-pack.lite.json      # Curated production RAG pack (~5 MB)
    ├── seed-modules.lite.json            # board_proven L1+L2+L3 blueprints (~3 MB)
    └── recurring-pitfalls.lite.json      # 240 canonical bilingual engineering pitfall cards
```

> **Legacy Pre-`1.0.0` Prototype Mapping → `v1.0.0` Canonical Paths**:
> - `pcb-gnn/subcircuit_gnn.onnx` → `models/sense/sense.onnx`
> - `sch/sch_layout_gps_v3.onnx` → `models/draft/draft.onnx` (**ABI bumped `v1(44d)` → `v2(52d)`**)
> - `sch/sch_critic_gnn_v3.onnx` → `models/draft/draft_judge.onnx`
> - `macro/boardflow_hg_v21_sch_compact.onnx` → `models/macro/macro.onnx`
> - `micro/flow_v40_3cad_scratch.onnx` → `models/micro/micro.onnx`
> - `micro/critic_v31_verihgn_bal.onnx` → `models/micro/micro_judge_balanced.onnx`
> - `micro/critic_v31_verihgn_cu.onnx` → `models/micro/micro_judge_copper.onnx`

---

## 3. Exact ONNX Tensor ABI Contracts (`v1.0.0`, Opset 17)

All ONNX models MUST target **ONNX Opset 17**, contain **zero** disallowed/custom ops, contain **zero** competitor strings, and pass PyTorch vs `onnxruntime` numerical parity checks.

### 3.1 `sense` — `oxme.sense.v1` (`models/sense/sense.onnx`)
- **Runtime**: Pure-Rust zero-dependency ONNX engine (`eda-core`) + optional PGIX v2 index (`sense/template_index.bin`, `sense/templates.jsonl`).
- **Allowed Ops (20)**: `Add, Concat, Constant, Div, Gather, Gemm, Identity, MatMul, Mul, ReduceMean, ReduceSum, Reshape, Shape, Sigmoid, Softmax, Sqrt, Squeeze, Sub, Transpose, Unsqueeze`.
- **Inputs**:
  - `node_feats`: `float32[num_nodes, 32]`
  - `adj`: `float32[4, num_nodes, num_nodes]`
  - `pair_indices`: `int64[num_pairs, 3]`
  - `pair_feats`: `float32[num_pairs, 20]`
- **Outputs**:
  - `role_logits`: `float32[num_nodes, 10]`
  - `ownership_logits`: `float32[num_pairs]`
  - `graph_embedding`: `float32[64]`
  - `placement_prior`: `float32[num_nodes, 6]`

### 3.2 `draft` — `oxme.draft.v2` (`models/draft/draft.onnx`)
- **Breaking Change vs Legacy `v3.4` (`44d`)**: `node_feats` expanded **`44 → 52`** (8 new Train-Serve-aligned label-width + power/GND flag footprint channels; 12-grid coordinate normalization; unified `V4_SCHEMATIC_TRAIN_SERVE_SPEC.md`). Runtime loaders expecting `44` dims MUST reject `oxme.draft.v2` cleanly and fall back until upgraded!
- **Allowed Ops (22)**: `Add, Clip, Concat, Constant, Div, Gather, Gemm, Identity, MatMul, Mul, ReduceMean, ReduceSum, Reshape, Shape, Sigmoid, Slice, Softmax, Sqrt, Sub, Tanh, Transpose, Unsqueeze`.
- **Inputs**:
  - `node_feats`: `float32[N, 52]`
  - `adj`: `float32[8, N, N]`
  - `pin_side_feats`: `float32[N, 12]`
- **Outputs**:
  - `block_pair_logits`: `float32[N, N]`
  - `flow_coords`: `float32[N, 2]`
  - `pin_axis_logits`: `float32[N, 8]`
  - `net_policy_logits`: `float32[N, 3]`
  - `slot_prior`: `float32[N, 8]`

### 3.3 `draft_judge` — `oxme.draft_judge.v1` (`models/draft/draft_judge.onnx`)
- **Allowed Ops (19)**: `Add, Concat, Constant, Div, Gather, Gemm, Identity, MatMul, Mul, ReduceMean, ReduceSum, Reshape, Shape, Sigmoid, Softmax, Sqrt, Sub, Transpose, Unsqueeze`.
- **Inputs**:
  - `geom_node_feats`: `float32[N, 36]`
  - `geom_adj`: `float32[5, N, N]`
- **Outputs**:
  - `readability_score`: `float32[1]`
  - `node_defect_logits`: `float32[N, 6]`

### 3.4 `macro` — `oxme.macro.v1` (`models/macro/macro.onnx`)
- **Geometry Convention**: Right-handed board frame; pose token `0..7` follows $A_z = R(k\cdot 90^\circ) M_x^b$ (`b = pose // 4`, `k = pose % 4`, `b=0` top, `b=1` bottom).
- **Allowed Ops (40)**: `Add, And, Cast, Clip, Concat, Constant, ConstantOfShape, Div, Equal, Expand, Gather, Gemm, Greater, GreaterOrEqual, IsInf, IsNaN, LayerNormalization, Less, LessOrEqual, Log, MatMul, Mul, Not, OneHot, Or, Reciprocal, ReduceMean, ReduceSum, Reshape, ScatterElements, Shape, Sigmoid, Slice, Softplus, Sqrt, Squeeze, Sub, Tanh, Unsqueeze, Where`.
- **Inputs (28)**:
  - `Xv: float32[V, 32]`, `Xu: float32[U, 16]`, `Xp: float32[P, 16]`, `b: float32[B, 72]`
  - `pad_comp: int64[P]`, `pad_role: float32[P, 3]`, `pad_to_nc: int64[P]`
  - `nc_comp: int64[M_nc]`, `nc_net: int64[M_nc]`, `nc_to_nm: int64[M_nc]`, `nm_net: int64[M_nm]`, `nc_same_mod_cnt: float32[M_nc]`
  - `net_type: int64[U]`, `net_deg_pad: float32[U]`, `net_deg_comp: float32[U]`, `net_deg_mod: float32[U]`
  - `group: int64[V]`, `mod_board_id: int64[K]`, `node_board_id: int64[V]`
  - `lock_mask: float32[V]`, `q_lock: float32[V, 2]`, `pose_lock: int64[V]`
  - `Xs: float32[V, 12]`, `sch_valid: float32[V, 1]`, `sch_q: float32[V, 1]`, `sch_edge_index: int64[2, E]`, `sch_edge_attr: float32[E, 6]`, `has_sch: float32[B, 1]`
- **Outputs (3)**:
  - `q_pred: float32[V, 2]`
  - `pose_logits: float32[V, 8]`
  - `halo_log_pred: float32[V, 4]` *(ONNX symbolic dim1 evaluates to 4 at runtime)*

### 3.5 `micro` — `oxme.micro.v1` (`models/micro/micro.onnx`)
- **Unified Single Model with Runtime Tiers**: Replaces separate `micro_fast` / `micro_turbo` binaries (`legacy_ids: ["micro_fast", "micro_turbo"]`):
  - `fast`: `k = 12`, `nms_top = 2`
  - `turbo`: `k = 12`, `nms_top = 4`
- **Allowed Ops (22)**: `Add, Concat, Constant, Div, Gather, Gemm, Identity, MatMul, Mul, Pow, ReduceMean, ReduceSum, Relu, Reshape, Shape, Sigmoid, Slice, Softmax, Sqrt, Sub, Transpose, Unsqueeze`.
- **Inputs (6)**:
  - `cond_feats: float32[num_nodes, 72]`
  - `fixed_pose: float32[num_nodes, 5]`
  - `mov_xy_t: float32[batch_k, num_nodes, 2]`
  - `mov_z_oh: float32[batch_k, num_nodes, 9]`
  - `ts_embed: float32[1, 32]`
  - `adj: float32[6, num_nodes, num_nodes]`
- **Outputs (2)**:
  - `vel_xy: float32[batch_k, num_nodes, 2]`
  - `pose_logits: float32[batch_k, num_nodes, 8]`

### 3.6 `micro_judge_balanced` & `micro_judge_copper` — `oxme.micro_judge.v1` (`models/micro/micro_judge_{balanced,copper}.onnx`)
- **Allowed Ops (23)**: `Add, Concat, Constant, Div, Gather, Gemm, Identity, MatMul, Mul, Pow, ReduceMean, ReduceSum, Relu, Reshape, Shape, Sigmoid, Slice, Softmax, Sqrt, Squeeze, Sub, Transpose, Unsqueeze`.
- **Inputs (3)**:
  - `cond_feats: float32[num_nodes, 66]`
  - `pose: float32[num_nodes, 5]`
  - `adj: float32[6, num_nodes, num_nodes]`
- **Outputs (4)**:
  - `layout_score: float32[1]`
  - `node_defect_logits: float32[num_nodes, 8]`
  - `phys_aux: float32[2]`
  - `pref_score: float32[1]`

---

## 4. Embedded ONNX `metadata_props` Self-Description Contract

Every released `.onnx` binary MUST carry these protobuf `metadata_props` keys (stamped cleanly without altering any graph node, initializer, or numerical output):

| Key | Example (`apache2-permissive`) | Example (`gpl3-extended`) |
| :--- | :--- | :--- |
| `oxme.schema` | `oxme.model-manifest.v2` | `oxme.model-manifest.v2` |
| `oxme.suite_version` | `1.0.0` | `1.0.0` |
| `oxme.edition` | `apache2-permissive` | `gpl3-extended` |
| `oxme.license_spdx` | `Apache-2.0` | `GPL-3.0-only` |
| `oxme.model_id` | `draft` | `draft` |
| `oxme.contract` | `oxme.draft.v2` | `oxme.draft.v2` |
| `oxme.training_lineage` | `from_scratch_clean_room` | `extended_3cad` |
| `oxme.research_ref` | `draft_v35_scratch_normuon` | `draft_v35_ft_adamw` |
| `oxme.git_commit` | `70bf336` | `70bf336` |
| `oxme.built_at` | `2026-12-27T01:15:00Z` | `2026-12-27T01:15:00Z` |

---

## 5. Host Runtime Verification Handshake (Graceful Degradation)

When any host runtime loads a release directory `<dir>` (`manifest.json`):
1. Assert `manifest.schema == "oxme.model-manifest.v2"`.
2. For each model entry, assert `entry.contract == RUNTIME_SUPPORTED_CONTRACTS[entry.id]`. On mismatch, skip ONLY that model with a clear structured warning (`CONTRACT_MISMATCH: expected oxme.draft.v2, got oxme.draft.v1`) and fall back to deterministic logic.
3. Verify `bytes` and `sha256` against the on-disk `.onnx` file before creating an ORT/Rust session.
4. Optional hot-swap: if a user installs an external `gpl3-extended` pack whose `contracts` match the runtime's supported contracts, load it through the identical generic loader and surface `manifest.edition` + `manifest.license_spdx` in runtime status telemetry.

---

## 6. Hard License Firewall (Enforced by `package_release.py`)

`package_release.py` and `check_license_zones.py` hard-fail (exit code non-zero) if ANY of the following occurs when packaging `apache2/`:
- A model source comes from a non-permissive / fine-tuned / legacy-copyleft run directory (must satisfy `training_lineage == "from_scratch_clean_room"`).
- Any ONNX graph violates its `contract` (input/output names, ranks, fixed dims, dtypes, opset != 17, or disallowed ops).
- Stamping `metadata_props` alters any ONNX graph node or `onnxruntime` numerical output (`max_abs_diff > 0.0`).
