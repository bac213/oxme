# OXME v4 Schematic Train-Serve Alignment & Anti-CAD-Leakage Specification

**Date**: 2026-12-25  
**Scope**: `Draft v3.5` (`SchLayoutGPS`) + `Draft-Judge v4` (`SchCriticGNN`) + `packages\agent-daemon\src\tools\schNeuralAdvisor.ts` (atomic sync at release)  
**Implemented Library (Verified)**:
- Core Python module: [`src\core\draft\v4_sch_features.py`](../../src/core/draft/v4_sch_features.py)
- Unit & Invariance Tests: [`src\core\draft\test_v4_sch_features.py`](../../src/core/draft/test_v4_sch_features.py) (`ALL v4_sch_features TESTS PASSED`)

---

## 1. Root-Cause Findings (Code + Empirical Audit)

### 1.1 Draft-Judge `ref_text_bbox` Train-Serve Split + 36-Dim CAD Leakage Audit

Code audit across `extract_3cad_draft_v3.py`, `build_draft_judge_3cad_v5.py`, and `packages\agent-daemon\src\tools\schNeuralAdvisor.ts` confirmed a **3-way contract split**:

| Environment | `c.ref_text_bbox` / `c.val_text_bbox` | Resulting `feats[27]` (`txt_col`) | Effect |
| :--- | :--- | :---: | :--- |
| **Training — KiCad** | Real hand-dragged KiCad text bboxes | `0.051` | Low collision, unique real-font distribution |
| **Training — AD26 / JLC** | `None` at parse -> `synthesize_canonical_text_bboxes()` fixed offset | `0.092` / `0.108` (`2.1×`) | Rigid synthetic box collides more often -> leaks CAD |
| **Serving — EasyEDA Pro** (`schNeuralAdvisor.ts`) | **Never passed** by any of 3 callers (`edaAuditTidyService`, `edaSchematicWriteService`, `buildVirtualJudgePageInput`) and **no fallback synthesizer** in `buildDraftJudgeTensors()` | **Permanently `0.000`!** | Virtual judge is blind to label/value collisions -> prefers overly tight spacing |

A full **36-dim single-feature CAD Probe ROC-AUC audit** on `datasets\draft_judge\critic_3cad_val.pkl` (`473` clean sheets: `227 KiCad / 225 AD26 / 21 JLC`) revealed the Top-7 leaking input dimensions:

| Rank | Dim | Feature | Mean AUC | Max AUC | Means (`KiCad / AD26 / JLC`) | Exact Root Cause |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **1** | `[35]` | `grid_res_1.27` | **0.835** | 0.790 | `0.065 / 0.275 / 0.283` | KiCad snaps to `1.27mm` (50 mil); AD26/JLC snap to `0.254mm` (10 mil) -> `4.3×` gap |
| **2** | `[23]` | `wtb` (wire-through-body) | **0.820** | 0.797 | `0.001 / 0.121 / 0.006` | AD26 padded `body_bbox` flags legitimate pin-entry wires as crossing body -> `120×` gap |
| **3** | `[3]` | `body_h` (`bh / 40mm`) | **0.782** | 0.577 | `0.145 / 0.249 / 0.161` | AD26 schematic symbols are ~`1.65×` larger in absolute mm |
| **4** | `[2]` | `body_w` (`bw / 40mm`) | **0.760** | 0.615 | `0.127 / 0.209 / 0.150` | Same AD26 absolute mm symbol scale bias |
| **5** | `[11]` | `inv_2pin_0` | **0.664** | 0.660 | `0.007 / 0.000 / 0.183` | Training penalized JLC legal horizontal power/GND flags; serving (`schNeuralAdvisor.ts:3669`) already relaxed it |
| **6** | `[30]` | `ref_val_len` | 0.645 | 0.576 | `0.390 / 0.461 / 0.390` | AD26 values carry longer MPN strings |
| **7** | `[27]` | `txt_col` | **0.637** | 0.628 | `0.051 / 0.092 / 0.108` | KiCad real hand-placed text boxes vs AD26/JLC fixed synthetic boxes |

**Input-Space 5-Fold Stratified Linear CAD Probe Ablation (`473` clean sheets)**:
- Raw 36-dim (mean+max): **`0.9559`**
- Dropping `[27, 28]` alone: `0.9596` (other 4 leaks dominate)
- Neutralizing Top-5 CAD artifacts (`[35, 23, 2, 3, 11, 27, 28]`): **`0.7549`** (**`-0.2010`** drop before any neural `CARD-HSIC` debiasing!). Combined with `CARD-HSIC (w=0.15)`, hidden `h_pool` CAD Probe AUC will stay pinned in `0.50–0.55` even under `NorMuon + InfoRM + WARM`.

### 1.2 Draft (`SchLayoutGPS`) Component Node Blindness to Attached Net Labels & Power/GND Flags

Audit of `src\core\draft\v3_src\sch_dataset.py` (`L713-L860`, `L1009-L1028`):
1. **Input Blindness**: Component node `ci` (`44` dims) only encodes `len(c.ref)` and `len(c.value)` — net name length (`min(len(net.name), 16)/16`) lives exclusively on Net node `u` (`L825`), gets attenuated by `1/sqrt(comp_deg * net_deg)` during message passing, and loses pin-side (`L/R/T/B`) and power/GND flag footprint geometry. When a small 0402 passive carries `VREF_1V0` or `H_SENSE_ISO_P` (wider than the resistor body itself!) or `+3V3_ANALOG` / `GND` flags, `slot_prior` regresses toward the cramped unlabeled passive mean (`~5–7mm`).
2. **Asymmetric Target Skew (`sch_dataset.py:1009-1028`)**: `slot_target[ci, 6..7]` expanded `c`'s bbox by KiCad-only `ref_text_bbox`/`val_text_bbox` while leaving `other` and AD26/JLC unexpanded, and clipped `min_gx / min_gy` at `8` grids (`20.32mm`), truncating wide-label corridors.

---

## 2. Canonical v4 Feature Contracts (`v4_sch_features.py`)

### 2.1 Draft-Judge v4 (36-Dim Fixed Contract, Zero ONNX Shape Breakage!)
All 5 fixes preserve the exact **`geom_node_feats[N, 36]`** tensor shape:
1. **`synthesize_canonical_text_bboxes(sheet, force_all_cads=True)`**: Unconditionally overwrites `ref_text_bbox`, `val_text_bbox`, `power_symbols.text_bbox`, and `labels.text_bbox` across **KiCad + AD26 + JLC** before `extract_critic_graph()` and `apply_defect_mode()`.
   - Component ref/val: `h = 1.6mm`, `w = max(2.5, len(txt) * 0.92)`; vertical 2-pin placed at `x0 = bx1 + 0.6`, `yc = cy ∓ 0.9`; horizontal/IC placed centered above `by0 - 0.5` / below `by1 + 0.5`.
   - Power symbol text: offset `dir * 2.4mm`, `w = max(2.5, len(rail) * 0.90)`, `h = 1.6mm`.
   - Signal label text: `w = max(3.5, len(clean_net) * 1.15 + 2.5)`, `h = 1.8mm`.
2. **Scale-normalized `body_w / body_h` (`dim 2, 3`)**: Normalize by `16.0 * estimate_sheet_pin_pitch_mm(comps)` (instead of fixed `40.0mm`) so AD26 `3.81mm` pitch matches KiCad/JLC `2.54mm` pitch.
3. **Pin-endpoint-aware `wtb` (`dim 23`)**: `wire_segment_crosses_body_v4()` ignores wire segments terminating within `0.6mm` of any own pin and shrinks interior box by `clip(0.20 * bdim, 0.35, 1.0) mm`.
4. **Unified `inv_2pin_pwr` (`dim 11..14`)**: `is_genuinely_inverted_2pin_power_v4()` aligns training strictly with `schNeuralAdvisor.ts:3669`.
5. **Universal 10-mil grid residual (`dim 35`)**: `universal_grid_residual_v4(x_mm, y_mm, 0.254)` instead of KiCad-specific `1.27mm`.

### 2.2 Draft v3.5 (`SchLayoutGPS`) — +8 Occupancy Dims + Symmetric 12-Grid Spacing Target
Append `compute_component_label_flag_occupancy(comps, nets)` (`[n_c, 8]`, zeros for Net nodes) to `node_feats` (`44 -> 52` dims; keep `pin_side_feats` `12` dims unchanged):

| New Dim | Name | Formula (Netlist + Symbol Geometry Only — 0 Placement Coordinates!) |
| :---: | :--- | :--- |
| `44` | `label_w_L` | `min(1.5, max_explicit_sig_label_w_mm_on_L / 25.4)` |
| `45` | `label_w_R` | `min(1.5, max_explicit_sig_label_w_mm_on_R / 25.4)` |
| `46` | `label_w_T` | `min(1.5, max_explicit_sig_label_w_mm_on_T / 25.4)` |
| `47` | `label_w_B` | `min(1.5, max_explicit_sig_label_w_mm_on_B / 25.4)` |
| `48` | `max_sig_label_w` | `min(1.5, max_explicit_sig_label_w_mm_any_pin / 25.4)` (critical for unoriented 2-pin passives!) |
| `49` | `pwr_flag_occ` | `min(1.5, (max_pwr_w_mm + 3.8 + min(pwr_cnt - 1, 3) * 2.0) / 25.4)` if `pwr_cnt > 0` else `0` |
| `50` | `gnd_flag_occ` | `min(1.0, 0.28 + min(gnd_cnt, 4) * 0.18)` if `gnd_cnt > 0` else `0` |
| `51` | `eff_bbox_expand` | `min(1.5, log1p(max(0, (eff_w * eff_h) / max(body_w * body_h, 2.0) - 1.0)) / 3.0)` |

- **Symmetric Target (`slot_target[:, 6:8]`)**: Use `compute_symmetric_slot_spacing_targets(comps, max_grids=12.0)` (`30.48mm` ceiling; update `decodeSlotSpacingMm(t)` in `schNeuralAdvisor.ts:272` to `Math.max(0.5, Math.min(12.0, t * 12.0)) * 2.54` atomically when deploying `draft_v35.onnx`!).

---

## 3. Ready-to-Apply `schNeuralAdvisor.ts` Sync Checklist (Ship Atomically with v4 ONNX)

> [!IMPORTANT]
> Do **NOT** modify `<app-repo>` until `Draft v3.5` and `Draft-Judge v4` ONNX binaries pass offline + `blind_200` / cross-CAD gates and receive user release approval.

When promoting `draft_judge_v4.onnx` and `draft_v35.onnx` into `packages\agent-daemon\src\tools\schNeuralAdvisor.ts`:
1. **`buildDraftJudgeTensors()` (`L3406-L3407`)**: Add deterministic `canonicalComponentTextBBoxes(bodyBox, ref, value, pins)` fallback unconditionally (mirroring `v4_sch_features.canonical_component_text_bboxes`), plus `estimateSheetPinPitchMm()` for `feats[2..3]`, pin-endpoint exclusion for `feats[23]` (`wtb`), and `0.254mm` grid residual for `feats[35]`.
2. **`buildDraftTensors()` (`L102`, `L744`)**: Bump `SCH_NODE_FEAT_DIM` from `44` to `52` (gated cleanly on manifest `version >= 'v3.5'` or ONNX input metadata shape so legacy `v3.3` remains loadable if ever rolled back!), populate dims `44..51` via exact mirror of `compute_component_label_flag_occupancy()`, and update `decodeSlotSpacingMm()` ceiling from `8.0` to `12.0` grids.
3. **Bit-Alignment Regression Test**: Add a golden fixture JSON exported from Python `v4_sch_features.py` asserting `max_abs_diff < 1e-5` against TypeScript `schNeuralAdvisor.ts` on KiCad, AD26, and EasyEDA Pro sample sheets.

---

## 4. Multi-Engine Score Calibration Contract (`AGY / Codex / Gemini Web`)

Empirical distribution audit on the live 503-board `v4_project_corpus` (2026-12-25 21:35) confirmed:
- **AGY CLI (`n=189`) vs Codex CLI (`n=72`)**: Tightly aligned (`pcb 3.33±0.71 vs 3.41±0.48`, `scheme 3.83±0.86 vs 3.84±0.79`, `sch 3.68±0.69 vs 3.95±0.65`).
- **Gemini Web `Tasks+Neon` (`n=242`, medium/small boards)**: Systematically `+0.24..+0.58` more lenient (`pcb 3.65±0.59`, `sch 4.26±0.54`, `scheme 4.24±0.61`).

Because board-complexity differences (1–3 IC small boards vs 15-sheet large boards) are confounded with engine identity, **NEVER** apply naive global mean-subtraction across disjoint board sets. All downstream v4 training & RAG exporters MUST enforce this 3-layer contract:

1. **Layer 1 — Within-Engine Pairwise Ranking Isolation (Primary for `Draft-Judge v4` & `Micro-Judge`)**:
   - Pairwise preference tuples `(A > B)` are constructed **strictly within the same `annotator_engine` family** (`agy↔agy`, `codex↔codex`, `gemini_web↔gemini_web`), mathematically cancelling any constant engine offset `Δ` without relying on scaling approximations.
2. **Layer 2 — Anchored Same-Board Linear/Monotonic Equating (For Regression Heads & Cross-Engine Blending)**:
   - Use the `~50`-board cross-audited anchor set (same projects independently graded by both `Gemini Web` and `AGY/Codex`) to fit per-metric equating `y_cal = clip(a_e * y_raw + b_e, 1.0, 5.0)` mapping `gemini_web` onto the `AGY/Codex` reference scale for `pcb_grade`, `sch_grade`, and `scheme_engineering_grade`.
   - Preserve raw scores untouched inside `annotations/<pid>.json`; emit `calibrated_*_grade` solely in export layers.
3. **Layer 3 — Calibrated RAG & Seed-Module Admission Gates**:
   - `export_v4_rag_packs.py` applies quality gates (`min_scheme_grade`, `min_pcb_grade`, `min_sch_grade`) on **`calibrated_*_grade`** once anchor equating coefficients are fitted (effectively raising raw `gemini_web` admission bar by ~`+0.3..+0.4` so borderline web-scored boards do not dilute top seed blueprints).
   - Discrete structural tasks (`Sense`, `PGIX v3`, `Draft v3.5` topology/geometry) are invariant to judge leniency and ingest 100% of Gemini Web medium/small boards losslessly.

---

## 5. V4 Dual-Track Training Policy (Always Compete Next6-FT vs From-Scratch!)

Consistent with empirical Next6 findings (where `Scratch + NorMuon` beat `FT` on `Sense`, `Draft`, and `Draft-Judge` while `FT` can preserve large-scale legacy priors), **every V4 training wave MUST run both tracks head-to-head** under identical holdout, OOD (`ext45`), CAD-invariance, and real Windows Rust `VERIFY_V1` `blind_200` gates (benchmarked against both Next6 and current `Next5` production baselines):

- **Track A (`Next6 FT 后训练`)**: Warm-starts from the winning **`Next6` `.pt` checkpoints** in `models\next6_runs\out\` (`sense_v26_scratch_normuon`, `draft_v34_scratch_normuon`, `draft_judge_v34_scratch_warm`, `micro_v41_*`, `mj_v32_r6_*`) using **pure `AdamW` (NEVER `NorMuon`, FAMO OFF)** per [`V4_ALGORITHM_HTML_AUDIT.md`](./V4_ALGORITHM_HTML_AUDIT.md) (`O1, O7`). Specifically for `Draft v3.5`'s `44 -> 52` expansion, `expand_draft_v34_to_v35_ckpt()` MUST shift `pin_side_feats` (`44:56 -> 52:64`) and zero-initialize the 8 inserted columns across **all 6 matrices** (`input_proj.weight` `[128, 56->64]`, `block/flow/pin/slot_fc1.weight` `[128, 184->192]`, and `net_fc1.weight` `[128, 221->229]`), AND rescale `slot_fc2.{weight,bias}[6:8]` by `8.0 / 12.0` (`2/3`) to match the `8 -> 12` grid spacing ceiling (asserting step-0 `max_abs_diff < 1e-6` vs `draft_v34`), refining smoothly on calibrated `v4_project_corpus` gold labels.
- **Track B (`From-Scratch 全新底座`)**: Trains from random initialization with `HybridNorMuonAdamW` (`allow_fc1=False`, excluding `graph_fc1` & input-skip `*_fc1`, on-device scaling) + fixed-probe `PriorSafeFAMO` on the clean `v4` dataset (plus deduplicated geometric union with `v4` gold label override/upweighting for `Sense` & `Micro`), free from legacy heuristic noise or old-schema local minima.
- **Promotion Rule**: Strictly objective winner-takes-all on locked holdout + `blind_200` + `CAD Probe AUC <= 0.60` + `Engine Probe AUC <= 0.60` + user sign-off before touching `models\production\` or `<app-repo>`.


