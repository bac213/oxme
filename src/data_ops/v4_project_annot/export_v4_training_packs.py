# -*- coding: utf-8 -*-
"""OXME V4 Pure-Permissive Training Pack Exporter (`Draft v3.5`, `Draft-Judge v4`, `Sense v3 Gold`, `Micro-Judge v4 Prefs`).

Consumes:
  - Pure-permissive `E:\\oxme\\datasets\\v4_project_corpus\\annotations\\*.json` (verified against `license_audit_v4.json`)
  - Blind cross-audit calibration `E:\\oxme\\datasets\\v4_project_corpus\\exports\\cross_audit_calibration.json`
  - Raw 3-CAD sources resolved via `prescreen_manifest.jsonl`
  - Train-Serve aligned schematic feature library `E:\\oxme\\src\\core\\draft\\v4_sch_features.py`
  - Locked legacy `val`/`test` repo registries (guaranteeing ZERO train/val/test leakage vs Next5/Next6 holdouts!)

Outputs (isolated under `E:\\oxme\\datasets\\v4_project_corpus\\exports\\training_packs\\`):
  1. `draft_v35/`:
       - `v4_draft_{kicad,ad26,jlc}_{train,val,test}.pkl`
         (`node_feats: [N, 52]` with 8-dim label/flag occupancy, `slot_target[:, 6:8]` symmetric 12-grid!)
       - `v4_draft_manifest.json`
  2. `draft_judge_v4/`:
       - `v4_critic_3cad_{train,val,test}.pkl`
         (Train-Serve aligned 36-dim `extract_critic_graph_v4`: forced canonical text bboxes,
          sheet-pitch-normalized `body_w/h`, pin-endpoint-aware `wtb`, unified `inv_2pin_pwr`,
          10-mil universal grid residual + clean & 6 synthetic defect negatives!)
       - `v4_critic_prefs.pkl`
         (STRICTLY within-engine strict & tie pairs across within-CAD & cross-CAD, SD-equated z-scores,
          `engine_id` for dual CAD+Engine unbiased CARD-HSIC, and blind cross-audit consensus gold flags!)
       - `v4_draft_judge_manifest.json` (includes empirical V3 vs V4 linear CAD Probe AUC diagnostic!)
  3. `sense_v3_gold/v4_sense_gold_overrides.json`:
       - Gold `topology_l2`, `pgix_family`, calibrated `scheme_grade`, `key_passive_refs`, `license_spdx`
  4. `micro_judge_v4/v4_pcb_board_prefs.json`:
       - Calibrated board-level PCB grades (`z_pcb`), within-engine PCB preference pairs, rubrics & defects
  5. `E:\\oxme\\releases\\apache2_permissive\\THIRD_PARTY_NOTICES.md` (auto-updated when `--write-notices` is set)

CPU-only (`CUDA_VISIBLE_DEVICES=-1`). NEVER touches `datasets/draft/`, `datasets/draft_judge/`, or `models/production/`.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import collections
import copy
import hashlib
import json
import math
import pickle
import random
import re
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (
    str(OXME_ROOT),
    str(HERE),
    str(OXME_ROOT / "src" / "core" / "draft"),
    str(OXME_ROOT / "src" / "pipelines" / "draft_sense"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
import schema_v4 as S4  # noqa: E402
from src.core.draft import v4_sch_features as V4F  # noqa: E402

ENGINE_NAME_TO_ID = {
    "agy_neon": 0,
    "agy_helium": 1,
    "gemini_web": 2,
    "mistral_5_flash": 3,
    "codex_astra": 4,
    "codex_62sol": 5,
    "mistral_5_flash_nopersona": 6,
}

PERM_SPDX_TP: Set[str] = {
    "MIT", "MIT License", "MIT-0",
    "Apache-2.0", "Apache License 2.0", "Apache 2.0",
    "BSD-3-Clause", "BSD-2-Clause", "BSD-1-Clause", "BSD License", "0BSD",
    "CC0-1.0", "CC0 1.0", "Unlicense", "Public Domain", "WTFPL",
    "ISC", "Zlib", "BSL-1.0",
    "CERN-OHL-P-2.0", "CERN-OHL-P",
    "CC-BY-4.0", "CC-BY-3.0", "CC BY 4.0", "CC BY 3.0",
    "Solderpad", "SHL-2.1", "SHL-0.51", "SHL-2.0", "TAPR-OHL-1.0",
}

GPL3_COMPAT_EXTRA_SPDX_TP: Set[str] = {
    "GPL-3.0", "GPL-3.0-only", "GPL-3.0-or-later",
    "LGPL-3.0", "LGPL-3.0-only", "LGPL-3.0-or-later",
    "LGPL-2.1", "LGPL-2.1-only", "LGPL-2.1-or-later",
    "CC-BY-SA-4.0", "CC BY-SA 4.0",
}


def _atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dst)


def _atomic_write_text(dst: Path, text: str) -> None:
    _atomic_write_bytes(dst, text.encode("utf-8"))


def _norm_repo(repo: str) -> str:
    s = str(repo or "").strip().lower()
    s = re.sub(r"^https?://(www\.)?github\.com/", "", s)
    s = s.rstrip("/").replace("\\", "/")
    if s.endswith(".git"):
        s = s[:-4]
    return s


def _engine_family(eng: str) -> str:
    e = str(eng or "").lower()
    if "mistral_5_flash" in e or "mistral-5-flash" in e:
        if "nopersona" in e:
            return "mistral_5_flash_nopersona"
        return "mistral_5_flash"
    if e.startswith("gemini_web"):
        return "gemini_web"
    if e.startswith("agy"):
        if "helium" in e:
            return "agy_helium"
        return "agy_neon"
    if "6_2_sol" in e or "6.2-sol" in e:
        return "codex_62sol"
    if e.startswith("codex") or not e:
        return "codex_astra"
    return "codex_astra"


def _hash_bucket(key: str) -> float:
    h = hashlib.md5(key.encode("utf-8")).hexdigest()[:8]
    return int(h, 16) / float(0xFFFFFFFF)


# ---------------------------------------------------------------------------
# 1. Locked Legacy Val/Test Repo Registry (Zero Leakage vs Next5/Next6 Holdouts)
# ---------------------------------------------------------------------------
def load_locked_repo_splits() -> Dict[str, Set[str]]:
    """Collect locked val & test normalized repos from existing Draft / Draft-Judge / Sense datasets."""
    locked: Dict[str, Set[str]] = {"val": set(), "test": set()}
    cand_files = [
        ("val", P.DATASETS_DIR / "draft_judge" / "critic_3cad_val.pkl"),
        ("test", P.DATASETS_DIR / "draft_judge" / "critic_3cad_test.pkl"),
        ("val", P.DATASETS_DIR / "draft" / "ad_draft_v3_val.pkl"),
        ("val", P.DATASETS_DIR / "draft" / "jlc_draft_v3_val.pkl"),
        ("val", P.DATASETS_DIR / "draft" / "layout_v3_val.pkl"),
        ("test", P.DATASETS_DIR / "draft" / "layout_v3_test.pkl"),
        ("val", P.DATASETS_DIR / "sense" / "val_subgraphs_v2.pkl"),
        ("test", P.DATASETS_DIR / "sense" / "test_subgraphs_v2.pkl"),
        ("val", P.DATASETS_DIR / "sense" / "ad_sense_val_v22.pkl"),
        ("val", P.DATASETS_DIR / "sense" / "jlc_sense_val_v2.pkl"),
        ("test", P.DATASETS_DIR / "sense" / "external_45_subgraphs_v2.pkl"),
    ]
    for sp, fp in cand_files:
        if not fp.is_file():
            continue
        try:
            obj = pickle.loads(fp.read_bytes())
            if isinstance(obj, list):
                for item in obj:
                    if isinstance(item, dict) and item.get("repo"):
                        locked[sp].add(_norm_repo(item["repo"]))
        except Exception:
            continue
    # Test takes precedence over val if ever shared
    locked["val"] -= locked["test"]
    return locked


def assign_all_repo_splits(
    valid_records: Sequence[Dict[str, Any]],
    locked_splits: Dict[str, Set[str]],
    val_frac: float = 0.12,
    test_frac: float = 0.08,
) -> Dict[str, str]:
    """Strictly repo-disjoint split assignment respecting all locked legacy val/test repos.

    Guarantees:
      1. ZERO leakage against legacy Next5/Next6 `val` and `test` repos (`locked_splits`).
      2. Mega-repos (>=8 projects, e.g. `fjutmti/mti-hardware-projects` which was legacy TRAIN)
         are never accidentally hijacked into `val`/`test` unless explicitly in `locked_splits`.
      3. Every CAD (`kicad`, `ad26`, `jlc`) with free repos gets balanced non-zero `train`, `val`, and `test`.
    """
    repo_to_split: Dict[str, str] = {}
    repo_proj_counts: Dict[str, int] = collections.Counter(r["repo_norm"] for r in valid_records)
    # Map each repo to its primary CAD (deterministic tie-break)
    repo_cads: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in valid_records:
        repo_cads[r["repo_norm"]][r["cad_source"]] += 1

    # 1. Honour all locked legacy splits first
    for repo in sorted(repo_proj_counts.keys()):
        if repo in locked_splits["test"]:
            repo_to_split[repo] = "test"
        elif repo in locked_splits["val"]:
            repo_to_split[repo] = "val"

    # 2. Stratified assignment for remaining free repos per CAD
    free_by_cad: Dict[str, List[str]] = collections.defaultdict(list)
    for repo in sorted(repo_proj_counts.keys()):
        if repo in repo_to_split:
            continue
        prim_cad = repo_cads[repo].most_common(1)[0][0]
        free_by_cad[prim_cad].append(repo)

    for cad, repos in free_by_cad.items():
        # Keep mega-repos (>=8 projects) in train so val/test aren't dominated by one mono-repo
        mega = [r for r in repos if repo_proj_counts[r] >= 8]
        normal = [r for r in repos if repo_proj_counts[r] < 8]
        for r in mega:
            repo_to_split[r] = "train"
        normal_sorted = sorted(normal, key=lambda r: _hash_bucket(f"v4_split:{cad}:{r}"))
        # Count already-locked test/val repos for this CAD
        locked_test_n = sum(1 for r, sp in repo_to_split.items() if sp == "test" and repo_cads[r].most_common(1)[0][0] == cad)
        locked_val_n = sum(1 for r, sp in repo_to_split.items() if sp == "val" and repo_cads[r].most_common(1)[0][0] == cad)
        total_cad_repos = len(repos) + locked_test_n + locked_val_n
        want_test = max(0, max(int(round(total_cad_repos * test_frac)), 5 if total_cad_repos >= 25 else 1) - locked_test_n)
        want_val = max(0, int(round(total_cad_repos * val_frac)) - locked_val_n)
        want_test = min(want_test, max(0, len(normal_sorted) // 4))
        want_val = min(want_val, max(0, (len(normal_sorted) - want_test) // 4))
        for idx, r in enumerate(normal_sorted):
            if idx < want_test:
                repo_to_split[r] = "test"
            elif idx < want_test + want_val:
                repo_to_split[r] = "val"
            else:
                repo_to_split[r] = "train"
    return repo_to_split


# ---------------------------------------------------------------------------
# 2. Multi-Engine SD-Equating Calibrator (Bench-40 Registry Primary -> AGY Neon Ruler v2.0)
# ---------------------------------------------------------------------------
# Empirical n=26 overlap equating Codex gpt-6.3-astra -> AGY Neon High v4.2 Reference Ruler
CODEX_ASTRA_TO_NEON_EQ = {
    "pcb_grade": {"a": 1.2174, "b": -0.7676, "n": 26, "source": "overlap_vs_agy_neon"},
    "sch_grade": {"a": 1.1746, "b": -0.8291, "n": 26, "source": "overlap_vs_agy_neon"},
    "scheme_grade": {"a": 1.3233, "b": -1.0170, "n": 26, "source": "overlap_vs_agy_neon"},
}

REGISTRY_KEY_BY_FAMILY = {
    "agy_helium": "agy_gemini_helium_high",
    "gemini_web": "gemini_web_tasks_neon_v42",
    "mistral_5_flash": "vibe_mistral_5_flash_max_v42",
    "mistral_5_flash_nopersona": "vibe_mistral_5_flash_max_v42_nopersona",
}


def build_engine_calibrator(
    valid_records: List[Dict[str, Any]],
    calib_path: Path,
    registry_path: Optional[Path] = None,
) -> Tuple[Dict[str, Dict[str, Dict[str, Any]]], Set[str]]:
    """Build per-engine linear equating `(a, b)` onto the unified `agy_neon` (`Ruler v2.0`) scale.

    Priority:
      1. `agy_neon`: exact reference ruler `(a=1.0, b=0.0)`.
      2. `apache2/datasets/engine_calibration_registry.json` (`OXME-EDA-Bench-40`, `n=40` common boards)
         for `agy_helium`, `gemini_web`, `mistral_5_flash`.
      3. Direct `n=26` empirical equating (`CODEX_ASTRA_TO_NEON_EQ`) for `codex_astra`.
      4. Transparent empirical SD-matching fallback onto `agy_neon` for any other engine.
    """
    cross_cal: Dict[str, Any] = {}
    consensus_pids: Set[str] = set()
    if calib_path.is_file():
        cross_cal = json.loads(calib_path.read_text(encoding="utf-8"))
        consensus_pids = set(cross_cal.get("consensus_gold_pids") or [])

    reg_engines: Dict[str, Any] = {}
    reg_p = registry_path or (P.RELEASE_APACHE2_DIR / "datasets" / "engine_calibration_registry.json")
    if reg_p.is_file():
        reg_obj = json.loads(reg_p.read_text(encoding="utf-8"))
        reg_engines = reg_obj.get("v42_engines") or {}
        # Mark Bench-40 reference boards as consensus gold too
        bench_p = OXME_ROOT / str(reg_obj.get("anchor_manifest") or "apache2/benchmarks/oxme_eda_bench_40.json")
        if bench_p.is_file():
            try:
                bm = json.loads(bench_p.read_text(encoding="utf-8"))
                for it in bm.get("projects") or bm.get("boards") or []:
                    if isinstance(it, dict) and it.get("project_id"):
                        consensus_pids.add(str(it["project_id"]))
            except Exception:
                pass

    raw_vals: Dict[str, Dict[str, List[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for rec in valid_records:
        fam = rec["engine_family"]
        ann = rec["ann"]
        raw_vals[fam]["pcb_grade"].append(float(ann["pcb_board_audit"]["pcb_grade"]))
        for sh in ann.get("schematic_sheets") or []:
            raw_vals[fam]["sch_grade"].append(float(sh["sch_grade"]))
        for sc in ann.get("anchor_subcircuits") or []:
            raw_vals[fam]["scheme_grade"].append(float(sc["scheme_engineering_grade"]))

    def _mean_sd(xs: List[float]) -> Tuple[float, float]:
        if not xs:
            return 3.4, 0.5
        m = sum(xs) / len(xs)
        v = sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)
        return m, max(0.15, math.sqrt(v))

    ref_fam = "agy_neon" if raw_vals["agy_neon"]["sch_grade"] else "codex_astra"
    ref_stats = {k: _mean_sd(raw_vals[ref_fam][k]) for k in ("pcb_grade", "sch_grade", "scheme_grade")}
    cal_table: Dict[str, Dict[str, Dict[str, Any]]] = {
        "agy_neon": {
            k: {"a": 1.0, "b": 0.0, "source": "reference_ruler_v2", "n": len(raw_vals["agy_neon"][k])}
            for k in ("pcb_grade", "sch_grade", "scheme_grade")
        }
    }

    metric_to_reg = {"pcb_grade": "pcb", "sch_grade": "sch", "scheme_grade": "scheme"}
    for fam in ("agy_helium", "gemini_web", "mistral_5_flash", "mistral_5_flash_nopersona", "codex_astra", "codex_62sol"):
        cal_table[fam] = {}
        reg_key = REGISTRY_KEY_BY_FAMILY.get(fam, "")
        re_obj = reg_engines.get(reg_key) or {}
        for metric in ("pcb_grade", "sch_grade", "scheme_grade"):
            rm = re_obj.get(metric_to_reg[metric]) or {}
            eq = rm.get("equating_linear") or {}
            n_reg = int(rm.get("n") or 0)
            if n_reg >= 10 and "a" in eq and "b" in eq:
                cal_table[fam][metric] = {
                    "a": float(eq["a"]),
                    "b": float(eq["b"]),
                    "source": f"bench40_registry:{reg_key}",
                    "n": n_reg,
                }
            elif fam == "codex_astra" and metric in CODEX_ASTRA_TO_NEON_EQ:
                cal_table[fam][metric] = dict(CODEX_ASTRA_TO_NEON_EQ[metric])
            else:
                mx, sx = _mean_sd(raw_vals[fam][metric])
                my, sy = ref_stats[metric]
                a = round(min(1.35, max(0.65, sy / sx)), 4) if raw_vals[fam][metric] else 1.0
                b = round(my - a * mx, 4) if raw_vals[fam][metric] else 0.0
                cal_table[fam][metric] = {
                    "a": a,
                    "b": b,
                    "source": "distribution_fallback",
                    "n": len(raw_vals[fam][metric]),
                }
    return cal_table, consensus_pids


def apply_equating(val: float, fam: str, metric: str, cal_table: Dict[str, Dict[str, Dict[str, Any]]]) -> float:
    cfg = cal_table.get(fam, {}).get(metric)
    if not cfg:
        return float(max(1.0, min(5.0, val)))
    y = float(cfg["a"]) * float(val) + float(cfg["b"])
    return float(max(1.0, min(5.0, y)))


# ---------------------------------------------------------------------------
# 3. V4 Train-Serve Aligned Feature Extractors (Zero Mutation of v3_src!)
# ---------------------------------------------------------------------------
def extract_critic_graph_v4(sheet: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Extract V4 Train-Serve aligned 36-dim `Draft-Judge v4` `(geom_node_feats, geom_adj)`.

    Eliminates all Top-5 empirically audited CAD-leaking dimensions (`V4_SCHEMATIC_TRAIN_SERVE_SPEC.md`):
      - [27] txt_col       : unconditionally synthesizes canonical text bboxes across ALL 3 CADs (`force_all_cads=True`)
      - [2, 3] body_w/h    : normalizes by sheet median pin pitch (`15.75 * pitch_mm`, =40mm at 2.54mm pitch)
      - [11, 12] pwr flags : only flags genuinely upside-down flags / 2-pin power (never legal horizontal JLC flags)
      - [23] wtb           : pin-endpoint-aware proportional body inset (`wire_segment_crosses_body_v4`)
      - [35] grid_res      : universal 10-mil (`0.254mm`) grid residual shared by KiCad/AD26/EasyEDA Pro
    """
    from v3_src.sch_critic_dataset import extract_critic_graph

    sh = copy.deepcopy(sheet)
    V4F.synthesize_canonical_text_bboxes(sh, force_all_cads=True)
    feats, adj = extract_critic_graph(sh)

    comps = sh.components
    n_c = len(comps)
    if n_c == 0:
        return feats, adj

    pitch_mm = V4F.estimate_sheet_pin_pitch_mm(comps)
    norm_span = 15.75 * pitch_mm  # 40.0 mm when pitch_mm == 2.54 mm
    net_by_name = {n.name: n for n in sh.nets}
    grid_excess = V4F.sheet_centered_pin_grid_residual_v4(comps, grid_mm=1.27)

    for ci, c in enumerate(comps):
        # [2, 3]: Scale-normalized symbol body dimensions
        bw = max(1.0, float(c.body_bbox[2] - c.body_bbox[0]))
        bh = max(1.0, float(c.body_bbox[3] - c.body_bbox[1]))
        feats[ci, 2] = float(min(bw / norm_span, 2.0))
        feats[ci, 3] = float(min(bh / norm_span, 2.0))

        # [11, 12]: Pure pin-geometry Train-Serve aligned rail inversion (eliminates JLC dir_dy parser leak!)
        feats[ci, 12] = float(V4F.is_genuinely_inverted_2pin_power_v4(c.pins, net_by_name))
        feats[ci, 11] = float(min(1.0, 0.5 * (feats[ci, 13] + feats[ci, 14]) + 0.5 * feats[ci, 12]))

        # [23]: Pin-endpoint-aware wire-through-body check
        pins_xy = [(float(p.x_mm), float(p.y_mm)) for p in c.pins]
        wtb = 0
        for x1, y1, x2, y2 in sh.wire_segs:
            if V4F.wire_segment_crosses_body_v4(x1, y1, x2, y2, c.body_bbox, pins_xy):
                wtb += 1
        feats[ci, 23] = float(min(1.0, wtb / 3.0))

        # [35]: Origin- & CAD-invariant sheet-centered circular-phase pin grid residual
        feats[ci, 35] = float(grid_excess[ci])

    return feats.astype(np.float32), adj.astype(np.float32)


def build_draft_v35_sample(
    sheet: Any,
    split: str,
    board_id: str,
    repo: str,
    cad: str,
) -> Optional[Dict[str, Any]]:
    """Build Draft v3.5 sample with 52-dim `node_feats` (+8 label/flag occupancy) & 12-grid symmetric `slot_target`."""
    import v3_src.sch_dataset as v3_ds
    from extract_3cad_draft_v33 import compute_coherent_ground_truth_blocks_v33

    # Non-invasively enforce V3.3 electrically-coherent rectangle filter
    v3_ds._compute_ground_truth_blocks = compute_coherent_ground_truth_blocks_v33

    sample = v3_ds.build_layout_graph_from_sheet(
        sheet,
        split=split,
        board_id=board_id,
        repo=repo,
        include_targets=True,
    )
    if sample is None:
        return None

    nf44 = np.asarray(sample["node_feats"], dtype=np.float32)
    n_c = int(sample["n_comps"])
    n_n = int(sample["n_nets"])
    if nf44.shape != (n_c + n_n, 44):
        return None

    # Append 8-dim netlist-only label width + power/GND flag occupancy (zero-padded on net nodes)
    occ8_comp = V4F.compute_component_label_flag_occupancy(sheet.components, sheet.nets)
    occ8_full = np.zeros((n_c + n_n, V4F.V4_OCCUPANCY_FEAT_DIM), dtype=np.float32)
    occ8_full[:n_c] = occ8_comp
    sample["node_feats"] = np.concatenate([nf44, occ8_full], axis=1).astype(np.float32)

    # Replace slot_target[:, 6:8] with CAD-symmetric 12-grid spacing targets
    slot_tgt = np.asarray(sample["slot_target"], dtype=np.float32).copy()
    slot_tgt[:, 6:8] = V4F.compute_symmetric_slot_spacing_targets(
        sheet.components,
        max_grids=V4F.V4_SLOT_MAX_GRIDS,
    )
    sample["slot_target"] = slot_tgt
    sample["cad"] = cad
    return sample


# ---------------------------------------------------------------------------
# 4. Per-Project Worker: Parse 3-CAD Schematics -> Draft v3.5 & Draft-Judge v4
# ---------------------------------------------------------------------------
def _norm_sheet_key(name: str) -> str:
    s = Path(str(name or "")).name.strip().lower()
    s = re.sub(r"\.(kicad_sch|schdoc|sch|esch|esch2|pdf)$", "", s)
    s = re.sub(r"#\d+$", "", s)
    return re.sub(r"[\s_\-]+", "", s)


def _match_sheet_annotation(sheet_path: str, ann_sheets: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not ann_sheets:
        return None
    if len(ann_sheets) == 1:
        return ann_sheets[0]
    raw_name = str(sheet_path).rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    k_target = _norm_sheet_key(raw_name)
    for sh in ann_sheets:
        if _norm_sheet_key(sh.get("sheet_name", "")) == k_target:
            return sh
    # Partial substring fallback
    for sh in ann_sheets:
        ks = _norm_sheet_key(sh.get("sheet_name", ""))
        if ks and (ks in k_target or k_target in ks):
            return sh
    return None


def _parse_project_sheets(meta: Dict[str, Any]) -> List[Any]:
    """Parse all canonical `SchSheetData` sheets for one KiCad / AD26 / JLC project."""
    import extract_3cad_draft_v3 as E3
    from extract_3cad_draft_v33 import infer_elec_from_name_v33
    from v3_src.sch_parser import parse_kicad_sch_sheet

    E3._infer_elec_from_name = infer_elec_from_name_v33

    cad = str(meta["cad_source"]).lower()
    raw_id = str(meta.get("raw_id") or meta["project_id"])
    sheets: List[Any] = []

    if cad == "kicad":
        sch_dir = Path(str(meta.get("sch_dir") or ""))
        if not sch_dir.is_dir():
            return []
        for sp in sorted(sch_dir.rglob("*.kicad_sch")):
            try:
                sh = parse_kicad_sch_sheet(sp)
                if sh is not None and len(sh.components) >= 5:
                    sheets.append(sh)
            except Exception:
                continue

    elif cad == "ad26":
        src_dir = Path(str(meta.get("source_dir") or ""))
        sch_p = src_dir / "ad26_sch_geometry.json"
        if not sch_p.is_file():
            return []
        try:
            sj = json.loads(sch_p.read_text(encoding="utf-8-sig", errors="replace"))
        except Exception:
            return []
        ir_by_sh, ir_by_ref = E3._load_ad_ir_lookup(src_dir / "ad26_compiled_ir.json")
        for sh_raw in sj.get("sheets") or []:
            sname = Path(str(sh_raw.get("file") or sh_raw.get("name") or "sheet")).name
            try:
                sh = E3.adapt_ad26_sheet(sh_raw, ir_by_sh.get(sname, {}), ir_by_ref, f"ad26://{raw_id}/{sname}")
                if sh is not None and len(sh.components) >= 5:
                    sheets.append(sh)
            except Exception:
                continue

    elif cad == "jlc":
        fmt = str(meta.get("jlc_source_format") or "")
        sfiles = [Path(x) for x in (meta.get("jlc_source_files") or []) if Path(x).is_file()]
        lines: List[str] = []
        eff_fmt = fmt
        if fmt in ("epro2", "epro") and sfiles:
            zf = sfiles[0]
            if zipfile.is_zipfile(zf):
                try:
                    with zipfile.ZipFile(zf) as z:
                        eprus = [n for n in z.namelist() if n.lower().endswith(".epru")]
                        if eprus:
                            lines = z.read(eprus[0]).decode("utf-8", errors="replace").splitlines()
                            eff_fmt = "epro2"
                        elif any(n.lower().endswith(".esch") for n in z.namelist()):
                            lines = E3._epro_zip_to_v3_lines(zf)
                            eff_fmt = "epro"
                except Exception:
                    lines = []
        elif fmt == "eprj3" and sfiles:
            for sp in sfiles:
                try:
                    lines.extend(sp.read_text(encoding="utf-8", errors="replace").splitlines())
                except Exception:
                    pass
            eff_fmt = "eprj3"
        if lines:
            try:
                parsed = E3.parse_jlc_v3_to_sch_sheets(lines, eff_fmt, raw_id)
                sheets = [sh for sh in parsed if sh is not None and len(sh.components) >= 5]
            except Exception:
                sheets = []
    return sheets


def _worker_export_project(job: Dict[str, Any]) -> Dict[str, Any]:
    """Process one annotated permissive project into Draft v3.5 samples + Draft-Judge v4 records + pref nodes."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from v3_src.sch_critic_dataset import (
        NUM_CRITIC_DEFECTS,
        _clone_sheet,
        apply_defect_mode,
        extract_critic_graph,
    )

    pid = job["project_id"]
    cad = job["cad_source"]
    repo = job["repo_norm"]
    split = job["split"]
    eng_fam = job["engine_family"]
    eng_id = ENGINE_NAME_TO_ID.get(eng_fam, 0)
    lic_spdx = job["license_spdx"]
    is_cons_gold = bool(job["is_consensus_gold"])
    neg_per_sheet = int(job["neg_per_sheet"])
    min_draft_grade = float(job["min_draft_grade"])
    ann_sheets = job["ann_sheets"]
    sheet_l2_map = job["sheet_l2_map"]

    sheets = _parse_project_sheets(job["meta"])
    draft_samples: List[Dict[str, Any]] = []
    critic_records: List[Dict[str, Any]] = []
    pref_nodes: List[Dict[str, Any]] = []
    v3_probe_vecs: List[Tuple[str, np.ndarray]] = []
    v4_probe_vecs: List[Tuple[str, np.ndarray]] = []

    for s_idx, sh in enumerate(sheets):
        n_c = len(sh.components)
        if n_c < 5 or n_c > 220:
            continue
        sh_ann = _match_sheet_annotation(str(sh.path), ann_sheets)
        if sh_ann is None:
            continue

        raw_g = float(sh_ann["raw_sch_grade"])
        cal_g = float(sh_ann["cal_sch_grade"])
        sh_name = str(sh_ann.get("sheet_name") or Path(str(sh.path)).name)
        l2_list = sheet_l2_map.get(_norm_sheet_key(sh_name), [])
        primary_l2 = l2_list[0] if l2_list else "general_sheet"

        # 1. Draft v3.5 sample (train gated on calibrated grade; JLC has lower natural EasyEDA mean ~3.09)
        if cad == "jlc":
            draft_gate = 2.95 if split == "train" else 2.80
        else:
            draft_gate = min_draft_grade if split == "train" else 3.0
        if cal_g >= draft_gate and (n_c + len(sh.nets)) <= 420:
            try:
                dsamp = build_draft_v35_sample(sh, split=split, board_id=pid, repo=repo, cad=cad)
                if dsamp is not None:
                    dsamp["annotator_engine"] = eng_fam
                    dsamp["engine_id"] = eng_id
                    dsamp["raw_sch_grade"] = raw_g
                    dsamp["cal_sch_grade"] = cal_g
                    dsamp["codex_sch_grade"] = cal_g  # backward-compat alias for trainers
                    dsamp["codex_sch_gold"] = bool(cal_g >= 3.8)
                    dsamp["license_spdx"] = lic_spdx
                    dsamp["is_consensus_gold"] = is_cons_gold
                    draft_samples.append(dsamp)
            except Exception:
                pass

        # 2. Draft-Judge v4 features + synthetic defect negatives
        try:
            nf_v4, adj_v4 = extract_critic_graph_v4(sh)
            if not (np.isfinite(nf_v4).all() and np.isfinite(adj_v4).all()):
                continue
            n_edges = int((adj_v4[0] > 0).sum() + (adj_v4[1] > 0).sum()) // 2
            if n_edges < 2:
                continue

            # Sample V3 vs V4 mean feature vectors for CAD Probe AUC verification (clean sheets)
            if s_idx < 3 and cal_g >= 3.0:
                nf_v3, _ = extract_critic_graph(sh)
                if np.isfinite(nf_v3).all():
                    v3_probe_vecs.append((cad, nf_v3.mean(axis=0).astype(np.float32)))
                    v4_probe_vecs.append((cad, nf_v4.mean(axis=0).astype(np.float32)))

            graph_id = f"{pid}::{sh_name}::s{s_idx}"
            pref_nodes.append({
                "graph_id": graph_id,
                "project_id": pid,
                "repo": repo,
                "cad": cad,
                "split": split,
                "engine_family": eng_fam,
                "engine_id": eng_id,
                "raw_sch_grade": raw_g,
                "cal_sch_grade": cal_g,
                "l2": primary_l2,
                "l2_set": l2_list,
                "n_comps": int(n_c),
                "is_consensus_gold": is_cons_gold,
                "license_spdx": lic_spdx,
                "graph": {
                    "node_feats": nf_v4,
                    "adj": adj_v4,
                    "defect_targets": np.zeros((n_c, NUM_CRITIC_DEFECTS), dtype=np.float32),
                    "cad": cad,
                    "engine_id": eng_id,
                    "n_comps": int(n_c),
                    "n_wires": int(len(sh.wire_segs)),
                    "n_edges": n_edges,
                },
            })

            # Only build clean-vs-synthetic-defect records from high-quality sheets (JLC natural mean ~3.09 -> 3.15 gate)
            critic_clean_gate = 3.15 if cad == "jlc" else 3.5
            if cal_g >= critic_clean_gate:
                seed = int(hashlib.md5(graph_id.encode("utf-8")).hexdigest()[:8], 16)
                rng = random.Random(seed)
                neg_items: List[Dict[str, Any]] = []
                for k in range(neg_per_sheet):
                    mut = _clone_sheet(sh)
                    dmask = np.zeros((n_c, NUM_CRITIC_DEFECTS), dtype=np.float32)
                    modes = [k] if k < NUM_CRITIC_DEFECTS else rng.sample(range(NUM_CRITIC_DEFECTS), 2)
                    ok = False
                    for m in modes:
                        if apply_defect_mode(mut, m, rng, dmask):
                            ok = True
                    if not ok or float(dmask.sum()) < 0.5:
                        apply_defect_mode(mut, (k + 3) % NUM_CRITIC_DEFECTS, rng, dmask)
                    nf_neg, adj_neg = extract_critic_graph_v4(mut)
                    if not (np.isfinite(nf_neg).all() and np.isfinite(adj_neg).all()):
                        continue
                    neg_items.append({
                        "node_feats": nf_neg,
                        "adj": adj_neg,
                        "defect_targets": dmask,
                        "modes": modes,
                        "cad": cad,
                        "engine_id": eng_id,
                        "n_comps": int(nf_neg.shape[0]),
                        "n_wires": int(len(mut.wire_segs)),
                        "n_edges": int((adj_neg[0] > 0).sum() + (adj_neg[1] > 0).sum()) // 2,
                    })
                if neg_items:
                    critic_records.append({
                        "board_id": pid,
                        "graph_id": graph_id,
                        "repo": repo,
                        "path": str(sh.path),
                        "cad": cad,
                        "split": split,
                        "engine_family": eng_fam,
                        "engine_id": eng_id,
                        "raw_sch_grade": raw_g,
                        "cal_sch_grade": cal_g,
                        "is_consensus_gold": is_cons_gold,
                        "license_spdx": lic_spdx,
                        "repeat": 1,
                        "clean": {
                            "node_feats": nf_v4,
                            "adj": adj_v4,
                            "defect_targets": np.zeros((n_c, NUM_CRITIC_DEFECTS), dtype=np.float32),
                            "cad": cad,
                            "engine_id": eng_id,
                            "n_comps": int(n_c),
                            "n_wires": int(len(sh.wire_segs)),
                            "n_edges": n_edges,
                        },
                        "negatives": neg_items,
                    })
        except Exception:
            continue

    return {
        "project_id": pid,
        "cad": cad,
        "sheets_parsed": len(sheets),
        "draft_samples": draft_samples,
        "critic_records": critic_records,
        "pref_nodes": pref_nodes,
        "v3_probe_vecs": v3_probe_vecs,
        "v4_probe_vecs": v4_probe_vecs,
    }


# ---------------------------------------------------------------------------
# 5. Strictly Within-Engine Preference Pair Builder (SD-Equated z-scores!)
# ---------------------------------------------------------------------------
def build_within_engine_sch_prefs(
    pref_nodes: List[Dict[str, Any]],
    max_strict_per_winner: int = 8,
    max_ties_per_node: int = 3,
    seed: int = 20261226,
) -> Dict[str, Any]:
    """Build strictly WITHIN-ENGINE (`engine_w == engine_l`) strict & tie schematic preference pairs.

    Zero cross-engine confounding, zero train/val/test repo overlap, and standardized `z_sch`
    aligned with V4 `BandRank`, `MMPO (gamma=0.90)`, `BTT (|dz|<=0.35)`, and within-engine `PoP`!
    """
    all_cal = [float(n["cal_sch_grade"]) for n in pref_nodes]
    mean_g = sum(all_cal) / max(1, len(all_cal))
    var_g = sum((x - mean_g) ** 2 for x in all_cal) / max(1, len(all_cal) - 1)
    sd_g = max(0.20, math.sqrt(var_g))

    graphs_dict: Dict[str, Dict[str, Any]] = {}
    by_split: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for node in pref_nodes:
        z = (float(node["cal_sch_grade"]) - mean_g) / sd_g
        node["z_sch_grade"] = round(z, 4)
        g = dict(node["graph"])
        g["cal_sch_grade"] = float(node["cal_sch_grade"])
        g["z_sch_grade"] = float(node["z_sch_grade"])
        g["engine_id"] = int(node["engine_id"])
        g["engine_family"] = str(node["engine_family"])
        g["is_consensus_gold"] = bool(node["is_consensus_gold"])
        graphs_dict[node["graph_id"]] = g
        by_split[node["split"]].append(node)

    rng = random.Random(seed)
    pairs_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    stats: Dict[str, Any] = collections.Counter()

    for sp in ("train", "val", "test"):
        nodes = by_split.get(sp, [])
        # Partition strictly by annotator engine_family so pairs NEVER cross annotator rubrics!
        by_eng: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for n in nodes:
            by_eng[n["engine_family"]].append(n)

        sp_pairs: List[Dict[str, Any]] = []
        for fam, enodes in sorted(by_eng.items()):
            rng.shuffle(enodes)
            for w in enodes:
                # Candidate pool: different repo, compatible component count (within 2.5x)
                strict_within_cad: List[Dict[str, Any]] = []
                strict_cross_cad: List[Dict[str, Any]] = []
                tie_cands: List[Dict[str, Any]] = []
                for l in enodes:
                    if l["repo"] == w["repo"]:
                        continue
                    ratio = max(w["n_comps"], l["n_comps"]) / max(1, min(w["n_comps"], l["n_comps"]))
                    if ratio > 2.5:
                        continue
                    dz = float(w["z_sch_grade"] - l["z_sch_grade"])
                    dg = float(w["cal_sch_grade"] - l["cal_sch_grade"])
                    same_l2 = bool(w["l2"] != "general_sheet" and w["l2"] == l["l2"])
                    if dz >= 0.45 and dg >= 0.25:
                        if w["cad"] == l["cad"]:
                            strict_within_cad.append((l, dz, dg, same_l2))
                        else:
                            strict_cross_cad.append((l, dz, dg, same_l2))
                    elif abs(dz) <= 0.30 and abs(dg) <= 0.20 and w["graph_id"] < l["graph_id"]:
                        tie_cands.append((l, dz, dg, same_l2))

                # Prioritize same-L2 pairs + balanced within-CAD & cross-CAD coverage
                def _pick(pool: List[Tuple[Any, float, float, bool]], k: int) -> List[Tuple[Any, float, float, bool]]:
                    if not pool:
                        return []
                    same = [x for x in pool if x[3]]
                    diff = [x for x in pool if not x[3]]
                    rng.shuffle(same)
                    rng.shuffle(diff)
                    return (same + diff)[:k]

                half = max(1, max_strict_per_winner // 2)
                chosen_strict = _pick(strict_within_cad, half) + _pick(strict_cross_cad, max_strict_per_winner - half)
                for l, dz, dg, same_l2 in chosen_strict:
                    ptype = "within_cad_strict" if w["cad"] == l["cad"] else "cross_cad_strict"
                    wt = 1.4 if same_l2 else 1.0
                    if w["is_consensus_gold"] and l["is_consensus_gold"]:
                        wt *= 1.3
                    sp_pairs.append({
                        "split": sp,
                        "pair_type": ptype,
                        "is_tie": False,
                        "same_l2": same_l2,
                        "l2": w["l2"] if same_l2 else "global",
                        "engine_family": fam,
                        "engine_id": ENGINE_NAME_TO_ID[fam],
                        "winner_id": w["graph_id"],
                        "loser_id": l["graph_id"],
                        "winner_key": w["graph_id"],
                        "loser_key": l["graph_id"],
                        "winner_repo": w["repo"],
                        "loser_repo": l["repo"],
                        "cad_w": w["cad"],
                        "cad_l": l["cad"],
                        "g_w": float(w["cal_sch_grade"]),
                        "g_l": float(l["cal_sch_grade"]),
                        "z_w": float(w["z_sch_grade"]),
                        "z_l": float(l["z_sch_grade"]),
                        "margin": round(dg, 4),
                        "margin_z": round(dz, 4),
                        "n_w": int(w["n_comps"]),
                        "n_l": int(l["n_comps"]),
                        "weight": round(wt, 4),
                    })
                    stats[f"{sp}:{ptype}"] += 1

                for l, dz, dg, same_l2 in _pick(tie_cands, max_ties_per_node):
                    ptype = "within_cad_tie" if w["cad"] == l["cad"] else "cross_cad_tie"
                    sp_pairs.append({
                        "split": sp,
                        "pair_type": ptype,
                        "is_tie": True,
                        "same_l2": same_l2,
                        "l2": w["l2"] if same_l2 else "global",
                        "engine_family": fam,
                        "engine_id": ENGINE_NAME_TO_ID[fam],
                        "winner_id": w["graph_id"],
                        "loser_id": l["graph_id"],
                        "winner_key": w["graph_id"],
                        "loser_key": l["graph_id"],
                        "winner_repo": w["repo"],
                        "loser_repo": l["repo"],
                        "cad_w": w["cad"],
                        "cad_l": l["cad"],
                        "g_w": float(w["cal_sch_grade"]),
                        "g_l": float(l["cal_sch_grade"]),
                        "z_w": float(w["z_sch_grade"]),
                        "z_l": float(l["z_sch_grade"]),
                        "margin": round(abs(dg), 4),
                        "margin_z": round(abs(dz), 4),
                        "n_w": int(w["n_comps"]),
                        "n_l": int(l["n_comps"]),
                        "weight": 1.0,
                    })
                    stats[f"{sp}:{ptype}"] += 1

        pairs_by_split[sp] = sp_pairs

    return {
        "version": "v4_within_engine_sdequated",
        "sch_grade_mean": round(mean_g, 4),
        "sch_grade_sd": round(sd_g, 4),
        "graphs": graphs_dict,
        "train": pairs_by_split["train"],
        "val": pairs_by_split["val"],
        "test": pairs_by_split["test"],
        "stats": dict(stats),
    }


# ---------------------------------------------------------------------------
# 6. Empirical 36-Dim Linear CAD Probe AUC Check (V3 Raw vs V4 Train-Serve)
# ---------------------------------------------------------------------------
def _compute_linear_cad_probe_auc(vecs: List[Tuple[str, np.ndarray]]) -> Optional[float]:
    if len(vecs) < 24:
        return None
    cad_to_i = {"kicad": 0, "ad26": 1, "jlc": 2}
    xs = np.stack([v for _, v in vecs], axis=0).astype(np.float64)
    ys = np.array([cad_to_i.get(c, -1) for c, _ in vecs], dtype=np.int64)
    valid = ys >= 0
    xs, ys = xs[valid], ys[valid]
    if len(set(ys.tolist())) < 2:
        return None
    # Deterministic 5-fold stratified Ridge linear probe macro-ROC-AUC (zero sklearn dependency!)
    mu = xs.mean(axis=0, keepdims=True)
    sd = np.maximum(xs.std(axis=0, keepdims=True), 1e-6)
    xn = (xs - mu) / sd
    n = len(ys)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    aucs: List[float] = []
    for c_idx in sorted(set(ys.tolist())):
        y_bin = (ys == c_idx).astype(np.float64)
        preds = np.zeros(n, dtype=np.float64)
        for f in range(5):
            va_idx = perm[f::5]
            tr_mask = np.ones(n, dtype=bool)
            tr_mask[va_idx] = False
            x_tr, y_tr = xn[tr_mask], y_bin[tr_mask]
            x_va = xn[va_idx]
            x_tr_b = np.concatenate([x_tr, np.ones((len(x_tr), 1))], axis=1)
            x_va_b = np.concatenate([x_va, np.ones((len(x_va), 1))], axis=1)
            reg = 10.0 * np.eye(x_tr_b.shape[1])
            reg[-1, -1] = 0.0
            w = np.linalg.solve(x_tr_b.T @ x_tr_b + reg, x_tr_b.T @ y_tr)
            preds[va_idx] = x_va_b @ w
        # Mann-Whitney U exact ROC-AUC
        pos = preds[y_bin > 0.5]
        neg = preds[y_bin < 0.5]
        if len(pos) > 0 and len(neg) > 0:
            diff = pos[:, None] - neg[None, :]
            auc = float((diff > 0).mean() + 0.5 * (diff == 0).mean())
            aucs.append(auc)
    return round(sum(aucs) / len(aucs), 4) if aucs else None


# ---------------------------------------------------------------------------
# 7. THIRD_PARTY_NOTICES.md Generator for Apache-2.0 Release Zone
# ---------------------------------------------------------------------------
def write_third_party_notices(valid_records: List[Dict[str, Any]], out_path: Path) -> None:
    by_repo: Dict[str, Dict[str, Any]] = {}
    lic_counts: collections.Counter = collections.Counter()
    cad_counts: collections.Counter = collections.Counter()
    for rec in valid_records:
        repo = rec["repo_norm"]
        spdx = rec["license_spdx"]
        cad = rec["cad_source"]
        lic_counts[spdx] += 1
        cad_counts[cad] += 1
        if repo not in by_repo:
            by_repo[repo] = {"repo": repo, "cad": cad, "spdx": spdx, "boards": 0}
        by_repo[repo]["boards"] += 1

    lines = [
        "# Third-Party Open-Hardware Attribution Notices (OXME Apache-2.0 Permissive Release)",
        "",
        f"- **Generated At**: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Permissive-Only Verified**: `true` (`0` copyleft / ShareAlike / NC boards included)",
        f"- **Total Verified Permissive Projects**: `{len(valid_records)}` across `{len(by_repo)}` unique repositories",
        f"- **CAD Breakdown**: `{dict(sorted(cad_counts.items()))}`",
        f"- **SPDX License Breakdown**: `{dict(sorted(lic_counts.items()))}`",
        "",
        "The model weights, RAG libraries, and deterministic seed modules in `apache2/`",
        "were trained and distilled exclusively from the permissive open-source hardware designs listed below",
        "(MIT, Apache-2.0, BSD-2/3-Clause, CC0-1.0, Unlicense, ISC, CERN-OHL-P-2.0, CC-BY-4.0, CC-BY-3.0).",
        "",
        "| Repository | CAD | SPDX License | Boards |",
        "| :--- | :---: | :--- | ---: |",
    ]
    for r in sorted(by_repo.values(), key=lambda x: (x["cad"], x["repo"])):
        lines.append(f"| `{r['repo']}` | {r['cad']} | `{r['spdx']}` | {r['boards']} |")
    lines.append("")
    _atomic_write_text(out_path, "\n".join(lines))


# ---------------------------------------------------------------------------
# 8. Main Orchestrator
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Export calibrated dual-license V5/V4 training packs for Draft, Draft-Judge, Sense, and Micro-Judge.")
    ap.add_argument("--zone", choices=["apache2", "gpl3"], default="apache2", help="License zone (apache2=pure permissive, gpl3=permissive+GPL3-compat)")
    ap.add_argument("--out-dir", type=str, default="", help="Override output dir (defaults to training_packs for apache2, training_packs_gpl3 for gpl3)")
    ap.add_argument("--workers", type=int, default=max(2, min(8, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--neg-per-sheet", type=int, default=6)
    ap.add_argument("--min-draft-grade", type=float, default=3.3)
    ap.add_argument("--limit", type=int, default=0, help="Optional 3-CAD balanced project cap for fast smoke tests")
    ap.add_argument("--write-notices", action="store_true", help="Update apache2/THIRD_PARTY_NOTICES.md (apache2 zone only)")
    ap.add_argument("--include-copyleft", action="store_true", help="Legacy alias for --zone gpl3")
    args = ap.parse_args()

    t0 = time.time()
    zone = "gpl3" if args.include_copyleft else args.zone
    permissive_only = (zone == "apache2")
    allowed_spdx = PERM_SPDX_TP if permissive_only else (PERM_SPDX_TP | GPL3_COMPAT_EXTRA_SPDX_TP)
    default_out = (P.V4_EXPORTS_DIR / "training_packs") if permissive_only else (P.V4_EXPORTS_DIR / "training_packs_gpl3")
    out_root = Path(args.out_dir) if args.out_dir else default_out
    for sub in ("draft_v35", "draft_judge_v4", "sense_v3_gold", "micro_judge_v4"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    lic_p = P.V4_CORPUS_DIR / "license_audit_v4.json"
    lic_map = json.loads(lic_p.read_text(encoding="utf-8")).get("projects", {})
    prescreen_map: Dict[str, Dict[str, Any]] = {}
    for line in (P.V4_CORPUS_DIR / "prescreen_manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            prescreen_map[r["project_id"]] = r

    locked_splits = load_locked_repo_splits()
    print(f"[INIT zone={zone}] Locked legacy repos: val={len(locked_splits['val'])}, test={len(locked_splits['test'])}", flush=True)

    # Scan & validate zone-compliant annotations
    ann_dirs: List[Path] = [P.V4_ANNOTATIONS_DIR]
    if zone == "gpl3":
        gpl_dir = P.V4_CORPUS_DIR / "annotations_gpl3_compat"
        if gpl_dir.is_dir():
            ann_dirs.append(gpl_dir)

    valid_records: List[Dict[str, Any]] = []
    seen_pids: Set[str] = set()
    skipped = collections.Counter()
    for ann_dir in ann_dirs:
        for ann_p in sorted(ann_dir.glob("*.json")):
            pid = ann_p.stem
            if pid in seen_pids:
                continue
            linfo = lic_map.get(pid)
            spdx = str((linfo or {}).get("license_spdx") or "").strip()
            if permissive_only:
                if not (linfo and linfo.get("is_permissive") is True and spdx in PERM_SPDX_TP):
                    skipped["non_permissive"] += 1
                    continue
            else:
                if not (linfo and spdx in allowed_spdx):
                    skipped["incompatible_for_gpl3"] += 1
                    continue
            meta = prescreen_map.get(pid)
            if meta is None:
                skipped["missing_prescreen"] += 1
                continue
            try:
                ann = json.loads(ann_p.read_text(encoding="utf-8"))
            except Exception:
                skipped["bad_json"] += 1
                continue
            if ann.get("schema_version") != S4.SCHEMA_VERSION:
                skipped["wrong_schema"] += 1
                continue
            cad = str(meta.get("cad_source") or ann.get("cad_source") or "").lower()
            repo_norm = _norm_repo(linfo.get("repo") if linfo else (meta.get("repo") or pid))
            eng_fam = _engine_family(ann.get("annotator_engine", ""))
            seen_pids.add(pid)
            valid_records.append({
                "project_id": pid,
                "cad_source": cad,
                "repo_norm": repo_norm,
                "engine_family": eng_fam,
                "license_spdx": spdx or "UNKNOWN",
                "meta": meta,
                "ann": ann,
            })

    if args.limit > 0:
        # Take 3-CAD balanced subset for smoke tests
        by_c: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in valid_records:
            by_c[r["cad_source"]].append(r)
        picked: List[Dict[str, Any]] = []
        per_c = max(1, args.limit // 3)
        for c in ("kicad", "ad26", "jlc"):
            picked.extend(by_c[c][:per_c])
        valid_records = picked[: args.limit]

    print(
        f"[CORPUS] Valid projects={len(valid_records)} (permissive_only={permissive_only}) "
        f"cads={dict(collections.Counter(r['cad_source'] for r in valid_records))} "
        f"engines={dict(collections.Counter(r['engine_family'] for r in valid_records))} skipped={dict(skipped)}",
        flush=True,
    )

    # Fit multi-engine calibrator & assign strictly repo-disjoint splits
    calib_p = P.V4_EXPORTS_DIR / "cross_audit_calibration.json"
    cal_table, consensus_pids = build_engine_calibrator(valid_records, calib_p)
    repo_split_map = assign_all_repo_splits(valid_records, locked_splits)

    split_repos: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
    for rec in valid_records:
        sp = repo_split_map[rec["repo_norm"]]
        rec["split"] = sp
        rec["is_consensus_gold"] = rec["project_id"] in consensus_pids
        split_repos[sp].add(rec["repo_norm"])

    # Hard zero-repo-leakage assertion!
    assert len(split_repos["train"] & split_repos["val"]) == 0, "Repo leak train <-> val!"
    assert len(split_repos["train"] & split_repos["test"]) == 0, "Repo leak train <-> test!"
    assert len(split_repos["val"] & split_repos["test"]) == 0, "Repo leak val <-> test!"
    assert len(split_repos["train"] & locked_splits["test"]) == 0, "Repo leak train <-> locked legacy test!"
    assert len(split_repos["train"] & locked_splits["val"]) == 0, "Repo leak train <-> locked legacy val!"

    # Build Sense v3 gold overrides + Micro-Judge v4 board prefs immediately (fast in-memory)
    sense_gold_rows: List[Dict[str, Any]] = []
    pcb_board_rows: List[Dict[str, Any]] = []
    jobs: List[Dict[str, Any]] = []

    for rec in valid_records:
        pid = rec["project_id"]
        fam = rec["engine_family"]
        ann = rec["ann"]
        raw_pcb = float(ann["pcb_board_audit"]["pcb_grade"])
        cal_pcb = apply_equating(raw_pcb, fam, "pcb_grade", cal_table)
        sub_l2s = []
        sheet_l2_map: Dict[str, List[str]] = collections.defaultdict(list)

        for sc in ann.get("anchor_subcircuits") or []:
            l2 = str(sc.get("topology_l2", "")).strip()
            pgix = str(sc.get("pgix_family", "")).strip()
            raw_sg = float(sc.get("scheme_engineering_grade", 3.5))
            cal_sg = apply_equating(raw_sg, fam, "scheme_grade", cal_table)
            sname = str(sc.get("sheet_name") or "")
            if l2:
                sub_l2s.append(l2)
                if sname:
                    sheet_l2_map[_norm_sheet_key(sname)].append(l2)
            sense_gold_rows.append({
                "project_id": pid,
                "raw_id": str(rec["meta"].get("raw_id") or pid),
                "cad_source": rec["cad_source"],
                "repo": rec["repo_norm"],
                "split": rec["split"],
                "engine_family": fam,
                "license_spdx": rec["license_spdx"],
                "anchor_ic_ref": str(sc.get("anchor_ic_ref", "")),
                "ic_part_number": str(sc.get("ic_part_number", "")),
                "topology_l2": l2,
                "fine_topology": str(sc.get("fine_topology", "")),
                "pgix_family": pgix,
                "raw_scheme_grade": raw_sg,
                "cal_scheme_grade": round(cal_sg, 3),
                "key_passive_refs": list(sc.get("key_passive_refs") or []),
            })

        pcb_board_rows.append({
            "project_id": pid,
            "raw_id": str(rec["meta"].get("raw_id") or pid),
            "cad_source": rec["cad_source"],
            "repo": rec["repo_norm"],
            "split": rec["split"],
            "engine_family": fam,
            "engine_id": ENGINE_NAME_TO_ID[fam],
            "license_spdx": rec["license_spdx"],
            "comp_count": int(rec["meta"].get("comp_count") or 0),
            "active_ic_count": int(rec["meta"].get("active_ic_count") or 0),
            "raw_pcb_grade": raw_pcb,
            "cal_pcb_grade": round(cal_pcb, 3),
            "pcb_rubric": ann["pcb_board_audit"].get("pcb_rubric") or {},
            "pcb_defects": list(ann["pcb_board_audit"].get("pcb_defects") or []),
            "l2_list": sorted(set(sub_l2s)),
            "is_consensus_gold": rec["is_consensus_gold"],
        })

        ann_sheets_cal = []
        for sh in ann.get("schematic_sheets") or []:
            rg = float(sh["sch_grade"])
            cg = apply_equating(rg, fam, "sch_grade", cal_table)
            ann_sheets_cal.append({
                "sheet_name": str(sh.get("sheet_name") or ""),
                "raw_sch_grade": rg,
                "cal_sch_grade": round(cg, 3),
                "sch_defects": list(sh.get("sch_defects") or []),
            })

        jobs.append({
            "project_id": pid,
            "cad_source": rec["cad_source"],
            "repo_norm": rec["repo_norm"],
            "split": rec["split"],
            "engine_family": fam,
            "license_spdx": rec["license_spdx"],
            "is_consensus_gold": rec["is_consensus_gold"],
            "neg_per_sheet": int(args.neg_per_sheet),
            "min_draft_grade": float(args.min_draft_grade),
            "ann_sheets": ann_sheets_cal,
            "sheet_l2_map": dict(sheet_l2_map),
            "meta": rec["meta"],
        })

    # Standardize z_pcb & build within-engine PCB preference pairs
    pcb_vals = [r["cal_pcb_grade"] for r in pcb_board_rows]
    pcb_mu = sum(pcb_vals) / max(1, len(pcb_vals))
    pcb_sd = max(0.20, math.sqrt(sum((x - pcb_mu) ** 2 for x in pcb_vals) / max(1, len(pcb_vals) - 1)))
    for r in pcb_board_rows:
        r["z_pcb_grade"] = round((r["cal_pcb_grade"] - pcb_mu) / pcb_sd, 4)

    pcb_pairs: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    rng_pcb = random.Random(20261226)
    for sp in ("train", "val", "test"):
        by_e: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in pcb_board_rows:
            if r["split"] == sp:
                by_e[r["engine_family"]].append(r)
        for fam, rows in sorted(by_e.items()):
            rng_pcb.shuffle(rows)
            for w in rows:
                cands = []
                for l in rows:
                    if l["repo"] == w["repo"]:
                        continue
                    dz = w["z_pcb_grade"] - l["z_pcb_grade"]
                    if dz >= 0.45:
                        shared_l2 = sorted(set(w["l2_list"]) & set(l["l2_list"]))
                        cands.append((l, dz, len(shared_l2) > 0, shared_l2[:2]))
                cands.sort(key=lambda x: (not x[2], -x[1]))
                for l, dz, same_l2, sl2 in cands[:6]:
                    pcb_pairs[sp].append({
                        "split": sp,
                        "engine_family": fam,
                        "engine_id": ENGINE_NAME_TO_ID[fam],
                        "winner_pid": w["project_id"],
                        "loser_pid": l["project_id"],
                        "cad_w": w["cad_source"],
                        "cad_l": l["cad_source"],
                        "g_w": w["cal_pcb_grade"],
                        "g_l": l["cal_pcb_grade"],
                        "z_w": w["z_pcb_grade"],
                        "z_l": l["z_pcb_grade"],
                        "margin_z": round(dz, 4),
                        "same_l2": same_l2,
                        "shared_l2": sl2,
                    })

    # Parallel 3-CAD schematic feature extraction for Draft v3.5 + Draft-Judge v4
    print(f"[EXTRACT] Running {len(jobs)} projects on {args.workers} CPU workers...", flush=True)
    draft_buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    critic_by_split: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    all_pref_nodes: List[Dict[str, Any]] = []
    v3_probe_vecs: List[Tuple[str, np.ndarray]] = []
    v4_probe_vecs: List[Tuple[str, np.ndarray]] = []
    sheets_parsed_tot = 0

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(_worker_export_project, j) for j in jobs]
        done_n = 0
        for fut in as_completed(futs):
            done_n += 1
            res = fut.result()
            sheets_parsed_tot += res["sheets_parsed"]
            for s in res["draft_samples"]:
                draft_buckets[(s["cad"], s["split"])].append(s)
            for cr in res["critic_records"]:
                critic_by_split[cr["split"]].append(cr)
            all_pref_nodes.extend(res["pref_nodes"])
            v3_probe_vecs.extend(res["v3_probe_vecs"])
            v4_probe_vecs.extend(res["v4_probe_vecs"])
            if done_n % 100 == 0 or done_n == len(jobs):
                print(
                    f"  [PROGRESS] {done_n}/{len(jobs)} projects | sheets={sheets_parsed_tot} "
                    f"draft={sum(len(v) for v in draft_buckets.values())} "
                    f"critic={sum(len(v) for v in critic_by_split.values())} prefs_nodes={len(all_pref_nodes)}",
                    flush=True,
                )

    # Save Draft v3.5 packs
    draft_counts: Dict[str, int] = {}
    for cad in ("kicad", "ad26", "jlc"):
        for sp in ("train", "val", "test"):
            rows = draft_buckets.get((cad, sp), [])
            p_out = out_root / "draft_v35" / f"v4_draft_{cad}_{sp}.pkl"
            _atomic_write_bytes(p_out, pickle.dumps(rows, protocol=pickle.HIGHEST_PROTOCOL))
            draft_counts[f"{cad}_{sp}"] = len(rows)

    # Save Draft-Judge v4 packs + within-engine prefs + empirical V3 vs V4 CAD Probe AUC check!
    critic_counts: Dict[str, int] = {}
    for sp in ("train", "val", "test"):
        rows = critic_by_split.get(sp, [])
        p_out = out_root / "draft_judge_v4" / f"v4_critic_3cad_{sp}.pkl"
        _atomic_write_bytes(p_out, pickle.dumps(rows, protocol=pickle.HIGHEST_PROTOCOL))
        critic_counts[sp] = len(rows)

    prefs_pack = build_within_engine_sch_prefs(all_pref_nodes)
    _atomic_write_bytes(
        out_root / "draft_judge_v4" / "v4_critic_prefs.pkl",
        pickle.dumps(prefs_pack, protocol=pickle.HIGHEST_PROTOCOL),
    )

    auc_v3 = _compute_linear_cad_probe_auc(v3_probe_vecs)
    auc_v4 = _compute_linear_cad_probe_auc(v4_probe_vecs)

    # Save Sense v3 gold overrides & Micro-Judge v4 PCB prefs
    _atomic_write_text(
        out_root / "sense_v3_gold" / "v4_sense_gold_overrides.json",
        json.dumps(
            {
                "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "permissive_only_verified": permissive_only,
                "zero_repo_leakage_verified": True,
                "total_gold_subcircuits": len(sense_gold_rows),
                "pgix_family_counts": dict(collections.Counter(r["pgix_family"] for r in sense_gold_rows)),
                "l2_counts": dict(collections.Counter(r["topology_l2"] for r in sense_gold_rows)),
                "subcircuits": sense_gold_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
    )
    _atomic_write_text(
        out_root / "micro_judge_v4" / "v4_pcb_board_prefs.json",
        json.dumps(
            {
                "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "permissive_only_verified": permissive_only,
                "zero_repo_leakage_verified": True,
                "pcb_grade_mean": round(pcb_mu, 4),
                "pcb_grade_sd": round(pcb_sd, 4),
                "total_boards": len(pcb_board_rows),
                "pair_counts": {sp: len(v) for sp, v in pcb_pairs.items()},
                "boards": pcb_board_rows,
                "pairs": pcb_pairs,
            },
            indent=2,
            ensure_ascii=False,
        ),
    )

    # Master manifest
    manifest = {
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "permissive_only_verified": permissive_only,
        "zero_repo_leakage_verified": True,
        "projects_exported": len(valid_records),
        "unique_repos_by_split": {k: len(v) for k, v in split_repos.items()},
        "cad_project_counts": dict(collections.Counter(r["cad_source"] for r in valid_records)),
        "engine_project_counts": dict(collections.Counter(r["engine_family"] for r in valid_records)),
        "license_spdx_counts": dict(collections.Counter(r["license_spdx"] for r in valid_records)),
        "calibrator": cal_table,
        "draft_v35": {
            "node_feat_dim": 52,
            "slot_max_grids": V4F.V4_SLOT_MAX_GRIDS,
            "min_train_cal_sch_grade": args.min_draft_grade,
            "counts": draft_counts,
            "total_sheets": sum(draft_counts.values()),
        },
        "draft_judge_v4": {
            "node_feat_dim": 36,
            "train_serve_aligned_v4": True,
            "empirical_input_cad_probe_auc_v3_raw": auc_v3,
            "empirical_input_cad_probe_auc_v4_clean": auc_v4,
            "cad_probe_auc_delta": round(auc_v4 - auc_v3, 4) if (auc_v3 is not None and auc_v4 is not None) else None,
            "critic_defect_counts": critic_counts,
            "pref_graph_count": len(prefs_pack["graphs"]),
            "pref_pair_counts": {sp: len(prefs_pack[sp]) for sp in ("train", "val", "test")},
            "pref_stats": prefs_pack["stats"],
            "sch_grade_mean": prefs_pack["sch_grade_mean"],
            "sch_grade_sd": prefs_pack["sch_grade_sd"],
        },
        "sense_v3_gold": {
            "total_gold_subcircuits": len(sense_gold_rows),
        },
        "micro_judge_v4": {
            "total_boards": len(pcb_board_rows),
            "pair_counts": {sp: len(v) for sp, v in pcb_pairs.items()},
        },
    }
    _atomic_write_text(out_root / "v4_training_packs_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))

    if args.write_notices and permissive_only and args.limit == 0:
        notices_p = P.RELEASE_APACHE2_DIR / "THIRD_PARTY_NOTICES.md"
        write_third_party_notices(valid_records, notices_p)
        print(f"[NOTICES] Updated {notices_p}", flush=True)

    print("\n=== V4 TRAINING PACK EXPORT COMPLETE ===", flush=True)
    print(json.dumps({k: v for k, v in manifest.items() if k != "calibrator"}, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
