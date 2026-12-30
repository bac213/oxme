# -*- coding: utf-8 -*-
r"""Build 3-CAD Structural Defect Dataset & Debiased Preference/Tie Pairs for Draft-Judge v3.3.

Outputs strictly under `--out-dir` (default:
`E:\rwkk\tools\pcb-foundation\expansion\ad_scale\next5_upgrade\draft_judge\data`):
  1. `critic_3cad_train.pkl`, `critic_3cad_val.pkl`, `critic_3cad_test.pkl`
     - KiCad `critic_{train,val,test}.pkl` (1x, locked splits)
     - AD26 Native V2 5-Gate sheets (1x, repo-disjoint `ad_val` matching `draft_v32`)
     - JLC Native Pro sheets (`jlc_upsample=2` locked default, repo-disjoint `jlc_val` matching `draft_v32`)
     - Full 6-mode synthetic defect generation on ALL 3 CADs via `v3_src.sch_critic_dataset`.
  2. `critic_prefs_3cad_v5.pkl`
     - Deduplicated graph store `graphs[graph_key]` (36-dim `node_feats`, 5-rel `adj`, `n_comps`, `n_wires`, `n_edges`, `cad`, `repo`, `board_id`, `sheet_name`)
     - Within-CAD same-L2 strict pairs (`Δg > 0.20`, different repos, stratified <= 10/winner)
     - Within-CAD same-L2 explicit BTT tie pairs (`|Δg| <= 0.20`, different repos, up to 25% of strict count per CAD/L2)
     - Anchor-debiased cross-CAD same-L2 pairs (identical L2, `|log N_1 - log N_2| <= 0.25`, `|Δg| >= 0.50`, exact 50/50 direction-balanced per CAD pair)
     - Degree-balanced importance weights `w_ij = 1 / sqrt(d_i * d_j)` normalized to mean 1.0
     - Strictly pure-split pairs (0 train/val/test repo overlap AND 0 cross-CAD repo overlap).
  3. `dataset_stats_v5.json`
     - Complete audit stats (`cad_counts`, `pair_type_counts`, `ad26_pair_count`, `repo_overlap == 0`, etc.).

Safety:
  - Strictly CPU-only (`CUDA_VISIBLE_DEVICES=-1`).
  - Re-runnable after Wave B adds more AD26 rows to `paired_submodule_rag_v3.jsonl` and `exports/`.
  - Never modifies `packages/`, `release/`, `tools/pcb-sch-lab/`, or `next4_colab/`.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import pickle
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

# Import canonical frozen V3 & 3-CAD adapters
_OXME_ROOT = Path(__file__).resolve().parents[2]
if str(_OXME_ROOT) not in sys.path:
    sys.path.insert(0, str(_OXME_ROOT))
import paths as P  # noqa: E402

if str(P.CORE_DRAFT_DIR) not in sys.path:
    sys.path.insert(0, str(P.CORE_DRAFT_DIR))
if str(P.CORE_DRAFT_SCH_LIB) not in sys.path:
    sys.path.insert(0, str(P.CORE_DRAFT_SCH_LIB))

import extract_3cad_draft_v3 as E3  # noqa: E402
from src.sch_aesthetic_filter import evaluate_sheet_aesthetics  # noqa: E402
from v3_src.sch_critic_dataset import (  # noqa: E402
    _clone_sheet,
    apply_defect_mode,
    extract_critic_graph,
)
from v3_src.sch_parser import SchSheetData, parse_kicad_sch_sheet  # noqa: E402
from v3_src.sch_schema import CRITIC_NODE_FEAT_DIM, CRITIC_NUM_RELATIONS, NUM_CRITIC_DEFECTS  # noqa: E402

RAW_SCH_ROOT = P.DS_RAW_CAD_DIR / "kicad_raw_v2" / "sch"
SPLITS_V2_PATH = P.DS_SENSE_DIR / "splits_v2.json"
CURATED_SHEETS_PATH = P.DS_DRAFT_DIR / "curated_sheets.json"
KICAD_CRITIC_PROC_DIR = P.DS_DRAFT_JUDGE_DIR / "kicad_base"
RAG_V3_DEFAULT = P.DS_RAG_V3_OUT_DIR / "paired_submodule_rag_v3.jsonl"
DEFAULT_OUT_DIR = P.DS_DRAFT_JUDGE_DIR

SEED = 261221
CAD_NAMES = ("kicad", "ad26", "jlc")


def _norm_repo(repo: Any) -> str:
    return str(repo or "").strip().lower().rstrip("/").removesuffix(".git")


def _hash_val_bucket(repo: str, val_pct: int = 15) -> str:
    h = int(hashlib.sha1(repo.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "val" if h < val_pct else "train"


def _fast_count_kicad_wires(path_str: str) -> int:
    p = Path(path_str)
    if not p.is_file():
        return 0
    try:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        return int(txt.count("(wire"))
    except Exception:
        return 0


def _adj_elec_edges(adj: np.ndarray) -> int:
    # Channels 0 (direct_wire) and 1 (net_label) are symmetric electrical edges
    return int(np.count_nonzero((adj[0] > 0.0) | (adj[1] > 0.0)) // 2)


def _graph_is_valid(nf: np.ndarray, adj: np.ndarray) -> bool:
    if nf.ndim != 2 or nf.shape[1] != CRITIC_NODE_FEAT_DIM or nf.shape[0] < 3:
        return False
    if adj.ndim != 3 or adj.shape != (CRITIC_NUM_RELATIONS, nf.shape[0], nf.shape[0]):
        return False
    return bool(np.isfinite(nf).all() and np.isfinite(adj).all())


def synthesize_canonical_text_bboxes(sheet: SchSheetData) -> None:
    """[P0-DJ1] Deterministically synthesize KiCad-equivalent ref/val text bboxes on AD26/JLC sheets.

    Populates `c.ref_text_bbox` and `c.val_text_bbox` anchored to `c.body_bbox` whenever None
    (orientation-aware for vertical 2-pin passives so text does not sit directly on top/bottom
    vertical pin wires), and offsets power-symbol text bboxes along `(dir_dx, dir_dy)` when
    centered directly on the pin tip. Must run BEFORE `extract_critic_graph()` and `apply_defect_mode()`.
    """
    h = 1.6
    for c in sheet.components:
        bx0, by0, bx1, by1 = c.body_bbox
        cx = 0.5 * (bx0 + bx1)
        cy = 0.5 * (by0 + by1)
        is_2pin_vert = (
            len(c.pins) == 2
            and abs(c.pins[1].y_mm - c.pins[0].y_mm) > abs(c.pins[1].x_mm - c.pins[0].x_mm)
        )
        if c.ref_text_bbox is None:
            txt = str(c.ref or "U1").strip() or "U1"
            w = max(2.5, len(txt) * 0.92)
            if is_2pin_vert:
                x0 = bx1 + 0.6
                yc = cy - 0.9
                c.ref_text_bbox = (round(x0, 3), round(yc - 0.5 * h, 3), round(x0 + w, 3), round(yc + 0.5 * h, 3))
            else:
                yc = by0 - 0.5 * h - 0.5
                c.ref_text_bbox = (round(cx - 0.5 * w, 3), round(yc - 0.5 * h, 3), round(cx + 0.5 * w, 3), round(yc + 0.5 * h, 3))
        if c.val_text_bbox is None:
            txt = str(c.value or "VAL").strip() or "VAL"
            w = max(2.5, len(txt) * 0.92)
            if is_2pin_vert:
                x0 = bx1 + 0.6
                yc = cy + 0.9
                c.val_text_bbox = (round(x0, 3), round(yc - 0.5 * h, 3), round(x0 + w, 3), round(yc + 0.5 * h, 3))
            else:
                yc = by1 + 0.5 * h + 0.5
                c.val_text_bbox = (round(cx - 0.5 * w, 3), round(yc - 0.5 * h, 3), round(cx + 0.5 * w, 3), round(yc + 0.5 * h, 3))

    for pw in sheet.power_symbols:
        if pw.text_bbox is not None and (abs(pw.dir_dx) > 0.1 or abs(pw.dir_dy) > 0.1):
            tb = pw.text_bbox
            tcx = 0.5 * (tb[0] + tb[2])
            tcy = 0.5 * (tb[1] + tb[3])
            # AD26/JLC adapters center text_bbox directly on pin tip (px, py); offset outward like KiCad
            if abs(tcx - pw.x_mm) < 0.2 and abs(tcy - pw.y_mm) < 0.2:
                tx = pw.x_mm + pw.dir_dx * 2.4
                ty = pw.y_mm + pw.dir_dy * 2.4
                w = max(2.5, len(str(pw.value or "PWR")) * 0.9)
                pw.text_bbox = (round(tx - 0.5 * w, 3), round(ty - 0.8, 3), round(tx + 0.5 * w, 3), round(ty + 0.8, 3))


def passes_clean_aesthetic_gate(sheet: SchSheetData, is_codex_gold: bool) -> Tuple[bool, str]:
    """[P0-DJ2] Deterministic aesthetic hygiene gate via `evaluate_sheet_aesthetics()` before 6-mode defects.

    Accepts a sheet as a `clean (defect=0)` base iff:
      - Strict hygiene: `overlaps == 0`, `wtb == 0`, `ortho >= 0.95`, `pwr_up_gnd_dn >= 0.85`,
        `four_way < 0.05`, `local_wire >= 0.35`, `crossing_density <= 0.85`, `conn_comp >= 0.65`
      - OR Codex visual gold rescue (`sch_grade >= 3.65`, not flawed) with `overlaps == 0`,
        `wtb == 0`, and `ortho >= 0.95`.
    """
    rep = evaluate_sheet_aesthetics(sheet)
    if rep.comp_overlap_count > 0:
        return False, "aesthetic_overlap"
    if rep.wire_through_body_count > 0:
        return False, "aesthetic_wtb"
    if rep.orthogonal_wire_ratio < 0.95:
        return False, "aesthetic_non_ortho"
    if (
        rep.power_up_gnd_down_ratio >= 0.85
        and rep.four_way_junction_ratio < 0.05
        and rep.healthy_connectivity_ratio >= 0.35
        and rep.wire_crossing_density <= 0.85
        and rep.connected_comp_ratio >= 0.65
    ):
        return True, "aesthetic_strict_pass"
    if is_codex_gold:
        return True, "aesthetic_gold_rescue"
    if rep.power_up_gnd_down_ratio < 0.85:
        return False, "aesthetic_pwr_inv"
    if rep.four_way_junction_ratio >= 0.05:
        return False, "aesthetic_four_way"
    if rep.healthy_connectivity_ratio < 0.35:
        return False, "aesthetic_label_spaghetti"
    if rep.wire_crossing_density > 0.85:
        return False, "aesthetic_high_crossings"
    return False, "aesthetic_disconnected"


def compute_3cad_feature_parity(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """[P0-DJ1] Audit 36-dim geom_node_feats mean/std parity across KiCad, AD26, and JLC clean sheets."""
    by_cad: Dict[str, List[np.ndarray]] = {"kicad": [], "ad26": [], "jlc": []}
    for rec in records:
        cad = str(rec.get("cad") or "")
        if cad in by_cad:
            by_cad[cad].append(np.asarray(rec["clean"]["node_feats"], dtype=np.float32))
    out: Dict[str, Any] = {"n_nodes_by_cad": {}, "mean_by_cad": {}, "std_by_cad": {}, "key_cols": {}}
    mats: Dict[str, np.ndarray] = {}
    for c in CAD_NAMES:
        if by_cad[c]:
            m = np.concatenate(by_cad[c], axis=0)
            mats[c] = m
            out["n_nodes_by_cad"][c] = int(m.shape[0])
            out["mean_by_cad"][c] = [round(float(x), 4) for x in m.mean(axis=0)]
            out["std_by_cad"][c] = [round(float(x), 4) for x in m.std(axis=0)]
        else:
            out["n_nodes_by_cad"][c] = 0
    key_col_names = {
        11: "wrong_pwr_flag",
        12: "inv_2pin_pwr",
        13: "pwr_pin_down",
        14: "gnd_pin_up",
        23: "wire_through_body",
        24: "comp_overlap",
        27: "txt_col",
        28: "pwr_col",
        35: "grid_snap_res",
    }
    for col_i, cname in key_col_names.items():
        row = {}
        for c in CAD_NAMES:
            if c in mats:
                row[c] = {
                    "mean": round(float(mats[c][:, col_i].mean()), 4),
                    "std": round(float(mats[c][:, col_i].std()), 4),
                    "nonzero_frac": round(float((mats[c][:, col_i] > 0.0).mean()), 4),
                }
        out["key_cols"][f"col{col_i}_{cname}"] = row
    return out


def _sheet_to_critic_record(
    sheet: SchSheetData,
    board_id: str,
    repo: str,
    cad: str,
    split: str,
    neg_per_sheet: int,
    seed: int,
    repeat: int = 1,
) -> Optional[Dict[str, Any]]:
    n_c = len(sheet.components)
    if n_c < 5 or n_c > 220:
        return None
    nf_clean, adj_clean = extract_critic_graph(sheet)
    if not _graph_is_valid(nf_clean, adj_clean):
        return None
    n_wires_clean = int(len(sheet.wire_segs))
    n_edges_clean = _adj_elec_edges(adj_clean)

    rng = random.Random(seed)
    neg_items: List[Dict[str, Any]] = []
    for k in range(neg_per_sheet):
        mut = _clone_sheet(sheet)
        dmask = np.zeros((n_c, NUM_CRITIC_DEFECTS), dtype=np.float32)
        modes = [k] if k < NUM_CRITIC_DEFECTS else rng.sample(range(NUM_CRITIC_DEFECTS), 2)
        ok = False
        for m in modes:
            if apply_defect_mode(mut, m, rng, dmask):
                ok = True
        if not ok or float(dmask.sum()) < 0.5:
            apply_defect_mode(mut, (k + 3) % NUM_CRITIC_DEFECTS, rng, dmask)
        nf_neg, adj_neg = extract_critic_graph(mut)
        if not _graph_is_valid(nf_neg, adj_neg):
            continue
        neg_items.append({
            "node_feats": nf_neg.astype(np.float32),
            "adj": adj_neg.astype(np.float32),
            "defect_targets": dmask.astype(np.float32),
            "modes": modes,
            "cad": cad,
            "n_comps": int(nf_neg.shape[0]),
            "n_wires": int(len(mut.wire_segs)),
            "n_edges": _adj_elec_edges(adj_neg),
        })
    if not neg_items:
        return None
    return {
        "board_id": board_id,
        "repo": repo,
        "path": str(sheet.path),
        "cad": cad,
        "split": split,
        "repeat": int(repeat),
        "clean": {
            "node_feats": nf_clean.astype(np.float32),
            "adj": adj_clean.astype(np.float32),
            "defect_targets": np.zeros((n_c, NUM_CRITIC_DEFECTS), dtype=np.float32),
            "cad": cad,
            "n_comps": int(nf_clean.shape[0]),
            "n_wires": n_wires_clean,
            "n_edges": n_edges_clean,
        },
        "negatives": neg_items,
    }


def _worker_ad26_folder(job: Tuple[str, str, str, str, int, int, bool]) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, int]]:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    folder_str, bid, nrepo, split, neg_per_sheet, seed_base, is_gold = job
    folder = Path(folder_str)
    stats: Dict[str, int] = collections.Counter()
    out: List[Dict[str, Any]] = []
    fps: List[str] = []

    sch_p = folder / "ad26_sch_geometry.json"
    if not sch_p.is_file():
        stats["missing_sch"] += 1
        return out, fps, dict(stats)
    try:
        sj = json.loads(sch_p.read_text(encoding="utf-8-sig", errors="replace"))
    except Exception:
        stats["json_error"] += 1
        return out, fps, dict(stats)
    if str(sj.get("geometry_source") or "") != "AD26_SCHSERVER_NATIVE_V2":
        stats["not_v2"] += 1
        return out, fps, dict(stats)

    ir_by_sh, ir_by_ref = E3._load_ad_ir_lookup(folder / "ad26_compiled_ir.json")
    for s_idx, sh_raw in enumerate(sj.get("sheets") or [], 1):
        stats["sheets_scanned"] += 1
        syms = sh_raw.get("symbols") or []
        wires = sh_raw.get("wires") or []
        n_pins = sum(len(s.get("pins") or []) for s in syms)
        if len(syms) < 8 or len(wires) < 10 or n_pins < 16:
            stats["below_v2_thresh"] += 1
            continue
        sh_file = str(sh_raw.get("file") or f"sheet_{s_idx}.SchDoc")
        sname = Path(sh_file).name.lower()
        sh_data = E3.adapt_ad26_sheet(sh_raw, ir_by_sh.get(sname, {}), ir_by_ref, f"ad26://{bid}/{Path(sh_file).name}")
        if sh_data is None:
            stats["adapt_none"] += 1
            continue
        ok, reason = E3._sheet_passes_sanity(sh_data, max_nodes=360)
        if not ok:
            stats[f"sanity_{reason}"] += 1
            continue
        if len(sh_data.components) < 5 or len(sh_data.components) > 220:
            stats["comp_count_oob"] += 1
            continue
        # [P0-DJ2] Deterministic aesthetic hygiene filter BEFORE generating 6-mode defects!
        aes_ok, aes_tag = passes_clean_aesthetic_gate(sh_data, is_codex_gold=is_gold)
        stats[aes_tag] += 1
        if not aes_ok:
            continue
        # [P0-DJ1] Synthesize canonical text bboxes BEFORE extract_critic_graph() & apply_defect_mode()!
        synthesize_canonical_text_bboxes(sh_data)
        sfp = E3._sheet_struct_fp(sh_data)
        rec = _sheet_to_critic_record(
            sh_data,
            board_id=bid,
            repo=nrepo,
            cad="ad26",
            split=split,
            neg_per_sheet=neg_per_sheet,
            seed=seed_base + s_idx * 31,
            repeat=1,
        )
        if rec is None:
            stats["critic_invalid"] += 1
            continue
        out.append(rec)
        fps.append(sfp)
        stats["kept_sheets"] += 1
    return out, fps, dict(stats)


def _worker_jlc_board(job: Tuple[str, str, Dict[str, Any], str, int, int, int, bool]) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, int]]:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    bid, nrepo, rec_meta, split, neg_per_sheet, seed_base, jlc_upsample, is_gold = job
    stats: Dict[str, int] = collections.Counter()
    out: List[Dict[str, Any]] = []
    fps: List[str] = []

    lines, eff_fmt = E3._load_jlc_v3_lines(rec_meta)
    if not lines:
        stats["no_v3_lines"] += 1
        return out, fps, dict(stats)
    sheets = E3.parse_jlc_v3_to_sch_sheets(lines, eff_fmt, bid)
    if not sheets:
        stats["no_parsed_sheets"] += 1
        return out, fps, dict(stats)

    rep = jlc_upsample if split == "train" else 1
    for s_idx, sh_data in enumerate(sheets, 1):
        stats["sheets_scanned"] += 1
        ok, reason = E3._sheet_passes_sanity(sh_data, max_nodes=360)
        if not ok:
            stats[f"sanity_{reason}"] += 1
            continue
        if len(sh_data.components) < 5 or len(sh_data.components) > 220:
            stats["comp_count_oob"] += 1
            continue
        # [P0-DJ2] Deterministic aesthetic hygiene filter BEFORE generating 6-mode defects!
        aes_ok, aes_tag = passes_clean_aesthetic_gate(sh_data, is_codex_gold=is_gold)
        stats[aes_tag] += 1
        if not aes_ok:
            continue
        # [P0-DJ1] Synthesize canonical text bboxes BEFORE extract_critic_graph() & apply_defect_mode()!
        synthesize_canonical_text_bboxes(sh_data)
        sfp = E3._sheet_struct_fp(sh_data)
        rec = _sheet_to_critic_record(
            sh_data,
            board_id=bid,
            repo=nrepo,
            cad="jlc",
            split=split,
            neg_per_sheet=neg_per_sheet,
            seed=seed_base + s_idx * 37,
            repeat=rep,
        )
        if rec is None:
            stats["critic_invalid"] += 1
            continue
        rec["jlc_format"] = eff_fmt
        out.append(rec)
        fps.append(sfp)
        stats["kept_sheets"] += 1
        stats[f"kept_fmt_{eff_fmt}"] += 1
    return out, fps, dict(stats)


def _load_locked_repo_maps(rag_jsonl: Optional[Path] = None) -> Dict[str, Set[str]]:
    """Load exact locked KiCad (train/val/test + RAG) + draft_v32 AD26/JLC (train/val) repo sets."""
    k_test: Set[str] = set()
    k_val: Set[str] = set()
    k_train: Set[str] = set()

    if SPLITS_V2_PATH.is_file():
        sv2 = json.loads(SPLITS_V2_PATH.read_text(encoding="utf-8"))
        for sp_k, tgt in (("test", k_test), ("val", k_val)):
            for r in (sv2.get(f"{sp_k}_repos") or []):
                nr = _norm_repo(r)
                if nr:
                    tgt.add(nr)
            for rec in (sv2.get(sp_k) or []):
                if isinstance(rec, dict) and rec.get("repo"):
                    nr = _norm_repo(rec["repo"])
                    if nr:
                        tgt.add(nr)

    if CURATED_SHEETS_PATH.is_file():
        curated = json.loads(CURATED_SHEETS_PATH.read_text(encoding="utf-8"))
        for r in curated.get("kept_sheets", []):
            nr = _norm_repo(r.get("repo"))
            if not nr:
                continue
            sp = str(r.get("split") or "")
            if sp == "test":
                k_test.add(nr)
            elif sp == "val":
                k_val.add(nr)
            else:
                k_train.add(nr)

    for sp, tgt in (("train", k_train), ("val", k_val), ("test", k_test)):
        p = KICAD_CRITIC_PROC_DIR / f"critic_{sp}.pkl"
        if p.is_file():
            for it in pickle.loads(p.read_bytes()):
                nr = _norm_repo(it.get("repo"))
                if nr:
                    tgt.add(nr)
        lp = E3.KICAD_V3_DATA / f"layout_v3_{sp}.pkl"
        if lp.is_file():
            for it in pickle.loads(lp.read_bytes()):
                nr = _norm_repo(it.get("repo"))
                if nr:
                    tgt.add(nr)

    ad_rag_repos: Set[str] = set()
    if rag_jsonl is not None and rag_jsonl.is_file():
        with rag_jsonl.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                src = rec.get("source") or {}
                scad = str(src.get("source_cad") or "").lower()
                nr = _norm_repo(src.get("source_repo"))
                bid = str(src.get("board_id") or "")
                if not nr and "__" in bid:
                    nr = _norm_repo(bid.split("__")[0].replace("_", "/", 1))
                if not nr:
                    continue
                if scad == "open_eda_paired":
                    if nr not in k_test and nr not in k_val:
                        k_train.add(nr)
                elif scad == "altium_native_ad26_v2":
                    ad_rag_repos.add(nr)

    k_val -= k_test
    k_train -= (k_test | k_val)
    k_all = k_train | k_val | k_test

    # Match draft_v32 repo-disjoint AD26 & JLC splits!
    ad_train: Set[str] = set()
    ad_val: Set[str] = set()
    jlc_train: Set[str] = set()
    jlc_val: Set[str] = set()

    for fname, tgt in (
        ("ad_draft_v3_train.pkl", ad_train),
        ("ad_draft_v3_val.pkl", ad_val),
        ("jlc_draft_v3_train.pkl", jlc_train),
        ("jlc_draft_v3_val.pkl", jlc_val),
    ):
        fp = NEXT4_DRAFT_DIR / fname
        if fp.is_file():
            for it in pickle.loads(fp.read_bytes()):
                nr = _norm_repo(it.get("repo"))
                if nr:
                    tgt.add(nr)

    ad_train -= k_all
    ad_val -= (k_all | ad_train)
    ad_rag_repos -= k_all
    ad_all = ad_train | ad_val | ad_rag_repos
    jlc_train -= (k_all | ad_all)
    jlc_val -= (k_all | ad_all | jlc_train)

    return {
        "kicad_train": k_train,
        "kicad_val": k_val,
        "kicad_test": k_test,
        "kicad_all": k_all,
        "ad_train": ad_train,
        "ad_val": ad_val,
        "ad_rag": ad_rag_repos,
        "jlc_train": jlc_train,
        "jlc_val": jlc_val,
    }


def _assign_ad_split(repo: str, repo_maps: Dict[str, Set[str]]) -> str:
    if repo in repo_maps["ad_val"]:
        return "val"
    if repo in repo_maps["ad_train"]:
        return "train"
    return _hash_val_bucket(repo, val_pct=15)


def _assign_jlc_split(repo: str, repo_maps: Dict[str, Set[str]]) -> str:
    if repo in repo_maps["jlc_val"]:
        return "val"
    if repo in repo_maps["jlc_train"]:
        return "train"
    return _hash_val_bucket(repo, val_pct=20)


def _assign_kicad_split(repo: str, repo_maps: Dict[str, Set[str]]) -> str:
    if repo in repo_maps["kicad_test"]:
        return "test"
    if repo in repo_maps["kicad_val"]:
        return "val"
    return "train"


def load_kicad_defect_records(
    repo_maps: Dict[str, Set[str]],
    max_per_split: int = 0,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load existing KiCad critic_{train,val,test}.pkl and annotate cad/n_wires/n_edges."""
    out: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for sp in ("train", "val", "test"):
        raw = pickle.loads((KICAD_CRITIC_PROC_DIR / f"critic_{sp}.pkl").read_bytes())
        if max_per_split > 0:
            raw = raw[:max_per_split]
        for rec in raw:
            repo = _norm_repo(rec.get("repo"))
            nw = _fast_count_kicad_wires(str(rec.get("path") or ""))
            cl = dict(rec["clean"])
            cl["node_feats"] = np.asarray(cl["node_feats"], dtype=np.float32)
            cl["adj"] = np.asarray(cl["adj"], dtype=np.float32)
            cl["defect_targets"] = np.asarray(cl["defect_targets"], dtype=np.float32)
            cl["cad"] = "kicad"
            cl["n_comps"] = int(cl["node_feats"].shape[0])
            cl["n_wires"] = int(nw if nw > 0 else _adj_elec_edges(cl["adj"]))
            cl["n_edges"] = _adj_elec_edges(cl["adj"])

            negs = []
            for neg in rec["negatives"]:
                nd = dict(neg)
                nd["node_feats"] = np.asarray(nd["node_feats"], dtype=np.float32)
                nd["adj"] = np.asarray(nd["adj"], dtype=np.float32)
                nd["defect_targets"] = np.asarray(nd["defect_targets"], dtype=np.float32)
                nd["cad"] = "kicad"
                nd["n_comps"] = int(nd["node_feats"].shape[0])
                ne = _adj_elec_edges(nd["adj"])
                nd["n_wires"] = int(nw if nw > 0 else ne)
                nd["n_edges"] = ne
                negs.append(nd)

            out[sp].append({
                "board_id": str(rec.get("board_id") or ""),
                "repo": repo,
                "path": str(rec.get("path") or ""),
                "cad": "kicad",
                "split": sp,
                "repeat": 1,
                "clean": cl,
                "negatives": negs,
            })
    return out


def extract_ad26_defect_records(
    repo_maps: Dict[str, Set[str]],
    flawed_bids: Set[str],
    gold_bids: Dict[str, float],
    neg_per_sheet: int = 6,
    workers: int = 8,
    max_boards: int = 0,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Set[str], Dict[str, int]]:
    """Extract AD26 Native V2 sheets with 6-mode defects, repo-disjoint from KiCad & aesthetically gated."""
    t0 = time.time()
    prov = E3._load_ad_provenance()
    stats: collections.Counter = collections.Counter()
    folders = sorted(p for p in E3.AD_EXPORTS_DIR.iterdir() if p.is_dir())
    if max_boards > 0:
        folders = folders[:max_boards]

    jobs: List[Tuple[str, str, str, str, int, int, bool]] = []
    ad_used_repos: Set[str] = set()
    for idx, folder in enumerate(folders):
        bid = folder.name
        if not (folder / "ad26_sch_geometry.json").is_file():
            stats["missing_sch"] += 1
            continue
        if bid.lower() in flawed_bids:
            stats["codex_flawed_board"] += 1
            continue
        repo, lic = prov.get(bid, ("", ""))
        nrepo = _norm_repo(repo)
        if not nrepo:
            stats["missing_repo"] += 1
            continue
        if nrepo in repo_maps["kicad_all"]:
            stats["kicad_repo_locked"] += 1
            continue
        if lic and lic.strip().lower() not in E3.PERMISSIVE_LICENSES:
            stats["non_permissive_license"] += 1
            continue
        sp = _assign_ad_split(nrepo, repo_maps)
        ad_used_repos.add(nrepo)
        jobs.append((str(folder), bid, nrepo, sp, neg_per_sheet, SEED + idx * 997, bid.lower() in gold_bids))

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
    seen_fps: Set[str] = set()

    if workers <= 1:
        results = [_worker_ad26_folder(j) for j in jobs]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_worker_ad26_folder, jobs, chunksize=8))

    for recs, fps, st in results:
        for k, v in st.items():
            stats[k] += v
        for rec, fp in zip(recs, fps):
            if fp in seen_fps:
                stats["dup_sheet_fp"] += 1
                continue
            seen_fps.add(fp)
            splits[rec["split"]].append(rec)

    print(
        f"[AD26 defects] boards={len(jobs)} train={len(splits['train'])} val={len(splits['val'])} "
        f"dup={stats['dup_sheet_fp']} in {time.time() - t0:.1f}s",
        flush=True,
    )
    return splits, ad_used_repos, dict(stats)


def extract_jlc_defect_records(
    repo_maps: Dict[str, Set[str]],
    ad_all_repos: Set[str],
    flawed_bids: Set[str],
    gold_bids: Dict[str, float],
    jlc_upsample: int = 2,
    neg_per_sheet: int = 6,
    workers: int = 8,
    max_boards: int = 0,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Set[str], Dict[str, int]]:
    """Extract JLC Native Pro sheets with 6-mode defects, repo-disjoint from KiCad & AD26."""
    t0 = time.time()
    qman = json.loads(E3.JLC_MANIFEST.read_text(encoding="utf-8"))["boards"]
    res_map: Dict[str, Dict[str, Any]] = {}
    with E3.JLC_CLONE_RESULTS.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                res_map[r["board_id"]] = r
            except Exception:
                continue

    stats: collections.Counter = collections.Counter()
    rejected_src_ids = {str(q.get("source_board_id") or "") for q in qman.values() if not q.get("accepted")}
    board_jobs: List[Tuple[str, str, str, Dict[str, Any]]] = []
    covered_src_ids: Set[str] = set()

    for bid, q in sorted(qman.items()):
        if not q.get("accepted"):
            stats["manifest_not_accepted"] += 1
            continue
        src_id = str(q.get("source_board_id") or "")
        rec = res_map.get(src_id)
        if not rec:
            stats["missing_clone_rec"] += 1
            continue
        covered_src_ids.add(src_id)
        board_jobs.append((bid, str(q.get("repo") or rec.get("repo") or ""), str(q.get("license") or rec.get("license") or ""), rec))

    for src_id, rec in sorted(res_map.items()):
        if src_id in covered_src_ids or src_id in rejected_src_ids:
            continue
        if rec.get("status") != "ok":
            continue
        if rec.get("format") not in ("epro2", "eprj3", "epro"):
            continue
        if rec.get("license_group") != "ok":
            continue
        repo = str(rec.get("repo") or "")
        if E3.AGENT_FIXTURE_REPO_RE.search(repo):
            stats["fixture_repo_skipped"] += 1
            continue
        bid_clean = (
            "jlc_extra_"
            + re.sub(r"[^A-Za-z0-9_]+", "_", src_id)[:48]
            + "_"
            + hashlib.sha1(src_id.encode("utf-8")).hexdigest()[:6]
        )
        board_jobs.append((bid_clean, repo, str(rec.get("license") or ""), rec))

    if max_boards > 0:
        board_jobs = board_jobs[:max_boards]

    jobs: List[Tuple[str, str, Dict[str, Any], str, int, int, int, bool]] = []
    jlc_used_repos: Set[str] = set()
    for idx, (bid, repo, lic, rec) in enumerate(board_jobs):
        if bid.lower() in flawed_bids:
            stats["codex_flawed_board"] += 1
            continue
        nrepo = _norm_repo(repo)
        if not nrepo:
            stats["missing_repo"] += 1
            continue
        if nrepo in repo_maps["kicad_all"]:
            stats["kicad_repo_locked"] += 1
            continue
        if nrepo in ad_all_repos:
            stats["ad_repo_overlap"] += 1
            continue
        if E3.AGENT_FIXTURE_REPO_RE.search(nrepo):
            stats["fixture_repo_skipped"] += 1
            continue
        if lic and lic.strip().lower() not in E3.PERMISSIVE_LICENSES:
            stats["non_permissive_license"] += 1
            continue
        sp = _assign_jlc_split(nrepo, repo_maps)
        jlc_used_repos.add(nrepo)
        jobs.append((bid, nrepo, rec, sp, neg_per_sheet, SEED + 700001 + idx * 991, jlc_upsample, bid.lower() in gold_bids))

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
    seen_fps: Set[str] = set()
    if workers <= 1:
        results = [_worker_jlc_board(j) for j in jobs]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_worker_jlc_board, jobs, chunksize=4))

    for recs, fps, st in results:
        for k, v in st.items():
            stats[k] += v
        for rec, fp in zip(recs, fps):
            if fp in seen_fps:
                stats["dup_sheet_fp"] += 1
                continue
            seen_fps.add(fp)
            splits[rec["split"]].append(rec)

    print(
        f"[JLC defects] boards={len(jobs)} train={len(splits['train'])} (x{jlc_upsample}={len(splits['train'])*jlc_upsample}) "
        f"val={len(splits['val'])} dup={stats['dup_sheet_fp']} in {time.time() - t0:.1f}s",
        flush=True,
    )
    return splits, jlc_used_repos, dict(stats)


# ---------------------------------------------------------------------------
# 3-CAD Codex Preference & Tie Pair Builder (BTT + MMPO + Cross-CAD Debiased)
# ---------------------------------------------------------------------------

def _extract_kicad_rag_graph(bid: str, sname: str) -> Optional[Dict[str, Any]]:
    bdir = RAW_SCH_ROOT / bid
    if not bdir.is_dir():
        return None
    cand: Optional[Path] = None
    if sname and (bdir / sname).is_file():
        cand = bdir / sname
    else:
        schs = sorted(bdir.glob("*.kicad_sch"))
        if schs:
            cand = max(schs, key=lambda p: p.stat().st_size)
    if cand is None:
        return None
    sh = parse_kicad_sch_sheet(cand)
    if sh is None or len(sh.components) < 3 or len(sh.components) > 260:
        return None
    nf, adj = extract_critic_graph(sh)
    if not _graph_is_valid(nf, adj):
        return None
    return {
        "node_feats": nf.astype(np.float32),
        "adj": adj.astype(np.float32),
        "n_comps": int(nf.shape[0]),
        "n_wires": int(len(sh.wire_segs)),
        "n_edges": _adj_elec_edges(adj),
        "cad": "kicad",
        "board_id": bid,
        "sheet_name": cand.name,
    }


def _extract_ad26_rag_graphs_for_board(
    bid: str,
    requested_sheets: List[str],
    ad_dirs: Dict[str, Path],
) -> Dict[str, Optional[Dict[str, Any]]]:
    out: Dict[str, Optional[Dict[str, Any]]] = {sn: None for sn in requested_sheets}
    cands = [bid.lower(), bid.split("__")[0].lower()]
    if cands[1].startswith("ad_"):
        cands.append(cands[1][3:])
    folder = next((ad_dirs[c] for c in cands if c in ad_dirs), None)
    if folder is None:
        return out
    sch_p = folder / "ad26_sch_geometry.json"
    if not sch_p.is_file():
        return out
    try:
        sj = json.loads(sch_p.read_text(encoding="utf-8-sig", errors="replace"))
    except Exception:
        return out
    if str(sj.get("geometry_source") or "") != "AD26_SCHSERVER_NATIVE_V2":
        return out

    ir_by_sh, ir_by_ref = E3._load_ad_ir_lookup(folder / "ad26_compiled_ir.json")
    raw_sheets = sj.get("sheets") or []
    by_name: Dict[str, Dict[str, Any]] = {}
    for sh_raw in raw_sheets:
        fn = Path(str(sh_raw.get("file") or "")).name.lower()
        if fn:
            by_name[fn] = sh_raw

    for sn in requested_sheets:
        sn_l = Path(sn).name.lower() if sn else ""
        sh_raw = by_name.get(sn_l)
        if sh_raw is None and sn_l:
            # Stem match fallback
            stem = Path(sn_l).stem
            sh_raw = next((v for k, v in by_name.items() if Path(k).stem == stem), None)
        if sh_raw is None and raw_sheets:
            sh_raw = max(raw_sheets, key=lambda s: len(s.get("symbols") or []))
        if sh_raw is None:
            continue
        sh_fn = Path(str(sh_raw.get("file") or sn or "sheet.SchDoc")).name
        sh_data = E3.adapt_ad26_sheet(sh_raw, ir_by_sh.get(sh_fn.lower(), {}), ir_by_ref, f"ad26://{bid}/{sh_fn}")
        if sh_data is None or len(sh_data.components) < 3 or len(sh_data.components) > 260:
            continue
        # [P0-DJ1] Synthesize canonical text bboxes BEFORE extract_critic_graph()!
        synthesize_canonical_text_bboxes(sh_data)
        nf, adj = extract_critic_graph(sh_data)
        if not _graph_is_valid(nf, adj):
            continue
        out[sn] = {
            "node_feats": nf.astype(np.float32),
            "adj": adj.astype(np.float32),
            "n_comps": int(nf.shape[0]),
            "n_wires": int(len(sh_data.wire_segs)),
            "n_edges": _adj_elec_edges(adj),
            "cad": "ad26",
            "board_id": bid,
            "sheet_name": sh_fn,
        }
    return out


def _extract_jlc_rag_graphs_for_board(
    bid: str,
    requested_sheets: List[str],
    rec_meta: Optional[Dict[str, Any]],
) -> Dict[str, Optional[Dict[str, Any]]]:
    out: Dict[str, Optional[Dict[str, Any]]] = {sn: None for sn in requested_sheets}
    if not rec_meta:
        return out
    lines, eff_fmt = E3._load_jlc_v3_lines(rec_meta)
    if not lines:
        return out
    sheets = E3.parse_jlc_v3_to_sch_sheets(lines, eff_fmt, bid)
    if not sheets:
        return out

    def _sheet_short_name(sh: SchSheetData) -> str:
        tail = str(sh.path).split("/")[-1]
        return tail.split("#")[0].strip().lower()

    for sn in requested_sheets:
        sn_l = str(sn or "").strip().lower()
        chosen: Optional[SchSheetData] = None
        if sn_l:
            exact = [s for s in sheets if _sheet_short_name(s) == sn_l]
            if exact:
                chosen = max(exact, key=lambda s: len(s.components))
            else:
                sub = [s for s in sheets if sn_l in str(s.path).lower()]
                if sub:
                    chosen = max(sub, key=lambda s: len(s.components))
        if chosen is None:
            chosen = max(sheets, key=lambda s: len(s.components))
        if len(chosen.components) < 3 or len(chosen.components) > 260:
            continue
        # [P0-DJ1] Synthesize canonical text bboxes BEFORE extract_critic_graph()!
        synthesize_canonical_text_bboxes(chosen)
        nf, adj = extract_critic_graph(chosen)
        if not _graph_is_valid(nf, adj):
            continue
        out[sn] = {
            "node_feats": nf.astype(np.float32),
            "adj": adj.astype(np.float32),
            "n_comps": int(nf.shape[0]),
            "n_wires": int(len(chosen.wire_segs)),
            "n_edges": _adj_elec_edges(adj),
            "cad": "jlc",
            "board_id": bid,
            "sheet_name": sn or _sheet_short_name(chosen),
        }
    return out


def _worker_rag_board_batch(job: Tuple[str, str, List[str], Any]) -> List[Tuple[str, Optional[Dict[str, Any]]]]:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    cad, bid, snames, aux = job
    if cad == "kicad":
        return [(f"kicad::{bid}::{sn}", _extract_kicad_rag_graph(bid, sn)) for sn in snames]
    elif cad == "ad26":
        ad_dirs = {bid.lower(): Path(aux), bid.split("__")[0].lower(): Path(aux)}
        res = _extract_ad26_rag_graphs_for_board(bid, snames, ad_dirs)
        return [(f"ad26::{bid}::{sn}", res.get(sn)) for sn in snames]
    elif cad == "jlc":
        res = _extract_jlc_rag_graphs_for_board(bid, snames, aux)
        return [(f"jlc::{bid}::{sn}", res.get(sn)) for sn in snames]
    return []


def _stratified_pick(items: List[Any], k: int) -> List[Any]:
    """Deterministically pick k evenly spaced items across a sorted list."""
    n = len(items)
    if n <= k:
        return list(items)
    if k == 1:
        return [items[0]]
    idxs = [int(round(i * (n - 1) / float(k - 1))) for i in range(k)]
    # Deduplicate while preserving order
    seen: Set[int] = set()
    picked: List[Any] = []
    for idx in idxs:
        if idx not in seen:
            seen.add(idx)
            picked.append(items[idx])
    return picked


def build_3cad_preference_pairs(
    rag_jsonl: Path,
    repo_maps: Dict[str, Set[str]],
    defect_ad_repos: Set[str],
    defect_jlc_repos: Set[str],
    workers: int = 8,
    max_strict_per_winner: int = 10,
    tie_ratio: float = 0.25,
    strict_min_dg: float = 0.20,
    tie_max_dg: float = 0.20,
    cross_min_dg: float = 0.50,
    cross_max_log_n_diff: float = 0.25,
    max_cross_per_l2_dir: int = 30,
    max_rag_rows: int = 0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build debiased 3-CAD strict, BTT-tie, and 50/50 cross-CAD preference pairs."""
    t0 = time.time()
    ad_dirs = {p.name.lower(): p for p in E3.AD_EXPORTS_DIR.iterdir() if p.is_dir()}
    qman = json.loads(E3.JLC_MANIFEST.read_text(encoding="utf-8"))["boards"]
    res_map: Dict[str, Dict[str, Any]] = {}
    with E3.JLC_CLONE_RESULTS.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                res_map[r["board_id"]] = r
            except Exception:
                continue

    # First collect all AD26 repos (defects + RAG) so JLC stays strictly repo-disjoint from KiCad & AD26
    raw_rows: List[Dict[str, Any]] = []
    rag_ad_repos: Set[str] = set()
    skip_stats: collections.Counter = collections.Counter()

    with rag_jsonl.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                skip_stats["bad_json"] += 1
                continue
            src = r.get("source") or {}
            scad = str(src.get("source_cad") or "").lower()
            sg = r.get("sch_grade")
            l2 = str(r.get("topology_category_l2") or "").strip()
            if not isinstance(sg, (int, float)) or not math.isfinite(float(sg)) or not l2:
                skip_stats["missing_grade_or_l2"] += 1
                continue
            bid = str(src.get("board_id") or "").strip()
            sname = str(src.get("sheet_name") or "").strip()
            repo = _norm_repo(src.get("source_repo"))
            if not repo and "__" in bid:
                repo = _norm_repo(bid.split("__")[0].replace("_", "/", 1))
            if not bid or not repo:
                skip_stats["missing_bid_or_repo"] += 1
                continue

            if scad == "open_eda_paired":
                cad = "kicad"
            elif scad == "altium_native_ad26_v2":
                cad = "ad26"
            elif scad == "jlc_pro_native_v1":
                cad = "jlc"
            else:
                # Skip V1 altium_native_ad26 (no wires/pins geometry) or unknown
                skip_stats[f"skip_scad_{scad}"] += 1
                continue

            if cad == "ad26":
                if repo in repo_maps["kicad_all"]:
                    skip_stats["ad_in_kicad_repo"] += 1
                    continue
                rag_ad_repos.add(repo)

            raw_rows.append({
                "id": str(r.get("id") or ""),
                "cad": cad,
                "board_id": bid,
                "sheet_name": sname,
                "repo": repo,
                "l2": l2,
                "sch_grade": float(sg),
                "sch_tier": str(r.get("sch_tier") or ""),
            })

    all_ad_repos = defect_ad_repos | rag_ad_repos | repo_maps["ad_train"] | repo_maps["ad_val"]
    filtered_rows: List[Dict[str, Any]] = []
    for row in raw_rows:
        cad = row["cad"]
        repo = row["repo"]
        if cad == "jlc":
            if repo in repo_maps["kicad_all"] or repo in all_ad_repos:
                skip_stats["jlc_repo_cross_cad"] += 1
                continue
            row["split"] = _assign_jlc_split(repo, repo_maps)
        elif cad == "ad26":
            row["split"] = _assign_ad_split(repo, repo_maps)
        else:
            row["split"] = _assign_kicad_split(repo, repo_maps)
        row["graph_key"] = f"{cad}::{row['board_id']}::{row['sheet_name']}"
        filtered_rows.append(row)

    if max_rag_rows > 0:
        # Keep proportional slice across all 3 CADs & splits in dry-run!
        by_cad_tmp: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for row in filtered_rows:
            by_cad_tmp[row["cad"]].append(row)
        capped: List[Dict[str, Any]] = []
        per_cad = max(40, max_rag_rows // 3)
        for c in CAD_NAMES:
            capped.extend(by_cad_tmp[c][:per_cad])
        filtered_rows = capped

    # Deduplicate (cad, board_id) -> list of sheet_names to parse in parallel
    board_sheets: Dict[Tuple[str, str], Set[str]] = collections.defaultdict(set)
    for row in filtered_rows:
        board_sheets[(row["cad"], row["board_id"])].add(row["sheet_name"])

    jobs: List[Tuple[str, str, List[str], Any]] = []
    for (cad, bid), sn_set in sorted(board_sheets.items()):
        snames = sorted(sn_set)
        if cad == "kicad":
            if (RAW_SCH_ROOT / bid).is_dir():
                jobs.append((cad, bid, snames, None))
        elif cad == "ad26":
            cands = [bid.lower(), bid.split("__")[0].lower()]
            if cands[1].startswith("ad_"):
                cands.append(cands[1][3:])
            folder = next((ad_dirs[c] for c in cands if c in ad_dirs), None)
            if folder is not None:
                jobs.append((cad, bid, snames, str(folder)))
        elif cad == "jlc":
            q = qman.get(bid)
            rec_meta = res_map.get(str(q.get("source_board_id") or "")) if q else None
            if rec_meta is not None:
                jobs.append((cad, bid, snames, rec_meta))

    graphs: Dict[str, Dict[str, Any]] = {}
    if workers <= 1:
        parsed_batches = [_worker_rag_board_batch(j) for j in jobs]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            parsed_batches = list(ex.map(_worker_rag_board_batch, jobs, chunksize=8))

    for batch in parsed_batches:
        for gkey, gval in batch:
            if gval is not None:
                graphs[gkey] = gval

    # Attach repo & filter rows to those with valid extracted critic graphs
    resolved_rows: List[Dict[str, Any]] = []
    for row in filtered_rows:
        g = graphs.get(row["graph_key"])
        if g is None:
            skip_stats[f"no_graph_{row['cad']}"] += 1
            continue
        g["repo"] = row["repo"]
        row["n_comps"] = int(g["n_comps"])
        row["n_wires"] = int(g["n_wires"])
        resolved_rows.append(row)

    # Deduplicate rows sharing exact same (graph_key, l2) by keeping highest-precision record (mean grade if duplicates)
    dedup_map: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for row in resolved_rows:
        dedup_map[(row["graph_key"], row["l2"])].append(row)
    clean_rows: List[Dict[str, Any]] = []
    for (_, _), grp in sorted(dedup_map.items()):
        rep = dict(grp[0])
        if len(grp) > 1:
            rep["sch_grade"] = round(float(np.mean([x["sch_grade"] for x in grp])), 4)
        clean_rows.append(rep)

    rng = random.Random(SEED + 55)
    pairs_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    pair_counts: collections.Counter = collections.Counter()

    # 1 & 2. Within-CAD Same-L2 Strict Pairs (Δg > 0.20) + Explicit BTT Tie Pairs (|Δg| <= 0.20)
    by_cad_sp_l2: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for row in clean_rows:
        by_cad_sp_l2[(row["cad"], row["split"], row["l2"])].append(row)

    for (cad, sp, l2), items in sorted(by_cad_sp_l2.items()):
        if len(items) < 2:
            continue
        items_desc = sorted(items, key=lambda x: (-x["sch_grade"], x["id"]))
        seen_strict: Set[Tuple[str, str]] = set()
        n_strict_l2 = 0

        for i, w in enumerate(items_desc):
            cands = []
            for j in range(i + 1, len(items_desc)):
                l = items_desc[j]
                if w["board_id"] == l["board_id"] or w["repo"] == l["repo"]:
                    continue
                if w["graph_key"] == l["graph_key"]:
                    continue
                dg = w["sch_grade"] - l["sch_grade"]
                if dg > strict_min_dg:
                    cands.append(l)
            if not cands:
                continue
            # Sort candidates ascending by grade (largest margin -> smallest margin), stratified pick <= 10!
            cands.sort(key=lambda x: (x["sch_grade"], x["id"]))
            chosen_losers = _stratified_pick(cands, max_strict_per_winner)
            for l in chosen_losers:
                pk = (w["graph_key"], l["graph_key"])
                if pk in seen_strict:
                    continue
                seen_strict.add(pk)
                dg = round(w["sch_grade"] - l["sch_grade"], 4)
                pairs_by_split[sp].append({
                    "split": sp,
                    "pair_type": "within_cad_strict",
                    "is_tie": False,
                    "l2": l2,
                    "winner_id": w["id"],
                    "loser_id": l["id"],
                    "winner_key": w["graph_key"],
                    "loser_key": l["graph_key"],
                    "winner_repo": w["repo"],
                    "loser_repo": l["repo"],
                    "cad_w": cad,
                    "cad_l": cad,
                    "g_w": round(w["sch_grade"], 4),
                    "g_l": round(l["sch_grade"], 4),
                    "margin": dg,
                    "n_w": int(w["n_comps"]),
                    "n_l": int(l["n_comps"]),
                })
                n_strict_l2 += 1
                pair_counts[(sp, "within_cad_strict", cad)] += 1

        # Explicit BTT Tie Pairs (|Δg| <= 0.20, different repos), up to 25% of strict count per CAD/L2
        tie_cands: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        for i in range(len(items_desc)):
            a = items_desc[i]
            for j in range(i + 1, len(items_desc)):
                b = items_desc[j]
                if a["board_id"] == b["board_id"] or a["repo"] == b["repo"]:
                    continue
                if a["graph_key"] == b["graph_key"]:
                    continue
                if abs(a["sch_grade"] - b["sch_grade"]) <= tie_max_dg:
                    tie_cands.append((a, b))
        if tie_cands:
            target_ties = max(1 if n_strict_l2 > 0 else 0, int(round(tie_ratio * n_strict_l2)))
            # In val split, still capture a few ties if available even when n_strict_l2 == 0
            if sp == "val" and target_ties == 0:
                target_ties = min(2, len(tie_cands))
            if target_ties > 0:
                rng.shuffle(tie_cands)
                # Prefer tighter ties first while keeping diversity
                tie_cands.sort(key=lambda ab: abs(ab[0]["sch_grade"] - ab[1]["sch_grade"]))
                picked_ties = _stratified_pick(tie_cands, target_ties)
                for a, b in picked_ties:
                    # Orient randomly on exact tie, otherwise a has >= grade
                    if abs(a["sch_grade"] - b["sch_grade"]) < 1e-6 and rng.random() < 0.5:
                        a, b = b, a
                    dg = round(a["sch_grade"] - b["sch_grade"], 4)
                    pairs_by_split[sp].append({
                        "split": sp,
                        "pair_type": "within_cad_tie",
                        "is_tie": True,
                        "l2": l2,
                        "winner_id": a["id"],
                        "loser_id": b["id"],
                        "winner_key": a["graph_key"],
                        "loser_key": b["graph_key"],
                        "winner_repo": a["repo"],
                        "loser_repo": b["repo"],
                        "cad_w": cad,
                        "cad_l": cad,
                        "g_w": round(a["sch_grade"], 4),
                        "g_l": round(b["sch_grade"], 4),
                        "margin": dg,
                        "n_w": int(a["n_comps"]),
                        "n_l": int(b["n_comps"]),
                    })
                    pair_counts[(sp, "within_cad_tie", cad)] += 1

    # 3. Anchor-Debiased Cross-CAD Same-L2 Pairs (identical L2, |log N1 - log N2| <= 0.25, |Δg| >= 0.50, exact 50/50 balanced!)
    cross_dir_audit: collections.Counter = collections.Counter()
    by_sp_l2_cad: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for row in clean_rows:
        by_sp_l2_cad[(row["split"], row["l2"], row["cad"])].append(row)

    all_sp_l2 = sorted({(row["split"], row["l2"]) for row in clean_rows})
    cad_pairs = (("kicad", "ad26"), ("kicad", "jlc"), ("ad26", "jlc"))

    for sp, l2 in all_sp_l2:
        for c1, c2 in cad_pairs:
            g1 = by_sp_l2_cad.get((sp, l2, c1), [])
            g2 = by_sp_l2_cad.get((sp, l2, c2), [])
            if not g1 or not g2:
                continue
            dir_12: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
            dir_21: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
            for a in g1:
                la = math.log(max(1, a["n_comps"]))
                for b in g2:
                    if a["repo"] == b["repo"]:
                        continue
                    lb = math.log(max(1, b["n_comps"]))
                    log_diff = abs(la - lb)
                    if log_diff > cross_max_log_n_diff:
                        continue
                    dg = a["sch_grade"] - b["sch_grade"]
                    if dg >= cross_min_dg:
                        dir_12.append((log_diff, a, b))
                    elif -dg >= cross_min_dg:
                        dir_21.append((log_diff, b, a))

            k_bal = min(len(dir_12), len(dir_21), max_cross_per_l2_dir)
            if k_bal <= 0:
                continue
            # Sort by tightest node-count match first, then diversify with stratified pick
            dir_12.sort(key=lambda t: (t[0], -(t[1]["sch_grade"] - t[2]["sch_grade"]), t[1]["id"], t[2]["id"]))
            dir_21.sort(key=lambda t: (t[0], -(t[1]["sch_grade"] - t[2]["sch_grade"]), t[1]["id"], t[2]["id"]))
            pick_12 = dir_12[:k_bal]
            pick_21 = dir_21[:k_bal]

            for _, w, l in pick_12:
                pairs_by_split[sp].append({
                    "split": sp,
                    "pair_type": "cross_cad_strict",
                    "is_tie": False,
                    "l2": l2,
                    "winner_id": w["id"],
                    "loser_id": l["id"],
                    "winner_key": w["graph_key"],
                    "loser_key": l["graph_key"],
                    "winner_repo": w["repo"],
                    "loser_repo": l["repo"],
                    "cad_w": w["cad"],
                    "cad_l": l["cad"],
                    "g_w": round(w["sch_grade"], 4),
                    "g_l": round(l["sch_grade"], 4),
                    "margin": round(w["sch_grade"] - l["sch_grade"], 4),
                    "n_w": int(w["n_comps"]),
                    "n_l": int(l["n_comps"]),
                })
                pair_counts[(sp, "cross_cad_strict", f"{w['cad']}>{l['cad']}")] += 1
                cross_dir_audit[(sp, f"{w['cad']}>{l['cad']}")] += 1

            for _, w, l in pick_21:
                pairs_by_split[sp].append({
                    "split": sp,
                    "pair_type": "cross_cad_strict",
                    "is_tie": False,
                    "l2": l2,
                    "winner_id": w["id"],
                    "loser_id": l["id"],
                    "winner_key": w["graph_key"],
                    "loser_key": l["graph_key"],
                    "winner_repo": w["repo"],
                    "loser_repo": l["repo"],
                    "cad_w": w["cad"],
                    "cad_l": l["cad"],
                    "g_w": round(w["sch_grade"], 4),
                    "g_l": round(l["sch_grade"], 4),
                    "margin": round(w["sch_grade"] - l["sch_grade"], 4),
                    "n_w": int(w["n_comps"]),
                    "n_l": int(l["n_comps"]),
                })
                pair_counts[(sp, "cross_cad_strict", f"{w['cad']}>{l['cad']}")] += 1
                cross_dir_audit[(sp, f"{w['cad']}>{l['cad']}")] += 1

    # Verify exact 50/50 cross-CAD directional balance!
    for sp in ("train", "val", "test"):
        for c1, c2 in cad_pairs:
            n12 = cross_dir_audit[(sp, f"{c1}>{c2}")]
            n21 = cross_dir_audit[(sp, f"{c2}>{c1}")]
            assert n12 == n21, f"Cross-CAD imbalance in {sp}: {c1}>{c2}={n12} vs {c2}>{c1}={n21}"

    # 4. Compute exact degree-balanced importance weights w_ij = 1 / sqrt(d_i * d_j), normalized to mean 1.0 per split!
    used_graph_keys: Set[str] = set()
    for sp in ("train", "val", "test"):
        sp_pairs = pairs_by_split[sp]
        if not sp_pairs:
            continue
        deg: collections.Counter = collections.Counter()
        for p in sp_pairs:
            deg[p["winner_key"]] += 1
            deg[p["loser_key"]] += 1
            used_graph_keys.add(p["winner_key"])
            used_graph_keys.add(p["loser_key"])
        raw_ws = [
            1.0 / math.sqrt(float(max(1, deg[p["winner_key"]]) * max(1, deg[p["loser_key"]])))
            for p in sp_pairs
        ]
        mean_w = float(np.mean(raw_ws)) if raw_ws else 1.0
        for p, w_raw in zip(sp_pairs, raw_ws):
            p["weight"] = round(w_raw / max(1e-8, mean_w), 5)

    # Prune unused graphs from graph store to keep pickle compact
    pruned_graphs = {k: graphs[k] for k in sorted(used_graph_keys) if k in graphs}

    # Summarize preference stats
    ad26_within_strict = sum(
        1 for sp in ("train", "val", "test") for p in pairs_by_split[sp]
        if p["pair_type"] == "within_cad_strict" and p["cad_w"] == "ad26"
    )
    ad26_within_tie = sum(
        1 for sp in ("train", "val", "test") for p in pairs_by_split[sp]
        if p["pair_type"] == "within_cad_tie" and p["cad_w"] == "ad26"
    )
    ad26_involving_total = sum(
        1 for sp in ("train", "val", "test") for p in pairs_by_split[sp]
        if p["cad_w"] == "ad26" or p["cad_l"] == "ad26"
    )

    pref_stats = {
        "rag_rows_resolved_by_cad": dict(collections.Counter(r["cad"] for r in clean_rows)),
        "unique_graphs_stored": len(pruned_graphs),
        "skip_stats": dict(skip_stats),
        "split_pair_totals": {sp: len(pairs_by_split[sp]) for sp in ("train", "val", "test")},
        "pair_type_counts": {
            f"{sp}__{pt}__{sub}": int(cnt)
            for (sp, pt, sub), cnt in sorted(pair_counts.items())
        },
        "cross_cad_direction_audit": {
            f"{sp}__{d}": int(cnt)
            for (sp, d), cnt in sorted(cross_dir_audit.items())
        },
        "ad26_pair_count": int(ad26_within_strict + ad26_within_tie),
        "ad26_within_strict_count": int(ad26_within_strict),
        "ad26_within_tie_count": int(ad26_within_tie),
        "ad26_involving_total_count": int(ad26_involving_total),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    pack = {
        "version": "draft_judge_3cad_v5",
        "graphs": pruned_graphs,
        "train": pairs_by_split["train"],
        "val": pairs_by_split["val"],
        "test": pairs_by_split["test"],
        "stats": pref_stats,
    }
    print(
        f"[3-CAD prefs] train={len(pack['train'])} val={len(pack['val'])} test={len(pack['test'])} "
        f"| AD26 within={ad26_within_strict}+{ad26_within_tie}ties (total involving AD26={ad26_involving_total}) "
        f"| graphs={len(pruned_graphs)} in {pref_stats['elapsed_sec']}s",
        flush=True,
    )
    return pack, pref_stats


def _assert_zero_repo_leakage(
    defects: Dict[str, List[Dict[str, Any]]],
    prefs: Dict[str, Any],
) -> Dict[str, Any]:
    """Assert ZERO repo overlap across train/val/test AND across KiCad/AD26/JLC."""
    split_repos: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
    cad_repos: Dict[str, Set[str]] = {"kicad": set(), "ad26": set(), "jlc": set()}

    for sp in ("train", "val", "test"):
        for rec in defects.get(sp, []):
            rp = _norm_repo(rec.get("repo"))
            cad = str(rec.get("cad") or "")
            if rp:
                split_repos[sp].add(rp)
                if cad in cad_repos:
                    cad_repos[cad].add(rp)
        for p in prefs.get(sp, []):
            for rk, ck in (("winner_repo", "cad_w"), ("loser_repo", "cad_l")):
                rp = _norm_repo(p.get(rk))
                cad = str(p.get(ck) or "")
                if rp:
                    split_repos[sp].add(rp)
                    if cad in cad_repos:
                        cad_repos[cad].add(rp)

    tv = split_repos["train"] & split_repos["val"]
    tt = split_repos["train"] & split_repos["test"]
    vt = split_repos["val"] & split_repos["test"]
    ka = cad_repos["kicad"] & cad_repos["ad26"]
    kj = cad_repos["kicad"] & cad_repos["jlc"]
    aj = cad_repos["ad26"] & cad_repos["jlc"]

    overlaps = {
        "train_val_overlap": len(tv),
        "train_test_overlap": len(tt),
        "val_test_overlap": len(vt),
        "kicad_ad26_overlap": len(ka),
        "kicad_jlc_overlap": len(kj),
        "ad26_jlc_overlap": len(aj),
        "repo_overlap": len(tv) + len(tt) + len(vt) + len(ka) + len(kj) + len(aj),
        "split_repo_counts": {sp: len(s) for sp, s in split_repos.items()},
        "cad_repo_counts": {c: len(s) for c, s in cad_repos.items()},
    }
    assert overlaps["repo_overlap"] == 0, f"REPO LEAKAGE DETECTED: {overlaps} | samples={list(tv)[:5]} {list(tt)[:5]} {list(ka)[:5]}"
    return overlaps


def main() -> int:
    ap = argparse.ArgumentParser(description="Build 3-CAD Draft-Judge v5 defect dataset & debiased preference/tie pairs.")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--rag-jsonl", type=str, default=str(RAG_V3_DEFAULT))
    ap.add_argument("--jlc-upsample", type=int, default=2, help="Locked JLC upsampling factor (default: 2)")
    ap.add_argument("--neg-per-sheet", type=int, default=6, help="Synthetic 6-mode defect variants per sheet")
    ap.add_argument("--workers", type=int, default=8, help="CPU worker processes for extraction")
    ap.add_argument("--max-strict-per-winner", type=int, default=10)
    ap.add_argument("--tie-ratio", type=float, default=0.25)
    ap.add_argument("--dry-run", action="store_true", help="Bounded fast build for smoke testing")
    ap.add_argument("--max-kicad-per-split", type=int, default=0)
    ap.add_argument("--max-ad-boards", type=int, default=0)
    ap.add_argument("--max-jlc-boards", type=int, default=0)
    ap.add_argument("--max-rag-rows", type=int, default=0)
    args = ap.parse_args()

    if args.dry_run:
        args.max_kicad_per_split = args.max_kicad_per_split or 20
        args.max_ad_boards = args.max_ad_boards or 40
        args.max_jlc_boards = args.max_jlc_boards or 30
        args.max_rag_rows = args.max_rag_rows or 180

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rag_jsonl = Path(args.rag_jsonl)

    print(
        f"[build_draft_judge_3cad_v5] out_dir={out_dir} jlc_upsample={args.jlc_upsample} "
        f"workers={args.workers} dry_run={args.dry_run}",
        flush=True,
    )

    repo_maps = _load_locked_repo_maps(rag_jsonl)
    flawed_bids, gold_bids = E3._load_codex_sch_audit()
    print(
        f"[locks] kicad(tr={len(repo_maps['kicad_train'])}, va={len(repo_maps['kicad_val'])}, te={len(repo_maps['kicad_test'])}) "
        f"| ad_v32(tr={len(repo_maps['ad_train'])}, va={len(repo_maps['ad_val'])}) "
        f"| jlc_v32(tr={len(repo_maps['jlc_train'])}, va={len(repo_maps['jlc_val'])}) "
        f"| codex flawed={len(flawed_bids)} gold={len(gold_bids)}",
        flush=True,
    )

    # 1. Structural Defect Datasets across ALL 3 CADs (with P0-DJ1 text bboxes + P0-DJ2 aesthetic filter)
    kicad_def = load_kicad_defect_records(repo_maps, max_per_split=args.max_kicad_per_split)
    ad_def, ad_def_repos, ad_def_stats = extract_ad26_defect_records(
        repo_maps,
        flawed_bids=flawed_bids,
        gold_bids=gold_bids,
        neg_per_sheet=args.neg_per_sheet,
        workers=args.workers,
        max_boards=args.max_ad_boards,
    )
    ad_all_repos_for_jlc = ad_def_repos | repo_maps["ad_train"] | repo_maps["ad_val"] | repo_maps["ad_rag"]
    jlc_def, jlc_def_repos, jlc_def_stats = extract_jlc_defect_records(
        repo_maps,
        ad_all_repos=ad_all_repos_for_jlc,
        flawed_bids=flawed_bids,
        gold_bids=gold_bids,
        jlc_upsample=args.jlc_upsample,
        neg_per_sheet=args.neg_per_sheet,
        workers=args.workers,
        max_boards=args.max_jlc_boards,
    )

    combined_defects: Dict[str, List[Dict[str, Any]]] = {
        "train": kicad_def["train"] + ad_def["train"] + jlc_def["train"],
        "val": kicad_def["val"] + ad_def["val"] + jlc_def["val"],
        "test": kicad_def["test"],
    }

    # 2. Debiased 3-CAD Preference & Tie Pairs from paired_submodule_rag_v3.jsonl
    pref_pack, pref_stats = build_3cad_preference_pairs(
        rag_jsonl=rag_jsonl,
        repo_maps=repo_maps,
        defect_ad_repos=ad_def_repos,
        defect_jlc_repos=jlc_def_repos,
        workers=args.workers,
        max_strict_per_winner=args.max_strict_per_winner,
        tie_ratio=args.tie_ratio,
        max_rag_rows=args.max_rag_rows,
    )
    pref_pack["jlc_upsample"] = int(args.jlc_upsample)

    # Attach sch_grade on each graph in pref_pack["graphs"] BEFORE saving (for matched-grade CAD-invariance audit!)
    grade_by_gkey: Dict[str, List[float]] = collections.defaultdict(list)
    for sp_k in ("train", "val", "test"):
        for p in pref_pack.get(sp_k, []):
            grade_by_gkey[p["winner_key"]].append(float(p["g_w"]))
            grade_by_gkey[p["loser_key"]].append(float(p["g_l"]))
    for gk, gdict in pref_pack.get("graphs", {}).items():
        if gk in grade_by_gkey:
            gdict["sch_grade"] = round(float(np.mean(grade_by_gkey[gk])), 4)

    # 3. Strict Anti-Leakage Assertion (ZERO train/val/test AND ZERO cross-CAD repo overlap!)
    leakage_report = _assert_zero_repo_leakage(combined_defects, pref_pack)

    # 4. Save Pickles Atomically
    for sp in ("train", "val", "test"):
        p_out = out_dir / f"critic_3cad_{sp}.pkl"
        tmp = p_out.with_suffix(".pkl.tmp")
        with tmp.open("wb") as fh:
            pickle.dump(combined_defects[sp], fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, p_out)

    prefs_out = out_dir / "critic_prefs_3cad_v5.pkl"
    tmp_p = prefs_out.with_suffix(".pkl.tmp")
    with tmp_p.open("wb") as fh:
        pickle.dump(pref_pack, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_p, prefs_out)

    # 5. Detailed Stats JSON
    cad_counts: Dict[str, Dict[str, int]] = {}
    for sp in ("train", "val", "test"):
        c_cnt = collections.Counter(rec["cad"] for rec in combined_defects[sp])
        c_eff = collections.Counter()
        for rec in combined_defects[sp]:
            c_eff[rec["cad"]] += int(rec.get("repeat", 1))
        cad_counts[sp] = {
            "kicad_sheets": int(c_cnt["kicad"]),
            "ad26_sheets": int(c_cnt["ad26"]),
            "jlc_sheets_unique": int(c_cnt["jlc"]),
            "jlc_sheets_effective": int(c_eff["jlc"]),
            "total_sheets_unique": len(combined_defects[sp]),
            "total_defect_pairs_unique": sum(len(r["negatives"]) for r in combined_defects[sp]),
            "total_defect_pairs_effective": sum(len(r["negatives"]) * int(r.get("repeat", 1)) for r in combined_defects[sp]),
        }

    # [P0-DJ1] 36-dim geom_node_feats distribution parity audit across KiCad / AD26 / JLC!
    feat_parity_train = compute_3cad_feature_parity(combined_defects["train"])
    feat_parity_val = compute_3cad_feature_parity(combined_defects["val"])

    stats_summary = {
        "version": "draft_judge_3cad_v5_p0",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dry_run": bool(args.dry_run),
        "jlc_upsample": int(args.jlc_upsample),
        "neg_per_sheet": int(args.neg_per_sheet),
        "rag_jsonl": str(rag_jsonl),
        "p0_fixes_enabled": ["P0-DJ1_synth_text_bbox", "P0-DJ2_aesthetic_hygiene_gate"],
        "cad_counts": cad_counts,
        "pair_type_counts": pref_stats["pair_type_counts"],
        "split_pair_totals": pref_stats["split_pair_totals"],
        "cross_cad_direction_audit": pref_stats["cross_cad_direction_audit"],
        "ad26_pair_count": pref_stats["ad26_pair_count"],
        "ad26_within_strict_count": pref_stats["ad26_within_strict_count"],
        "ad26_within_tie_count": pref_stats["ad26_within_tie_count"],
        "ad26_involving_total_count": pref_stats["ad26_involving_total_count"],
        "unique_pref_graphs": pref_stats["unique_graphs_stored"],
        "rag_rows_resolved_by_cad": pref_stats["rag_rows_resolved_by_cad"],
        "repo_overlap": leakage_report["repo_overlap"],
        "anti_leakage": leakage_report,
        "geom_node_feats_parity_train": feat_parity_train,
        "geom_node_feats_parity_val": feat_parity_val,
        "ad_extract_stats": ad_def_stats,
        "jlc_extract_stats": jlc_def_stats,
        "pref_skip_stats": pref_stats["skip_stats"],
        "output_files_mb": {
            f.name: round(f.stat().st_size / (1024.0 * 1024.0), 2)
            for f in (
                out_dir / "critic_3cad_train.pkl",
                out_dir / "critic_3cad_val.pkl",
                out_dir / "critic_3cad_test.pkl",
                prefs_out,
            )
            if f.is_file()
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    stats_path = out_dir / "dataset_stats_v5.json"
    tmp_s = stats_path.with_suffix(".json.tmp")
    tmp_s.write_text(json.dumps(stats_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_s, stats_path)

    print("DRAFT_JUDGE_3CAD_V5_BUILD_DONE:", flush=True)
    print(json.dumps({
        "cad_counts": cad_counts,
        "split_pair_totals": pref_stats["split_pair_totals"],
        "ad26_pair_count": pref_stats["ad26_pair_count"],
        "ad26_within_strict_count": pref_stats["ad26_within_strict_count"],
        "ad26_within_tie_count": pref_stats["ad26_within_tie_count"],
        "ad26_involving_total_count": pref_stats["ad26_involving_total_count"],
        "repo_overlap": leakage_report["repo_overlap"],
        "key_feat_parity_val": feat_parity_val["key_cols"],
        "output_files_mb": stats_summary["output_files_mb"],
        "elapsed_sec": stats_summary["elapsed_sec"],
    }, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
