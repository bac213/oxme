# -*- coding: utf-8 -*-
r"""Build Repo-Disjoint 3-CAD (KiCad + AD26 5-Gate + JLC v2 2x) Real-Rust GRPO Fixture Pack.

Outputs strictly under `--out-dir` (default: `next5_upgrade/micro/pack/`):
  - `v40_grpo_fixtures_3cad_train.pkl`
  - `v40_grpo_fixtures_3cad_val.pkl`
  - `v40_grpo_fixtures_3cad_stats.json`

Key Guarantees:
  1. Pure CPU (`CUDA_VISIBLE_DEVICES=-1`); NEVER touches local GPU.
  2. Strict ZERO-leakage assertions against:
       - `blind_200_v2test_pack.pkl`
       - `bench_100_fixtures.pkl`
       - KiCad locked `v3_layout_test.pkl`, `v3_layout_val.pkl`, `splits_v2.json` (test + val)
       - Canonical AD26 val repos (`repo_disjoint_split(..., val_frac=0.15, seed=261221)` / `micro_v39_*_3cad.pt`)
       - Canonical JLC val repos (`jlc_micro_val_v2.pkl`)
       - Codex visually flawed blacklist (`codex_visual_audit_boards.json["flawed_boards"]`)
  3. Reuses exact canonical `extract_canonical_fixture` + `_enrich_sample_from_board` (with frozen
     `subcircuit_gps_v2.onnx` GNN priors) + `build_strict_v2_clean_spec` so every KiCad, AD26, and JLC
     fixture matches the exact `PersistentRustPoolV35` / `eda-core-cli` `ROUTE3D` schema.
  4. Locks `--jlc-upsample 2` default (stored per-fixture as `cad_weight` and recorded in pack metadata;
     unique fixtures are preserved without duplication so `replace=False` batch sampling never collides).
  5. Optional real `eda-core-cli` smoke routing check across all 3 CAD domains (`--verify-rust`).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
if str(OXME_ROOT) not in sys.path:
    sys.path.insert(0, str(OXME_ROOT))
import paths as P  # noqa: E402

LAYOUT_LAB = P.CORE_MICRO_DIR
GNN_LAB = P.CORE_SENSE_DIR
DEFAULT_EDA_CLI = P.APP_EDA_CLI_EXE
DEFAULT_OUT_DIR = P.DS_MICRO_GRPO_DIR

SPLIT_SEED = 261221

for _p in (
    str(HERE),
    str(LAYOUT_LAB),
    str(P.DATA_OPS_DIR / "ad26" / "extract_micro"),
    str(P.DATA_OPS_DIR / "jlc" / "epro_scan"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.bench_rust_100 import (  # noqa: E402
    build_strict_eval_spec,
    evaluate_placement_on_fixture,
    extract_canonical_fixture,
    poses_from_gt,
)
from src.build_v3_pack import select_stratified_fixtures  # noqa: E402
from src.common import load_gnn_lab_module, resolve_v2_onnx_path  # noqa: E402
from src.eval_flow_and_critic import _enrich_sample_from_board, _make_ort_cpu_session, poses_to_mov_y  # noqa: E402
from train_flow_v35_grpo_joint import build_strict_v2_clean_spec  # noqa: E402
from micro_v40_utils import (  # noqa: E402
    VerifiedEdaCoreWorker,
    snap_flow_output_checked_p0c,
    verify_p0a_zero_phantom_edges,
    verify_p0b_gt_tamper_invariance,
    verify_z_rel_bottom_anchor_convention,
)


def norm_repo(repo: Any) -> str:
    return str(repo or "").strip().lower().rstrip("/").removesuffix(".git")


def norm_board_id(bid: Any) -> str:
    s = str(bid or "").strip().lower()
    return s[3:] if s.startswith("ad_") else s


def repo_disjoint_val_repos(items: List[Dict[str, Any]], val_frac: float = 0.15, seed: int = SPLIT_SEED) -> Set[str]:
    """Reproduce exact canonical `next4` deterministic repo-disjoint val split (`seed=261221`)."""
    repos = sorted({str(x.get("repo") or "").strip().lower() for x in items})
    rng = random.Random(seed)
    rng.shuffle(repos)
    n_val = max(1, int(round(len(repos) * val_frac)))
    return {norm_repo(r) for r in repos[:n_val] if r}


def deterministic_hash_is_val(repo_key: str, val_frac: float = 0.15) -> bool:
    """Deterministic fallback repo split for brand-new Wave-B boards not yet in `ad_micro_train_v22_5gate.pkl`."""
    h = int(hashlib.sha256(f"v40_waveb::{repo_key}".encode("utf-8")).hexdigest()[:8], 16)
    return (h / float(0xFFFFFFFF)) < float(val_frac)


def _sample_all_finite(sample: Dict[str, Any]) -> bool:
    for k in ("node_feats_32", "intrinsic_lw", "pad_span", "pin_xy", "pin_normal", "fixed_pose", "topo_feats", "flow_extra", "gnn_priors", "y_gt"):
        arr = sample.get(k)
        if arr is not None and not bool(np.all(np.isfinite(arr))):
            return False
    return True


def _extract_ad_board_worker(task: Tuple[str, Dict[str, Any], str, str]) -> List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], str]]:
    """Worker: convert one AD26 5-Gate board export into Rust-routable fixtures + clean BoardIR metadata."""
    bid, meta, exports_dir_str, gps_onnx_str = task
    import extract_ad_micro as AU  # local import inside worker

    folder = Path(exports_dir_str) / bid
    req = [folder / "ad26_pcb_geometry.json", folder / "ad26_sch_geometry.json", folder / "ad26_compiled_ir.json"]
    if not all(p.is_file() for p in req):
        return []
    try:
        b = AU.Board(folder)
        g, sch = b.g, b.sch
        if str(g.get("geometry_source") or "") not in AU.REQUIRED_PCB_SOURCES:
            return []
        if str(sch.get("geometry_source") or "") not in AU.REQUIRED_SCH_SOURCES:
            return []
        if sch.get("coordinate_units", "mm") != "mm":
            return []
        if len(g.get("board_outline_mm", [])) < AU.GATE_MIN_OUTLINE_POINTS:
            return []
        groups, _ = b.group()
        kept, _, _, _ = b.select(groups)
        kg = b.kept_geometry(kept)
        if len(kg.get("components", [])) < AU.GATE_MIN_COMPS or len(kg.get("pads", [])) < AU.GATE_MIN_PADS:
            return []

        board = AU._convert_ad_to_board_ir(kg, b.ir_refs, bid, req[0])
        gf = load_gnn_lab_module("graph_features")
        gf2 = load_gnn_lab_module("graph_features_v2")
        al2 = load_gnn_lab_module("auto_labeler_v2")

        preindexed = gf.build_board_net_index(board)
        gt_map = al2.auto_label_board_v2(board)
        comp_by_ref = {c.ref: c for c in board.components if not getattr(c, "dnp", False)}
        ic_pins_cache: Dict[str, Any] = {}

        trk_nets = {str(t.get("net") or "").strip() for t in (g.get("tracks") or []) if str(t.get("net") or "").strip()}
        pad_net_deg = collections.Counter(
            str(p.get("net") or "").strip() for p in (g.get("pads") or []) if str(p.get("net") or "").strip()
        )
        repo = str(meta.get("repo") or "").strip() or f"__ad_board__:{bid}"
        rec = {
            "board_id": bid,
            "repo": repo,
            "license_spdx": str(meta.get("license_spdx") or ""),
            "domain_tags": [str(meta["domain"])] if meta.get("domain") else [],
        }

        sess_gps = _make_ort_cpu_session(Path(gps_onnx_str), threads=1) if gps_onnx_str and Path(gps_onnx_str).is_file() else None
        out: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], str]] = []
        for ic in board.components:
            if ic.category != "IC" or ic.pin_count < 4 or getattr(ic, "dnp", False):
                continue
            if trk_nets:
                ic_multi_nets = {
                    str(p.net_name or "").strip()
                    for p in ic.pads
                    if str(p.net_name or "").strip() and pad_net_deg.get(str(p.net_name or "").strip(), 0) >= 2
                }
                if len(ic_multi_nets) >= 3 and (len(ic_multi_nets & trk_nets) / len(ic_multi_nets)) < 0.65:
                    continue
            fx = extract_canonical_fixture(
                board, rec, ic, gt_map, comp_by_ref, ic_pins_cache, gf.PASSIVE_CATS,
                filter_gt_colliding_obs=False,
            )
            if fx is None:
                continue
            if fx["usable_nm"].width() > 66_000_000 or fx["usable_nm"].height() > 66_000_000:
                continue
            spec_raw = build_strict_eval_spec(fx)
            spec_v2, _ = build_strict_v2_clean_spec(fx, spec_raw)
            if len(spec_v2["connections_spec"]) == 0:
                continue
            samp = _enrich_sample_from_board(fx, board, gf2, preindexed, sess_gps, sch_pls=None)
            samp.pop("gps_cache", None)
            if not _sample_all_finite(samp):
                continue
            out.append((fx, samp, spec_raw, spec_v2))
        return out
    except Exception:
        return []


def _extract_jlc_board_worker(task: Tuple[str, Dict[str, Any], str, str]) -> List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]]:
    """Worker: convert one JLC Gate-5 clean board export into Rust-routable fixtures."""
    bid, qinfo, exports_dir_str, gps_onnx_str = task
    import extract_ad_micro as AU
    from extract_jlc_macro_and_micro import _adapt_jlc_for_extractors
    from extract_jlc_v2_all import is_autorouter_pcb

    pf = Path(exports_dir_str) / bid / "jlc_pcb_geometry.json"
    if not pf.is_file():
        return []
    try:
        jlc_pcb = json.loads(pf.read_text(encoding="utf-8"))
        is_ar, _ = is_autorouter_pcb(jlc_pcb)
        if is_ar:
            return []
        g, _, ir = _adapt_jlc_for_extractors(jlc_pcb, flip_y_for_micro=True)
        ir_refs = {c["ref"]: c for c in ir["sheets"][0]["components"]}
        board = AU._convert_ad_to_board_ir(g, ir_refs, bid, pf)

        gf = load_gnn_lab_module("graph_features")
        gf2 = load_gnn_lab_module("graph_features_v2")
        al2 = load_gnn_lab_module("auto_labeler_v2")

        preindexed = gf.build_board_net_index(board)
        gt_map = al2.auto_label_board_v2(board)
        comp_by_ref = {c.ref: c for c in board.components if not getattr(c, "dnp", False)}
        ic_pins_cache: Dict[str, Any] = {}

        trk_nets = {str(t.get("net") or "").strip() for t in (g.get("tracks") or []) if str(t.get("net") or "").strip()}
        pad_net_deg = collections.Counter(
            str(p.get("net") or "").strip() for p in (g.get("pads") or []) if str(p.get("net") or "").strip()
        )
        repo = str(qinfo.get("repo") or "").strip() or f"__jlc_board__:{bid}"
        rec = {
            "board_id": bid,
            "repo": repo,
            "license_spdx": str(qinfo.get("license") or ""),
            "domain_tags": [],
        }

        sess_gps = _make_ort_cpu_session(Path(gps_onnx_str), threads=1) if gps_onnx_str and Path(gps_onnx_str).is_file() else None
        out: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
        for ic in board.components:
            if ic.category != "IC" or ic.pin_count < 4 or getattr(ic, "dnp", False):
                continue
            if trk_nets:
                ic_multi_nets = {
                    str(p.net_name or "").strip()
                    for p in ic.pads
                    if str(p.net_name or "").strip() and pad_net_deg.get(str(p.net_name or "").strip(), 0) >= 2
                }
                if len(ic_multi_nets) >= 3 and (len(ic_multi_nets & trk_nets) / len(ic_multi_nets)) < 0.65:
                    continue
            fx = extract_canonical_fixture(
                board, rec, ic, gt_map, comp_by_ref, ic_pins_cache, gf.PASSIVE_CATS,
                filter_gt_colliding_obs=False,
            )
            if fx is None:
                continue
            if fx["usable_nm"].width() > 66_000_000 or fx["usable_nm"].height() > 66_000_000:
                continue
            spec_raw = build_strict_eval_spec(fx)
            spec_v2, _ = build_strict_v2_clean_spec(fx, spec_raw)
            if len(spec_v2["connections_spec"]) == 0:
                continue
            samp = _enrich_sample_from_board(fx, board, gf2, preindexed, sess_gps, sch_pls=None)
            samp.pop("gps_cache", None)
            if not _sample_all_finite(samp):
                continue
            out.append((fx, samp, spec_raw, spec_v2))
        return out
    except Exception:
        return []


def _select_stratified_pack_items(
    items: List[Dict[str, Any]],
    cap: int,
) -> List[Dict[str, Any]]:
    if cap <= 0 or len(items) <= cap:
        return list(items)
    by_fid = {it["fx"]["fixture_id"]: it for it in items}
    picked_fxs = select_stratified_fixtures([it["fx"] for it in items], target_n=cap)
    return [by_fid[fx["fixture_id"]] for fx in picked_fxs if fx["fixture_id"] in by_fid]


def load_leakage_sentinels(
    blind200_path: Path,
    bench100_path: Path,
    k_val_path: Path,
    k_test_path: Path,
    splits_v2_path: Path,
    ad_micro_pkl: Path,
    jlc_val_pkl: Path,
    codex_audit_path: Path,
) -> Dict[str, Set[str]]:
    """Load ALL frozen test/val/flawed sentinel repo & board sets for hard zero-leakage assertions."""
    sentinels: Dict[str, Set[str]] = {
        "blind200_repos": set(),
        "blind200_boards": set(),
        "bench100_repos": set(),
        "bench100_boards": set(),
        "k_test_repos": set(),
        "k_test_boards": set(),
        "k_val_repos": set(),
        "k_val_boards": set(),
        "ad_val_repos": set(),
        "jlc_val_repos": set(),
        "codex_gold_boards": set(),
        "codex_flawed_boards": set(),
    }

    if blind200_path.is_file():
        for it in pickle.load(blind200_path.open("rb")):
            fx = it["fx"]
            if fx.get("repo"):
                sentinels["blind200_repos"].add(norm_repo(fx["repo"]))
            if fx.get("board_id"):
                sentinels["blind200_boards"].add(norm_board_id(fx["board_id"]))

    if bench100_path.is_file():
        for fx in pickle.load(bench100_path.open("rb")):
            if fx.get("repo"):
                sentinels["bench100_repos"].add(norm_repo(fx["repo"]))
            if fx.get("board_id"):
                sentinels["bench100_boards"].add(norm_board_id(fx["board_id"]))

    if k_test_path.is_file():
        for s in pickle.load(k_test_path.open("rb")):
            if s.get("repo"):
                sentinels["k_test_repos"].add(norm_repo(s["repo"]))
            if s.get("board_id"):
                sentinels["k_test_boards"].add(norm_board_id(s["board_id"]))

    if k_val_path.is_file():
        for s in pickle.load(k_val_path.open("rb")):
            if s.get("repo"):
                sentinels["k_val_repos"].add(norm_repo(s["repo"]))
            if s.get("board_id"):
                sentinels["k_val_boards"].add(norm_board_id(s["board_id"]))

    if splits_v2_path.is_file():
        sp = json.loads(splits_v2_path.read_text(encoding="utf-8"))
        sentinels["k_test_repos"] |= {norm_repo(r) for r in sp["repo_splits"]["test"] if r}
        sentinels["k_test_boards"] |= {norm_board_id(b) for b in sp["board_splits"]["test"] if b}
        sentinels["k_val_repos"] |= {norm_repo(r) for r in sp["repo_splits"]["val"] if r}
        sentinels["k_val_boards"] |= {norm_board_id(b) for b in sp["board_splits"]["val"] if b}

    if ad_micro_pkl.is_file():
        ad_all = pickle.load(ad_micro_pkl.open("rb"))
        sentinels["ad_val_repos"] = repo_disjoint_val_repos(ad_all, val_frac=0.15, seed=SPLIT_SEED)

    if jlc_val_pkl.is_file():
        jlc_va = pickle.load(jlc_val_pkl.open("rb"))
        sentinels["jlc_val_repos"] = {norm_repo(r.get("repo", "")) for r in jlc_va if r.get("repo")}

    if codex_audit_path.is_file():
        aud = json.loads(codex_audit_path.read_text(encoding="utf-8"))
        sentinels["codex_gold_boards"] = {norm_board_id(k) for k in aud.get("gold_boards", {})}
        sentinels["codex_flawed_boards"] = {norm_board_id(k) for k in aud.get("flawed_boards", {})}

    return sentinels


def verify_zero_leakage(
    train_items: List[Dict[str, Any]],
    val_items: List[Dict[str, Any]],
    sentinels: Dict[str, Set[str]],
) -> Dict[str, Any]:
    """Run hard repo- and board-level zero-leakage assertions; raise AssertionError on ANY overlap."""
    tr_repos = {norm_repo(it["fx"].get("repo", "")) for it in train_items if it["fx"].get("repo")}
    tr_boards = {norm_board_id(it["fx"].get("board_id", "")) for it in train_items if it["fx"].get("board_id")}
    va_repos = {norm_repo(it["fx"].get("repo", "")) for it in val_items if it["fx"].get("repo")}
    va_boards = {norm_board_id(it["fx"].get("board_id", "")) for it in val_items if it["fx"].get("board_id")}

    tr_non_kicad_boards = {
        norm_board_id(it["fx"].get("board_id", ""))
        for it in train_items
        if it.get("cad_source") != "kicad" and it["fx"].get("board_id")
    }
    va_non_kicad_boards = {
        norm_board_id(it["fx"].get("board_id", ""))
        for it in val_items
        if it.get("cad_source") != "kicad" and it["fx"].get("board_id")
    }

    checks = {
        "train_vs_blind200_repos": len(tr_repos & sentinels["blind200_repos"]),
        "train_vs_blind200_boards": len(tr_boards & sentinels["blind200_boards"]),
        "train_vs_bench100_repos": len(tr_repos & sentinels["bench100_repos"]),
        "train_vs_bench100_boards": len(tr_boards & sentinels["bench100_boards"]),
        "train_vs_kicad_test_repos": len(tr_repos & sentinels["k_test_repos"]),
        "train_vs_kicad_test_boards": len(tr_boards & sentinels["k_test_boards"]),
        "train_vs_kicad_val_repos": len(tr_repos & sentinels["k_val_repos"]),
        "train_vs_kicad_val_boards": len(tr_boards & sentinels["k_val_boards"]),
        "train_vs_ad_val_repos": len(tr_repos & sentinels["ad_val_repos"]),
        "train_vs_jlc_val_repos": len(tr_repos & sentinels["jlc_val_repos"]),
        "train_vs_pack_val_repos": len(tr_repos & va_repos),
        "train_vs_pack_val_boards": len(tr_boards & va_boards),
        "val_vs_blind200_repos": len(va_repos & sentinels["blind200_repos"]),
        "val_vs_blind200_boards": len(va_boards & sentinels["blind200_boards"]),
        "val_vs_bench100_repos": len(va_repos & sentinels["bench100_repos"]),
        "val_vs_bench100_boards": len(va_boards & sentinels["bench100_boards"]),
        "val_vs_kicad_test_repos": len(va_repos & sentinels["k_test_repos"]),
        "val_vs_kicad_test_boards": len(va_boards & sentinels["k_test_boards"]),
        "train_non_kicad_vs_codex_flawed": len(tr_non_kicad_boards & sentinels["codex_flawed_boards"]),
        "val_non_kicad_vs_codex_flawed": len(va_non_kicad_boards & sentinels["codex_flawed_boards"]),
    }
    bad = {k: v for k, v in checks.items() if v > 0}
    if bad:
        raise AssertionError(f"ZERO-LEAKAGE CHECK FAILED: {bad}")
    return {
        "all_zero_leakage_passed": True,
        "overlap_counts": checks,
        "train_unique_repos": len(tr_repos),
        "train_unique_boards": len(tr_boards),
        "val_unique_repos": len(va_repos),
        "val_unique_boards": len(va_boards),
    }


def _verify_rust_smoke(items: List[Dict[str, Any]], eda_cli: Path, per_cad: int = 2) -> List[Dict[str, Any]]:
    """Run real `VerifiedEdaCoreWorker` (`VERIFY_V1` + P0-C pre-swap legalizer) smoke evaluation per CAD."""
    if per_cad <= 0 or not eda_cli.is_file():
        return []
    by_cad: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for it in items:
        by_cad[str(it.get("cad_source", "unknown"))].append(it)
    sample_items: List[Dict[str, Any]] = []
    for cad in ("kicad", "ad26", "jlc"):
        sample_items.extend(by_cad[cad][:per_cad])
    if not sample_items:
        return []

    results: List[Dict[str, Any]] = []
    with VerifiedEdaCoreWorker(eda_cli, frame_timeout_sec=20.0) as worker:
        assert worker.ping(), f"VerifiedEdaCoreWorker ping failed: {eda_cli}"
        for it in sample_items:
            fx = it["fx"]
            sp2 = it["strict_spec_v2"]
            gt_poses = poses_from_gt(fx)
            y_gt = poses_to_mov_y(fx, gt_poses)
            leg_poses, _, leg_info = snap_flow_output_checked_p0c(
                fx, y_gt, legalize=True, enforce_polarity=True, force_anchor_layer=False, enforce_chains=True
            )
            ev = evaluate_placement_on_fixture(
                worker,
                fx,
                leg_poses,
                mode="strict",
                strict_spec=sp2,
                proj_disp_mm=float(leg_info["proj_disp_mm"]),
                legalize_ok=(leg_info["status"] == "ok"),
            )
            results.append(
                {
                    "cad_source": it["cad_source"],
                    "fixture_id": fx["fixture_id"],
                    "family": fx["family"],
                    "n_parts": len(fx["parts"]),
                    "legalize_status": leg_info["status"],
                    "proj_disp_p0c_mm": round(float(leg_info["proj_disp_mm"]), 3),
                    "resolved_conns": int(ev["resolved_conns"]),
                    "total_conns": int(ev["total_conns"]),
                    "resolved_ratio": round(float(ev["resolved_ratio"]), 4),
                    "num_vias": int(ev["num_vias"]),
                    "wirelength_mm": round(float(ev["wirelength_mm"]), 2),
                    "strict_feasible_300um": bool(ev["strict_feasible_300um"]),
                    "reward_strict": round(float(ev["reward_strict"]), 4),
                }
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Build repo-disjoint 3-CAD real-Rust GRPO fixture pack for Micro v4.0.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--kicad-grpo-train", type=Path, default=P.DS_MICRO_GRPO_DIR / "v3_grpo_fixtures_train.pkl")
    parser.add_argument("--kicad-grpo-val", type=Path, default=P.DS_MICRO_GRPO_DIR / "v3_grpo_fixtures_val.pkl")
    parser.add_argument("--ad-manifest", type=Path, default=P.DS_RAW_CAD_DIR / "ad26_manifests" / "ad26_v22_5gate_quality_manifest.json")
    parser.add_argument("--ad-exports-dir", type=Path, default=P.DS_RAW_CAD_DIR / "ad26_exports")
    parser.add_argument("--ad-micro-pkl", type=Path, default=P.DS_MICRO_DIR / "ad_micro_train_v22_5gate.pkl")
    parser.add_argument("--jlc-scan-dir", type=Path, default=P.DS_RAW_CAD_DIR / "jlc_raw" / "epro_scan")
    parser.add_argument("--jlc-micro-val-pkl", type=Path, default=P.DS_MICRO_DIR / "jlc_micro_val_v2.pkl")
    parser.add_argument("--codex-audit", type=Path, default=P.DS_RAG_V3_OUT_DIR / "codex_visual_audit_boards.json")
    parser.add_argument("--blind200-pkl", type=Path, default=P.DS_MICRO_BENCHMARKS_DIR / "blind_200_v2test_pack.pkl")
    parser.add_argument("--bench100-pkl", type=Path, default=P.DS_MICRO_BENCHMARKS_DIR / "bench_100_fixtures.pkl")
    parser.add_argument("--kicad-val-pkl", type=Path, default=P.DS_MICRO_DIR / "v3_layout_val.pkl")
    parser.add_argument("--kicad-test-pkl", type=Path, default=P.DS_MICRO_DIR / "v3_layout_test.pkl")
    parser.add_argument("--splits-v2", type=Path, default=P.DS_SENSE_DIR / "splits_v2.json")
    parser.add_argument("--eda-cli", type=Path, default=DEFAULT_EDA_CLI)
    parser.add_argument("--jlc-upsample", type=int, default=2, help="Locked default JLC upsampling weight (default=2).")
    parser.add_argument("--kicad-train-cap", type=int, default=0, help="0 = keep all KiCad GRPO train fixtures.")
    parser.add_argument("--kicad-val-cap", type=int, default=0, help="0 = keep all KiCad GRPO val fixtures.")
    parser.add_argument("--ad-train-cap", type=int, default=280)
    parser.add_argument("--ad-val-cap", type=int, default=40)
    parser.add_argument("--jlc-train-cap", type=int, default=160)
    parser.add_argument("--jlc-val-cap", type=int, default=24)
    parser.add_argument("--max-ad-boards", type=int, default=0, help="Optional cap on AD26 boards scanned (0 = all).")
    parser.add_argument("--max-jlc-boards", type=int, default=0, help="Optional cap on JLC boards scanned (0 = all).")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify-rust", type=int, default=2, help="Real eda-core-cli smoke fixtures per CAD (0 to skip).")
    parser.add_argument("--dry-run-cpu", action="store_true", help="Fast smoke build on capped AD26/JLC boards with full leakage audit.")
    args = parser.parse_args()

    if args.jlc_upsample < 1:
        raise ValueError(f"--jlc-upsample must be >= 1, got {args.jlc_upsample}")

    if args.dry_run_cpu:
        args.kicad_train_cap = args.kicad_train_cap or 16
        args.kicad_val_cap = args.kicad_val_cap or 6
        args.ad_train_cap = min(args.ad_train_cap, 12)
        args.ad_val_cap = min(args.ad_val_cap, 6)
        args.jlc_train_cap = min(args.jlc_train_cap, 12)
        args.jlc_val_cap = min(args.jlc_val_cap, 6)
        args.max_ad_boards = args.max_ad_boards or 45
        args.max_jlc_boards = args.max_jlc_boards or 45
        args.workers = min(args.workers, 4)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gps_onnx = resolve_v2_onnx_path()
    gps_onnx_str = str(gps_onnx) if (gps_onnx is not None and gps_onnx.is_file()) else ""

    sentinels = load_leakage_sentinels(
        blind200_path=args.blind200_pkl,
        bench100_path=args.bench100_pkl,
        k_val_path=args.kicad_val_pkl,
        k_test_path=args.kicad_test_pkl,
        splits_v2_path=args.splits_v2,
        ad_micro_pkl=args.ad_micro_pkl,
        jlc_val_pkl=args.jlc_micro_val_pkl,
        codex_audit_path=args.codex_audit,
    )
    forbidden_all_test_repos = sentinels["blind200_repos"] | sentinels["bench100_repos"] | sentinels["k_test_repos"]
    forbidden_all_test_boards = sentinels["blind200_boards"] | sentinels["bench100_boards"] | sentinels["k_test_boards"]
    forbidden_kicad_val_repos = sentinels["k_val_repos"]
    forbidden_kicad_val_boards = sentinels["k_val_boards"]

    print(
        f"[3CAD-GRPO-Pack] dry_run={args.dry_run_cpu} jlc_upsample={args.jlc_upsample} workers={args.workers} | "
        f"sentinels: blind200={len(sentinels['blind200_repos'])}r bench100={len(sentinels['bench100_repos'])}r "
        f"k_te={len(sentinels['k_test_repos'])}r k_va={len(sentinels['k_val_repos'])}r "
        f"ad_va={len(sentinels['ad_val_repos'])}r jlc_va={len(sentinels['jlc_val_repos'])}r "
        f"flawed={len(sentinels['codex_flawed_boards'])}b gold={len(sentinels['codex_gold_boards'])}b",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1. KiCad existing GRPO fixtures (strict-v2 cleaned & audited)
    # ------------------------------------------------------------------
    kicad_train: List[Dict[str, Any]] = []
    kicad_val: List[Dict[str, Any]] = []
    kicad_all_repos: Set[str] = set()
    phantom_removed = {"kicad_train": 0, "kicad_val": 0}

    for split_key, src_path, dst_list, cap in (
        ("kicad_train", args.kicad_grpo_train, kicad_train, args.kicad_train_cap),
        ("kicad_val", args.kicad_grpo_val, kicad_val, args.kicad_val_cap),
    ):
        raw = pickle.load(src_path.open("rb"))
        for it in raw:
            fx = it["fx"]
            rn = norm_repo(fx.get("repo", ""))
            bn = norm_board_id(fx.get("board_id", ""))
            if rn in forbidden_all_test_repos or bn in forbidden_all_test_boards:
                continue
            if split_key == "kicad_train" and (rn in forbidden_kicad_val_repos or bn in forbidden_kicad_val_boards):
                continue
            sp2, rem = build_strict_v2_clean_spec(fx, it.get("strict_spec"))
            phantom_removed[split_key] += rem
            if not sp2["connections_spec"]:
                continue
            samp_clean = {k: v for k, v in it["sample"].items() if k != "gps_cache"}
            dst_list.append(
                {
                    "fx": fx,
                    "sample": samp_clean,
                    "strict_spec": it["strict_spec"],
                    "strict_spec_v2": sp2,
                    "cad_source": "kicad",
                    "cad_weight": 1.0,
                    "is_codex_gold": bn in sentinels["codex_gold_boards"],
                    "repo_norm": rn,
                }
            )
            if rn:
                kicad_all_repos.add(rn)
        if cap > 0 and len(dst_list) > cap:
            sel = _select_stratified_pack_items(dst_list, cap)
            dst_list[:] = sel

    print(
        f"[1/3 KiCad] train={len(kicad_train)} val={len(kicad_val)} "
        f"(phantom_edges_removed: tr={phantom_removed['kicad_train']} va={phantom_removed['kicad_val']})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. AD26 5-Gate routable fixtures (strictly split by canonical ad_val_repos)
    # ------------------------------------------------------------------
    import extract_ad_micro as AU

    ad_meta = AU._load_board_meta()
    qman_ad = json.loads(args.ad_manifest.read_text(encoding="utf-8"))
    qman_ad_boards = qman_ad.get("boards", qman_ad)
    ad_known_tr_repos: Set[str] = set()
    if args.ad_micro_pkl.is_file():
        for r in pickle.load(args.ad_micro_pkl.open("rb")):
            rn = norm_repo(r.get("repo", ""))
            if rn and rn not in sentinels["ad_val_repos"]:
                ad_known_tr_repos.add(rn)

    ad_val_board_tasks: List[Tuple[str, Dict[str, Any], str, str]] = []
    ad_tr_board_tasks: List[Tuple[str, Dict[str, Any], str, str]] = []
    ad_repos_seen: Set[str] = set()

    for bid in sorted(qman_ad_boards.keys()):
        qinfo = qman_ad_boards[bid]
        if not qinfo or not qinfo.get("accepted"):
            continue
        bn = norm_board_id(bid)
        if bn in sentinels["codex_flawed_boards"] or bn in forbidden_all_test_boards or bn in forbidden_kicad_val_boards:
            continue
        meta = ad_meta.get(bid, {})
        rn = norm_repo(meta.get("repo") or f"__ad_board__:{bid}")
        if rn in forbidden_all_test_repos or rn in forbidden_kicad_val_repos or rn in kicad_all_repos or rn in sentinels["jlc_val_repos"]:
            continue
        ad_repos_seen.add(rn)
        is_val = (rn in sentinels["ad_val_repos"]) or (rn not in ad_known_tr_repos and deterministic_hash_is_val(rn, 0.15))
        task = (bid, meta, str(args.ad_exports_dir), gps_onnx_str)
        if is_val:
            ad_val_board_tasks.append(task)
        else:
            ad_tr_board_tasks.append(task)

    if args.max_ad_boards > 0:
        n_v = max(1, min(len(ad_val_board_tasks), max(8, args.max_ad_boards // 3)))
        n_t = max(1, min(len(ad_tr_board_tasks), args.max_ad_boards - n_v))
        ad_val_board_tasks = ad_val_board_tasks[:n_v]
        ad_tr_board_tasks = ad_tr_board_tasks[:n_t]

    def _run_pool(fn, tasks: List[Any], label: str) -> List[Any]:
        if not tasks:
            return []
        t_s = time.perf_counter()
        out_all: List[Any] = []
        n_w = max(1, min(args.workers, len(tasks)))
        if n_w == 1:
            for t in tasks:
                out_all.extend(fn(t))
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
                for res in ex.map(fn, tasks, chunksize=4):
                    out_all.extend(res)
        print(f"  [{label}] scanned {len(tasks)} boards -> {len(out_all)} candidate fixtures in {time.perf_counter()-t_s:.1f}s", flush=True)
        return out_all

    ad_tr_raw = _run_pool(_extract_ad_board_worker, ad_tr_board_tasks, "AD26-train")
    ad_va_raw = _run_pool(_extract_ad_board_worker, ad_val_board_tasks, "AD26-val")

    def _wrap_items(raw_list: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]], cad: str, weight: float) -> List[Dict[str, Any]]:
        wrapped = []
        for fx, samp, sp_raw, sp2 in raw_list:
            bn = norm_board_id(fx.get("board_id", ""))
            rn = norm_repo(fx.get("repo", ""))
            wrapped.append(
                {
                    "fx": fx,
                    "sample": samp,
                    "strict_spec": sp_raw,
                    "strict_spec_v2": sp2,
                    "cad_source": cad,
                    "cad_weight": float(weight),
                    "is_codex_gold": bn in sentinels["codex_gold_boards"],
                    "repo_norm": rn,
                }
            )
        return wrapped

    ad_train = _select_stratified_pack_items(_wrap_items(ad_tr_raw, "ad26", 1.0), args.ad_train_cap)
    ad_val = _select_stratified_pack_items(_wrap_items(ad_va_raw, "ad26", 1.0), args.ad_val_cap)
    print(f"[2/3 AD26] selected train={len(ad_train)} (from {len(ad_tr_raw)}) val={len(ad_val)} (from {len(ad_va_raw)})", flush=True)

    # ------------------------------------------------------------------
    # 3. JLC v2 Gate-5 routable fixtures (strictly split by jlc_val_repos, locked 2x weight)
    # ------------------------------------------------------------------
    from extract_jlc_macro_and_micro import _split_by_repo

    qman_jlc = json.loads((args.jlc_scan_dir / "jlc_v1_quality_manifest.json").read_text(encoding="utf-8"))["boards"]
    jlc_exports_dir = args.jlc_scan_dir / "exports"
    jlc_tr_board_tasks: List[Tuple[str, Dict[str, Any], str, str]] = []
    jlc_va_board_tasks: List[Tuple[str, Dict[str, Any], str, str]] = []

    for bid in sorted(qman_jlc.keys()):
        qinfo = qman_jlc[bid]
        if not qinfo or not qinfo.get("accepted"):
            continue
        bn = norm_board_id(bid)
        if bn in sentinels["codex_flawed_boards"] or bn in forbidden_all_test_boards or bn in forbidden_kicad_val_boards:
            continue
        repo_raw = str(qinfo.get("repo") or "").strip()
        rn = norm_repo(repo_raw or f"__jlc_board__:{bid}")
        if (
            rn in forbidden_all_test_repos
            or rn in forbidden_kicad_val_repos
            or rn in kicad_all_repos
            or rn in ad_repos_seen
            or rn in sentinels["ad_val_repos"]
        ):
            continue
        is_val = (rn in sentinels["jlc_val_repos"]) or (_split_by_repo(repo_raw, bid, val_frac=0.15) == "val")
        task = (bid, qinfo, str(jlc_exports_dir), gps_onnx_str)
        if is_val:
            jlc_va_board_tasks.append(task)
        else:
            jlc_tr_board_tasks.append(task)

    if args.max_jlc_boards > 0:
        n_v = max(1, min(len(jlc_va_board_tasks), max(8, args.max_jlc_boards // 3)))
        n_t = max(1, min(len(jlc_tr_board_tasks), args.max_jlc_boards - n_v))
        jlc_va_board_tasks = jlc_va_board_tasks[:n_v]
        jlc_tr_board_tasks = jlc_tr_board_tasks[:n_t]

    jlc_tr_raw = _run_pool(_extract_jlc_board_worker, jlc_tr_board_tasks, "JLC-train")
    jlc_va_raw = _run_pool(_extract_jlc_board_worker, jlc_va_board_tasks, "JLC-val")

    jlc_train = _select_stratified_pack_items(_wrap_items(jlc_tr_raw, "jlc", float(args.jlc_upsample)), args.jlc_train_cap)
    jlc_val = _select_stratified_pack_items(_wrap_items(jlc_va_raw, "jlc", 1.0), args.jlc_val_cap)
    print(
        f"[3/3 JLC] selected train={len(jlc_train)} (weight={args.jlc_upsample}x, effective={len(jlc_train)*args.jlc_upsample}, from {len(jlc_tr_raw)}) "
        f"val={len(jlc_val)} (from {len(jlc_va_raw)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. Combine, deduplicate fixture_ids, HARD ZERO-LEAKAGE AUDIT, and Real Rust Smoke!
    # ------------------------------------------------------------------
    def _dedup(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen: Set[str] = set()
        out = []
        for it in items:
            fid = str(it["fx"]["fixture_id"])
            if fid not in seen:
                seen.add(fid)
                out.append(it)
        return out

    train_all = _dedup(kicad_train + ad_train + jlc_train)
    val_all = _dedup(kicad_val + ad_val + jlc_val)
    assert len(train_all) > 0 and len(val_all) > 0, "Empty train or val 3-CAD GRPO pack!"

    leakage_audit = verify_zero_leakage(train_all, val_all, sentinels)
    print(f"[ZERO-LEAKAGE AUDIT PASSED] {json.dumps(leakage_audit)}", flush=True)

    # S5 P0-A (0 phantom 2-hop edges), P0-B (0/N GT-tamper SHA-256 diffs), and bottom-anchor z_rel audits
    p0a_audit = verify_p0a_zero_phantom_edges(train_all + val_all)
    p0b_audit = verify_p0b_gt_tamper_invariance(train_all + val_all, max_check=40)
    zrel_audit = verify_z_rel_bottom_anchor_convention([it["sample"] for it in (train_all + val_all)])
    s5_integrity_audit = {
        "p0a_phantom_edges": p0a_audit,
        "p0b_gt_tamper": p0b_audit,
        "z_rel_bottom_anchor": zrel_audit,
    }
    print(f"[S5 INTEGRITY AUDIT PASSED] {json.dumps(s5_integrity_audit)}", flush=True)

    rust_smoke = _verify_rust_smoke(train_all, args.eda_cli, per_cad=args.verify_rust)
    if rust_smoke:
        print(f"[REAL RUST VERIFY_V1 SMOKE PASSED] {len(rust_smoke)} fixtures routed via {args.eda_cli.name}:", flush=True)
        for r in rust_smoke:
            print(
                f"  [{r['cad_source']:5s}] {r['fixture_id'][:44]:44s} n={r['n_parts']:2d} leg={r['legalize_status']} "
                f"cu={r['resolved_conns']}/{r['total_conns']} ({r['resolved_ratio']:.3f}) "
                f"vias={r['num_vias']} wl={r['wirelength_mm']:.1f}mm disp={r['proj_disp_p0c_mm']:.2f}mm "
                f"feas={r['strict_feasible_300um']} R={r['reward_strict']:+.3f}",
                flush=True,
            )

    train_path = args.out_dir / "v40_grpo_fixtures_3cad_train.pkl"
    val_path = args.out_dir / "v40_grpo_fixtures_3cad_val.pkl"
    stats_path = args.out_dir / "v40_grpo_fixtures_3cad_stats.json"

    for p, obj in ((train_path, train_all), (val_path, val_all)):
        tmp = p.with_suffix(".pkl.tmp")
        with tmp.open("wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, p)

    def _cad_breakdown(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_cad = collections.Counter(it["cad_source"] for it in items)
        by_fam = collections.Counter(it["fx"]["family"] for it in items)
        eff_w = sum(float(it.get("cad_weight", 1.0)) for it in items)
        gold_n = sum(1 for it in items if it.get("is_codex_gold"))
        return {
            "total_unique": len(items),
            "effective_weighted_count": round(eff_w, 1),
            "by_cad": dict(by_cad),
            "by_family": dict(by_fam),
            "codex_gold_count": gold_n,
        }

    stats = {
        "generated_at_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "dry_run_cpu": bool(args.dry_run_cpu),
        "jlc_upsample": int(args.jlc_upsample),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "train_pkl": str(train_path),
        "val_pkl": str(val_path),
        "train_size_mb": round(train_path.stat().st_size / (1024.0 * 1024.0), 3),
        "val_size_mb": round(val_path.stat().st_size / (1024.0 * 1024.0), 3),
        "train": _cad_breakdown(train_all),
        "val": _cad_breakdown(val_all),
        "leakage_audit": leakage_audit,
        "s5_integrity_audit": s5_integrity_audit,
        "rust_smoke": rust_smoke,
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[3CAD-GRPO-Pack DONE in {stats['elapsed_sec']}s] "
        f"train={stats['train']['by_cad']} (eff={stats['train']['effective_weighted_count']}) | "
        f"val={stats['val']['by_cad']} -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
