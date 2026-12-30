# -*- coding: utf-8 -*-
"""Strict verifier for the AD micro_v3 pack.

This verifier reads the target train/val/test packs, the AD output, and the
sidecar provenance.  It never mutates either input pack and writes only
``out/verify_report.json``.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
ROOT = Path(r"E:\rwkk\tools")
TARGET = ROOT / "pcb-foundation" / "data" / "unified" / "micro_v3_pack"
LAYOUT_ROOT = ROOT / "pcb-layout-gen-lab"
if str(LAYOUT_ROOT) not in sys.path:
    sys.path.insert(0, str(LAYOUT_ROOT))
from src.layout_tensors import compute_sample_input_hash  # noqa: E402

SCHEMA_KEYS = [
    "board_id", "repo", "ic_ref", "family", "n_mov", "n_exit", "n_obs", "n_total",
    "anchor_hw", "node_feats_32", "node_type", "intrinsic_lw", "pad_span", "pin_xy",
    "pin_normal", "fixed_pose", "topo_feats", "flow_extra", "gnn_priors", "edges_u8",
    "y_gt", "z_gt", "anchor_layer", "pad_match_mode", "polarity_valid", "aux_pin_dot",
    "role_gt", "pairs", "chains", "chain_next_idx", "mov_refs", "split",
]


def _load(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def _norm_repo(value: Any) -> str:
    return str(value or "").strip().lower().rstrip("/").removesuffix(".git")


def _array_ok(value: Any, shape: Tuple[int, ...], dtype: str, finite: bool = True) -> bool:
    if not isinstance(value, np.ndarray) or value.shape != shape or str(value.dtype) != dtype:
        return False
    return (not finite) or bool(np.isfinite(value.astype(np.float64, copy=False)).all())


def _check_row(row: Dict[str, Any], index: int, issues: List[Dict[str, Any]]) -> None:
    def fail(code: str, detail: Any = "") -> None:
        issues.append({"row": index, "code": code, "detail": str(detail)})

    if list(row.keys()) != SCHEMA_KEYS:
        fail("field_set_or_order", list(row.keys()))
        if set(row.keys()) != set(SCHEMA_KEYS):
            return
    for key in ("board_id", "repo", "ic_ref", "family", "split"):
        if not isinstance(row.get(key), str):
            fail("scalar_type", key)
    for key in ("n_mov", "n_exit", "n_obs", "n_total", "anchor_layer"):
        if not isinstance(row.get(key), (int, np.integer)) or isinstance(row.get(key), bool):
            fail("scalar_type", key)
    n_mov, n_exit, n_obs, n_total = [int(row[k]) for k in ("n_mov", "n_exit", "n_obs", "n_total")]
    if n_total != 1 + n_mov + n_exit + n_obs:
        fail("n_total_contract", n_total)
    specs = {
        "anchor_hw": ((2,), "float32"),
        "node_feats_32": ((n_total, 32), "float32"),
        "node_type": ((n_total,), "uint8"),
        "intrinsic_lw": ((n_total, 2), "float32"),
        "pad_span": ((n_total,), "float32"),
        "pin_xy": ((n_total, 2), "float32"),
        "pin_normal": ((n_total, 2), "float32"),
        "fixed_pose": ((n_total, 5), "float32"),
        "topo_feats": ((n_total, 5), "float32"),
        "flow_extra": ((n_total, 6), "float32"),
        "gnn_priors": ((n_mov, 16), "float16"),
        "edges_u8": ((-1, 3), "uint8"),
        "y_gt": ((n_mov, 5), "float32"),
        "z_gt": ((n_mov,), "int64"),
        "pad_match_mode": ((n_mov,), "uint8"),
        "polarity_valid": ((n_mov,), "float32"),
        "aux_pin_dot": ((n_mov,), "float32"),
        "role_gt": ((n_mov,), "uint8"),
        "chain_next_idx": ((n_mov,), "int16"),
    }
    for key, (shape, dtype) in specs.items():
        if key == "edges_u8":
            value = row.get(key)
            ok = isinstance(value, np.ndarray) and value.ndim == 2 and value.shape[1] == 3 and str(value.dtype) == dtype
            if ok and len(value):
                if int(value[:, 1:].max()) >= n_total or int(value[:, 0].max()) >= 6:
                    fail("edge_bounds", key)
            if not ok:
                fail("array_shape_dtype", f"{key}: got={getattr(value, 'shape', None)}/{getattr(value, 'dtype', None)}")
            elif not np.isfinite(value.astype(np.float64)).all():
                fail("nonfinite", key)
            continue
        if not _array_ok(row.get(key), shape, dtype):
            fail("array_shape_dtype", f"{key}: got={getattr(row.get(key), 'shape', None)}/{getattr(row.get(key), 'dtype', None)} expected={shape}/{dtype}")
    if not isinstance(row.get("mov_refs"), list) or len(row["mov_refs"]) != n_mov or not all(isinstance(x, str) for x in row["mov_refs"]):
        fail("mov_refs_contract")
    if not isinstance(row.get("pairs"), list) or not all(isinstance(x, (list, tuple)) and len(x) == 2 for x in row["pairs"]):
        fail("pairs_contract")
    if not isinstance(row.get("chains"), list) or not all(isinstance(x, (list, tuple)) for x in row["chains"]):
        fail("chains_contract")
    for pair in row.get("pairs", []):
        if any(int(i) < 0 or int(i) >= n_mov for i in pair):
            fail("pair_bounds", pair)
    for chain in row.get("chains", []):
        if any(int(i) < 0 or int(i) >= n_mov for i in chain):
            fail("chain_bounds", chain)
    if isinstance(row.get("chain_next_idx"), np.ndarray):
        nxt = row["chain_next_idx"]
        if np.any((nxt < -1) | (nxt >= n_mov)):
            fail("chain_next_bounds")
    for key in ("anchor_hw", "node_feats_32", "intrinsic_lw", "pad_span", "pin_xy", "pin_normal", "fixed_pose", "topo_feats", "flow_extra", "gnn_priors", "edges_u8", "y_gt", "z_gt", "pad_match_mode", "polarity_valid", "aux_pin_dot", "role_gt", "chain_next_idx"):
        value = row.get(key)
        if isinstance(value, np.ndarray) and not np.isfinite(value.astype(np.float64)).all():
            fail("nonfinite", key)


REQUIRED_PCB_SOURCES = {"AD26_PCBSERVER_NATIVE", "AD26_PCBSERVER_NATIVE_V2"}
REQUIRED_SCH_SOURCES = {"AD26_SCHSERVER_NATIVE", "AD26_SCHSERVER_NATIVE_V2"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify AD micro_v3 pack against target schema.")
    parser.add_argument("--samples", type=Path, default=OUT / "ad_micro_train_v2.pkl")
    parser.add_argument("--prov", type=Path, default=OUT / "provenance_v2.json")
    parser.add_argument("--report", type=Path, default=OUT / "verify_report_v2.json")
    parser.add_argument("--mirror-report", type=Path, default=HERE / "verify_report_v2.json")
    args = parser.parse_args()

    sample_path = args.samples
    prov_path = args.prov
    issues: List[Dict[str, Any]] = []
    if not sample_path.exists():
        raise FileNotFoundError(sample_path)
    rows = _load(sample_path)
    provenance = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else []
    if not isinstance(rows, list):
        issues.append({"code": "pack_not_list"})
        rows = []
    if len(provenance) != len(rows):
        issues.append({"code": "provenance_length", "detail": f"{len(provenance)} != {len(rows)}"})
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            issues.append({"row": i, "code": "row_not_dict"})
            continue
        _check_row(row, i, issues)

    target_board_ids: set = set()
    target_repos: set = set()
    target_hashes: set = set()
    target_rows = 0
    for split in ("train", "val", "test"):
        path = TARGET / f"v3_layout_{split}.pkl"
        if not path.exists():
            issues.append({"code": "missing_target_split", "detail": str(path)})
            continue
        ref_rows = _load(path)
        target_rows += len(ref_rows)
        for ref in ref_rows:
            target_board_ids.add(str(ref.get("board_id", "")))
            if _norm_repo(ref.get("repo")):
                target_repos.add(_norm_repo(ref.get("repo")))
            try:
                target_hashes.add(compute_sample_input_hash(ref))
            except Exception as exc:
                issues.append({"code": "target_hash_error", "detail": type(exc).__name__})

    ad_board_ids = {str(r.get("board_id", "")) for r in rows if isinstance(r, dict)}
    ad_repos = {_norm_repo(r.get("repo")) for r in rows if isinstance(r, dict) and _norm_repo(r.get("repo"))}
    board_overlap = sorted(ad_board_ids & target_board_ids)
    repo_overlap = sorted(ad_repos & target_repos)
    if board_overlap:
        issues.append({"code": "board_overlap_target", "detail": board_overlap})
    if repo_overlap:
        issues.append({"code": "repo_overlap_target", "detail": repo_overlap})

    ad_hashes: List[str] = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        try:
            fp = compute_sample_input_hash(row)
            ad_hashes.append(fp)
            if fp in target_hashes:
                issues.append({"row": i, "code": "content_fingerprint_overlap_target", "detail": fp})
        except Exception as exc:
            issues.append({"row": i, "code": "content_hash_error", "detail": type(exc).__name__})
    if len(ad_hashes) != len(set(ad_hashes)):
        issues.append({"code": "duplicate_ad_content_fingerprint", "detail": len(ad_hashes) - len(set(ad_hashes))})

    prov_by_idx = {int(p.get("sample_index")): p for p in provenance if isinstance(p, dict) and "sample_index" in p}
    for i, row in enumerate(rows):
        p = prov_by_idx.get(i)
        if p is None:
            issues.append({"row": i, "code": "missing_provenance"})
            continue
        for key in ("board_id", "repo", "source_files", "geometry_source", "sch_geometry_source", "coordinate_units", "content_fingerprint"):
            if not p.get(key):
                issues.append({"row": i, "code": "incomplete_provenance", "detail": key})
        if p.get("board_id") != row.get("board_id") or p.get("ic_ref") != row.get("ic_ref"):
            issues.append({"row": i, "code": "provenance_row_mismatch"})
        if p.get("geometry_source") not in REQUIRED_PCB_SOURCES or p.get("sch_geometry_source") not in REQUIRED_SCH_SOURCES or p.get("coordinate_units") != "mm":
            issues.append({"row": i, "code": "provenance_geometry_gate"})

    board_counts = collections.Counter(str(r.get("board_id", "")) for r in rows if isinstance(r, dict))
    board_repos = {}
    for r in rows:
        if isinstance(r, dict):
            board_repos.setdefault(str(r.get("board_id", "")), str(r.get("repo", "")))
    per_board = [
        {"board_id": bid, "repo": board_repos.get(bid, ""), "rows": int(board_counts[bid])}
        for bid in sorted(board_counts)
    ]
    report = {
        "ok": not issues,
        "issues_count": len(issues),
        "issues": issues,
        "schema_keys": SCHEMA_KEYS,
        "target": {"rows": target_rows, "boards": len(target_board_ids), "repos": len(target_repos), "content_fingerprints": len(target_hashes)},
        "ad": {"rows": len(rows), "boards": len(ad_board_ids), "repos": len(ad_repos), "content_fingerprints": len(set(ad_hashes))},
        "overlap": {"board_ids": board_overlap, "repos": repo_overlap, "content_fingerprints": sorted(set(ad_hashes) & target_hashes)},
        "per_board": per_board,
        "provenance_rows": len(provenance),
        "family_distribution": dict(collections.Counter(str(r.get("family", "")) for r in rows if isinstance(r, dict))),
        "gnn_status_counts": dict(collections.Counter(str(p.get("gnn_status", "")) for p in provenance)),
        "geometry_source_counts": dict(collections.Counter(str(p.get("geometry_source", "")) for p in provenance)),
        "routed_stats": {
            "boards_with_tracks": len({p["board_id"] for p in provenance if int(p.get("tracks_count", 0)) > 0 or p.get("tracks_present")}),
            "boards_with_vias": len({p["board_id"] for p in provenance if int(p.get("vias_count", 0)) > 0 or p.get("vias_present")}),
            "rows_with_tracks": sum(1 for p in provenance if int(p.get("tracks_count", 0)) > 0 or p.get("tracks_present")),
            "rows_with_vias": sum(1 for p in provenance if int(p.get("vias_count", 0)) > 0 or p.get("vias_present")),
        },
        "route_dependent_fields": {
            "tracks": "V2 exports contain tracks; micro_v3 schema has no route-dependent field.",
            "vias": "V2 exports contain vias; micro_v3 schema has no route-dependent field.",
            "policy": "Rows are retained because the micro_v3 schema has no route-dependent field. Route-aware downstream tasks must filter to tracks_present/vias_present.",
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.report.with_suffix(args.report.suffix + ".tmp")
    report_text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    tmp.write_text(report_text, encoding="utf-8")
    os.replace(tmp, args.report)
    if args.mirror_report:
        args.mirror_report.parent.mkdir(parents=True, exist_ok=True)
        top_tmp = args.mirror_report.with_suffix(args.mirror_report.suffix + ".tmp")
        top_tmp.write_text(report_text, encoding="utf-8")
        os.replace(top_tmp, args.mirror_report)
    print(json.dumps({"ok": report["ok"], "issues": len(issues), "rows": len(rows), "boards": len(ad_board_ids), "repos": len(ad_repos)}, ensure_ascii=False))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
