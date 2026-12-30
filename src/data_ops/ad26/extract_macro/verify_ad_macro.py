# -*- coding: utf-8 -*-
"""Verify the AD26 BoardFlow macro package against the frozen target schema."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

import torch

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"
OUTPUT_PACK = OUT_DIR / "ad_macro_boardflow_v1.pt.gz"
AUDIT_PATH = OUT_DIR / "extraction_audit.json"
TARGET_PACK = Path(r"E:\rwkk\tools\pcb-foundation\data\unified\macro_boardflow_v1\boardflow_macro_v1.pt.gz")
REPORT_PATH = HERE / "verify_report.json"


def load_bundle(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rb") as f:
        return torch.load(f, map_location="cpu", weights_only=False)


def tensor_dtype(value: Any) -> str:
    return str(value.dtype) if isinstance(value, torch.Tensor) else type(value).__name__


def validate_split(
    split_name: str,
    value: Dict[str, Any],
    target_value: Dict[str, Any],
    issues: List[str],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {"split": split_name, "num_boards": int(value.get("num_boards", -1))}
    expected_keys = set(target_value.keys())
    actual_keys = set(value.keys())
    if actual_keys != expected_keys:
        issues.append(f"{split_name}:field_set_mismatch:missing={sorted(expected_keys-actual_keys)}:extra={sorted(actual_keys-expected_keys)}")

    b = int(value.get("num_boards", -1))
    if not isinstance(value.get("metas"), list) or len(value.get("metas", [])) != b:
        issues.append(f"{split_name}:metas_length_mismatch")
    if b < 0:
        issues.append(f"{split_name}:negative_num_boards")
        b = 0

    dynamic_first_dims = {
        "v_ptr": b + 1,
        "u_ptr": b + 1,
        "p_ptr": b + 1,
        "e_ptr": b + 1,
        "d_ptr": b + 1,
        "b": b,
    }
    for key in sorted(expected_keys & actual_keys):
        actual = value[key]
        expected = target_value[key]
        if key == "num_boards":
            if not isinstance(actual, int):
                issues.append(f"{split_name}:{key}:dtype_mismatch:{type(actual).__name__}")
            continue
        if key == "metas":
            continue
        if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
            issues.append(f"{split_name}:{key}:tensor_type_mismatch")
            continue
        if actual.dtype != expected.dtype:
            issues.append(f"{split_name}:{key}:dtype_mismatch:{actual.dtype}!={expected.dtype}")
        if key in dynamic_first_dims:
            wanted = (dynamic_first_dims[key],) + tuple(expected.shape[1:])
        elif key == "sch_edge_index":
            wanted = (2, int(actual.shape[1]))
        elif key == "decoup_pairs":
            wanted = (int(actual.shape[0]), 3)
        else:
            wanted = (int(actual.shape[0]),) + tuple(expected.shape[1:])
        if tuple(actual.shape) != wanted:
            issues.append(f"{split_name}:{key}:shape_mismatch:{tuple(actual.shape)}!={wanted}")
        if actual.is_floating_point() and not bool(torch.isfinite(actual).all()):
            issues.append(f"{split_name}:{key}:nonfinite_values")

    # CSR pointers and local index ranges.
    pointers = {k: value.get(k) for k in ("v_ptr", "u_ptr", "p_ptr", "e_ptr", "d_ptr")}
    for key, ptr in pointers.items():
        if not isinstance(ptr, torch.Tensor) or ptr.numel() != b + 1:
            continue
        if ptr.dtype != torch.int64 or not bool(torch.all(ptr[1:] >= ptr[:-1])):
            issues.append(f"{split_name}:{key}:invalid_monotone_pointer")
    lengths = {
        "v_ptr": int(value.get("Xv", torch.empty(0)).shape[0]),
        "u_ptr": int(value.get("Xu", torch.empty(0)).shape[0]),
        "p_ptr": int(value.get("Xp", torch.empty(0)).shape[0]),
        "e_ptr": int(value.get("sch_edge_attr", torch.empty(0)).shape[0]),
        "d_ptr": int(value.get("decoup_pairs", torch.empty(0)).shape[0]),
    }
    for key, length in lengths.items():
        ptr = pointers.get(key)
        if isinstance(ptr, torch.Tensor) and ptr.numel() == b + 1 and int(ptr[-1]) != length:
            issues.append(f"{split_name}:{key}:terminal_pointer_mismatch:{int(ptr[-1])}!={length}")

    for i, meta in enumerate(value.get("metas", [])):
        if not isinstance(meta, dict):
            issues.append(f"{split_name}:meta[{i}]:not_dict")
            continue
        for field in ("board_id", "repo", "source_files", "source_content_sha256", "geometry_source", "sch_geometry_source", "coordinate_units"):
            if field not in meta or meta[field] in (None, ""):
                issues.append(f"{split_name}:meta[{i}]:missing_provenance:{field}")
        sf = meta.get("source_files")
        if isinstance(sf, dict) and set(sf) != {"pcb", "sch", "ir"}:
            issues.append(f"{split_name}:meta[{i}]:source_file_set_mismatch")
        for field in ("num_comps", "num_nets", "num_pads"):
            if field not in meta or not isinstance(meta[field], int):
                issues.append(f"{split_name}:meta[{i}]:missing_count:{field}")

    # Per-board CSR slices must agree with metadata and maintain local IDs.
    for i, meta in enumerate(value.get("metas", [])):
        if not all(isinstance(value.get(k), torch.Tensor) and value[k].numel() == b + 1 for k in pointers):
            break
        vs, ve = int(value["v_ptr"][i]), int(value["v_ptr"][i + 1])
        us, ue = int(value["u_ptr"][i]), int(value["u_ptr"][i + 1])
        ps, pe = int(value["p_ptr"][i]), int(value["p_ptr"][i + 1])
        es, ee = int(value["e_ptr"][i]), int(value["e_ptr"][i + 1])
        ds, de = int(value["d_ptr"][i]), int(value["d_ptr"][i + 1])
        if int(meta.get("num_comps", -1)) != ve - vs or int(meta.get("num_nets", -1)) != ue - us or int(meta.get("num_pads", -1)) != pe - ps:
            issues.append(f"{split_name}:meta[{i}]:csr_count_mismatch")
        pad_comp = value["pad_comp"][ps:pe]
        pad_net = value["pad_net"][ps:pe]
        if pad_comp.numel() and (int(pad_comp.min()) < 0 or int(pad_comp.max()) >= ve-vs):
            issues.append(f"{split_name}:meta[{i}]:pad_comp_out_of_local_range")
        if pad_net.numel() and (int(pad_net.min()) < 0 or int(pad_net.max()) >= ue-us):
            issues.append(f"{split_name}:meta[{i}]:pad_net_out_of_local_range")
        pairs = value["decoup_pairs"][ds:de]
        if pairs.numel() and (int(pairs[:, :2].min()) < 0 or int(pairs[:, :2].max()) >= ve-vs or int(pairs[:, 2].min()) < 0 or int(pairs[:, 2].max()) >= ue-us):
            issues.append(f"{split_name}:meta[{i}]:decoup_pair_out_of_local_range")
        edges = value["sch_edge_index"][:, es:ee]
        if edges.numel() and (int(edges.min()) < 0 or int(edges.max()) >= ve-vs):
            issues.append(f"{split_name}:meta[{i}]:sch_edge_out_of_local_range")
    result["component_rows"] = int(value["Xv"].shape[0])
    result["pad_rows"] = int(value["Xp"].shape[0])
    result["net_rows"] = int(value["Xu"].shape[0])
    result["sch_edge_rows"] = int(value["sch_edge_attr"].shape[0])
    result["decoup_rows"] = int(value["decoup_pairs"].shape[0])
    return result


def _norm_repo(value: Any) -> str:
    return str(value or "").strip().lower().rstrip("/").removesuffix(".git")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify AD26 BoardFlow macro package against target schema.")
    parser.add_argument("--input", type=Path, default=OUTPUT_PACK)
    parser.add_argument("--audit", type=Path, default=AUDIT_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args()

    out_pack = args.input
    audit_path = args.audit
    report_path = args.report

    issues: List[str] = []
    report: Dict[str, Any] = {
        "target_package": str(TARGET_PACK),
        "output_package": str(out_pack),
        "schema": {},
        "duplicate_checks": {},
        "board_yields": [],
        "skipped_inputs": [],
        "issues": issues,
        "unfillable_fields": {
            "routing_segments": "V2 exports contain tracks, but the frozen 38-field BoardFlow schema has no route tensor, so no schema key is fabricated.",
            "vias": "V2 exports contain vias, but the frozen 38-field BoardFlow schema has no via tensor, so no schema key is fabricated.",
            "copper_layer_count": "V2 boards infer copper_layers from tracks/vias and reported copper_layer_count; V1/missing-stack boards fall back to default 2 (recorded in copper_layers_source).",
            "board_holes": "V2 boards populate mechanical/large drill holes from pad hole_mm; V1 exports have hole_mm=0 so num_holes=0.",
            "explicit_component_locks": "AD geometry JSON has no locked-component flag. lock_mask is derived only from the frozen edge-connector/mounting heuristic, with explicit_locked=False.",
            "schematic_pin_electrical_types": "Altium power pin code 7 does not distinguish power_in/power_out, so pin_etypes remain empty.",
            "schematic_symbol_size": "V2 SCH geometry populates symbol bbox w/h in mm; V1 SCH geometry falls back to 0.0.",
            "board_split_assignment": "Default keeps accepted boards in train with exact repo provenance so downstream trainers can hold out a repo-disjoint AD val split.",
        },
    }
    if not out_pack.exists():
        issues.append("missing_output_bundle")
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    target = load_bundle(TARGET_PACK)
    output = load_bundle(out_pack)
    if set(output) != set(target) or set(output) != {"train", "val", "test"}:
        issues.append(f"top_level_split_set_mismatch:output={sorted(output)}:target={sorted(target)}")
    report["schema"]["target_field_counts"] = {s: len(v) for s, v in target.items()}
    report["schema"]["output_field_counts"] = {s: len(v) for s, v in output.items()}
    split_reports = []
    for split in ("train", "val", "test"):
        if split not in output or split not in target:
            continue
        split_reports.append(validate_split(split, output[split], target[split], issues))
    report["schema"]["splits"] = split_reports
    report["schema"]["field_set_equal"] = all(set(output.get(s, {})) == set(target.get(s, {})) for s in ("train", "val", "test"))
    report["schema"]["dtype_shape_alignment"] = not any("dtype_mismatch" in x or "shape_mismatch" in x for x in issues)
    report["schema"]["all_finite"] = not any("nonfinite_values" in x for x in issues)

    target_board_ids: set[str] = set()
    target_repos: set[str] = set()
    target_fps: set[str] = set()
    for split in target.values():
        for meta in split.get("metas", []):
            target_board_ids.add(str(meta.get("board_id", "")).lower())
            if meta.get("repo"):
                target_repos.add(_norm_repo(meta["repo"]))
            for key in ("struct_fp", "struct_fingerprint"):
                if meta.get(key):
                    target_fps.add(str(meta[key]).lower())

    out_board_ids: List[str] = []
    out_repos: List[str] = []
    out_fps: List[str] = []
    out_hashes: List[str] = []
    for split_name, split in output.items():
        for meta in split.get("metas", []):
            board_id = str(meta.get("board_id", ""))
            repo = str(meta.get("repo", ""))
            fp = str(meta.get("struct_fp", "")).lower()
            out_board_ids.append(board_id.lower())
            if repo:
                out_repos.append(_norm_repo(repo))
            if fp:
                out_fps.append(fp)
            if meta.get("source_content_sha256"):
                out_hashes.append(str(meta["source_content_sha256"]).lower())
            report["board_yields"].append(
                {
                    "split": split_name,
                    "board_id": board_id,
                    "repo": repo,
                    "struct_fp": fp,
                    "num_comps": int(meta.get("num_comps", -1)),
                    "num_nets": int(meta.get("num_nets", -1)),
                    "num_pads": int(meta.get("num_pads", -1)),
                    "num_sch_edges": int(meta.get("num_sch_edges", -1)),
                    "num_decoup_pairs": int(meta.get("num_decoup_pairs", -1)),
                    "has_sch": bool(meta.get("has_sch", False)),
                    "source_content_sha256": meta.get("source_content_sha256", ""),
                }
            )
    def dup_count(values: List[str]) -> int:
        return sum(n - 1 for n in Counter(values).values() if n > 1)
    checks = {
        "board_repo_overlap_board_id_count": len(set(out_board_ids) & target_board_ids),
        "board_repo_overlap_repo_count": len(set(out_repos) & target_repos),
        "content_fingerprint_overlap_count": len(set(out_fps) & target_fps),
        "output_duplicate_board_id_count": dup_count(out_board_ids),
        "output_duplicate_repo_count": dup_count(out_repos),
        "output_duplicate_struct_fp_count": dup_count(out_fps),
        "output_duplicate_source_content_sha256_count": dup_count(out_hashes),
    }
    report["duplicate_checks"] = checks
    for key, count in checks.items():
        # Several AD boards intentionally come from one repository.  The hard
        # leakage condition is overlap with the target package, while repeated
        # repo names inside this augmentation batch are valid and reported.
        if key == "output_duplicate_repo_count":
            continue
        if count:
            issues.append(f"{key}={count}")

    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        report["input_audit_counts"] = dict(Counter(a.get("status", "UNKNOWN") for a in audit))
        report["skipped_inputs"] = [
            {"board_id": a.get("board_id", ""), "reason": a.get("reason", ""), "source_files": a.get("source_files", {})}
            for a in audit if a.get("status") != "OK"
        ]
        report["input_skip_count"] = len(report["skipped_inputs"])
        # out_board_ids 已经是小写（与目标包比对用），审计 ID 也要同样归一化，
        # 否则含大写字母的 board_id（如 NekokeCore_EDA_Project_MiniPC）会被误判为集合不一致。
        accepted_audit_ids = {str(a.get("board_id", "")).lower() for a in audit if a.get("status") == "OK"}
        if accepted_audit_ids != set(out_board_ids):
            issues.append("audit_output_board_set_mismatch")
    else:
        report["input_audit_counts"] = {}
        report["input_skip_count"] = None

    report["output_rows"] = sum(int(v.get("num_boards", 0)) for v in output.values())
    report["output_component_rows"] = sum(int(v.get("component_rows", 0)) for v in split_reports)
    report["output_board_count"] = len(out_board_ids)
    report["validation_problem_count"] = len(issues)
    report["problem_count"] = len(issues)
    report["ok"] = not issues
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "problem_count": len(issues), "output_rows": report["output_rows"], "output_boards": report["output_board_count"], "input_skips": report.get("input_skip_count")}, ensure_ascii=False, indent=2))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
