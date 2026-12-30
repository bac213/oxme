# -*- coding: utf-8 -*-
"""Audit AD26_SCHSERVER_NATIVE_V2 schematic geometry readiness for Draft v3.2."""
from __future__ import annotations

import collections
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

HERE = Path(__file__).resolve().parent
EXPORTS = Path(r"E:\rwkk\tools\pcb-rag-judge-lab\altium_flagships\exports")
ALTIUM_ROOT = Path(r"E:\rwkk\tools\pcb-rag-judge-lab\altium_flagships")
PROV_PATH = HERE / "new_boards_provenance.json"
OUT_PATH = HERE / "extractors" / "sch_v2_inventory.json"


def _norm_repo(repo: Any) -> str:
    return str(repo or "").strip().lower().rstrip("/").removesuffix(".git")


def _finite(val: Any) -> bool:
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _load_provenance() -> Dict[str, Tuple[str, str]]:
    out: Dict[str, Tuple[str, str]] = {}
    inv_path = ALTIUM_ROOT / "altium_geometry_inventory.json"
    if inv_path.exists():
        inv = json.loads(inv_path.read_text(encoding="utf-8-sig", errors="replace"))
        for r in inv.get("items") or []:
            bid = str(r.get("board_id") or "").strip()
            if bid:
                out[bid] = (str(r.get("source_repo") or ""), str(r.get("source_license") or ""))
    cat_path = ALTIUM_ROOT / "new_board_catalog.json"
    if cat_path.exists():
        cat = json.loads(cat_path.read_text(encoding="utf-8-sig", errors="replace"))
        if isinstance(cat, list):
            for r in cat:
                bid = str(r.get("board_id") or "").strip()
                if bid and bid not in out:
                    out[bid] = (str(r.get("repo") or ""), str(r.get("license") or ""))
    if PROV_PATH.exists():
        for r in json.loads(PROV_PATH.read_text(encoding="utf-8-sig", errors="replace")):
            bid = str(r.get("board_id") or "").strip()
            if bid:
                out[bid] = (str(r.get("repo") or ""), str(r.get("license") or ""))
    return out


def main() -> int:
    prov = _load_provenance()
    v2_boards = 0
    v1_boards = 0
    missing_boards = 0
    other_source_boards: collections.Counter[str] = collections.Counter()
    units_counts: collections.Counter[str] = collections.Counter()
    elec_counts: collections.Counter[str] = collections.Counter()
    license_counts: collections.Counter[str] = collections.Counter()

    total_sheets = 0
    sheets_with_wires = 0
    sheets_with_symbols = 0
    sheets_with_pins = 0
    sheets_with_ports = 0
    sheets_with_net_labels = 0
    sheets_with_power_objects = 0

    total_symbols = 0
    symbols_with_nonzero_bbox = 0
    total_pins = 0
    pins_with_coords = 0
    pins_with_coords_and_elec = 0
    total_wires = 0
    total_wire_segments = 0
    total_ports = 0
    total_net_labels = 0
    total_power_objects = 0

    # Threshold buckets: (syms, wires, pins)
    thresholds = {
        "draft_light_4_4_8": (4, 4, 8),
        "draft_std_8_10_16": (8, 10, 16),
        "draft_rich_12_20_24": (12, 20, 24),
        "draft_dense_20_40_40": (20, 40, 40),
    }
    thresh_sheets = {k: 0 for k in thresholds}
    thresh_boards: Dict[str, set[str]] = {k: set() for k in thresholds}
    thresh_repos: Dict[str, set[str]] = {k: set() for k in thresholds}

    all_v2_repos: set[str] = set()
    repos_with_wires: set[str] = set()
    boards_with_wires: set[str] = set()
    parse_errors = []

    for folder in sorted(p for p in EXPORTS.iterdir() if p.is_dir()):
        bid = folder.name
        sch_path = folder / "ad26_sch_geometry.json"
        if not sch_path.is_file():
            missing_boards += 1
            continue
        try:
            sj = json.loads(sch_path.read_text(encoding="utf-8-sig", errors="replace"))
        except Exception as exc:
            parse_errors.append({"board_id": bid, "error": f"{type(exc).__name__}: {exc}"})
            continue
        src = str(sj.get("geometry_source") or "")
        if src == "AD26_SCHSERVER_NATIVE":
            v1_boards += 1
            continue
        if src != "AD26_SCHSERVER_NATIVE_V2":
            other_source_boards[src] += 1
            continue

        v2_boards += 1
        units_counts[str(sj.get("coordinate_units") or "")] += 1
        repo, lic = prov.get(bid, ("", ""))
        nrepo = _norm_repo(repo)
        if nrepo:
            all_v2_repos.add(nrepo)
        if lic:
            license_counts[lic] += 1

        for sheet in sj.get("sheets") or []:
            total_sheets += 1
            syms = sheet.get("symbols") or []
            wires = sheet.get("wires") or []
            ports = sheet.get("ports") or []
            net_labels = sheet.get("net_labels") or []
            power_objs = sheet.get("power_objects") or []

            n_syms = len(syms)
            n_wires = len(wires)
            n_ports = len(ports)
            n_labels = len(net_labels)
            n_power = len(power_objs)
            n_pins = 0

            if n_syms > 0:
                sheets_with_symbols += 1
            if n_wires > 0:
                sheets_with_wires += 1
                boards_with_wires.add(bid)
                if nrepo:
                    repos_with_wires.add(nrepo)
            if n_ports > 0:
                sheets_with_ports += 1
            if n_labels > 0:
                sheets_with_net_labels += 1
            if n_power > 0:
                sheets_with_power_objects += 1

            total_symbols += n_syms
            total_wires += n_wires
            total_ports += n_ports
            total_net_labels += n_labels
            total_power_objects += n_power

            for w in wires:
                pts = w.get("pts") or []
                if isinstance(pts, list) and len(pts) >= 2:
                    total_wire_segments += len(pts) - 1

            for sym in syms:
                bb = sym.get("bbox_mm")
                if (
                    isinstance(bb, (list, tuple))
                    and len(bb) >= 4
                    and all(_finite(v) for v in bb[:4])
                    and abs(float(bb[2]) - float(bb[0])) > 0.0
                    and abs(float(bb[3]) - float(bb[1])) > 0.0
                ):
                    symbols_with_nonzero_bbox += 1
                pins = sym.get("pins") or []
                n_pins += len(pins)
                for pin in pins:
                    has_xy = _finite(pin.get("x")) and _finite(pin.get("y"))
                    elec_val = pin.get("elec")
                    has_elec = elec_val is not None and str(elec_val).strip() != ""
                    if has_xy:
                        pins_with_coords += 1
                    if has_xy and has_elec:
                        pins_with_coords_and_elec += 1
                    if has_elec:
                        elec_counts[str(elec_val).strip()] += 1

            if n_pins > 0:
                sheets_with_pins += 1
            total_pins += n_pins

            for tname, (min_s, min_w, min_p) in thresholds.items():
                if n_syms >= min_s and n_wires >= min_w and n_pins >= min_p:
                    thresh_sheets[tname] += 1
                    thresh_boards[tname].add(bid)
                    if nrepo:
                        thresh_repos[tname].add(nrepo)

    summary = {
        "exports_dir": str(EXPORTS),
        "v2_boards": v2_boards,
        "v1_boards": v1_boards,
        "missing_sch_boards": missing_boards,
        "other_source_boards": dict(other_source_boards),
        "parse_errors": parse_errors,
        "coordinate_units": dict(units_counts),
        "unique_v2_repos": len(all_v2_repos),
        "license_counts_v2_boards": dict(license_counts.most_common()),
        "total_sheets": total_sheets,
        "sheets_with_symbols": sheets_with_symbols,
        "sheets_with_wires": sheets_with_wires,
        "sheets_with_pins": sheets_with_pins,
        "sheets_with_ports": sheets_with_ports,
        "sheets_with_net_labels": sheets_with_net_labels,
        "sheets_with_power_objects": sheets_with_power_objects,
        "boards_with_wires": len(boards_with_wires),
        "repos_with_wires": len(repos_with_wires),
        "total_symbols": total_symbols,
        "symbols_with_nonzero_bbox_mm": symbols_with_nonzero_bbox,
        "total_pins": total_pins,
        "pins_with_coords": pins_with_coords,
        "pins_with_coords_and_elec": pins_with_coords_and_elec,
        "pin_elec_code_counts": dict(elec_counts.most_common()),
        "total_wires": total_wires,
        "total_wire_segments": total_wire_segments,
        "total_ports": total_ports,
        "total_net_labels": total_net_labels,
        "total_power_objects": total_power_objects,
        "threshold_readiness": {
            tname: {
                "min_syms": thresholds[tname][0],
                "min_wires": thresholds[tname][1],
                "min_pins": thresholds[tname][2],
                "sheets": thresh_sheets[tname],
                "boards": len(thresh_boards[tname]),
                "unique_repos": len(thresh_repos[tname]),
            }
            for tname in thresholds
        },
        "draft_v3_2_assessment": {
            "meets_minimum_scale": thresh_sheets["draft_std_8_10_16"] >= 500 and len(thresh_repos["draft_std_8_10_16"]) >= 150,
            "note": "Threshold draft_std_8_10_16 = (syms>=8, wires>=10, pins>=16). Verify KiCad repo overlap before training.",
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
