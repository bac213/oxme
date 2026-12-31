# -*- coding: utf-8 -*-
"""Build BoardFlow-HG macro samples from native Altium Designer 26 exports.

This extractor is intentionally CPU-only and writes only below this directory.
The tensor construction is delegated to the read-only BoardFlow source module
after adapting AD26 JSON into its RawComp/RawPad representation.  No KiCad or
Altium source files are modified.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Hard CPU guard required by the data-generation contract.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

import numpy as np
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[3]
OUT_DIR = HERE / "out"
EXPORTS = OXME_ROOT / "datasets" / "raw_cad" / "ad26_exports"
INVENTORY = OXME_ROOT / "datasets" / "raw_cad" / "ad26_manifests" / "altium_geometry_inventory.json"
CATALOG = OXME_ROOT / "datasets" / "raw_cad" / "ad26_manifests" / "new_board_catalog.json"
TARGET_PACK = OXME_ROOT / "datasets" / "training_packs" / "permissive_pcb" / "macro_boardflow_v1" / "boardflow_macro_v1.pt.gz"
MACRO_SOURCE = OXME_ROOT / "src" / "core" / "macro" / "src" / "extract_macro_dataset.py"

# The macro source's stable limits are retained as explicit quality gates.
MIN_OUTLINE_POINTS = 3
MIN_COMPONENTS = 10
MIN_PADS = 20
MIN_ACTIVE_NETS = 2
MAX_COMPONENTS = 400
REQUIRED_PCB_SOURCES = {"AD26_PCBSERVER_NATIVE", "AD26_PCBSERVER_NATIVE_V2"}
REQUIRED_SCH_SOURCES = {"AD26_SCHSERVER_NATIVE", "AD26_SCHSERVER_NATIVE_V2"}
REQUIRED_UNITS = "mm"


def _norm_repo(repo: Any) -> str:
    return str(repo or "").strip().lower().rstrip("/").removesuffix(".git")


def _is_copper_layer_name(name: Any) -> bool:
    s = str(name or "").strip().lower()
    return (
        s in ("top layer", "bottom layer")
        or s.startswith("mid-layer")
        or s.startswith("mid layer")
        or s.startswith("internal plane")
    )


def infer_copper_layers(pcb_json: Dict[str, Any]) -> Tuple[int, str]:
    """Infer true copper layer count from v2 tracks/vias and reported stack count."""
    try:
        rep = int(pcb_json.get("copper_layer_count") or 0)
    except (TypeError, ValueError):
        rep = 0
    copper_seen: set[str] = set()
    for t in pcb_json.get("tracks") or []:
        ln = str(t.get("layer") or "").strip()
        if ln and _is_copper_layer_name(ln):
            copper_seen.add(ln.lower().replace("-", " "))
    for v in pcb_json.get("vias") or []:
        for key in ("l1", "l2"):
            ln = str(v.get(key) or "").strip()
            if ln and _is_copper_layer_name(ln):
                copper_seen.add(ln.lower().replace("-", " "))
    if len(copper_seen) >= 2:
        return max(rep, len(copper_seen)), "v2_inferred"
    if rep >= 2:
        return rep, "v2_reported"
    return 2, "default_2"


def _load_macro_source():
    """Load the read-only BoardFlow extractor without creating bytecode files."""
    name = "_ad_macro_readonly_boardflow_source"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(MACRO_SOURCE))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load read-only macro source: {MACRO_SOURCE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    return module


M = _load_macro_source()


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def combined_source_hash(paths: Iterable[Path]) -> Tuple[str, Dict[str, str]]:
    per_file: Dict[str, str] = {}
    h = hashlib.sha256()
    for p in paths:
        digest = sha256_file(p)
        per_file[p.name] = digest
        h.update(p.name.encode("utf-8"))
        h.update(bytes.fromhex(digest))
    return h.hexdigest(), per_file


def finite_number(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def value_of(ir_row: Optional[Dict[str, Any]]) -> str:
    params = (ir_row or {}).get("params") or {}
    for key in ("Value", "Capacitance", "Resistance", "Inductance", "Comment", "Part Number"):
        value = str(params.get(key) or "").strip()
        if value and not value.startswith("=") and "\ufffd" not in value and value != "*":
            return value
    return ""


def normalize_outline(raw_outline: Any) -> Tuple[List[Tuple[float, float]], Optional[str]]:
    if not isinstance(raw_outline, list) or len(raw_outline) < MIN_OUTLINE_POINTS:
        return [], "outline_points_below_threshold"
    outline: List[Tuple[float, float]] = []
    for row in raw_outline:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            return [], "outline_point_malformed"
        if not finite_number(row[0]) or not finite_number(row[1]):
            return [], "outline_nonfinite"
        # AD export is left-handed in its native Y coordinate.  BoardFlow uses
        # right-handed X=x, Y=-y, matching the validated AD extraction rules.
        point = (float(row[0]), -float(row[1]))
        if not outline or math.hypot(point[0] - outline[-1][0], point[1] - outline[-1][1]) > 1e-6:
            outline.append(point)
    if len(outline) > 1 and math.hypot(outline[0][0] - outline[-1][0], outline[0][1] - outline[-1][1]) <= 1e-6:
        outline.pop()
    if len(outline) < MIN_OUTLINE_POINTS:
        return [], "outline_points_below_threshold_after_dedup"
    xs = [p[0] for p in outline]
    ys = [p[1] for p in outline]
    if max(xs) - min(xs) < 3.0 or max(ys) - min(ys) < 3.0:
        return [], "outline_extent_below_3mm"
    return outline, None


def _ir_index(ir: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    duplicate_refs: set[str] = set()
    for sheet in ir.get("sheets", []):
        for row in sheet.get("components", []) or []:
            ref = str(row.get("ref", "")).strip()
            if not ref:
                continue
            if ref in rows:
                duplicate_refs.add(ref)
            rows.setdefault(ref, row)
    # Duplicate IR refs do not change the deterministic first record, but are
    # retained as a quality statistic in the audit.
    if duplicate_refs:
        rows["__duplicate_ref_count__"] = {"count": len(duplicate_refs)}
    return rows


def build_parsed_board(
    g: Dict[str, Any],
    sch: Dict[str, Any],
    ir: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Dict[str, Any], Optional[str]]:
    """Convert AD JSON into the read-only source module's intermediate format."""
    stats: Dict[str, Any] = Counter()
    outline, outline_error = normalize_outline(g.get("board_outline_mm"))
    if outline_error:
        return None, None, stats, outline_error

    ir_rows = _ir_index(ir)
    pads_by_ref: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for pad in g.get("pads", []) or []:
        ref = str(pad.get("ref", "")).strip()
        pads_by_ref[ref].append(pad)

    net_names = sorted({str(p.get("net", "")).strip() for p in g.get("pads", []) or [] if str(p.get("net", "")).strip()})
    net_ids = {name: idx + 1 for idx, name in enumerate(net_names)}
    comps: List[Any] = []
    max_reconstruction_error = 0.0

    for row in g.get("components", []) or []:
        ref = str(row.get("ref", "")).strip()
        layer = str(row.get("layer", "")).strip()
        if not ref or "?" in ref:
            stats["component_skipped_bad_ref"] += 1
            continue
        if layer not in ("Top Layer", "Bottom Layer"):
            stats["component_skipped_non_copper_layer"] += 1
            continue
        if not pads_by_ref.get(ref):
            stats["component_skipped_without_pads"] += 1
            continue
        required = [row.get(k) for k in ("x_mm", "y_mm", "rotation_deg")]
        if not all(finite_number(v) for v in required):
            stats["component_skipped_nonfinite_geometry"] += 1
            continue

        x = float(row["x_mm"])
        y = -float(row["y_mm"])
        rotation = float(row.get("rotation_deg", 0.0)) % 360.0
        is_bottom = layer == "Bottom Layer"
        rot_canon = (rotation + 180.0) % 360.0 if is_bottom else rotation

        raw_pads: List[Any] = []
        seen_phys: set[Tuple[str, int, int, int]] = set()
        for p in pads_by_ref[ref]:
            pvals = [p.get(k) for k in ("x_mm", "y_mm", "size_x_mm", "size_y_mm")]
            if not all(finite_number(v) for v in pvals):
                stats["pad_skipped_nonfinite_geometry"] += 1
                continue
            pad_num = str(p.get("pad_name", "")).strip()
            net_name = str(p.get("net", "")).strip()
            net_id = net_ids.get(net_name, 0)
            abs_x = float(p["x_mm"])
            abs_y = -float(p["y_mm"])
            dx, dy = abs_x - x, abs_y - y
            lx_lib, ly_lib = M.inv_continuous_pose(dx, dy, rot_canon, is_bottom)
            rx, ry = M.apply_continuous_pose(lx_lib, ly_lib, rot_canon, is_bottom)
            max_reconstruction_error = max(max_reconstruction_error, math.hypot(rx - dx, ry - dy))
            key = (pad_num, net_id, int(round(lx_lib * 1000.0)), int(round(ly_lib * 1000.0)))
            if key in seen_phys:
                stats["pad_deduplicated"] += 1
                continue
            seen_phys.add(key)
            raw_pads.append(
                M.RawPad(
                    pad_num=pad_num,
                    lx_lib=lx_lib,
                    ly_lib=ly_lib,
                    abs_x=abs_x,
                    abs_y=abs_y,
                    sx=max(0.05, float(p["size_x_mm"])),
                    sy=max(0.05, float(p["size_y_mm"])),
                    net_id=net_id,
                    net_name=net_name,
                    is_tht=not bool(p.get("is_smd", False)),
                )
            )
        if not raw_pads:
            stats["component_skipped_without_valid_pads"] += 1
            continue

        bbox = row.get("bbox_mm") or []
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4 and all(finite_number(v) for v in bbox[:4]):
            width = max(0.25, abs(float(bbox[2]) - float(bbox[0])))
            height = max(0.25, abs(float(bbox[3]) - float(bbox[1])))
        else:
            width = max(p.lx_lib + 0.5 * p.sx for p in raw_pads) - min(p.lx_lib - 0.5 * p.sx for p in raw_pads)
            height = max(p.ly_lib + 0.5 * p.sy for p in raw_pads) - min(p.ly_lib - 0.5 * p.sy for p in raw_pads)
            width, height = max(0.25, width), max(0.25, height)
            stats["component_bbox_fallback"] += 1

        ir_row = ir_rows.get(ref)
        if ir_row is None:
            stats["component_without_ir"] += 1
        value = value_of(ir_row)
        footprint = str(row.get("footprint", "") or "")
        pin_count = len({p.pad_num for p in raw_pads if p.pad_num}) or len(raw_pads)
        category = M.classify_component(ref, value, footprint, pin_count)
        rot_quarter = int(round(rot_canon / 90.0)) % 4
        angle_dist = min(abs(rot_canon - rot_quarter * 90.0), 360.0 - abs(rot_canon - rot_quarter * 90.0))
        is_mounting = bool(M._MOUNT_RE.match(ref)) or "mountinghole" in footprint.lower()
        comps.append(
            M.RawComp(
                ref=ref,
                value=value,
                fp_name=footprint,
                category=category,
                x=x,
                y=y,
                rot_canon=rot_canon,
                is_bottom=is_bottom,
                pose_z=rot_quarter + (4 if is_bottom else 0),
                is_non_ortho=angle_dist > 5.0,
                explicit_locked=False,
                is_mounting=is_mounting,
                w_mm=width,
                h_mm=height,
                pin_count=pin_count,
                has_tht=any(p.is_tht for p in raw_pads),
                pads=raw_pads,
            )
        )

    stats["pad_reconstruction_max_error_mm"] = max_reconstruction_error
    if max_reconstruction_error > 1e-5:
        return None, None, stats, "pad_local_reconstruction_error_gt_1e-5mm"
    stats["pcb_component_records"] = len(comps)
    stats["pcb_pad_records"] = sum(len(c.pads) for c in comps)
    if len(comps) < MIN_COMPONENTS:
        return None, None, stats, "component_count_below_threshold"
    if len(comps) > MAX_COMPONENTS:
        return None, None, stats, "component_count_above_threshold"
    if stats["pcb_pad_records"] < MIN_PADS:
        return None, None, stats, "pad_count_below_threshold"

    comps.sort(key=lambda c: c.ref)
    xs, ys = [p[0] for p in outline], [p[1] for p in outline]
    bbox = (min(xs), max(xs), min(ys), max(ys))
    width, height = bbox[1] - bbox[0], bbox[3] - bbox[2]
    max_hole_mm = min(width, height)
    holes: List[Tuple[float, float, float]] = []
    for p in g.get("pads", []) or []:
        if bool(p.get("is_smd", False)):
            continue
        if not all(finite_number(p.get(k)) for k in ("x_mm", "y_mm", "hole_mm")):
            continue
        drill = float(p.get("hole_mm") or 0.0)
        if drill <= 0.0 or drill > max_hole_mm:
            continue
        sx = float(p.get("size_x_mm") or 0.0) if finite_number(p.get("size_x_mm")) else 0.0
        sy = float(p.get("size_y_mm") or 0.0) if finite_number(p.get("size_y_mm")) else 0.0
        ref = str(p.get("ref") or "").strip()
        net = str(p.get("net") or "").strip()
        if drill >= 2.0 or (not net and drill >= 0.8 and (not ref or sx <= 0.0 or sy <= 0.0)):
            holes.append((float(p["x_mm"]), -float(p["y_mm"]), 0.5 * drill))

    grid8, avail_ratio, is_non_rect, num_cutouts = M.rasterize_board_outline([outline], holes, bbox)
    if not np.isfinite(grid8).all() or not np.isfinite(avail_ratio):
        return None, None, stats, "outline_raster_nonfinite"
    if avail_ratio <= 0.0:
        return None, None, stats, "outline_has_zero_available_area"

    copper_layers, copper_layers_source = infer_copper_layers(g)
    stats["copper_layers"] = int(copper_layers)
    stats["copper_layers_source"] = copper_layers_source
    stats["num_holes"] = len(holes)
    stats["tracks_count"] = len(g.get("tracks") or [])
    stats["vias_count"] = len(g.get("vias") or [])

    # V2 AD SCHServer exports include symbol bbox_mm (mm); V1 provides centers
    # only, so w/h fall back to 0.0 when bbox_mm is unavailable.  pin_etypes
    # remain empty because Altium power pin code 7 does not distinguish in/out.
    sch_by_ref: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    sch_bbox_count = 0
    for sheet_index, sheet in enumerate(sch.get("sheets", []) or []):
        symbols = sheet.get("symbols", []) or []
        valid_symbols = [s for s in symbols if finite_number(s.get("x")) and finite_number(s.get("y"))]
        if not valid_symbols:
            continue
        sx = [float(s["x"]) for s in valid_symbols]
        sy = [-float(s["y"]) for s in valid_symbols]
        sheet_diag = max(250.0, math.hypot(max(sx) - min(sx), max(sy) - min(sy)))
        sheet_file = str(sheet.get("file", ""))
        sheet_id = f"ad_sheet_{sheet_index}:{sheet_file}"
        for symbol, px, py in zip(valid_symbols, sx, sy):
            ref = str(symbol.get("ref", "")).strip()
            if not ref:
                continue
            sbb = symbol.get("bbox_mm")
            if isinstance(sbb, (list, tuple)) and len(sbb) >= 4 and all(finite_number(v) for v in sbb[:4]):
                sw = abs(float(sbb[2]) - float(sbb[0]))
                sh = abs(float(sbb[3]) - float(sbb[1]))
                if sw > 0.0 or sh > 0.0:
                    sch_bbox_count += 1
            else:
                sw, sh = 0.0, 0.0
            sch_by_ref[ref].append(
                {
                    "ref": ref,
                    "sheet_id": sheet_id,
                    "x": px,
                    "y": py,
                    "w": sw,
                    "h": sh,
                    "sheet_diag": sheet_diag,
                    "pin_etypes": {},
                }
            )
    stats["sch_symbol_records"] = sum(len(v) for v in sch_by_ref.values())
    stats["sch_bbox_count"] = sch_bbox_count
    stats["sch_unique_refs"] = len(sch_by_ref)
    stats["ir_unique_refs"] = len([k for k in ir_rows if not k.startswith("__")])

    parsed = {
        "comps": comps,
        "net_names": {idx: name for name, idx in net_ids.items()},
        "copper_layers": copper_layers,
        "bbox": bbox,
        "W": width,
        "H": height,
        "D": math.hypot(width, height),
        "cx": 0.5 * (bbox[0] + bbox[1]),
        "cy": 0.5 * (bbox[2] + bbox[3]),
        "grid8": grid8,
        "avail_ratio": avail_ratio,
        "is_concave_or_cutout": is_non_rect,
        "num_cutouts": num_cutouts,
        "has_real_outline": True,
        "num_holes": len(holes),
    }
    sch_data = {"by_ref": dict(sch_by_ref), "sheet_count": len(sch.get("sheets", []) or [])}
    return parsed, sch_data, stats, None


def structural_fingerprint(parsed: Dict[str, Any]) -> str:
    """Match schema_v2's structural fingerprint contract for AD-adapted boards."""
    comps = parsed["comps"]
    comp_tokens: List[str] = []
    num_ics = 0
    num_passives = 0
    for c in comps:
        if c.category == "IC":
            num_ics += 1
        elif c.category in ("R", "C", "L", "FB", "XTAL", "TVS"):
            num_passives += 1
        bucket = ""
        if c.category == "C":
            value = M._gnn_schema.parse_capacitance_f(c.value)
            bucket = f"C:{round(math.log10(value), 1):.1f}" if value and value > 0 else ""
        elif c.category in ("R", "FB"):
            value = M._gnn_schema.parse_resistance_ohm(c.value)
            bucket = f"R:{round(math.log10(value), 1):.1f}" if value and value > 0 else ""
        elif c.category == "L":
            value = M._gnn_schema.parse_inductance_h(c.value)
            bucket = f"L:{round(math.log10(value), 1):.1f}" if value and value > 0 else ""
        elif c.category == "XTAL":
            value = M._gnn_schema.parse_frequency_hz(c.value)
            bucket = f"F:{round(math.log10(value), 1):.1f}" if value and value > 0 else ""
        if not bucket:
            bucket = re.sub(r"[^a-z0-9]", "", (c.value or "").lower())[:12] or "-"
        comp_tokens.append(f"{c.category}:{c.pin_count}:{bucket}")
    comp_tokens.sort()
    raw_net_to_pads: Dict[int, List[Any]] = defaultdict(list)
    for c in comps:
        for p in c.pads:
            if p.net_id > 0:
                raw_net_to_pads[p.net_id].append((c, p))
    top_degs = sorted((len(v) for v in raw_net_to_pads.values() if len(v) >= 2), reverse=True)[:32]
    payload = f"{num_ics}|{num_passives}|{len([v for v in raw_net_to_pads.values() if len(v) >= 2])}|{','.join(str(d) for d in top_degs)}|" + ";".join(comp_tokens)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def load_provenance() -> Dict[str, Tuple[str, str]]:
    """Read repo/license provenance, with explicit fallback for later exports."""
    out: Dict[str, Tuple[str, str]] = {}
    if INVENTORY.exists():
        try:
            inv = load_json(INVENTORY)
            for item in inv.get("items", []) or []:
                bid = str(item.get("board_id", "")).strip()
                if bid and bid not in out:
                    out[bid] = (str(item.get("source_repo", "")), str(item.get("source_license", "")))
        except Exception:
            pass
    if CATALOG.exists():
        try:
            for item in load_json(CATALOG) if isinstance(load_json(CATALOG), list) else []:
                bid = str(item.get("board_id", "")).strip()
                if bid and bid not in out:
                    out[bid] = (str(item.get("repo", "")), str(item.get("license", "")))
        except Exception:
            pass
    # 本轮扩容板的 repo / license（由 ad_scale/build_provenance.py 从克隆与导出记录汇总）。
    extra = HERE.parent.parent / "new_boards_provenance.json"
    if extra.exists():
        try:
            for item in load_json(extra):
                bid = str(item.get("board_id", "")).strip()
                if bid:
                    out[bid] = (str(item.get("repo", "")), str(item.get("license", "")))
        except Exception:
            pass
    # Fallbacks cover board IDs introduced after the inventory snapshot.
    fallback = {
        "helios_ld_harness": ("pulp-bio/helios-r", "Solderpad-Hardware-0.51 (Apache-2.0 option)"),
        "helios_ld_monitoring_decoupling": ("pulp-bio/helios-r", "Solderpad-Hardware-0.51 (Apache-2.0 option)"),
        "helios_ld_pulser": ("pulp-bio/helios-r", "Solderpad-Hardware-0.51 (Apache-2.0 option)"),
        "helios_ld_pulser_testboard": ("pulp-bio/helios-r", "Solderpad-Hardware-0.51 (Apache-2.0 option)"),
        "helios_ld_system_control": ("pulp-bio/helios-r", "Solderpad-Hardware-0.51 (Apache-2.0 option)"),
        "heron_angle_sensor_mit": ("pa-ost-2023/heron-hardware", "MIT"),
        "heron_mainboard_mit": ("pa-ost-2023/heron-hardware", "MIT"),
        "heron_microphone_arm_mit": ("pa-ost-2023/heron-hardware", "MIT"),
        "limesdr_xtrx_rev5": ("myriadrf/limesdr-xtrx", "Solderpad-Hardware-2.1 (Apache-2.0)"),
        "riscv_fe310_module": ("antmicro/riscv-badge-hw", "Apache-2.0"),
        "jetson_tx2_cam_adapter": ("antmicro/jetson-tx2-deep-learning-platform", "Apache-2.0"),
        "odrive_v2_inverter": ("odriverobotics/odrivehardware", "MIT"),
        "odrive_v3": ("odriverobotics/odrivehardware", "MIT"),
        "solar_bms_afe_1_0": ("zbrozek/solarcar-batterypack", "MIT"),
        "solar_bms_afe_1_1": ("zbrozek/solarcar-batterypack", "MIT"),
        "solar_bms_afe_tester_1_0": ("zbrozek/solarcar-batterypack", "MIT"),
        "solar_bms_fan_breakout_1_0": ("zbrozek/solarcar-batterypack", "MIT"),
        "solar_bms_main_1_0": ("zbrozek/solarcar-batterypack", "MIT"),
        "solar_bms_main_1_1": ("zbrozek/solarcar-batterypack", "MIT"),
        "solar_bms_tester_1_1": ("zbrozek/solarcar-batterypack", "MIT"),
        "buck_converter_cern": ("dw-debug/buck-converter", "CERN-OHL-P-2.0"),
        "cube_sat_eps_mit": ("dominik-workshop/cube-sat-eps", "MIT"),
        "audio_amp_mit": ("dmg0345/audio-amplifier-pcb", "MIT"),
        "classd_amp_mit": ("vijayalakshmi44/Altium-Class-D-Amplifier", "MIT"),
        "apalis_smart_vision": ("antmicro/apalis-smart-vision-baseboard", "Apache-2.0"),
        "google_coral_baseboard": ("antmicro/google-coral-baseboard", "Apache-2.0"),
        "jetson_tx2_baseboard": ("antmicro/jetson-tx2-deep-learning-platform", "Apache-2.0"),
        "limesdr_mini_v2": ("myriadrf/limesdr-mini-v2", "Solderpad-Hardware-2.1 (Apache-2.0)"),
        "limesdr_xtrx": ("myriadrf/limesdr-xtrx", "Solderpad-Hardware-2.1 (Apache-2.0)"),
        "parallella_lcd_board": ("antmicro/parallella-lcd-baseboard", "Apache-2.0"),
        "riscv_badge_fe310": ("antmicro/riscv-badge-hw", "Apache-2.0"),
        "solar_bms_main_1_1": ("zbrozek/solarcar-batterypack", "MIT"),
        "solar_bms_tester_1_1": ("zbrozek/solarcar-batterypack", "MIT"),
        "ultrascale_plus_module": ("antmicro/ultrascale-plus-processing-module", "Apache-2.0"),
        "zynq_video": ("antmicro/zynq-video-board", "Apache-2.0"),
    }
    for bid, value in fallback.items():
        out.setdefault(bid, value)
    return out


def target_sets() -> Tuple[set[str], set[str], set[str]]:
    board_ids: set[str] = set()
    repos: set[str] = set()
    fps: set[str] = set()
    if not TARGET_PACK.exists():
        return board_ids, repos, fps
    with gzip.open(TARGET_PACK, "rb") as f:
        target = torch.load(f, map_location="cpu", weights_only=False)
    for split in target.values():
        for meta in split.get("metas", []):
            board_ids.add(str(meta.get("board_id", "")).lower())
            repo = _norm_repo(meta.get("repo", ""))
            if repo:
                repos.add(repo)
            for key in ("struct_fp", "struct_fingerprint"):
                value = str(meta.get(key, "")).strip().lower()
                if value:
                    fps.add(value)
    return board_ids, repos, fps


def empty_pack() -> Dict[str, Any]:
    """Create a schema-identical empty split when no board lands there."""
    z = lambda shape, dtype: torch.zeros(shape, dtype=dtype)
    return {
        "num_boards": 0,
        "metas": [],
        "v_ptr": z((1,), torch.int64),
        "u_ptr": z((1,), torch.int64),
        "p_ptr": z((1,), torch.int64),
        "e_ptr": z((1,), torch.int64),
        "d_ptr": z((1,), torch.int64),
        "b": z((0, 72), torch.float32),
        "Xv": z((0, 32), torch.float16),
        "Xu": z((0, 16), torch.float16),
        "Xp": z((0, 16), torch.float16),
        "pad_comp": z((0,), torch.int32),
        "pad_net": z((0,), torch.int32),
        "pad_role": z((0, 3), torch.float16),
        "pad_local_xy": z((0, 2), torch.float32),
        "pad_lock_abs_xy": z((0, 2), torch.float32),
        "group": z((0,), torch.int32),
        "net_type": z((0,), torch.uint8),
        "net_deg_pad": z((0,), torch.int32),
        "net_deg_comp": z((0,), torch.int32),
        "net_deg_mod": z((0,), torch.int32),
        "lock_mask": z((0,), torch.uint8),
        "q_lock": z((0, 2), torch.float32),
        "pose_lock": z((0,), torch.uint8),
        "Y_q": z((0, 2), torch.float32),
        "Y_pose": z((0,), torch.uint8),
        "Y_rot_deg": z((0,), torch.float32),
        "Y_halo": z((0, 4), torch.float32),
        "halo_mask": z((0,), torch.uint8),
        "comp_size_mm": z((0, 2), torch.float32),
        "heat_weight": z((0,), torch.float32),
        "domain_id": z((0,), torch.uint8),
        "decoup_pairs": z((0, 3), torch.int32),
        "Xs": z((0, 12), torch.float16),
        "sch_valid": z((0,), torch.uint8),
        "sch_q": z((0,), torch.float16),
        "sch_edge_index": z((2, 0), torch.int32),
        "sch_edge_attr": z((0, 6), torch.float16),
    }


def extract_board(
    board_id: str,
    repo: str,
    license_spdx: str,
    paths: Dict[str, Path],
    split: str,
    target_board_ids: set[str],
    target_repos: set[str],
    target_fps: set[str],
    seen_fps: set[str],
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    audit: Dict[str, Any] = {
        "board_id": board_id,
        "repo": repo,
        "license_spdx": license_spdx,
        "split": split,
        "source_files": {k: str(v) for k, v in paths.items()},
    }
    if board_id.lower() in target_board_ids:
        audit["status"] = "SKIP"
        audit["reason"] = "board_id_duplicate_in_target"
        return None, audit
    if _norm_repo(repo) and _norm_repo(repo) in target_repos:
        audit["status"] = "SKIP"
        audit["reason"] = "repo_duplicate_in_target"
        return None, audit
    if not all(p.is_file() for p in paths.values()):
        audit["status"] = "SKIP"
        audit["reason"] = "missing_export_file"
        audit["missing_files"] = [k for k, p in paths.items() if not p.is_file()]
        return None, audit

    try:
        g, sch, ir = (load_json(paths[k]) for k in ("pcb", "sch", "ir"))
        pcb_src = str(g.get("geometry_source") or "")
        sch_src = str(sch.get("geometry_source") or "")
        sch_units = str(sch.get("coordinate_units") or "")
        audit["geometry_source"] = pcb_src
        audit["sch_geometry_source"] = sch_src
        audit["coordinate_units"] = sch_units
        if pcb_src not in REQUIRED_PCB_SOURCES:
            raise ValueError("pcb_geometry_source_mismatch")
        if sch_src not in REQUIRED_SCH_SOURCES:
            raise ValueError("sch_geometry_source_mismatch")
        if sch_units != REQUIRED_UNITS:
            raise ValueError("schematic_units_mismatch")
        source_hash, source_hashes = combined_source_hash(paths.values())
        audit["source_hash"] = source_hash
        audit["source_hashes"] = source_hashes
        parsed, sch_data, stats, reason = build_parsed_board(g, sch, ir)
        audit.update({k: (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, (np.floating,)) else v) for k, v in stats.items()})
        if reason or parsed is None or sch_data is None:
            audit["status"] = "SKIP"
            audit["reason"] = reason or "adapter_failed"
            return None, audit
        fp = structural_fingerprint(parsed)
        audit["struct_fp"] = fp
        if fp.lower() in target_fps:
            audit["status"] = "SKIP"
            audit["reason"] = "structural_fingerprint_duplicate_in_target"
            return None, audit
        if fp in seen_fps:
            audit["status"] = "SKIP"
            audit["reason"] = "structural_fingerprint_duplicate_in_ad_batch"
            return None, audit

        entry = {
            "board_id": board_id,
            "local_file": str(paths["pcb"]),
            "split": split,
            "repo": repo,
            "struct_fp": fp,
            "sch_matched": True,
            "sch_root_file": str(paths["sch"]),
        }
        old_parse = M.parse_pcb_macro
        old_sch_parse = M._parse_sch_tree_rich
        M.parse_pcb_macro = lambda _path: parsed
        M._parse_sch_tree_rich = lambda _path: sch_data
        try:
            board, status = M.extract_single_board(entry)
        finally:
            M.parse_pcb_macro = old_parse
            M._parse_sch_tree_rich = old_sch_parse
        if board is None or status != "ok":
            audit["status"] = "SKIP"
            audit["reason"] = f"boardflow_gate:{status}"
            return None, audit

        meta = board["meta"]
        meta.update(
            {
                "license_spdx": license_spdx,
                "source_file": str(paths["pcb"]),
                "source_files": {k: str(v) for k, v in paths.items()},
                "geometry_source": pcb_src,
                "sch_geometry_source": sch_src,
                "coordinate_units": REQUIRED_UNITS,
                "copper_layers_source": str(stats["copper_layers_source"]),
                "tracks_count": int(stats["tracks_count"]),
                "vias_count": int(stats["vias_count"]),
                "source_content_sha256": source_hash,
                "source_file_sha256": source_hashes,
                "provenance": {
                    "board_id": board_id,
                    "repo": repo,
                    "license_spdx": license_spdx,
                    "source_files": {k: str(v) for k, v in paths.items()},
                    "source_content_sha256": source_hash,
                },
            }
        )
        # Guard the output before accepting it.  This catches adapter regressions
        # early and leaves the accepted board audit traceable.
        for key in ("b", "Xv", "Xu", "Xp", "pad_role", "pad_local_xy", "pad_lock_abs_xy", "q_lock", "Y_q", "Y_rot_deg", "Y_halo", "comp_size_mm", "heat_weight", "Xs", "sch_q", "sch_edge_attr"):
            if not np.isfinite(board[key]).all():
                audit["status"] = "SKIP"
                audit["reason"] = f"nonfinite_output:{key}"
                return None, audit
        audit.update(
            {
                "status": "OK",
                "num_comps": int(meta["num_comps"]),
                "num_nets": int(meta["num_nets"]),
                "num_pads": int(meta["num_pads"]),
                "num_sch_edges": int(meta["num_sch_edges"]),
                "num_decoup_pairs": int(meta["num_decoup_pairs"]),
                "has_sch": bool(meta["has_sch"]),
                "output_rows": 1,
                "output_component_rows": int(meta["num_comps"]),
            }
        )
        seen_fps.add(fp)
        return board, audit
    except Exception as exc:
        audit["status"] = "ERROR"
        audit["reason"] = f"{type(exc).__name__}:{exc}"
        return None, audit


def _assign_split(repo: str, board_id: str, val_frac: float) -> str:
    if val_frac <= 0.0:
        return "train"
    key = _norm_repo(repo) or board_id.lower()
    h = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    return "val" if h < val_frac else "train"


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract AD26 BoardFlow macro dataset (v1/v2).")
    parser.add_argument("--out", type=Path, default=OUT_DIR / "ad_macro_boardflow_v2.pt.gz")
    parser.add_argument("--audit-out", type=Path, default=OUT_DIR / "extraction_audit_v2.json")
    parser.add_argument("--summary-out", type=Path, default=OUT_DIR / "extraction_summary_v2.json")
    parser.add_argument("--val-frac", type=float, default=0.0, help="Optional repo-disjoint val fraction (default 0.0 keeps all in train).")
    parser.add_argument("--quality-manifest", type=Path, default=None, help="Optional 4-gate quality manifest JSON (rejects boards with accepted!=True).")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    qmap: Optional[Dict[str, Dict[str, Any]]] = None
    if args.quality_manifest is not None:
        qraw = json.loads(args.quality_manifest.read_text(encoding="utf-8"))
        qmap = qraw.get("boards", qraw)
    provenance = load_provenance()
    target_board_ids, target_repos, target_fps = target_sets()
    audits: List[Dict[str, Any]] = []
    boards_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    seen_fps: set[str] = set()

    # Default val_frac=0.0 keeps every accepted board in train while storing
    # exact repo provenance so downstream trainers can hold out a repo-disjoint
    # AD validation split.  Passing --val-frac > 0 splits deterministically by repo.
    for folder in sorted(p for p in EXPORTS.iterdir() if p.is_dir()):
        board_id = folder.name
        if qmap is not None:
            qinfo = qmap.get(board_id)
            if not qinfo or not qinfo.get("accepted"):
                reason = "not_in_quality_manifest_or_v1" if not qinfo else ("quality_gate:" + ",".join(qinfo.get("reasons") or ["rejected"]))
                audits.append({"board_id": board_id, "status": "SKIP", "reason": reason})
                continue
        paths = {
            "pcb": folder / "ad26_pcb_geometry.json",
            "sch": folder / "ad26_sch_geometry.json",
            "ir": folder / "ad26_compiled_ir.json",
        }
        repo, license_spdx = provenance.get(board_id, ("", ""))
        split = _assign_split(repo, board_id, args.val_frac)
        board, audit = extract_board(
            board_id,
            repo,
            license_spdx,
            paths,
            split,
            target_board_ids,
            target_repos,
            target_fps,
            seen_fps,
        )
        audits.append(audit)
        if board is not None:
            if qmap is not None and board_id in qmap:
                board["meta"]["geom_quality_tier"] = qmap[board_id].get("tier")
                board["meta"]["geom_quality_score"] = qmap[board_id].get("geom_quality_score")
            boards_by_split[split].append(board)

    bundle = {
        s: (M.pack_boards_csr(boards_by_split[s]) if boards_by_split[s] else empty_pack())
        for s in ("train", "val", "test")
    }
    out_bundle = args.out
    # Fixed gzip mtime makes repeated runs byte-for-byte reproducible.
    with out_bundle.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=4, mtime=0) as f:
            torch.save(bundle, f)

    boards = boards_by_split["train"] + boards_by_split["val"] + boards_by_split["test"]
    args.audit_out.write_text(json.dumps(audits, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    summary = {
        "output_bundle": str(out_bundle),
        "output_size_bytes": out_bundle.stat().st_size,
        "accepted_boards": len(boards),
        "accepted_unique_repos": len({_norm_repo(b["meta"].get("repo", "")) for b in boards if _norm_repo(b["meta"].get("repo", ""))}),
        "accepted_rows": len(boards),
        "accepted_component_rows": sum(int(b["meta"]["num_comps"]) for b in boards),
        "accepted_pad_rows": sum(int(b["meta"]["num_pads"]) for b in boards),
        "accepted_net_rows": sum(int(b["meta"]["num_nets"]) for b in boards),
        "accepted_decoup_pairs": sum(int(b["meta"]["num_decoup_pairs"]) for b in boards),
        "accepted_sch_edges": sum(int(b["meta"]["num_sch_edges"]) for b in boards),
        "accepted_holes_total": sum(int(b["meta"]["num_holes"]) for b in boards),
        "copper_layers_distribution": {str(k): v for k, v in sorted(Counter(int(b["meta"]["copper_layers"]) for b in boards).items())},
        "copper_layers_source_counts": dict(Counter(str(b["meta"].get("copper_layers_source", "")) for b in boards)),
        "geometry_source_counts": dict(Counter(str(b["meta"].get("geometry_source", "")) for b in boards)),
        "sch_geometry_source_counts": dict(Counter(str(b["meta"].get("sch_geometry_source", "")) for b in boards)),
        "routed_boards_with_tracks": sum(1 for b in boards if int(b["meta"].get("tracks_count", 0)) > 0),
        "routed_boards_with_vias": sum(1 for b in boards if int(b["meta"].get("vias_count", 0)) > 0),
        "status_counts": dict(Counter(a.get("status", "UNKNOWN") for a in audits)),
        "skip_reasons": dict(Counter(a.get("reason", "") for a in audits if a.get("status") != "OK")),
        "split_board_counts": {s: len(boards_by_split[s]) for s in ("train", "val", "test")},
        "output_sha256": sha256_file(out_bundle),
    }
    args.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
