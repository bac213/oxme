# -*- coding: utf-8 -*-
r"""Unified Pure-Python JLC EDA Pro Native Parser + 4-Gate Geometric Quality Filter.

Supports ALL 4 JLC EDA Pro native formats (zero GUI required):
  1. .eprj3        (Pro v3 folder: *.epcb2 + *.esch2 in `header||payload|` JSONL)
  2. .epro2        (Pro v2.2+ ZIP containing *.epru in `header||payload|` JSONL)
  3. .epro         (Pro v2.0 ZIP containing PCB/*.epcb, FOOTPRINT/*.efoo, SHEET/*/*.esch JSON-array lines)
  4. epcb_unpacked (Unpacked Pro v2.0 dir with *.epcb / *.efoo / *.esch)

Coordinate units: 1 EasyEDA Pro internal unit = 1 mil = 0.0254 mm (verified against ISO ID-1 & real track endpoints).
Bottom-layer pad transform: mirror Y locally (`py -> -py`), then rotate by `+angle` (verified against real track touches).

Outputs:
  - E:\rwkk\tools\pcb-foundation\expansion\jlc_scale\epro_scan\exports\<board_id>\
      {ad26_pcb_geometry.json, ad26_sch_geometry.json, ad26_compiled_ir.json}
    (AD26-v2-compatible normalized geometry JSON with geometry_source="JLC_PRO_NATIVE_V1" + LCSC part numbers!)
  - E:\rwkk\tools\pcb-foundation\expansion\jlc_scale\epro_scan\jlc_v1_quality_manifest.json
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

AD_SCALE = Path(r"E:\rwkk\tools\pcb-foundation\expansion\ad_scale")
SCAN_DIR = Path(r"E:\rwkk\tools\pcb-foundation\expansion\jlc_scale\epro_scan")
OUT_EXPORTS = SCAN_DIR / "exports"

sys.path.insert(0, str(AD_SCALE))
from geom_quality_gate import evaluate_pcb_geometry  # noqa: E402

MIL_TO_MM = 0.0254
COPPER_LAYER_IDS = {1, 2} | set(range(15, 47))


def _layer_name(lid: int) -> str:
    if lid == 1:
        return "Top Layer"
    if lid == 2:
        return "Bottom Layer"
    if 15 <= lid <= 46:
        return f"Mid Layer {lid - 14}"
    if lid == 12:
        return "Multi-Layer"
    return f"Layer_{lid}"


def _extract_poly_points_mil(path_obj: Any) -> List[Tuple[float, float]]:
    """Decode EasyEDA Pro path formats into a list of (x_mil, y_mil) points."""
    pts: List[Tuple[float, float]] = []
    if not isinstance(path_obj, list) or not path_obj:
        return pts
    # Nested list of sub-paths e.g. [["CIRCLE", cx, cy, r]] or [[x0, y0, "L", ...]]
    if isinstance(path_obj[0], list):
        for sub in path_obj:
            pts.extend(_extract_poly_points_mil(sub))
        return pts
    head = path_obj[0]
    if isinstance(head, str):
        cmd = head.upper()
        if cmd == "R" and len(path_obj) >= 5:
            # EasyEDA Pro R-rect: ["R", x, y, w, h, rot_deg?, corner_r?]
            # In EasyEDA Pro Y-up coordinates, (x, y) is the TOP-LEFT corner, so unrotated height goes DOWN (y - h)!
            try:
                x, y, w, h = float(path_obj[1]), float(path_obj[2]), float(path_obj[3]), float(path_obj[4])
                rot = float(path_obj[5]) if len(path_obj) >= 6 and isinstance(path_obj[5], (int, float)) else 0.0
                corners = [(0.0, 0.0), (w, 0.0), (w, -h), (0.0, -h)]
                if abs(rot % 360.0) > 1e-3:
                    rad = math.radians(rot)
                    co, si = math.cos(rad), math.sin(rad)
                    return [(x + dx * co - dy * si, y + dx * si + dy * co) for dx, dy in corners]
                return [(x + dx, y + dy) for dx, dy in corners]
            except Exception:
                return pts
        if cmd == "CIRCLE" and len(path_obj) >= 4:
            try:
                cx, cy, r = float(path_obj[1]), float(path_obj[2]), float(path_obj[3])
                return [(cx + r * math.cos(2 * math.pi * k / 24), cy + r * math.sin(2 * math.pi * k / 24)) for k in range(24)]
            except Exception:
                return pts
        return pts

    # Flat polyline stream: [x0, y0, "L", x1, y1, ..., "ARC"|"CARC", angle, end_x, end_y, ...]
    i = 0
    n = len(path_obj)
    while i < n:
        v = path_obj[i]
        if isinstance(v, str):
            cu = v.upper()
            if cu in ("ARC", "CARC"):
                if i + 3 < n and isinstance(path_obj[i + 2], (int, float)) and isinstance(path_obj[i + 3], (int, float)):
                    pts.append((float(path_obj[i + 2]), float(path_obj[i + 3])))
                i += 4
                continue
            i += 1
            continue
        if i + 1 < n and isinstance(v, (int, float)) and isinstance(path_obj[i + 1], (int, float)):
            pts.append((float(v), float(path_obj[i + 1])))
            i += 2
        else:
            i += 1
    return pts


def _extract_outline_mm(outline_polys: List[List[Tuple[float, float]]], outline_lines: List[Tuple[float, float, float, float]]) -> List[List[float]]:
    """Extract board outline polygon from Layer 11 primitives (supports single closed POLY or multi-segment POLY/LINE)."""
    all_pts: List[Tuple[float, float]] = []
    best_pts: List[Tuple[float, float]] = []
    best_area = -1.0
    for pts in outline_polys:
        all_pts.extend(pts)
        if len(pts) < 3:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        if area > best_area:
            best_area = area
            best_pts = pts
    for x1, y1, x2, y2 in outline_lines:
        all_pts.append((x1, y1))
        all_pts.append((x2, y2))

    # Compare largest single closed poly vs combined bounding area of all Layer-11 primitives
    if all_pts:
        axs = [p[0] for p in all_pts]
        ays = [p[1] for p in all_pts]
        all_area = (max(axs) - min(axs)) * (max(ays) - min(ays))
        if best_pts and best_area >= 0.65 * all_area and best_area > 100.0:
            return [[round(x * MIL_TO_MM, 4), round(y * MIL_TO_MM, 4)] for x, y in best_pts]
        if all_area > 100.0:
            x0, x1 = min(axs) * MIL_TO_MM, max(axs) * MIL_TO_MM
            y0, y1 = min(ays) * MIL_TO_MM, max(ays) * MIL_TO_MM
            return [[round(x0, 4), round(y0, 4)], [round(x1, 4), round(y0, 4)], [round(x1, 4), round(y1, 4)], [round(x0, 4), round(y1, 4)]]
    return []


def _pad_dims_from_v3(pj: Dict[str, Any]) -> Tuple[float, float, float]:
    dp = pj.get("defaultPad") or {}
    w = float(dp.get("width") or dp.get("diameter") or 20.0) * MIL_TO_MM
    h = float(dp.get("height") or dp.get("width") or dp.get("diameter") or 20.0) * MIL_TO_MM
    hole_obj = pj.get("hole")
    hole = 0.0
    if isinstance(hole_obj, dict):
        hole = float(hole_obj.get("width") or hole_obj.get("diameter") or 0.0) * MIL_TO_MM
    return max(0.05, w), max(0.05, h), max(0.0, hole)


def _pad_dims_from_v2(arr: List[Any]) -> Tuple[float, float, float]:
    # ["PAD", id, lock, net, layerId, num, x, y, rot, hole_spec, pad_spec, ...]
    hole = 0.0
    if len(arr) > 9 and isinstance(arr[9], list) and len(arr[9]) >= 2 and isinstance(arr[9][1], (int, float)):
        hole = float(arr[9][1]) * MIL_TO_MM
    w = h = 20.0 * MIL_TO_MM
    if len(arr) > 10 and isinstance(arr[10], list):
        ps = arr[10]
        if len(ps) >= 3 and isinstance(ps[1], (int, float)) and isinstance(ps[2], (int, float)):
            w, h = float(ps[1]) * MIL_TO_MM, float(ps[2]) * MIL_TO_MM
        elif len(ps) >= 2 and isinstance(ps[1], (int, float)):
            w = h = float(ps[1]) * MIL_TO_MM
    return max(0.05, w), max(0.05, h), max(0.0, hole)


def _transform_pad(cx: float, cy: float, ang_deg: float, is_bottom: bool, px: float, py: float) -> Tuple[float, float]:
    ly = -py if is_bottom else py
    rad = math.radians(ang_deg)
    co, si = math.cos(rad), math.sin(rad)
    return (cx + px * co - ly * si, cy + px * si + ly * co)


def parse_v3_stream(lines: Iterable[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Parse EasyEDA Pro v3 / .epcb2 / .esch2 / .epru (`header||payload|`) stream -> (pcb_boards, sch_sheets)."""
    footprints: Dict[str, Dict[str, Any]] = {}
    devices: Dict[str, Dict[str, Any]] = {}
    pcbs: List[Dict[str, Any]] = []
    sch_sheets: List[Dict[str, Any]] = []

    cur_doc: Optional[str] = None
    cur_uuid: Optional[str] = None
    cur_pcb: Optional[Dict[str, Any]] = None
    cur_sch: Optional[Dict[str, Any]] = None

    for raw in lines:
        if "||" not in raw:
            continue
        h, _, rest = raw.partition("||")
        rest = rest.rstrip("|\r\n ")
        if not rest:
            continue
        try:
            hj = json.loads(h)
            pj = json.loads(rest)
        except Exception:
            continue
        if not isinstance(hj, dict) or not isinstance(pj, dict):
            continue
        t = hj.get("type")
        if t == "DOCHEAD":
            cur_doc = str(pj.get("docType") or "")
            cur_uuid = str(pj.get("uuid") or "")
            cur_pcb = None
            cur_sch = None
            if cur_doc == "FOOTPRINT":
                footprints[cur_uuid] = {"uuid": cur_uuid, "title": "", "pads": []}
            elif cur_doc == "DEVICE":
                devices[cur_uuid] = {"uuid": cur_uuid, "title": "", "lcsc_part": "", "mpn": "", "value": ""}
            elif cur_doc == "PCB":
                cur_pcb = {
                    "uuid": cur_uuid, "title": "", "comps": {}, "attrs": collections.defaultdict(dict),
                    "pad_nets": {}, "standalone_pads": [], "tracks": [], "vias": [],
                    "outline_polys": [], "outline_lines": [], "used_copper_layers": set(),
                }
                pcbs.append(cur_pcb)
            elif cur_doc in ("SCH_PAGE", "SCH", "SCHEMATIC"):
                cur_sch = {
                    "uuid": cur_uuid, "title": "", "comps": {}, "attrs": collections.defaultdict(dict),
                    "wires": [], "netlabels": [], "pins": 0,
                }
                sch_sheets.append(cur_sch)
            continue

        if cur_doc == "DEVICE" and cur_uuid in devices:
            dev = devices[cur_uuid]
            if t == "META":
                dev["title"] = str(pj.get("title") or "")
            elif t == "ATTR":
                k = str(pj.get("key") or "")
                v = str(pj.get("value") or "").strip()
                if k in ("Supplier Part", "LCSC Part", "LCSC Part Name") and v:
                    dev["lcsc_part"] = v
                elif k in ("Manufacturer Part", "MPN") and v:
                    dev["mpn"] = v
                elif k == "Value" and v:
                    dev["value"] = v
            elif t == "DEVICE_INFO" or t == "PROPS":
                for k in ("Supplier Part", "LCSC Part"):
                    if pj.get(k):
                        dev["lcsc_part"] = str(pj[k]).strip()
                if pj.get("Manufacturer Part"):
                    dev["mpn"] = str(pj["Manufacturer Part"]).strip()
        elif cur_doc == "FOOTPRINT" and cur_uuid in footprints:
            fp = footprints[cur_uuid]
            if t == "META":
                fp["title"] = str(pj.get("title") or "")
            elif t == "PAD":
                w_mm, h_mm, hole_mm = _pad_dims_from_v3(pj)
                fp["pads"].append({
                    "id": str(hj.get("id") or ""),
                    "num": str(pj.get("num") or ""),
                    "cx": float(pj.get("centerX") or 0.0),
                    "cy": float(pj.get("centerY") or 0.0),
                    "layer_id": int(pj.get("layerId") or 1),
                    "w_mm": w_mm, "h_mm": h_mm, "hole_mm": hole_mm,
                })
        elif cur_doc == "PCB" and cur_pcb is not None:
            if t == "META":
                cur_pcb["title"] = str(pj.get("title") or "")
            elif t == "LAYER":
                try:
                    lid = int(pj.get("layerId") or json.loads(str(hj.get("id")))[1])
                except Exception:
                    lid = 0
                if lid in COPPER_LAYER_IDS and pj.get("use"):
                    cur_pcb["used_copper_layers"].add(lid)
            elif t == "COMPONENT":
                cid = str(hj.get("id") or "")
                cur_pcb["comps"][cid] = {
                    "id": cid,
                    "layer_id": int(pj.get("layerId") or 1),
                    "x": float(pj.get("x") or 0.0),
                    "y": float(pj.get("y") or 0.0),
                    "angle": float(pj.get("angle") or 0.0),
                    "attrs": pj.get("attrs") if isinstance(pj.get("attrs"), dict) else {},
                }
            elif t == "ATTR":
                pid = str(pj.get("parentId") or "")
                key = str(pj.get("key") or "")
                if pid and key:
                    cur_pcb["attrs"][pid][key] = str(pj.get("value") or "")
            elif t == "PAD_NET":
                try:
                    arr = json.loads(str(hj.get("id")))
                except Exception:
                    arr = []
                if isinstance(arr, list) and len(arr) >= 4:
                    cur_pcb["pad_nets"][(str(arr[1]), str(arr[3]))] = str(pj.get("padNet") or "")
                    cur_pcb["pad_nets"].setdefault((str(arr[1]), f"num:{arr[2]}"), str(pj.get("padNet") or ""))
            elif t == "LINE":
                lid = int(pj.get("layerId") or 0)
                x1, y1 = float(pj.get("startX") or 0.0), float(pj.get("startY") or 0.0)
                x2, y2 = float(pj.get("endX") or 0.0), float(pj.get("endY") or 0.0)
                if lid in COPPER_LAYER_IDS:
                    cur_pcb["tracks"].append({
                        "x1_mm": round(x1 * MIL_TO_MM, 4), "y1_mm": round(y1 * MIL_TO_MM, 4),
                        "x2_mm": round(x2 * MIL_TO_MM, 4), "y2_mm": round(y2 * MIL_TO_MM, 4),
                        "width_mm": round(float(pj.get("width") or 10.0) * MIL_TO_MM, 4),
                        "net": str(pj.get("netName") or ""),
                        "layer": _layer_name(lid),
                    })
                elif lid == 11:
                    cur_pcb["outline_lines"].append((x1, y1, x2, y2))
            elif t == "VIA":
                cur_pcb["vias"].append({
                    "x_mm": round(float(pj.get("centerX") or 0.0) * MIL_TO_MM, 4),
                    "y_mm": round(float(pj.get("centerY") or 0.0) * MIL_TO_MM, 4),
                    "size_mm": round(float(pj.get("viaDiameter") or 24.0) * MIL_TO_MM, 4),
                    "hole_mm": round(float(pj.get("holeDiameter") or 12.0) * MIL_TO_MM, 4),
                    "net": str(pj.get("netName") or ""),
                    "l1": "Top Layer", "l2": "Bottom Layer",
                })
            elif t == "POLY":
                if int(pj.get("layerId") or 0) == 11:
                    pts = _extract_poly_points_mil(pj.get("path"))
                    if len(pts) >= 2:
                        cur_pcb["outline_polys"].append(pts)
        elif cur_doc in ("SCH_PAGE", "SCH", "SCHEMATIC") and cur_sch is not None:
            if t == "META":
                cur_sch["title"] = str(pj.get("title") or "")
            elif t == "COMPONENT":
                cid = str(hj.get("id") or "")
                cur_sch["comps"][cid] = {
                    "id": cid, "x": float(pj.get("x") or 0.0), "y": float(pj.get("y") or 0.0),
                    "angle": float(pj.get("angle") or 0.0),
                    "attrs": pj.get("attrs") if isinstance(pj.get("attrs"), dict) else {},
                }
            elif t == "ATTR":
                pid = str(pj.get("parentId") or "")
                key = str(pj.get("key") or "")
                if pid and key:
                    cur_sch["attrs"][pid][key] = str(pj.get("value") or "")
            elif t == "WIRE":
                cur_sch["wires"].append(pj)
            elif t in ("NETLABEL", "NET_LABEL", "NETFLAG", "NETPORT"):
                cur_sch["netlabels"].append(pj)

    # Resolve footprints + devices onto components for every PCB
    resolved_pcbs = [_finalize_pcb(p, footprints, devices) for p in pcbs if p["comps"]]
    return resolved_pcbs, sch_sheets


def parse_v2_epro_files(
    pcb_texts: List[Tuple[str, str]],
    efoo_texts: Dict[str, str],
    esch_texts: List[Tuple[str, str]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Parse EasyEDA Pro v2.0 JSON-array `.epcb` + `.efoo` + `.esch`."""
    footprints: Dict[str, Dict[str, Any]] = {}
    for fp_uuid, txt in efoo_texts.items():
        fp = {"uuid": fp_uuid, "title": "", "pads": []}
        for raw in txt.splitlines():
            s = raw.strip()
            if not s.startswith("["):
                continue
            try:
                arr = json.loads(s)
            except Exception:
                continue
            if not isinstance(arr, list) or not arr:
                continue
            t = arr[0]
            if t == "ATTR" and len(arr) >= 9 and arr[7] == "Footprint":
                fp["title"] = str(arr[8] or "")
            elif t == "PAD" and len(arr) >= 8:
                w_mm, h_mm, hole_mm = _pad_dims_from_v2(arr)
                try:
                    cx, cy = float(arr[6]), float(arr[7])
                except Exception:
                    continue
                fp["pads"].append({
                    "id": str(arr[1]),
                    "num": str(arr[5] or ""),
                    "cx": cx, "cy": cy,
                    "layer_id": int(arr[4] or 1),
                    "w_mm": w_mm, "h_mm": h_mm, "hole_mm": hole_mm,
                })
        footprints[fp_uuid] = fp

    pcbs: List[Dict[str, Any]] = []
    for name, txt in pcb_texts:
        cur_pcb = {
            "uuid": Path(name).stem, "title": Path(name).stem, "comps": {},
            "attrs": collections.defaultdict(dict), "pad_nets": {}, "standalone_pads": [],
            "tracks": [], "vias": [], "outline_polys": [], "outline_lines": [], "used_copper_layers": set(),
        }
        for raw in txt.splitlines():
            s = raw.strip()
            if not s.startswith("["):
                continue
            try:
                arr = json.loads(s)
            except Exception:
                continue
            if not isinstance(arr, list) or not arr:
                continue
            t = arr[0]
            if t == "LAYER" and len(arr) >= 5:
                try:
                    lid = int(arr[1])
                    if lid in COPPER_LAYER_IDS and arr[4]:
                        cur_pcb["used_copper_layers"].add(lid)
                except Exception:
                    pass
            elif t == "COMPONENT" and len(arr) >= 7:
                cid = str(arr[1])
                try:
                    cur_pcb["comps"][cid] = {
                        "id": cid, "layer_id": int(arr[3] or 1),
                        "x": float(arr[4]), "y": float(arr[5]), "angle": float(arr[6] or 0.0),
                        "attrs": arr[7] if len(arr) > 7 and isinstance(arr[7], dict) else {},
                    }
                except Exception:
                    pass
            elif t == "ATTR" and len(arr) >= 9:
                pid = str(arr[3] or "")
                key = str(arr[7] or "")
                if pid and key:
                    cur_pcb["attrs"][pid][key] = str(arr[8] or "")
            elif t == "PAD_NET" and len(arr) >= 5:
                cur_pcb["pad_nets"][(str(arr[1]), str(arr[4]))] = str(arr[3] or "")
                cur_pcb["pad_nets"].setdefault((str(arr[1]), f"num:{arr[2]}"), str(arr[3] or ""))
            elif t == "LINE" and len(arr) >= 10:
                try:
                    lid = int(arr[4])
                    x1, y1, x2, y2 = float(arr[5]), float(arr[6]), float(arr[7]), float(arr[8])
                    w = float(arr[9] or 10.0)
                except Exception:
                    continue
                if lid in COPPER_LAYER_IDS:
                    cur_pcb["tracks"].append({
                        "x1_mm": round(x1 * MIL_TO_MM, 4), "y1_mm": round(y1 * MIL_TO_MM, 4),
                        "x2_mm": round(x2 * MIL_TO_MM, 4), "y2_mm": round(y2 * MIL_TO_MM, 4),
                        "width_mm": round(w * MIL_TO_MM, 4),
                        "net": str(arr[3] or ""),
                        "layer": _layer_name(lid),
                    })
                elif lid == 11:
                    cur_pcb["outline_lines"].append((x1, y1, x2, y2))
            elif t == "VIA" and len(arr) >= 9:
                try:
                    cur_pcb["vias"].append({
                        "x_mm": round(float(arr[5]) * MIL_TO_MM, 4),
                        "y_mm": round(float(arr[6]) * MIL_TO_MM, 4),
                        "hole_mm": round(float(arr[7]) * MIL_TO_MM, 4),
                        "size_mm": round(float(arr[8]) * MIL_TO_MM, 4),
                        "net": str(arr[3] or ""),
                        "l1": "Top Layer", "l2": "Bottom Layer",
                    })
                except Exception:
                    pass
            elif t == "POLY" and len(arr) >= 7:
                try:
                    if int(arr[4]) == 11:
                        pts = _extract_poly_points_mil(arr[6])
                        if len(pts) >= 2:
                            cur_pcb["outline_polys"].append(pts)
                except Exception:
                    pass
        if cur_pcb["comps"]:
            pcbs.append(_finalize_pcb(cur_pcb, footprints, {}))

    sch_sheets: List[Dict[str, Any]] = []
    for name, txt in esch_texts:
        comps = {}
        attrs = collections.defaultdict(dict)
        wires = 0
        netlabels = 0
        for raw in txt.splitlines():
            s = raw.strip()
            if not s.startswith("["):
                continue
            try:
                arr = json.loads(s)
            except Exception:
                continue
            if not arr:
                continue
            t = arr[0]
            if t == "COMPONENT" and len(arr) >= 5:
                comps[str(arr[1])] = {"id": str(arr[1]), "x": float(arr[3]), "y": float(arr[4])}
            elif t == "ATTR" and len(arr) >= 9:
                attrs[str(arr[3])][str(arr[7])] = str(arr[8] or "")
            elif t == "WIRE":
                wires += 1
            elif t in ("NETLABEL", "NETFLAG", "NETPORT"):
                netlabels += 1
        sch_sheets.append({"uuid": Path(name).stem, "title": name, "comps": comps, "attrs": attrs, "n_wires": wires, "n_netlabels": netlabels})

    return pcbs, sch_sheets


def _finalize_pcb(p: Dict[str, Any], footprints: Dict[str, Dict[str, Any]], devices: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    outline_mm = _extract_outline_mm(p["outline_polys"], p["outline_lines"])
    components = []
    pads = []
    used_refs = collections.Counter()

    for cid, c in p["comps"].items():
        amap = p["attrs"].get(cid, {})
        raw_attrs = c.get("attrs") or {}
        ref = (amap.get("Designator") or raw_attrs.get("Designator") or "").strip()
        if not ref:
            ref = f"U_{cid[:6]}"
        used_refs[ref] += 1
        if used_refs[ref] > 1:
            ref = f"{ref}_{used_refs[ref]}"
        fp_uuid = (amap.get("Footprint") or raw_attrs.get("Footprint") or "").strip()
        fp_obj = footprints.get(fp_uuid)
        fp_name = (fp_obj["title"] if fp_obj and fp_obj["title"] else amap.get("FootprintName") or fp_uuid[:16])
        dev_uuid = (amap.get("Device") or raw_attrs.get("Device") or "").strip()
        dev_obj = devices.get(dev_uuid) or {}
        val = (amap.get("Value") or amap.get("Name") or dev_obj.get("value") or dev_obj.get("title") or amap.get("Manufacturer Part") or "").strip()
        if not val and isinstance(raw_attrs.get("DeviceName"), str):
            try:
                dn = json.loads(raw_attrs["DeviceName"])
                val = str(dn.get("name") or "")
            except Exception:
                val = raw_attrs["DeviceName"][:40]
        lcsc = (amap.get("Supplier Part") or amap.get("LCSC Part") or dev_obj.get("lcsc_part") or "").strip()
        mpn = (amap.get("Manufacturer Part") or dev_obj.get("mpn") or dev_obj.get("title") or "").strip()

        cx_mil, cy_mil = c["x"], c["y"]
        ang = float(c["angle"]) % 360.0
        is_bot = int(c["layer_id"]) == 2
        layer_str = "Bottom Layer" if is_bot else "Top Layer"

        xs, ys = [], []
        if fp_obj and fp_obj["pads"]:
            for fp_pad in fp_obj["pads"]:
                ax_mil, ay_mil = _transform_pad(cx_mil, cy_mil, ang, is_bot, fp_pad["cx"], fp_pad["cy"])
                ax_mm, ay_mm = ax_mil * MIL_TO_MM, ay_mil * MIL_TO_MM
                net = p["pad_nets"].get((cid, fp_pad["id"])) or p["pad_nets"].get((cid, f"num:{fp_pad['num']}")) or ""
                pl = fp_pad["layer_id"]
                if pl == 12:
                    pl_str = "Multi-Layer"
                elif is_bot:
                    pl_str = "Bottom Layer" if pl == 1 else "Top Layer"
                else:
                    pl_str = "Top Layer" if pl == 1 else "Bottom Layer"
                pads.append({
                    "ref": ref,
                    "pin": fp_pad["num"] or fp_pad["id"],
                    "x_mm": round(ax_mm, 4),
                    "y_mm": round(ay_mm, 4),
                    "size_x_mm": round(fp_pad["w_mm"], 4),
                    "size_y_mm": round(fp_pad["h_mm"], 4),
                    "hole_mm": round(fp_pad["hole_mm"], 4),
                    "layer": pl_str,
                    "net": net,
                })
                xs.extend([ax_mm - fp_pad["w_mm"] * 0.5, ax_mm + fp_pad["w_mm"] * 0.5])
                ys.extend([ay_mm - fp_pad["h_mm"] * 0.5, ay_mm + fp_pad["h_mm"] * 0.5])

        cx_mm, cy_mm = cx_mil * MIL_TO_MM, cy_mil * MIL_TO_MM
        bbox_mm = [round(min(xs), 4), round(min(ys), 4), round(max(xs), 4), round(max(ys), 4)] if xs else [round(cx_mm - 1.0, 4), round(cy_mm - 1.0, 4), round(cx_mm + 1.0, 4), round(cy_mm + 1.0, 4)]
        components.append({
            "ref": ref,
            "value": val[:64],
            "footprint": fp_name[:64],
            "lcsc_part": lcsc[:24],
            "mpn": mpn[:64],
            "x_mm": round(cx_mm, 4),
            "y_mm": round(cy_mm, 4),
            "rotation_deg": round(ang, 2),
            "layer": layer_str,
            "bbox_mm": bbox_mm,
        })

    trk_layers = {t["layer"] for t in p["tracks"]}
    rep_layers = max(len(p["used_copper_layers"]), len(trk_layers), 2 if p["tracks"] else 0)
    return {
        "geometry_source": "JLC_PRO_NATIVE_V1",
        "coordinate_units": "mm",
        "pcb_uuid": p["uuid"],
        "pcb_title": p["title"],
        "copper_layer_count": rep_layers,
        "board_outline_mm": outline_mm,
        "components": components,
        "pads": pads,
        "tracks": p["tracks"],
        "vias": p["vias"],
    }


def _struct_fp(pcb: Dict[str, Any]) -> str:
    n_c = len(pcb["components"])
    n_p = len(pcb["pads"])
    n_t = len(pcb["tracks"])
    n_v = len(pcb["vias"])
    nets = sorted({pd["net"] for pd in pcb["pads"] if pd["net"]})[:20]
    refs = sorted(c["ref"] for c in pcb["components"])[:25]
    raw = f"{n_c}|{n_p}|{n_t}|{n_v}|{','.join(refs)}|{','.join(nets)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def load_project(rec: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    repo_root = Path(rec["local_repo"])
    fmt = rec["format"]
    if fmt == "epro2":
        fp = repo_root / rec["file"].replace("/", os.sep)
        if not fp.is_file() or not zipfile.is_zipfile(fp):
            return [], []
        with zipfile.ZipFile(fp) as z:
            eprus = [n for n in z.namelist() if n.lower().endswith(".epru")]
            if eprus:
                txt = z.read(eprus[0]).decode("utf-8", errors="replace")
                return parse_v3_stream(txt.splitlines())
            # Some .epro2 files might use v2 .epcb layout inside
            epcbs = [(n, z.read(n).decode("utf-8", errors="replace")) for n in z.namelist() if n.lower().endswith(".epcb")]
            efoos = {Path(n).stem: z.read(n).decode("utf-8", errors="replace") for n in z.namelist() if n.lower().endswith(".efoo")}
            eschs = [(n, z.read(n).decode("utf-8", errors="replace")) for n in z.namelist() if n.lower().endswith(".esch")]
            if epcbs:
                return parse_v2_epro_files(epcbs, efoos, eschs)
        return [], []
    if fmt == "epro":
        fp = repo_root / rec["file"].replace("/", os.sep)
        if not fp.is_file() or not zipfile.is_zipfile(fp):
            return [], []
        with zipfile.ZipFile(fp) as z:
            eprus = [n for n in z.namelist() if n.lower().endswith(".epru")]
            if eprus:
                txt = z.read(eprus[0]).decode("utf-8", errors="replace")
                return parse_v3_stream(txt.splitlines())
            epcbs = [(n, z.read(n).decode("utf-8", errors="replace")) for n in z.namelist() if n.lower().endswith(".epcb")]
            efoos = {Path(n).stem: z.read(n).decode("utf-8", errors="replace") for n in z.namelist() if n.lower().endswith(".efoo")}
            eschs = [(n, z.read(n).decode("utf-8", errors="replace")) for n in z.namelist() if n.lower().endswith(".esch")]
            return parse_v2_epro_files(epcbs, efoos, eschs)
    if fmt == "eprj3":
        all_pcbs: List[Dict[str, Any]] = []
        all_schs: List[Dict[str, Any]] = []
        for rel in rec.get("pcb_files") or []:
            p = repo_root / rel.replace("/", os.sep)
            if p.is_file():
                ps, ss = parse_v3_stream(p.read_text(encoding="utf-8", errors="replace").splitlines())
                all_pcbs.extend(ps)
                all_schs.extend(ss)
        for rel in rec.get("sch_files") or []:
            p = repo_root / rel.replace("/", os.sep)
            if p.is_file():
                _, ss = parse_v3_stream(p.read_text(encoding="utf-8", errors="replace").splitlines())
                all_schs.extend(ss)
        return all_pcbs, all_schs
    if fmt == "epcb_unpacked":
        droot = repo_root / (rec.get("dir") or "").replace("/", os.sep)
        epcbs = [(rel, (repo_root / rel.replace("/", os.sep)).read_text(encoding="utf-8", errors="replace"))
                 for rel in (rec.get("pcb_files") or []) if (repo_root / rel.replace("/", os.sep)).is_file()]
        eschs = [(rel, (repo_root / rel.replace("/", os.sep)).read_text(encoding="utf-8", errors="replace"))
                 for rel in (rec.get("sch_files") or []) if (repo_root / rel.replace("/", os.sep)).is_file()]
        efoos = {}
        if droot.is_dir():
            for ef in droot.rglob("*.efoo"):
                efoos[ef.stem] = ef.read_text(encoding="utf-8", errors="replace")
        return parse_v2_epro_files(epcbs, efoos, eschs)
    return [], []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-exports", action="store_true", default=True)
    args = ap.parse_args()

    t0 = time.time()
    OUT_EXPORTS.mkdir(parents=True, exist_ok=True)
    res_path = SCAN_DIR / "clone_v2_results.jsonl"
    latest = {}
    for l in res_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if l.strip():
            try:
                r = json.loads(l)
                latest[r["board_id"]] = r
            except Exception:
                pass
    ok_projs = [r for r in latest.values() if r.get("status") == "ok"]
    print(f"[jlc-parse] loading {len(ok_projs)} cloned Pro projects...", flush=True)

    seen_fp = set()
    tier_cnt = collections.Counter()
    reason_cnt = collections.Counter()
    fmt_acc = collections.Counter()
    layer_acc = collections.Counter()
    boards_manifest: Dict[str, Any] = {}
    tot_c = tot_p = tot_t = tot_v = tot_lcsc = dup_cnt = parse_err = 0

    for idx, rec in enumerate(ok_projs, 1):
        try:
            pcbs, schs = load_project(rec)
        except Exception:
            parse_err += 1
            continue
        for b_idx, pcb in enumerate(pcbs):
            fp = _struct_fp(pcb)
            if fp in seen_fp:
                dup_cnt += 1
                continue
            seen_fp.add(fp)
            slug = re.sub(r"[^A-Za-z0-9_]+", "_", f"{rec['repo']}_{Path(rec.get('file') or rec.get('dir') or 'root').stem}").strip("_")[:56]
            h4 = hashlib.md5(f"{rec['board_id']}#{b_idx}".encode("utf-8")).hexdigest()[:4]
            bid = f"jlc_{slug}_{h4}"

            q = evaluate_pcb_geometry(
                board_id=bid,
                comps=pcb["components"],
                pads=pcb["pads"],
                tracks=pcb["tracks"],
                vias=pcb["vias"],
                outline=pcb["board_outline_mm"],
                reported_layers=int(pcb.get("copper_layer_count") or 2),
            )
            lcsc_cnt = sum(1 for c in pcb["components"] if re.match(r"^C\d{4,}$", c.get("lcsc_part") or ""))
            q["repo"] = rec["repo"]
            q["license"] = rec["license"]
            q["format"] = rec["format"]
            q["source_board_id"] = rec["board_id"]
            q["sch_sheets"] = len(schs)
            q["lcsc_part_count"] = lcsc_cnt
            q["struct_fp"] = fp
            boards_manifest[bid] = q
            tier_cnt[q["tier"]] += 1
            for r in q["reasons"]:
                reason_cnt[r.split("(")[0]] += 1

            if q["accepted"]:
                fmt_acc[rec["format"]] += 1
                layer_acc[q["metrics"]["layers"]] += 1
                tot_c += len(pcb["components"])
                tot_p += len(pcb["pads"])
                tot_t += len(pcb["tracks"])
                tot_v += len(pcb["vias"])
                tot_lcsc += lcsc_cnt
                if args.write_exports:
                    bdir = OUT_EXPORTS / bid
                    bdir.mkdir(parents=True, exist_ok=True)
                    pcb_out = {
                        **pcb,
                        "board_id": bid,
                        "repo": rec["repo"],
                        "license": rec["license"],
                        "format": rec["format"],
                        "geom_quality_tier": q["tier"],
                        "geom_quality_score": q["geom_quality_score"],
                    }
                    (bdir / "jlc_pcb_geometry.json").write_text(json.dumps(pcb_out, ensure_ascii=False), encoding="utf-8")
                    # Lightweight schematic summary & compiled IR for downstream macro/micro/sch adapters
                    ir_comps = [
                        {"ref": c["ref"], "value": c["value"], "footprint": c["footprint"], "lcsc_part": c["lcsc_part"], "mpn": c["mpn"]}
                        for c in pcb["components"]
                    ]
                    (bdir / "jlc_compiled_ir.json").write_text(
                        json.dumps({"board_id": bid, "repo": rec["repo"], "license": rec["license"], "sch_sheets": len(schs), "components": ir_comps}, ensure_ascii=False),
                        encoding="utf-8",
                    )
        if idx % 100 == 0 or idx == len(ok_projs):
            print(f"  [parse {idx:3d}/{len(ok_projs)}] unique_pcbs={len(boards_manifest)} accepted={tier_cnt['GOLD']+tier_cnt['SILVER']} dups={dup_cnt}", flush=True)

    acc_repos = len({b["repo"] for b in boards_manifest.values() if b["accepted"]})
    scores_acc = [b["geom_quality_score"] for b in boards_manifest.values() if b["accepted"]]
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "cloned_pro_projects_scanned": len(ok_projs),
        "parse_errors": parse_err,
        "duplicate_pcbs_dropped": dup_cnt,
        "unique_pcbs_audited": len(boards_manifest),
        "tier_counts": dict(tier_cnt),
        "accepted_total": tier_cnt["GOLD"] + tier_cnt["SILVER"],
        "accepted_unique_repos": acc_repos,
        "accepted_by_format": dict(fmt_acc),
        "accepted_layers": {str(k): v for k, v in sorted(layer_acc.items())},
        "accepted_score_mean": round(sum(scores_acc) / max(len(scores_acc), 1), 2),
        "accepted_totals": {"comps": tot_c, "pads": tot_p, "tracks": tot_t, "vias": tot_v, "lcsc_parts": tot_lcsc},
        "reject_reason_counts": dict(reason_cnt.most_common()),
    }
    (SCAN_DIR / "jlc_v1_quality_manifest.json").write_text(
        json.dumps({"summary": summary, "boards": boards_manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("=== JLC NATIVE V1 PARSE + 4-GATE QUALITY SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
