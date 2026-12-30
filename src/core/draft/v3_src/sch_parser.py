"""Full KiCad 6/7/8/9 .kicad_sch AST & Visual Geometry Parser.

Extracts complete single-sheet schematic structure, geometry, connectivity,
text/label bboxes, power symbol orientations, wire crossings, and block frames
for aesthetic quality filtering, SchLayoutGPS, SchCriticGNN, and compilation.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .sch_schema import (
    classify_net,
    classify_sch_component,
    clean_net_name,
    is_polarized_component,
    parse_sch_value_features,
)

_TOKEN_RE = re.compile(
    r"""\s*(?:(\()|(\))|"((?:\\.|[^"\\])*)"|([^\s()"]+))"""
)

PAPER_DIMS_MM: Dict[str, Tuple[float, float]] = {
    "a5": (210.0, 148.0),
    "a4": (297.0, 210.0),
    "a3": (420.0, 297.0),
    "a2": (594.0, 420.0),
    "a1": (841.0, 594.0),
    "a0": (1189.0, 841.0),
    "usletter": (279.4, 215.9),
    "letter": (279.4, 215.9),
    "uslegal": (355.6, 215.9),
    "legal": (355.6, 215.9),
    "ustabloid": (431.8, 279.4),
    "ustabload": (431.8, 279.4),
    "tabloid": (431.8, 279.4),
    "ledger": (431.8, 279.4),
}


def parse_sexpr_fast(text: str) -> List[Any]:
    """Iterative S-expression parser safe for large schematic files."""
    stack: List[List[Any]] = [[]]
    cur = stack[0]
    for m in _TOKEN_RE.finditer(text):
        g_open, g_close, g_str, g_atom = m.groups()
        if g_open is not None:
            nxt: List[Any] = []
            cur.append(nxt)
            stack.append(nxt)
            cur = nxt
        elif g_close is not None:
            if len(stack) > 1:
                stack.pop()
                cur = stack[-1]
        elif g_str is not None:
            if "\\" in g_str:
                g_str = g_str.replace('\\"', '"').replace("\\\\", "\\")
            cur.append(g_str)
        elif g_atom is not None:
            cur.append(g_atom)
    return stack[0][0] if stack[0] else []


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _q(x: float, y: float) -> Tuple[int, int]:
    """Quantize sheet mm coordinates to 0.05 mm integer grid units."""
    return (int(round(x * 20.0)), int(round(y * 20.0)))


def _transform_point(
    lx: float,
    ly: float,
    sx: float,
    sy: float,
    rot_deg: float,
    mirror: Optional[str],
) -> Tuple[float, float]:
    """KiCad lib-symbol (Y-up) -> sheet (Y-down) transform."""
    a = math.radians(rot_deg)
    ca = math.cos(a)
    sa = math.sin(a)
    xr = lx * ca - ly * sa
    yr = lx * sa + ly * ca
    if mirror == "y":
        xr = -xr
    elif mirror == "x":
        yr = -yr
    return round(sx + xr, 3), round(sy - yr, 3)


def _transform_vec(
    vx: float,
    vy: float,
    rot_deg: float,
    mirror: Optional[str],
) -> Tuple[float, float]:
    """Transform a direction vector from lib (Y-up) -> sheet (Y-down)."""
    a = math.radians(rot_deg)
    ca = math.cos(a)
    sa = math.sin(a)
    xr = vx * ca - vy * sa
    yr = vx * sa + vy * ca
    if mirror == "y":
        xr = -xr
    elif mirror == "x":
        yr = -yr
    return round(xr, 4), round(-yr, 4)


@dataclass
class LibPinDef:
    unit: int
    style: int
    number: str
    name: str
    elec_type: str
    lx: float
    ly: float
    dir_deg: float
    length: float


@dataclass
class LibSymbolDef:
    lib_id: str
    is_power: bool
    is_multi_unit: bool
    pins: List[LibPinDef]
    # Graphic body bbox per unit (unit 0 = shared): {unit: (x0, y0, x1, y1)} in lib Y-up coords
    body_bboxes_lib: Dict[int, Tuple[float, float, float, float]]
    # Power graphic centroid relative to pin (0, 0) in lib Y-up coords
    power_centroid_lib: Tuple[float, float] = (0.0, 0.0)


@dataclass
class SchPinInst:
    number: str
    name: str
    elec_type: str
    x_mm: float
    y_mm: float
    out_dx: float  # outward unit vector in sheet space (Y-down)
    out_dy: float
    lib_lx: float
    lib_ly: float
    lib_out_dx: float
    lib_out_dy: float
    net_name: str = ""
    wire_cluster_id: int = 0

    @property
    def sheet_side(self) -> str:
        if abs(self.out_dx) >= abs(self.out_dy):
            return "L" if self.out_dx < 0 else "R"
        return "T" if self.out_dy < 0 else "B"

    @property
    def lib_side(self) -> str:
        if abs(self.lib_out_dx) >= abs(self.lib_out_dy):
            return "L" if self.lib_out_dx < 0 else "R"
        # In lib Y-up: +y is TOP, -y is BOTTOM
        return "T" if self.lib_out_dy > 0 else "B"


@dataclass
class SchCompInst:
    idx: int
    instance_id: str
    ref: str
    value: str
    lib_id: str
    category: str
    unit: int
    x_mm: float
    y_mm: float
    rot_deg: float
    mirror: Optional[str]
    is_multi_unit: bool
    is_polarized: bool
    val_feats: Tuple[float, float, float]
    # Sheet-space body bbox (excluding pin stubs) and full bbox (incl pins)
    body_bbox: Tuple[float, float, float, float]
    full_bbox: Tuple[float, float, float, float]
    # Text bboxes for visible Ref / Value
    ref_text_bbox: Optional[Tuple[float, float, float, float]]
    val_text_bbox: Optional[Tuple[float, float, float, float]]
    pins: List[SchPinInst]
    # Intrinsic library geometry metrics (canonicalized for 2-pin passives!)
    lib_body_w_mm: float
    lib_body_h_mm: float
    lib_pin_side_fracs: Tuple[float, float, float, float]  # L, R, T, B
    lib_pin_elec_fracs: Tuple[float, float, float, float]  # pwr_top_left, gnd_bot_right, in_left, out_right
    pin_span_mm: float
    body_thickness_mm: float
    block_id: int = -1


@dataclass
class SchPowerInst:
    lib_id: str
    ref: str
    value: str
    is_power: bool
    is_gnd: bool
    is_neg_rail: bool
    is_pwr_flag: bool
    x_mm: float
    y_mm: float
    rot_deg: float
    mirror: Optional[str]
    dir_dx: float  # sheet space (Y-down): dy < 0 means UP, dy > 0 means DOWN
    dir_dy: float
    text_bbox: Optional[Tuple[float, float, float, float]]
    wire_cluster_id: int = 0


@dataclass
class SchLabelInst:
    kind: str  # "label", "global_label", "hierarchical_label"
    text: str
    x_mm: float
    y_mm: float
    rot_deg: float
    text_bbox: Tuple[float, float, float, float]
    wire_cluster_id: int = 0


@dataclass
class SchNetInfo:
    net_id: int
    name: str
    is_power: bool
    is_gnd: bool
    is_neg_rail: bool
    pin_refs: List[Tuple[int, str]]  # (comp_idx, pin_num)
    comp_indices: List[int]
    wire_cluster_ids: Set[int]
    label_count: int
    power_flag_count: int
    policy: str  # "direct_wire", "net_label", "local_power_flag"
    pin_wire_cluster_ids: Set[int] = field(default_factory=set)
    annotation_count: int = 0
    needs_cut: bool = False


@dataclass
class SchSheetData:
    path: str
    paper_w_mm: float
    paper_h_mm: float
    components: List[SchCompInst]
    power_symbols: List[SchPowerInst]
    labels: List[SchLabelInst]
    wire_segs: List[Tuple[float, float, float, float]]
    junctions: List[Tuple[float, float]]
    no_connects: List[Tuple[float, float]]
    block_rects: List[Tuple[float, float, float, float]]
    subsheet_rects: List[Tuple[float, float, float, float]]
    nets: List[SchNetInfo]
    raw_tree: Optional[List[Any]] = None


def _parse_text_bbox(
    prop_node: List[Any],
    text_str: str,
    fallback_x: float,
    fallback_y: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Estimate visible text bounding box in sheet mm."""
    if not text_str:
        return None
    tx, ty, tang = fallback_x, fallback_y, 0.0
    fh = 1.27
    hidden = False
    for sub in prop_node:
        if not isinstance(sub, list) or not sub:
            continue
        if sub[0] == "at" and len(sub) >= 3:
            tx = _to_float(sub[1], fallback_x)
            ty = _to_float(sub[2], fallback_y)
            tang = _to_float(sub[3], 0.0) if len(sub) >= 4 else 0.0
        elif sub[0] == "hide":
            if len(sub) == 1 or str(sub[1]).lower() in ("yes", "true", "1"):
                hidden = True
        elif sub[0] == "effects":
            for eff in sub[1:]:
                if not isinstance(eff, list) or not eff:
                    continue
                if eff[0] == "hide":
                    if len(eff) == 1 or str(eff[1]).lower() in ("yes", "true", "1"):
                        hidden = True
                elif eff[0] == "font":
                    for fn in eff[1:]:
                        if isinstance(fn, list) and len(fn) >= 3 and fn[0] == "size":
                            fh = max(0.5, _to_float(fn[2], 1.27))
    if hidden:
        return None
    w = max(1, len(text_str)) * fh * 0.72
    h = fh * 1.15
    rot = int(round(tang)) % 180
    if rot == 90:
        bw, bh = h, w
    else:
        bw, bh = w, h
    return (round(tx - bw * 0.5, 3), round(ty - bh * 0.5, 3), round(tx + bw * 0.5, 3), round(ty + bh * 0.5, 3))


def _collect_graphic_pts(node: List[Any]) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    tag = node[0]
    if tag == "rectangle":
        for sub in node[1:]:
            if isinstance(sub, list) and len(sub) >= 3 and sub[0] in ("start", "end"):
                pts.append((_to_float(sub[1]), _to_float(sub[2])))
    elif tag == "polyline":
        for sub in node[1:]:
            if isinstance(sub, list) and sub and sub[0] == "pts":
                for p in sub[1:]:
                    if isinstance(p, list) and len(p) >= 3 and p[0] == "xy":
                        pts.append((_to_float(p[1]), _to_float(p[2])))
    elif tag == "circle":
        cx, cy, r = 0.0, 0.0, 0.0
        for sub in node[1:]:
            if isinstance(sub, list) and sub:
                if sub[0] == "center" and len(sub) >= 3:
                    cx, cy = _to_float(sub[1]), _to_float(sub[2])
                elif sub[0] == "radius" and len(sub) >= 2:
                    r = _to_float(sub[1])
        pts.extend([(cx - r, cy - r), (cx + r, cy + r)])
    elif tag == "arc":
        for sub in node[1:]:
            if isinstance(sub, list) and len(sub) >= 3 and sub[0] in ("start", "mid", "end"):
                pts.append((_to_float(sub[1]), _to_float(sub[2])))
    return pts


def parse_lib_symbols(tree: List[Any]) -> Dict[str, LibSymbolDef]:
    """Parse (lib_symbols ...) into full LibSymbolDef objects with inheritance resolution."""
    defs: Dict[str, LibSymbolDef] = {}
    extends_map: Dict[str, str] = {}

    def _parse_pins_and_graphics(
        nodes: List[Any],
        unit: int,
        style: int,
        pins_out: List[LibPinDef],
        gpts_by_unit: Dict[int, List[Tuple[float, float]]],
    ) -> None:
        for item in nodes:
            if not isinstance(item, list) or not item:
                continue
            tag = item[0]
            if tag == "pin":
                elec_type = str(item[1]).strip().lower() if len(item) >= 2 else "passive"
                px, py, pdir, plen = 0.0, 0.0, 0.0, 0.0
                has_at = False
                pnum, pname = "", ""
                for sub in item[1:]:
                    if not isinstance(sub, list) or not sub:
                        continue
                    if sub[0] == "at" and len(sub) >= 3:
                        px = _to_float(sub[1])
                        py = _to_float(sub[2])
                        pdir = _to_float(sub[3], 0.0) if len(sub) >= 4 else 0.0
                        has_at = True
                    elif sub[0] == "length" and len(sub) >= 2:
                        plen = _to_float(sub[1])
                    elif sub[0] == "number" and len(sub) >= 2:
                        pnum = str(sub[1]).strip()
                    elif sub[0] == "name" and len(sub) >= 2:
                        pname = str(sub[1]).strip()
                if has_at and pnum:
                    pins_out.append(LibPinDef(unit, style, pnum, pname, elec_type, px, py, pdir, plen))
            elif tag in ("rectangle", "polyline", "circle", "arc"):
                gpts_by_unit[unit].extend(_collect_graphic_pts(item))

    for top in tree[1:]:
        if not isinstance(top, list) or not top or top[0] != "lib_symbols":
            continue
        for sym in top[1:]:
            if not isinstance(sym, list) or len(sym) < 2 or sym[0] != "symbol":
                continue
            lid = str(sym[1]).strip()
            is_power = lid.lower().startswith("power:")
            pins: List[LibPinDef] = []
            gpts: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
            units_seen: Set[int] = set()

            _parse_pins_and_graphics(sym[2:], 0, 0, pins, gpts)
            for sub in sym[2:]:
                if not isinstance(sub, list) or not sub:
                    continue
                if sub[0] == "power":
                    is_power = True
                elif sub[0] == "extends" and len(sub) >= 2:
                    extends_map[lid] = str(sub[1]).strip()
                elif sub[0] == "symbol" and len(sub) >= 2:
                    sname = str(sub[1]).strip()
                    parts = sname.rsplit("_", 2)
                    u = int(parts[1]) if len(parts) == 3 and parts[1].isdigit() else 0
                    st = int(parts[2]) if len(parts) == 3 and parts[2].isdigit() else 0
                    if u > 0:
                        units_seen.add(u)
                    _parse_pins_and_graphics(sub[2:], u, st, pins, gpts)

            bboxes: Dict[int, Tuple[float, float, float, float]] = {}
            all_gpts: List[Tuple[float, float]] = []
            for u_idx, pts in gpts.items():
                if pts:
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    bboxes[u_idx] = (min(xs), min(ys), max(xs), max(ys))
                    all_gpts.extend(pts)

            if all_gpts:
                gx = sum(p[0] for p in all_gpts) / len(all_gpts)
                gy = sum(p[1] for p in all_gpts) / len(all_gpts)
            else:
                gx, gy = 0.0, 0.0

            defs[lid] = LibSymbolDef(
                lib_id=lid,
                is_power=is_power,
                is_multi_unit=len(units_seen) > 1,
                pins=pins,
                body_bboxes_lib=bboxes,
                power_centroid_lib=(gx, gy),
            )

    # Resolve (extends "Base") inheritance
    for lid, base_name in extends_map.items():
        base = defs.get(base_name)
        if base is None and ":" in lid:
            pref = lid.split(":", 1)[0]
            base = defs.get(f"{pref}:{base_name}")
        if base is not None and lid in defs:
            cur = defs[lid]
            if not cur.pins:
                cur.pins = list(base.pins)
            if not cur.body_bboxes_lib:
                cur.body_bboxes_lib = dict(base.body_bboxes_lib)
            cur.is_multi_unit = cur.is_multi_unit or base.is_multi_unit
            if cur.power_centroid_lib == (0.0, 0.0):
                cur.power_centroid_lib = base.power_centroid_lib

    return defs


def _compute_lib_outward_vec(p: LibPinDef, body_bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """Compute outward unit direction vector of a pin in lib (Y-up) coordinates."""
    if p.length > 0.05:
        rad = math.radians(p.dir_deg)
        ox = -math.cos(rad)
        oy = -math.sin(rad)
        if abs(ox) > 0.1 or abs(oy) > 0.1:
            return (round(ox, 4), round(oy, 4))
    x0, y0, x1, y1 = body_bbox
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    nx = (p.lx - cx) / bw
    ny = (p.ly - cy) / bh
    if abs(nx) >= abs(ny):
        return (-1.0 if nx < 0 else 1.0, 0.0)
    return (0.0, 1.0 if ny > 0 else -1.0)


def _merge_bboxes(b1: Optional[Tuple[float, float, float, float]], b2: Optional[Tuple[float, float, float, float]]) -> Optional[Tuple[float, float, float, float]]:
    if b1 is None:
        return b2
    if b2 is None:
        return b1
    return (min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3]))


def parse_kicad_sch_sheet(
    path: str | Path,
    text: Optional[str] = None,
    rotate_two_pin_rc_deg: float = 0.0,
    keep_raw_tree: bool = False,
) -> Optional[SchSheetData]:
    """Parse a single .kicad_sch file into rich SchSheetData.

    `rotate_two_pin_rc_deg` allows exact G5 cross-EDA invariance testing:
    rotates the default library symbol geometry of all 2-pin R/C symbols by N degrees
    while compensating instance rot_deg so the sheet geometry remains physically identical!
    """
    p = Path(path)
    if text is None:
        text = p.read_text(encoding="utf-8", errors="replace")
    if "(kicad_sch" not in text[:1024]:
        return None
    tree = parse_sexpr_fast(text)
    if not isinstance(tree, list) or not tree or tree[0] != "kicad_sch":
        return None

    paper_w, paper_h = 297.0, 210.0  # A4 default
    root_uuid = ""
    for item in tree[1:]:
        if not isinstance(item, list) or not item:
            continue
        if item[0] == "uuid" and len(item) >= 2:
            root_uuid = str(item[1]).strip()
        elif item[0] == "paper" and len(item) >= 2:
            kind = str(item[1]).strip().lower()
            if kind == "user" and len(item) >= 4:
                pw, ph = _to_float(item[2], 297.0), _to_float(item[3], 210.0)
                if pw > 10 and ph > 10:
                    paper_w, paper_h = pw, ph
            elif kind in PAPER_DIMS_MM:
                paper_w, paper_h = PAPER_DIMS_MM[kind]
    cur_hier = f"/{root_uuid}" if root_uuid else ""

    lib_defs = parse_lib_symbols(tree)

    # G5 Cross-EDA simulation: rotate default R/C 2-pin symbols in lib_defs!
    rotated_lids: Set[str] = set()
    if abs(rotate_two_pin_rc_deg) > 1e-3:
        ang = math.radians(rotate_two_pin_rc_deg)
        ca, sa = math.cos(ang), math.sin(ang)
        for lid, ldef in lib_defs.items():
            if ldef.is_power:
                continue
            pins_u1 = [pn for pn in ldef.pins if pn.unit in (0, 1) and pn.style in (0, 1)]
            if len(pins_u1) == 2 and (
                lid.upper().endswith((":R", ":C", ":R_SMALL", ":C_SMALL", ":C_POLARIZED", ":CP"))
                or any(k in lid.upper() for k in ("DEVICE:R", "DEVICE:C"))
            ):
                rotated_lids.add(lid)
                for pn in ldef.pins:
                    nx = pn.lx * ca - pn.ly * sa
                    ny = pn.lx * sa + pn.ly * ca
                    pn.lx, pn.ly = round(nx, 4), round(ny, 4)
                    pn.dir_deg = (pn.dir_deg + rotate_two_pin_rc_deg) % 360.0
                new_boxes = {}
                for u_k, (x0, y0, x1, y1) in ldef.body_bboxes_lib.items():
                    corners = [(x0, y0), (x0, y1), (x1, y0), (x1, y1)]
                    rc = [(cx * ca - cy * sa, cx * sa + cy * ca) for cx, cy in corners]
                    new_boxes[u_k] = (
                        min(c[0] for c in rc), min(c[1] for c in rc),
                        max(c[0] for c in rc), max(c[1] for c in rc),
                    )
                ldef.body_bboxes_lib = new_boxes

    components: List[SchCompInst] = []
    power_symbols: List[SchPowerInst] = []
    labels: List[SchLabelInst] = []
    wire_segs: List[Tuple[float, float, float, float]] = []
    junctions: List[Tuple[float, float]] = []
    no_connects: List[Tuple[float, float]] = []
    block_rects: List[Tuple[float, float, float, float]] = []
    subsheet_rects: List[Tuple[float, float, float, float]] = []

    seen_inst_ids: Dict[str, int] = defaultdict(int)

    for item in tree[1:]:
        if not isinstance(item, list) or not item:
            continue
        tag = item[0]

        if tag == "wire":
            for sub in item[1:]:
                if isinstance(sub, list) and sub and sub[0] == "pts":
                    pts = [
                        (_to_float(pt[1]), _to_float(pt[2]))
                        for pt in sub[1:]
                        if isinstance(pt, list) and len(pt) >= 3 and pt[0] == "xy"
                    ]
                    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
                        if abs(x2 - x1) > 1e-4 or abs(y2 - y1) > 1e-4:
                            wire_segs.append((x1, y1, x2, y2))

        elif tag == "junction":
            for sub in item[1:]:
                if isinstance(sub, list) and len(sub) >= 3 and sub[0] == "at":
                    junctions.append((_to_float(sub[1]), _to_float(sub[2])))

        elif tag == "no_connect":
            for sub in item[1:]:
                if isinstance(sub, list) and len(sub) >= 3 and sub[0] == "at":
                    no_connects.append((_to_float(sub[1]), _to_float(sub[2])))

        elif tag in ("label", "global_label", "hierarchical_label") and len(item) >= 2:
            ltxt = str(item[1]).strip()
            lx, ly, lrot = 0.0, 0.0, 0.0
            fh = 1.27
            for sub in item[2:]:
                if not isinstance(sub, list) or not sub:
                    continue
                if sub[0] == "at" and len(sub) >= 3:
                    lx, ly = _to_float(sub[1]), _to_float(sub[2])
                    lrot = _to_float(sub[3], 0.0) if len(sub) >= 4 else 0.0
                elif sub[0] == "effects":
                    for eff in sub[1:]:
                        if isinstance(eff, list) and eff and eff[0] == "font":
                            for fn in eff[1:]:
                                if isinstance(fn, list) and len(fn) >= 3 and fn[0] == "size":
                                    fh = max(0.5, _to_float(fn[2], 1.27))
            w = max(1, len(ltxt)) * fh * 0.72
            h = fh * 1.15
            rot_m = int(round(lrot)) % 180
            bw, bh = (h, w) if rot_m == 90 else (w, h)
            # Labels typically extend outward from pin anchor; center approx near anchor
            if int(round(lrot)) % 360 == 0:
                tb = (lx, ly - bh * 0.5, lx + bw, ly + bh * 0.5)
            elif int(round(lrot)) % 360 == 180:
                tb = (lx - bw, ly - bh * 0.5, lx, ly + bh * 0.5)
            else:
                tb = (lx - bw * 0.5, ly - bh * 0.5, lx + bw * 0.5, ly + bh * 0.5)
            labels.append(SchLabelInst(tag, ltxt, lx, ly, lrot, tb))

        elif tag == "rectangle":
            x0, y0, x1, y1 = None, None, None, None
            for sub in item[1:]:
                if isinstance(sub, list) and len(sub) >= 3:
                    if sub[0] == "start":
                        x0, y0 = _to_float(sub[1]), _to_float(sub[2])
                    elif sub[0] == "end":
                        x1, y1 = _to_float(sub[1]), _to_float(sub[2])
            if x0 is not None and x1 is not None:
                rx0, rx1 = min(x0, x1), max(x0, x1)
                ry0, ry1 = min(y0, y1), max(y0, y1)
                area = (rx1 - rx0) * (ry1 - ry0)
                if 150.0 <= area <= 0.85 * paper_w * paper_h:
                    block_rects.append((rx0, ry0, rx1, ry1))

        elif tag == "polyline":
            # Detect closed 4-corner graphic rectangles drawn as polylines
            pts = []
            for sub in item[1:]:
                if isinstance(sub, list) and sub and sub[0] == "pts":
                    pts = [
                        (_to_float(pt[1]), _to_float(pt[2]))
                        for pt in sub[1:]
                        if isinstance(pt, list) and len(pt) >= 3 and pt[0] == "xy"
                    ]
            if len(pts) in (4, 5):
                xs = [pt[0] for pt in pts]
                ys = [pt[1] for pt in pts]
                rx0, rx1 = min(xs), max(xs)
                ry0, ry1 = min(ys), max(ys)
                area = (rx1 - rx0) * (ry1 - ry0)
                if 150.0 <= area <= 0.85 * paper_w * paper_h and len(set(round(v, 1) for v in xs)) == 2 and len(set(round(v, 1) for v in ys)) == 2:
                    block_rects.append((rx0, ry0, rx1, ry1))

        elif tag == "sheet":
            sx0, sy0, sw, sh = None, None, None, None
            for sub in item[1:]:
                if isinstance(sub, list) and sub:
                    if sub[0] == "at" and len(sub) >= 3:
                        sx0, sy0 = _to_float(sub[1]), _to_float(sub[2])
                    elif sub[0] == "size" and len(sub) >= 3:
                        sw, sh = _to_float(sub[1]), _to_float(sub[2])
            if sx0 is not None and sw is not None and sw > 2 and sh > 2:
                subsheet_rects.append((sx0, sy0, sx0 + sw, sy0 + sh))

        elif tag == "symbol":
            lib_id = ""
            lib_name = ""
            sx, sy, srot = 0.0, 0.0, 0.0
            mirror: Optional[str] = None
            unit, convert = 1, 1
            has_at, dnp, on_board = False, False, True
            prop_ref, value = "", ""
            ref_node, val_node = None, None
            inst_refs: List[Tuple[str, str, Optional[int]]] = []

            for sub in item[1:]:
                if not isinstance(sub, list) or not sub:
                    continue
                stag = sub[0]
                if stag == "lib_id" and len(sub) >= 2:
                    lib_id = str(sub[1]).strip()
                elif stag == "lib_name" and len(sub) >= 2:
                    lib_name = str(sub[1]).strip()
                elif stag == "at" and len(sub) >= 3:
                    sx, sy = _to_float(sub[1]), _to_float(sub[2])
                    srot = _to_float(sub[3], 0.0) if len(sub) >= 4 else 0.0
                    has_at = True
                elif stag == "mirror" and len(sub) >= 2:
                    mirror = str(sub[1]).strip().lower()
                elif stag == "unit" and len(sub) >= 2:
                    unit = int(_to_float(sub[1], 1.0))
                elif stag == "convert" and len(sub) >= 2:
                    convert = int(_to_float(sub[1], 1.0))
                elif stag == "dnp" and len(sub) >= 2 and str(sub[1]).lower() in ("yes", "true", "1"):
                    dnp = True
                elif stag == "on_board" and len(sub) >= 2 and str(sub[1]).lower() in ("no", "false", "0"):
                    on_board = False
                elif stag == "property" and len(sub) >= 3:
                    pname = str(sub[1]).strip().lower()
                    pval = str(sub[2]).strip()
                    if pname == "reference":
                        prop_ref = pval
                        ref_node = sub[1:]
                    elif pname == "value":
                        value = pval
                        val_node = sub[1:]
                    elif pname == "dnp" and pval.lower() in ("yes", "true", "1", "dnp"):
                        dnp = True
                elif stag == "instances":
                    for proj in sub[1:]:
                        if isinstance(proj, list) and proj and proj[0] == "project":
                            for pnode in proj[2:]:
                                if isinstance(pnode, list) and len(pnode) >= 2 and pnode[0] == "path":
                                    ipath = str(pnode[1]).strip()
                                    iref, iunit = "", None
                                    for psub in pnode[2:]:
                                        if isinstance(psub, list) and len(psub) >= 2:
                                            if psub[0] == "reference":
                                                iref = str(psub[1]).strip()
                                            elif psub[0] == "unit":
                                                iunit = int(_to_float(psub[1], 1.0))
                                    if iref:
                                        inst_refs.append((ipath, iref, iunit))

            if not has_at:
                continue

            ref = prop_ref
            eff_unit = unit
            if inst_refs:
                exact = [(r, u) for ip, r, u in inst_refs if ip == cur_hier]
                if exact:
                    ref = exact[0][0]
                    if exact[0][1] is not None:
                        eff_unit = exact[0][1]
                elif len(inst_refs) == 1:
                    ref = inst_refs[0][1]
                    if inst_refs[0][2] is not None:
                        eff_unit = inst_refs[0][2]
            ref = ref.strip()

            ldef = lib_defs.get(lib_name) if lib_name else None
            if ldef is None:
                ldef = lib_defs.get(lib_id)

            is_power_sym = (
                lib_id.lower().startswith("power:")
                or ref.startswith("#PWR")
                or ref.startswith("#FLG")
                or (ldef is not None and ldef.is_power)
            )
            if is_power_sym:
                is_pwr_flag = (
                    "pwr_flag" in lib_id.lower()
                    or value.strip().lower() == "pwr_flag"
                    or ref.startswith("#FLG")
                )
                gx, gy = ldef.power_centroid_lib if ldef else (0.0, -2.0 if "gnd" in value.lower() else 2.0)
                if gx == 0.0 and gy == 0.0:
                    _, gnd_tmp, neg_tmp = classify_net(value)
                    gy = -2.0 if (gnd_tmp or neg_tmp) else 2.0
                dx, dy = _transform_vec(gx, gy, srot, mirror)
                is_p, is_g, is_neg = classify_net(value)
                tb = _parse_text_bbox(val_node or [], value, sx, sy)
                power_symbols.append(
                    SchPowerInst(
                        lib_id=lib_id,
                        ref=ref,
                        value=value,
                        is_power=is_p,
                        is_gnd=is_g,
                        is_neg_rail=is_neg,
                        is_pwr_flag=is_pwr_flag,
                        x_mm=sx,
                        y_mm=sy,
                        rot_deg=srot,
                        mirror=mirror,
                        dir_dx=dx,
                        dir_dy=dy,
                        text_bbox=tb,
                    )
                )
                continue

            if dnp or not on_board or not ref or ref.startswith("#") or ref.endswith("?"):
                continue
            vlow = value.lower()
            if vlow in ("dnp", "dni", "no_populate", "not populated") or vlow.startswith(("dnp_", "dni_")):
                continue

            # Compensate instance rotation if this lib_id was rotated for G5 testing
            eff_rot = srot
            if lib_id in rotated_lids:
                # Since _transform_point rotates by +eff_rot and then mirrors, wait:
                # If mirror == 'y' or 'x', compensating lib rotation needs exact inverse before mirror:
                # lib_rot(theta) then inst_rot(eff_rot) = inst_rot(theta + eff_rot) -> eff_rot = srot - deg
                eff_rot = (srot - rotate_two_pin_rc_deg) % 360.0

            # Resolve unit pins and body bbox in lib space
            unit_pins: List[LibPinDef] = []
            body_lib_bbox: Optional[Tuple[float, float, float, float]] = None
            is_multi_unit = False
            if ldef is not None:
                is_multi_unit = ldef.is_multi_unit
                for pn in ldef.pins:
                    if pn.unit in (0, eff_unit) and pn.style in (0, convert):
                        unit_pins.append(pn)
                body_lib_bbox = _merge_bboxes(ldef.body_bboxes_lib.get(0), ldef.body_bboxes_lib.get(eff_unit))

            if body_lib_bbox is None:
                if unit_pins:
                    pxs = [pn.lx for pn in unit_pins]
                    pys = [pn.ly for pn in unit_pins]
                    body_lib_bbox = (min(pxs) - 1.27, min(pys) - 1.27, max(pxs) + 1.27, max(pys) + 1.27)
                else:
                    body_lib_bbox = (-2.54, -2.54, 2.54, 2.54)

            # Deduplicate pin numbers within unit
            dedup_pins: Dict[str, LibPinDef] = {}
            for pn in unit_pins:
                if pn.number not in dedup_pins:
                    dedup_pins[pn.number] = pn
            ordered_lib_pins = list(dedup_pins.values())

            sheet_pins: List[SchPinInst] = []
            for pn in ordered_lib_pins:
                ox_lib, oy_lib = _compute_lib_outward_vec(pn, body_lib_bbox)
                px_s, py_s = _transform_point(pn.lx, pn.ly, sx, sy, eff_rot, mirror)
                ox_s, oy_s = _transform_vec(ox_lib, oy_lib, eff_rot, mirror)
                sheet_pins.append(
                    SchPinInst(
                        number=pn.number,
                        name=pn.name,
                        elec_type=pn.elec_type,
                        x_mm=px_s,
                        y_mm=py_s,
                        out_dx=ox_s,
                        out_dy=oy_s,
                        lib_lx=pn.lx,
                        lib_ly=pn.ly,
                        lib_out_dx=ox_lib,
                        lib_out_dy=oy_lib,
                    )
                )

            # Sheet-space body bbox & full bbox
            bx0, by0, bx1, by1 = body_lib_bbox
            corners = [(bx0, by0), (bx0, by1), (bx1, by0), (bx1, by1)]
            scorners = [_transform_point(cx, cy, sx, sy, eff_rot, mirror) for cx, cy in corners]
            s_bx0 = min(c[0] for c in scorners)
            s_by0 = min(c[1] for c in scorners)
            s_bx1 = max(c[0] for c in scorners)
            s_by1 = max(c[1] for c in scorners)
            body_bbox = (round(s_bx0, 3), round(s_by0, 3), round(s_bx1, 3), round(s_by1, 3))

            if sheet_pins:
                fx0 = min(s_bx0, min(sp.x_mm for sp in sheet_pins))
                fy0 = min(s_by0, min(sp.y_mm for sp in sheet_pins))
                fx1 = max(s_bx1, max(sp.x_mm for sp in sheet_pins))
                fy1 = max(s_by1, max(sp.y_mm for sp in sheet_pins))
                full_bbox = (round(fx0, 3), round(fy0, 3), round(fx1, 3), round(fy1, 3))
            else:
                full_bbox = body_bbox

            # Canonicalized intrinsic lib geometry metrics
            raw_bw = max(1.0, bx1 - bx0)
            raw_bh = max(1.0, by1 - by0)
            pin_cnt = len(sheet_pins)
            if pin_cnt == 2:
                p0, p1 = sheet_pins[0], sheet_pins[1]
                pin_span_mm = round(math.hypot(p1.lib_lx - p0.lib_lx, p1.lib_ly - p0.lib_ly), 3)
                # Thickness perpendicular to pin-to-pin vector
                vx = p1.lib_lx - p0.lib_lx
                vy = p1.lib_ly - p0.lib_ly
                if abs(vx) >= abs(vy):
                    body_thick = raw_bh
                else:
                    body_thick = raw_bw
                # STRICT G5 INVARIANCE: canonicalize 2-pin passive lib pin sides!
                lib_body_w = max(pin_span_mm, 2.54)
                lib_body_h = max(body_thick, 1.27)
                pin_side_fracs = (0.5, 0.5, 0.0, 0.0)
                pin_elec_fracs = (0.0, 0.0, 0.0, 0.0)
            else:
                pin_span_mm = round(math.hypot(raw_bw, raw_bh), 3)
                body_thick = min(raw_bw, raw_bh)
                lib_body_w = raw_bw
                lib_body_h = raw_bh
                if pin_cnt > 0:
                    cL = sum(1 for sp in sheet_pins if sp.lib_side == "L") / pin_cnt
                    cR = sum(1 for sp in sheet_pins if sp.lib_side == "R") / pin_cnt
                    cT = sum(1 for sp in sheet_pins if sp.lib_side == "T") / pin_cnt
                    cB = sum(1 for sp in sheet_pins if sp.lib_side == "B") / pin_cnt
                    pin_side_fracs = (round(cL, 4), round(cR, 4), round(cT, 4), round(cB, 4))
                    pwr_tl = sum(1 for sp in sheet_pins if "power" in sp.elec_type and sp.lib_side in ("T", "L")) / pin_cnt
                    gnd_br = sum(1 for sp in sheet_pins if "power" in sp.elec_type and sp.lib_side in ("B", "R")) / pin_cnt
                    in_l = sum(1 for sp in sheet_pins if sp.elec_type in ("input", "tri_state") and sp.lib_side == "L") / pin_cnt
                    out_r = sum(1 for sp in sheet_pins if sp.elec_type in ("output", "open_collector", "open_emitter") and sp.lib_side == "R") / pin_cnt
                    pin_elec_fracs = (round(pwr_tl, 4), round(gnd_br, 4), round(in_l, 4), round(out_r, 4))
                else:
                    pin_side_fracs = (0.0, 0.0, 0.0, 0.0)
                    pin_elec_fracs = (0.0, 0.0, 0.0, 0.0)

            cat = classify_sch_component(ref, value, lib_id, pin_cnt)
            val_feats = parse_sch_value_features(cat, value)
            is_pol = is_polarized_component(cat, value, lib_id)

            base_iid = f"{ref}_u{eff_unit}" if is_multi_unit else ref
            seen_inst_ids[base_iid] += 1
            iid = base_iid if seen_inst_ids[base_iid] == 1 else f"{base_iid}#{seen_inst_ids[base_iid]}"

            ref_tb = _parse_text_bbox(ref_node or [], ref, sx, sy)
            val_tb = _parse_text_bbox(val_node or [], value, sx, sy)

            components.append(
                SchCompInst(
                    idx=len(components),
                    instance_id=iid,
                    ref=ref,
                    value=value,
                    lib_id=lib_id,
                    category=cat,
                    unit=eff_unit,
                    x_mm=sx,
                    y_mm=sy,
                    rot_deg=eff_rot,
                    mirror=mirror,
                    is_multi_unit=is_multi_unit,
                    is_polarized=is_pol,
                    val_feats=val_feats,
                    body_bbox=body_bbox,
                    full_bbox=full_bbox,
                    ref_text_bbox=ref_tb,
                    val_text_bbox=val_tb,
                    pins=sheet_pins,
                    lib_body_w_mm=round(lib_body_w, 3),
                    lib_body_h_mm=round(lib_body_h, 3),
                    lib_pin_side_fracs=pin_side_fracs,
                    lib_pin_elec_fracs=pin_elec_fracs,
                    pin_span_mm=pin_span_mm,
                    body_thickness_mm=round(body_thick, 3),
                )
            )

    # -----------------------------------------------------------------------
    # Build Physical Wire Clusters + Logical Sheet Nets
    # -----------------------------------------------------------------------
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
    h_segs: Dict[int, List[Tuple[int, int, Tuple[int, int]]]] = defaultdict(list)
    v_segs: Dict[int, List[Tuple[int, int, Tuple[int, int]]]] = defaultdict(list)

    def _find(pt: Tuple[int, int]) -> Tuple[int, int]:
        cur = pt
        while parent.get(cur, cur) != cur:
            nxt = parent[cur]
            parent[cur] = parent.get(nxt, nxt)
            cur = nxt
        return cur

    def _union(a: Tuple[int, int], b: Tuple[int, int]) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    for x1, y1, x2, y2 in wire_segs:
        qa, qb = _q(x1, y1), _q(x2, y2)
        if qa not in parent:
            parent[qa] = qa
        if qb not in parent:
            parent[qb] = qb
        _union(qa, qb)
        if qa[1] == qb[1]:
            h_segs[qa[1]].append((min(qa[0], qb[0]), max(qa[0], qb[0]), qa))
        elif qa[0] == qb[0]:
            v_segs[qa[0]].append((min(qa[1], qb[1]), max(qa[1], qb[1]), qa))

    def _attach_point_to_wires(pt_q: Tuple[int, int]) -> None:
        if pt_q not in parent:
            parent[pt_q] = pt_q
        px, py = pt_q
        for dy in (-1, 0, 1):
            for xlo, xhi, rep in h_segs.get(py + dy, ()):
                if xlo - 1 <= px <= xhi + 1:
                    _union(pt_q, rep)
        for dx in (-1, 0, 1):
            for ylo, yhi, rep in v_segs.get(px + dx, ()):
                if ylo - 1 <= py <= yhi + 1:
                    _union(pt_q, rep)

    for jx, jy in junctions:
        _attach_point_to_wires(_q(jx, jy))
    for comp in components:
        for sp in comp.pins:
            _attach_point_to_wires(_q(sp.x_mm, sp.y_mm))
    for pw in power_symbols:
        _attach_point_to_wires(_q(pw.x_mm, pw.y_mm))
    for lb in labels:
        _attach_point_to_wires(_q(lb.x_mm, lb.y_mm))

    root_to_cid: Dict[Tuple[int, int], int] = {}

    def _get_cid(pt_q: Tuple[int, int]) -> int:
        r = _find(pt_q)
        cid = root_to_cid.get(r)
        if cid is None:
            cid = len(root_to_cid) + 1
            root_to_cid[r] = cid
        return cid

    for comp in components:
        for sp in comp.pins:
            sp.wire_cluster_id = _get_cid(_q(sp.x_mm, sp.y_mm))
    for pw in power_symbols:
        pw.wire_cluster_id = _get_cid(_q(pw.x_mm, pw.y_mm))
    for lb in labels:
        lb.wire_cluster_id = _get_cid(_q(lb.x_mm, lb.y_mm))

    # Merge physical wire clusters that share a label or power symbol name
    cid_parent: Dict[int, int] = {}

    def _find_c(c: int) -> int:
        while cid_parent.get(c, c) != c:
            cid_parent[c] = cid_parent.get(cid_parent[c], cid_parent[c])
            c = cid_parent[c]
        return c

    def _union_c(a: int, b: int) -> None:
        ra, rb = _find_c(a), _find_c(b)
        if ra != rb:
            cid_parent[ra] = rb

    name_to_cids: Dict[str, List[int]] = defaultdict(list)
    cid_to_names: Dict[int, List[str]] = defaultdict(list)
    for lb in labels:
        nm = clean_net_name(lb.text)
        if nm:
            name_to_cids[nm].append(lb.wire_cluster_id)
            cid_to_names[lb.wire_cluster_id].append(nm)
    for pw in power_symbols:
        if pw.is_pwr_flag:
            continue
        nm = clean_net_name(pw.value)
        if nm:
            name_to_cids[nm].append(pw.wire_cluster_id)
            cid_to_names[pw.wire_cluster_id].append(nm)

    for nm, cids in name_to_cids.items():
        first = cids[0]
        for other in cids[1:]:
            _union_c(first, other)

    # Group all pins, labels, and power symbols by merged logical net root
    net_pins: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
    net_cids: Dict[int, Set[int]] = defaultdict(set)
    net_pin_cids: Dict[int, Set[int]] = defaultdict(set)
    net_labels_cnt: Dict[int, int] = defaultdict(int)
    net_pwr_cnt: Dict[int, int] = defaultdict(int)
    net_raw_names: Dict[int, List[str]] = defaultdict(list)

    for comp in components:
        for sp in comp.pins:
            r = _find_c(sp.wire_cluster_id)
            net_pins[r].append((comp.idx, sp.number))
            net_cids[r].add(sp.wire_cluster_id)
            net_pin_cids[r].add(sp.wire_cluster_id)
            if sp.wire_cluster_id in cid_to_names:
                net_raw_names[r].extend(cid_to_names[sp.wire_cluster_id])

    for lb in labels:
        r = _find_c(lb.wire_cluster_id)
        net_cids[r].add(lb.wire_cluster_id)
        net_labels_cnt[r] += 1
        nm = clean_net_name(lb.text)
        if nm:
            net_raw_names[r].append(nm)

    for pw in power_symbols:
        if pw.is_pwr_flag:
            continue
        r = _find_c(pw.wire_cluster_id)
        net_cids[r].add(pw.wire_cluster_id)
        net_pwr_cnt[r] += 1
        nm = clean_net_name(pw.value)
        if nm:
            net_raw_names[r].append(nm)

    nets: List[SchNetInfo] = []
    root_to_net_name: Dict[int, str] = {}
    for idx_n, (r, pins_list) in enumerate(sorted(net_pins.items(), key=lambda kv: kv[0])):
        if len(pins_list) < 2 and net_pwr_cnt[r] == 0 and net_labels_cnt[r] == 0:
            # Unconnected single pin
            continue
        names = [n for n in net_raw_names[r] if n]
        net_name = names[0] if names else f"Net-({components[pins_list[0][0]].ref}-Pad{pins_list[0][1]})"
        root_to_net_name[r] = net_name
        is_p, is_g, is_neg = classify_net(net_name)
        n_pwr_syms = net_pwr_cnt[r]
        n_lbls = net_labels_cnt[r]
        # V3 P0 fix: needs_cut strictly counts physical wire clusters carrying REAL pins
        # (excludes empty floating label islands and multiple readability labels on one continuous wire!)
        pin_cids = set(net_pin_cids[r])
        n_pin_islands = len(pin_cids)
        needs_cut = n_pin_islands >= 2

        if is_p or is_g or n_pwr_syms >= 2:
            policy = "local_power_flag" if n_pwr_syms >= 1 else ("net_label" if needs_cut else "direct_wire")
        elif needs_cut:
            policy = "net_label"
        else:
            policy = "direct_wire"

        comp_set = sorted({ci for ci, _ in pins_list})
        nets.append(
            SchNetInfo(
                net_id=len(nets),
                name=net_name,
                is_power=is_p,
                is_gnd=is_g,
                is_neg_rail=is_neg,
                pin_refs=pins_list,
                comp_indices=comp_set,
                wire_cluster_ids=net_cids[r],
                label_count=n_lbls,
                power_flag_count=n_pwr_syms,
                policy=policy,
                pin_wire_cluster_ids=pin_cids,
                annotation_count=n_lbls,
                needs_cut=needs_cut,
            )
        )

    for comp in components:
        for sp in comp.pins:
            r = _find_c(sp.wire_cluster_id)
            sp.net_name = root_to_net_name.get(r, "")

    # Assign block_id from containing block_rects / subsheet_rects if available
    all_frames = block_rects + subsheet_rects
    for comp in components:
        cx, cy = comp.x_mm, comp.y_mm
        best_area = 1e18
        best_bid = -1
        for bi, (rx0, ry0, rx1, ry1) in enumerate(all_frames):
            if rx0 - 2.0 <= cx <= rx1 + 2.0 and ry0 - 2.0 <= cy <= ry1 + 2.0:
                area = (rx1 - rx0) * (ry1 - ry0)
                if area < best_area:
                    best_area = area
                    best_bid = bi
        comp.block_id = best_bid

    return SchSheetData(
        path=str(p),
        paper_w_mm=paper_w,
        paper_h_mm=paper_h,
        components=components,
        power_symbols=power_symbols,
        labels=labels,
        wire_segs=wire_segs,
        junctions=junctions,
        no_connects=no_connects,
        block_rects=block_rects,
        subsheet_rects=subsheet_rects,
        nets=nets,
        raw_tree=tree if keep_raw_tree else None,
    )
