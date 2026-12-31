"""BoardFlow-HG Macro Hypergraph + Paired Schematic Weak-Relation Dataset Extractor (CPU-only).

Reads the frozen 6,000 KiCad PCB & 3,828 matched .kicad_sch dataset from `tools/pcb-gnn-lab/data/`
(STRICTLY READ-ONLY) using the frozen repo/struct_fp-isolated split `splits_v2.json`.

Design guarantees (V3 Constitution + Paper 3 / Followup / Paper 7 §4.5 / Paper 8 §4.4):
1. Strict right-handed mm coordinates (X = x_kc, Y = -y_kc), diagonal normalization D = hypot(W, H).
2. Un-mirrored canonical library pad offsets r_lib for BOTH F.Cu and B.Cu footprints so that
   V3 dihedral pose transform A_z = R(k*pi/2) * M_x^b (z = k + 4*b in 0..7) reproduces exact
   physical global pad coordinates with ZERO ground-truth layer leakage in library features.
3. Canonical deduplicated physical pad->net incidence table keyed by
   (comp_idx, net_id, pad_num, round(lx, 3), round(ly, 3)) with exact d_pad / d_comp / d_module.
4. Strict separation of base netlist features (Arm A) vs schematic weak-relation branch (Arm B):
   - Base Xv/Xu/Xp NEVER use schematic files or movable component GT coordinates/poses.
   - Schematic branch Xs/I_sch/R_sch extracts the 3 weak relations (A_near, non-public-net cluster,
     trusted DAG flow depth from lib_symbols electrical pin types).
5. Global GND isolation: GND boundaries preserved (AGND/DGND never merged); excluded from topology
   module clustering and global dynamic broadcast while keeping node-level GND domain features.
6. Real closed Edge.Cuts polygon rasterization (8x8 available-area grid, inner cutouts/holes),
   rigid edge-locked connector/mounting-hole pad anchors, and intrinsic 4-side peripheral Halo labels.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import posixpath
import re
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

# Enforce pure CPU locally (never touch local RTX 5060 Ti)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

_HERE_MACRO = Path(__file__).resolve().parent
GNN_LAB_ROOT = (_HERE_MACRO.parents[1] / "sense") if (_HERE_MACRO.parents[1] / "sense" / "src").is_dir() else (_HERE_MACRO.parents[1] / "pcb-gnn-lab")
MACRO_LAB_ROOT = _HERE_MACRO.parent

# Read-only import of universal classifiers & fast S-expr tokenizer (namespace-safe)
import importlib.util as _ilu
import types as _types

def _load_gnn_readonly():
    pkg_name = "_gnn_lab_readonly_src"
    if pkg_name not in sys.modules:
        pkg = _types.ModuleType(pkg_name)
        pkg.__path__ = [str(GNN_LAB_ROOT / "src")]
        sys.modules[pkg_name] = pkg
    for mod in ("schema", "kicad_parser"):
        full = f"{pkg_name}.{mod}"
        if full not in sys.modules:
            spec = _ilu.spec_from_file_location(full, str(GNN_LAB_ROOT / "src" / f"{mod}.py"))
            m = _ilu.module_from_spec(spec)
            sys.modules[full] = m
            spec.loader.exec_module(m)
    return sys.modules[f"{pkg_name}.schema"], sys.modules[f"{pkg_name}.kicad_parser"]

_gnn_schema, _gnn_kp = _load_gnn_readonly()
parse_sexpr_fast = _gnn_kp.parse_sexpr_fast
COMP_CATEGORIES = _gnn_schema.COMP_CATEGORIES
COMP_CAT_TO_IDX = _gnn_schema.COMP_CAT_TO_IDX
classify_component = _gnn_schema.classify_component
classify_net = _gnn_schema.classify_net
clean_net_name = _gnn_schema.clean_net_name

# ---------------------------------------------------------------------------
# Constants & Net Classifiers
# ---------------------------------------------------------------------------

NET_CLASSES: Tuple[str, ...] = (
    "signal",
    "power",
    "gnd",
    "clock",
    "diff_pair",
    "reset",
    "analog",
    "bus",
    "hi_fanout_unk",
)
NET_CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(NET_CLASSES)}

_CLK_RE = re.compile(r"(^|[/_.\-\s])(clk|clock|xtal|osc|mclk|bclk|sclk|lrclk|pclk|hse|lse|xin|xout)([0-9a-z]*$|[/_.\-\s])", re.I)
_DIFF_RE = re.compile(r"(_[pn]$|[+-]$|usb_d[pm]|dp$|dm$|d\+$|d-$|tx[pn]$|rx[pn]$|can[hl]$|rs485_[ab]$|lvds|diff)", re.I)
_RST_RE = re.compile(r"(^|[/_.\-\s])(rst|reset|nrst|mrst|por|en|enable|shdn|ce|cs)([0-9a-z]*$|[/_.\-\s])", re.I)
_ANA_RE = re.compile(r"(^|[/_.\-\s])(ana|analog|adc|dac|ain|aout|vref|mic|audio|line_?[lr]|spk|amp|opamp|sense|agnd|avdd|avcc|vdda)([0-9a-z]*$|[/_.\-\s])", re.I)
_BUS_RE = re.compile(r"(^|[/_.\-\s])(sda|scl|i2c|spi|mosi|miso|uart|txd|rxd|tx|rx|swdio|swclk|jtag|tck|tms|tdi|tdo|can|sdio|qspi|i2s)([0-9a-z]*$|[/_.\-\s])", re.I)
_DIG_NOISY_RE = re.compile(r"(^|[/_.\-\s])(clk|clock|sw|lx|bst|boot|pwm|usb|spi|qspi|sdio|eth|hdmi|ddr|swd|dgnd|dvdd|vddd)([0-9a-z]*$|[/_.\-\s])", re.I)
_REG_KW = ("ldo", "buck", "boost", "pmic", "reg", "1117", "tps", "lm25", "mp15", "mp23", "sy8", "rt8", "ap21", "xc62", "me62", "ltc", "bq2", "dc-dc", "dcdc")
_HEAT_KW = ("ldo", "buck", "boost", "pmic", "reg", "mosfet", "fet", "drv", "tmc", "l298", "amp", "tpa", "fpga", "cpu", "mcu", "esp32", "stm32", "rp2040", "1117", "tps", "mp15", "mp23", "led")
_MOUNT_RE = re.compile(r"^(mh|h|hole|mount|standoff|screw)\d*$", re.I)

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
    "tabloid": (431.8, 279.4),
    "ledger": (431.8, 279.4),
}


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _to_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def classify_macro_net(net_name: str, deg_comp: int) -> int:
    is_pwr, is_gnd = classify_net(net_name)
    if is_gnd:
        return NET_CLASS_TO_IDX["gnd"]
    if is_pwr:
        return NET_CLASS_TO_IDX["power"]
    tail = clean_net_name(net_name)
    if tail:
        if _CLK_RE.search(tail):
            return NET_CLASS_TO_IDX["clock"]
        if _DIFF_RE.search(tail):
            return NET_CLASS_TO_IDX["diff_pair"]
        if _RST_RE.search(tail):
            return NET_CLASS_TO_IDX["reset"]
        if _ANA_RE.search(tail):
            return NET_CLASS_TO_IDX["analog"]
        if _BUS_RE.search(tail):
            return NET_CLASS_TO_IDX["bus"]
    if deg_comp >= 32:
        return NET_CLASS_TO_IDX["hi_fanout_unk"]
    return NET_CLASS_TO_IDX["signal"]


# ---------------------------------------------------------------------------
# Dihedral Pose Helpers (Exact V3 Constitution: A_z = R(k*pi/2) * M_x^b)
# ---------------------------------------------------------------------------

def apply_pose_token(lx: float, ly: float, z: int) -> Tuple[float, float]:
    """Apply A_z = R(k*pi/2) * M_x^b to canonical library offset (lx, ly)."""
    x = -lx if (z & 4) else lx
    y = ly
    k = z & 3
    if k == 0:
        return x, y
    if k == 1:
        return -y, x
    if k == 2:
        return -x, -y
    return y, -x


def apply_continuous_pose(lx: float, ly: float, rot_deg: float, is_bottom: bool) -> Tuple[float, float]:
    """Apply exact continuous R(rot_deg) * M_x^b to canonical library offset (lx, ly)."""
    x = -lx if is_bottom else lx
    y = ly
    rad = math.radians(rot_deg)
    c, s = math.cos(rad), math.sin(rad)
    return x * c - y * s, x * s + y * c


def inv_continuous_pose(dx: float, dy: float, rot_deg: float, is_bottom: bool) -> Tuple[float, float]:
    """Inverse of R(rot_deg) * M_x^b: M_x^b * R(-rot_deg)."""
    rad = math.radians(-rot_deg)
    c, s = math.cos(rad), math.sin(rad)
    rx = dx * c - dy * s
    ry = dx * s + dy * c
    if is_bottom:
        rx = -rx
    return rx, ry


# ---------------------------------------------------------------------------
# Closed Edge.Cuts Polygon & 8x8 Available-Area Rasterizer
# ---------------------------------------------------------------------------

def _arc_points_3pt(p0: Tuple[float, float], pm: Tuple[float, float], p1: Tuple[float, float], steps: int = 8) -> List[Tuple[float, float]]:
    """Sample circular arc passing through p0 -> pm -> p1."""
    x1, y1 = p0
    x2, y2 = pm
    x3, y3 = p1
    d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-8:
        return [p0, pm, p1]
    ux = ((x1 * x1 + y1 * y1) * (y2 - y3) + (x2 * x2 + y2 * y2) * (y3 - y1) + (x3 * x3 + y3 * y3) * (y1 - y2)) / d
    uy = ((x1 * x1 + y1 * y1) * (x3 - x2) + (x2 * x2 + y2 * y2) * (x1 - x3) + (x3 * x3 + y3 * y3) * (x2 - x1)) / d
    r = math.hypot(x1 - ux, y1 - uy)
    if r <= 1e-6 or r > 5000.0:
        return [p0, pm, p1]
    a0 = math.atan2(y1 - uy, x1 - ux)
    am = math.atan2(y2 - uy, x2 - ux)
    a1 = math.atan2(y3 - uy, x3 - ux)

    def _norm(a: float) -> float:
        return a % (2.0 * math.pi)

    d_m = _norm(am - a0)
    d_1 = _norm(a1 - a0)
    if d_m < d_1:
        sweep = d_1
    else:
        sweep = d_1 - 2.0 * math.pi
    pts = []
    for k in range(steps + 1):
        a = a0 + sweep * (k / steps)
        pts.append((ux + r * math.cos(a), uy + r * math.sin(a)))
    return pts


def _polygon_area_abs(poly: List[Tuple[float, float]]) -> float:
    if len(poly) < 3:
        return 0.0
    s = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * abs(s)


def _stitch_segments_to_loops(
    segments: List[Tuple[Tuple[float, float], Tuple[float, float]]],
    tol: float = 0.25,
) -> List[List[Tuple[float, float]]]:
    """Stitch unordered 2D line segments into closed polygon loops."""
    if not segments:
        return []
    # Quantize endpoints on grid = tol to cluster vertices
    adj: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    pts: List[Tuple[float, float]] = []
    cell_map: Dict[Tuple[int, int], List[int]] = defaultdict(list)

    def _get_vid(p: Tuple[float, float]) -> int:
        gx, gy = int(round(p[0] / tol)), int(round(p[1] / tol))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for vid in cell_map.get((gx + dx, gy + dy), ()):
                    vx, vy = pts[vid]
                    if math.hypot(p[0] - vx, p[1] - vy) <= tol:
                        return vid
        vid = len(pts)
        pts.append(p)
        cell_map[(gx, gy)].append(vid)
        return vid

    valid_edges: List[Tuple[int, int]] = []
    for a, b in segments:
        if math.hypot(a[0] - b[0], a[1] - b[1]) < 1e-4:
            continue
        u = _get_vid(a)
        v = _get_vid(b)
        if u == v:
            continue
        eid = len(valid_edges)
        valid_edges.append((u, v))
        adj[u].append((v, eid))
        adj[v].append((u, eid))

    used = [False] * len(valid_edges)
    loops: List[List[Tuple[float, float]]] = []
    for eid, (u0, v0) in enumerate(valid_edges):
        if used[eid]:
            continue
        used[eid] = True
        chain = [u0, v0]
        cur = v0
        for _ in range(len(valid_edges) + 2):
            if cur == u0:
                break
            nxt_v = None
            nxt_e = None
            for nb, neid in adj[cur]:
                if not used[neid]:
                    nxt_v = nb
                    nxt_e = neid
                    break
            if nxt_v is None:
                break
            used[nxt_e] = True
            chain.append(nxt_v)
            cur = nxt_v
        if len(chain) >= 4 and chain[-1] == chain[0]:
            loops.append([pts[v] for v in chain[:-1]])
    return loops


def _points_in_poly_vec(px: np.ndarray, py: np.ndarray, poly: List[Tuple[float, float]]) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon for 2D arrays px, py."""
    inside = np.zeros(px.shape, dtype=bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-18) + xi)
        inside ^= cond
        j = i
    return inside


def rasterize_board_outline(
    closed_polys: List[List[Tuple[float, float]]],
    holes: List[Tuple[float, float, float]],  # (x, y, radius_mm)
    bbox: Tuple[float, float, float, float],
) -> Tuple[np.ndarray, float, bool, int]:
    """Compute 8x8 available-area grid, avail_area_ratio, is_concave_or_cutout, num_cutouts."""
    xmin, xmax, ymin, ymax = bbox
    w = max(xmax - xmin, 1e-3)
    h = max(ymax - ymin, 1e-3)

    # 32x32 fine sample centers
    xs = xmin + (np.arange(32, dtype=np.float64) + 0.5) * (w / 32.0)
    ys = ymin + (np.arange(32, dtype=np.float64) + 0.5) * (h / 32.0)
    gx, gy = np.meshgrid(xs, ys)  # [32, 32]

    num_cutouts = 0
    if closed_polys:
        sorted_polys = sorted(closed_polys, key=_polygon_area_abs, reverse=True)
        outer = sorted_polys[0]
        outer_area = _polygon_area_abs(outer)
        if outer_area >= 0.05 * w * h:
            mask = _points_in_poly_vec(gx, gy, outer)
            # Subtract inner cutouts
            for poly in sorted_polys[1:]:
                pa = _polygon_area_abs(poly)
                if pa < 0.5:
                    continue
                # Check if poly centroid is inside outer
                cx = sum(p[0] for p in poly) / len(poly)
                cy = sum(p[1] for p in poly) / len(poly)
                if _points_in_poly_vec(np.array([cx]), np.array([cy]), outer)[0]:
                    inner_mask = _points_in_poly_vec(gx, gy, poly)
                    mask &= ~inner_mask
                    num_cutouts += 1
                else:
                    # Disjoint panel piece -> union
                    mask |= _points_in_poly_vec(gx, gy, poly)
        else:
            mask = np.ones((32, 32), dtype=bool)
    else:
        mask = np.ones((32, 32), dtype=bool)

    large_holes = 0
    for hx, hy, hr in holes:
        if hr >= 0.75:
            large_holes += 1
            mask &= ((gx - hx) ** 2 + (gy - hy) ** 2) > (hr * hr)

    grid8 = mask.astype(np.float32).reshape(8, 4, 8, 4).mean(axis=(1, 3))
    avail_ratio = float(mask.mean())
    is_non_rect = (avail_ratio < 0.88) or (num_cutouts > 0)
    return grid8, avail_ratio, is_non_rect, num_cutouts


# ---------------------------------------------------------------------------
# KiCad PCB Parser (Right-handed mm + Un-mirrored Library Pads + Edge.Cuts)
# ---------------------------------------------------------------------------

@dataclass
class RawPad:
    pad_num: str
    lx_lib: float
    ly_lib: float
    abs_x: float
    abs_y: float
    sx: float
    sy: float
    net_id: int
    net_name: str
    is_tht: bool


@dataclass
class RawComp:
    ref: str
    value: str
    fp_name: str
    category: str
    x: float          # right-handed mm
    y: float          # right-handed mm
    rot_canon: float  # canonical deg [0, 360) for R(rot)*M_x^b
    is_bottom: bool
    pose_z: int       # k + 4*b in 0..7
    is_non_ortho: bool
    explicit_locked: bool
    is_mounting: bool
    w_mm: float       # canonical library width (X span)
    h_mm: float       # canonical library height (Y span)
    pin_count: int
    has_tht: bool
    pads: List[RawPad]


def _extract_edge_primitives(
    item: List[Any],
    edge_segments: List[Tuple[Tuple[float, float], Tuple[float, float]]],
    edge_polys: List[List[Tuple[float, float]]],
    edge_pts: List[Tuple[float, float]],
) -> None:
    tag = item[0]
    is_edge = False
    start = end = mid = center = None
    poly_pts: List[Tuple[float, float]] = []
    angle_deg: Optional[float] = None
    for sub in item[1:]:
        if not isinstance(sub, list) or not sub:
            continue
        st = sub[0]
        if st == "layer" and len(sub) >= 2 and str(sub[1]) == "Edge.Cuts":
            is_edge = True
        elif st == "start" and len(sub) >= 3:
            start = (_to_float(sub[1]), -_to_float(sub[2]))
        elif st == "end" and len(sub) >= 3:
            end = (_to_float(sub[1]), -_to_float(sub[2]))
        elif st == "mid" and len(sub) >= 3:
            mid = (_to_float(sub[1]), -_to_float(sub[2]))
        elif st == "center" and len(sub) >= 3:
            center = (_to_float(sub[1]), -_to_float(sub[2]))
        elif st == "angle" and len(sub) >= 2:
            angle_deg = _to_float(sub[1])
        elif st == "pts":
            for pt in sub[1:]:
                if isinstance(pt, list) and len(pt) >= 3 and pt[0] == "xy":
                    poly_pts.append((_to_float(pt[1]), -_to_float(pt[2])))
    if not is_edge:
        return

    if tag == "gr_line" and start and end:
        edge_segments.append((start, end))
        edge_pts.extend([start, end])
    elif tag == "gr_rect" and start and end:
        x0, y0 = start
        x1, y1 = end
        p = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        edge_polys.append(p)
        edge_pts.extend(p)
    elif tag == "gr_poly" and len(poly_pts) >= 3:
        edge_polys.append(poly_pts)
        edge_pts.extend(poly_pts)
    elif tag == "gr_circle" and center and end:
        r = math.hypot(end[0] - center[0], end[1] - center[1])
        if r > 0.1:
            p = [
                (center[0] + r * math.cos(2 * math.pi * k / 24), center[1] + r * math.sin(2 * math.pi * k / 24))
                for k in range(24)
            ]
            edge_polys.append(p)
            edge_pts.extend(p)
    elif tag == "gr_arc":
        if start and mid and end:
            pts = _arc_points_3pt(start, mid, end, steps=8)
            for k in range(len(pts) - 1):
                edge_segments.append((pts[k], pts[k + 1]))
            edge_pts.extend(pts)
        elif start and end and angle_deg is not None:
            # KiCad 5 arc: start=center, end=arc_start, angle=sweep (CW in Y-down -> CCW in Y-up negated)
            cx, cy = start
            r = math.hypot(end[0] - cx, end[1] - cy)
            if r > 1e-4:
                a0 = math.atan2(end[1] - cy, end[0] - cx)
                sweep = -math.radians(angle_deg)
                pts = [(cx + r * math.cos(a0 + sweep * k / 8), cy + r * math.sin(a0 + sweep * k / 8)) for k in range(9)]
                for k in range(len(pts) - 1):
                    edge_segments.append((pts[k], pts[k + 1]))
                edge_pts.extend(pts)


def parse_pcb_macro(pcb_path: Path) -> Optional[Dict[str, Any]]:
    """Parse a .kicad_pcb file into canonical right-handed mm components, nets, outline, and holes."""
    text = pcb_path.read_text(encoding="utf-8", errors="replace")
    if "(kicad_pcb" not in text[:1024]:
        return None
    tree = parse_sexpr_fast(text)
    if not isinstance(tree, list) or not tree or tree[0] != "kicad_pcb":
        return None

    net_names: Dict[int, str] = {}
    edge_segments: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    edge_polys: List[List[Tuple[float, float]]] = []
    edge_pts: List[Tuple[float, float]] = []
    holes: List[Tuple[float, float, float]] = []
    comps: List[RawComp] = []
    copper_layers = 2

    for item in tree[1:]:
        if not isinstance(item, list) or not item:
            continue
        tag = item[0]
        if tag == "layers":
            cu = 0
            for sub in item[1:]:
                if isinstance(sub, list) and len(sub) >= 2 and str(sub[1]).endswith(".Cu"):
                    cu += 1
            if cu >= 2:
                copper_layers = cu
        elif tag == "net" and len(item) >= 3:
            nid = _to_int(item[1], -1)
            if nid >= 0:
                net_names[nid] = str(item[2])
        elif tag in ("gr_line", "gr_rect", "gr_poly", "gr_arc", "gr_circle"):
            _extract_edge_primitives(item, edge_segments, edge_polys, edge_pts)
        elif tag in ("footprint", "module"):
            fp_name = str(item[1]) if len(item) >= 2 and isinstance(item[1], str) else ""
            ref = ""
            value = ""
            is_bottom = False
            fx_kc = fy_kc = frot = 0.0
            dnp = False
            explicit_locked = False
            raw_pads: List[Tuple[str, float, float, float, float, int, str, bool]] = []
            fab_xs: List[float] = []
            fab_ys: List[float] = []

            for sub in item[2:]:
                if sub == "locked":
                    explicit_locked = True
                    continue
                if not isinstance(sub, list) or not sub:
                    continue
                st = sub[0]
                if st == "locked":
                    explicit_locked = True
                elif st == "layer" and len(sub) >= 2:
                    is_bottom = str(sub[1]).startswith("B.")
                elif st == "at" and len(sub) >= 3:
                    fx_kc = _to_float(sub[1])
                    fy_kc = _to_float(sub[2])
                    frot = _to_float(sub[3], 0.0) if len(sub) >= 4 else 0.0
                elif st == "attr":
                    for tok in sub[1:]:
                        if isinstance(tok, str) and tok.lower() == "dnp":
                            dnp = True
                elif st in ("fp_text", "property") and len(sub) >= 3:
                    kind = str(sub[1]).lower()
                    if kind == "reference":
                        ref = str(sub[2]).strip()
                    elif kind == "value":
                        value = str(sub[2]).strip()
                    elif kind == "dnp" and str(sub[2]).lower() in ("1", "true", "yes", "dnp"):
                        dnp = True
                elif st == "pad" and len(sub) >= 4:
                    pnum = str(sub[1]).strip()
                    ptype = str(sub[2]).strip()
                    lx_kc = ly_kc = 0.0
                    sx = sy = 0.5
                    drill = 0.0
                    nid = 0
                    nname = ""
                    for ps in sub[3:]:
                        if not isinstance(ps, list) or not ps:
                            continue
                        pt = ps[0]
                        if pt == "at" and len(ps) >= 3:
                            lx_kc = _to_float(ps[1])
                            ly_kc = _to_float(ps[2])
                        elif pt == "size" and len(ps) >= 3:
                            sx = max(0.05, _to_float(ps[1], 0.5))
                            sy = max(0.05, _to_float(ps[2], 0.5))
                        elif pt == "drill" and len(ps) >= 2:
                            for tok in ps[1:]:
                                if isinstance(tok, str) and tok not in ("oval",):
                                    dv = _to_float(tok, 0.0)
                                    if dv > 0:
                                        drill = max(drill, dv)
                                        break
                        elif pt == "net" and len(ps) >= 2:
                            nid = _to_int(ps[1], 0)
                            if len(ps) >= 3:
                                nname = str(ps[2])
                            else:
                                nname = net_names.get(nid, "")
                    if nid > 0 and not nname:
                        nname = net_names.get(nid, "")
                    # Record mechanical drill holes (NPTH or large mounting drills)
                    if ptype == "np_thru_hole":
                        if drill >= 0.8:
                            rad = math.radians(frot)
                            c, s = math.cos(rad), math.sin(rad)
                            gx = fx_kc + lx_kc * c + ly_kc * s
                            gy = -(fy_kc - lx_kc * s + ly_kc * c)
                            holes.append((gx, gy, 0.5 * drill))
                        continue
                    is_tht = ptype in ("thru_hole", "connect")
                    if is_tht and drill >= 2.0:
                        rad = math.radians(frot)
                        c, s = math.cos(rad), math.sin(rad)
                        gx = fx_kc + lx_kc * c + ly_kc * s
                        gy = -(fy_kc - lx_kc * s + ly_kc * c)
                        holes.append((gx, gy, 0.5 * drill))
                    raw_pads.append((pnum, lx_kc, ly_kc, sx, sy, nid, nname, is_tht))
                elif st in ("fp_line", "fp_rect"):
                    is_fab = False
                    is_fp_edge = False
                    fpts: List[Tuple[float, float]] = []
                    for gs in sub[1:]:
                        if isinstance(gs, list) and gs:
                            if gs[0] == "layer" and len(gs) >= 2:
                                lay_s = str(gs[1])
                                if lay_s in ("F.Fab", "B.Fab"):
                                    is_fab = True
                                elif lay_s == "Edge.Cuts":
                                    is_fp_edge = True
                            elif gs[0] in ("start", "end") and len(gs) >= 3:
                                fpts.append((_to_float(gs[1]), _to_float(gs[2])))
                    if is_fab:
                        for px, py in fpts:
                            fab_xs.append(px)
                            fab_ys.append(py if is_bottom else -py)
                    elif is_fp_edge and len(fpts) >= 2:
                        rad = math.radians(frot)
                        c, s = math.cos(rad), math.sin(rad)
                        gpts = [
                            (fx_kc + px * c + py * s, -(fy_kc - px * s + py * c))
                            for px, py in fpts
                        ]
                        if st == "fp_line":
                            edge_segments.append((gpts[0], gpts[1]))
                            edge_pts.extend(gpts[:2])
                        elif st == "fp_rect":
                            # Approximate footprint Edge.Cuts rect corners
                            (x0, y0), (x1, y1) = fpts[0], fpts[1]
                            corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                            gc = [(fx_kc + px * c + py * s, -(fy_kc - px * s + py * c)) for px, py in corners]
                            edge_polys.append(gc)
                            edge_pts.extend(gc)

            vlow = value.lower()
            if vlow in ("dnp", "dni", "nc", "nf", "no_populate", "not populated") or vlow.startswith(("dnp_", "dni_")):
                dnp = True
            if dnp or not raw_pads:
                continue

            is_mounting = bool(_MOUNT_RE.match(ref)) or ("mountinghole" in fp_name.lower())
            if not ref or ref.startswith("#") or ref.upper().startswith(("FID", "LOGO", "G***", "REF**")):
                if len(raw_pads) <= 1 and not is_mounting:
                    continue

            fx_rh = fx_kc
            fy_rh = -fy_kc
            # Canonical unflipped library coordinates & canonical rotation for A_z = R(k*pi/2) * M_x^b
            rot_canon = (frot + 180.0) % 360.0 if is_bottom else (frot % 360.0)
            k_rot = int(round(rot_canon / 90.0)) % 4
            ang_dist = min(abs(rot_canon - k_rot * 90.0), 360.0 - abs(rot_canon - k_rot * 90.0))
            is_non_ortho = ang_dist > 5.0
            pose_z = k_rot + (4 if is_bottom else 0)

            # Deduplicate exact physical pads: (pad_num, net_id, round(lx, 3), round(ly, 3))
            seen_phys: Set[Tuple[str, int, int, int]] = set()
            pads: List[RawPad] = []
            for pnum, lx_kc, ly_kc, sx, sy, nid, nname, is_tht in raw_pads:
                lx_lib = lx_kc
                ly_lib = ly_kc if is_bottom else -ly_kc
                key = (pnum, nid, int(round(lx_lib * 1000.0)), int(round(ly_lib * 1000.0)))
                if key in seen_phys:
                    continue
                seen_phys.add(key)
                dx, dy = apply_continuous_pose(lx_lib, ly_lib, rot_canon, is_bottom)
                pads.append(
                    RawPad(
                        pad_num=pnum,
                        lx_lib=lx_lib,
                        ly_lib=ly_lib,
                        abs_x=fx_rh + dx,
                        abs_y=fy_rh + dy,
                        sx=sx,
                        sy=sy,
                        net_id=nid,
                        net_name=nname,
                        is_tht=is_tht,
                    )
                )

            if not pads:
                continue

            min_x = min(p.lx_lib - 0.5 * p.sx for p in pads)
            max_x = max(p.lx_lib + 0.5 * p.sx for p in pads)
            min_y = min(p.ly_lib - 0.5 * p.sy for p in pads)
            max_y = max(p.ly_lib + 0.5 * p.sy for p in pads)
            w_mm = max(0.25, max_x - min_x)
            h_mm = max(0.25, max_y - min_y)
            if fab_xs and fab_ys:
                fw = max(fab_xs) - min(fab_xs)
                fh = max(fab_ys) - min(fab_ys)
                if 0.2 <= fw <= w_mm * 2.5 + 3.0 and 0.2 <= fh <= h_mm * 2.5 + 3.0:
                    w_mm = max(w_mm, fw)
                    h_mm = max(h_mm, fh)

            uniq_pnums = {p.pad_num for p in pads if p.pad_num}
            pin_count = max(len(uniq_pnums), 1) if uniq_pnums else len(pads)
            cat = classify_component(ref, value, fp_name, pin_count)
            has_tht = any(p.is_tht for p in pads)

            comps.append(
                RawComp(
                    ref=ref,
                    value=value,
                    fp_name=fp_name,
                    category=cat,
                    x=fx_rh,
                    y=fy_rh,
                    rot_canon=rot_canon,
                    is_bottom=is_bottom,
                    pose_z=pose_z,
                    is_non_ortho=is_non_ortho,
                    explicit_locked=explicit_locked,
                    is_mounting=is_mounting,
                    w_mm=w_mm,
                    h_mm=h_mm,
                    pin_count=pin_count,
                    has_tht=has_tht,
                    pads=pads,
                )
            )

    # Stitch Edge.Cuts segments into closed polygons
    stitched = _stitch_segments_to_loops(edge_segments, tol=0.25)
    all_polys = list(edge_polys) + stitched
    has_real_outline = False
    if edge_pts:
        xs = [p[0] for p in edge_pts]
        ys = [p[1] for p in edge_pts]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        if (xmax - xmin) >= 3.0 and (ymax - ymin) >= 3.0:
            has_real_outline = True
    if not has_real_outline:
        if not comps:
            return None
        xs = [c.x for c in comps]
        ys = [c.y for c in comps]
        xmin, xmax = min(xs) - 2.0, max(xs) + 2.0
        ymin, ymax = min(ys) - 2.0, max(ys) + 2.0

    W = max(xmax - xmin, 1.0)
    H = max(ymax - ymin, 1.0)
    D = math.hypot(W, H)
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    grid8, avail_ratio, is_concave_or_cutout, num_cutouts = rasterize_board_outline(
        all_polys, holes, (xmin, xmax, ymin, ymax)
    )

    return {
        "comps": comps,
        "net_names": net_names,
        "copper_layers": copper_layers,
        "bbox": (xmin, xmax, ymin, ymax),
        "W": W,
        "H": H,
        "D": D,
        "cx": cx,
        "cy": cy,
        "grid8": grid8,
        "avail_ratio": avail_ratio,
        "is_concave_or_cutout": is_concave_or_cutout,
        "num_cutouts": num_cutouts,
        "has_real_outline": has_real_outline,
        "num_holes": len(holes),
    }


# ---------------------------------------------------------------------------
# Paired Schematic Weak-Relation Extractor (Paper 8 §4.4)
# ---------------------------------------------------------------------------

def _parse_sch_lib_symbols(tree: List[Any]) -> Dict[str, Dict[str, Any]]:
    """Parse (lib_symbols ...) -> {lib_id: {'pins': [(unit, style, pnum, etype, px, py)], 'bbox': (w, h)}}."""
    raw: Dict[str, Dict[str, Any]] = {}
    extends_map: Dict[str, str] = {}

    def _walk(nodes: List[Any], unit: int, style: int, pins: list, bpts: list) -> None:
        for it in nodes:
            if not isinstance(it, list) or not it:
                continue
            t = it[0]
            if t == "pin" and len(it) >= 3:
                etype = str(it[1]).strip().lower()
                px = py = 0.0
                pnum = ""
                has_at = False
                for sub in it[2:]:
                    if not isinstance(sub, list) or not sub:
                        continue
                    if sub[0] == "at" and len(sub) >= 3:
                        px, py = _to_float(sub[1]), _to_float(sub[2])
                        has_at = True
                    elif sub[0] == "number" and len(sub) >= 2:
                        pnum = str(sub[1]).strip()
                if has_at:
                    bpts.append((px, py))
                    if pnum:
                        pins.append((unit, style, pnum, etype, px, py))
            elif t == "rectangle":
                for sub in it[1:]:
                    if isinstance(sub, list) and len(sub) >= 3 and sub[0] in ("start", "end"):
                        bpts.append((_to_float(sub[1]), _to_float(sub[2])))

    for top in tree[1:]:
        if not isinstance(top, list) or not top or top[0] != "lib_symbols":
            continue
        for sym in top[1:]:
            if not isinstance(sym, list) or len(sym) < 2 or sym[0] != "symbol":
                continue
            lid = str(sym[1]).strip()
            pins: list = []
            bpts: list = []
            _walk(sym[2:], 0, 0, pins, bpts)
            for sub in sym[2:]:
                if not isinstance(sub, list) or not sub:
                    continue
                if sub[0] == "extends" and len(sub) >= 2:
                    extends_map[lid] = str(sub[1]).strip()
                elif sub[0] == "symbol" and len(sub) >= 2:
                    sname = str(sub[1]).strip()
                    parts = sname.rsplit("_", 2)
                    u = int(parts[1]) if len(parts) == 3 and parts[1].isdigit() else 0
                    st = int(parts[2]) if len(parts) == 3 and parts[2].isdigit() else 0
                    _walk(sub[2:], u, st, pins, bpts)
            if bpts:
                bw = max(p[0] for p in bpts) - min(p[0] for p in bpts)
                bh = max(p[1] for p in bpts) - min(p[1] for p in bpts)
            else:
                bw, bh = 5.08, 5.08
            raw[lid] = {"pins": pins, "w": max(2.54, bw), "h": max(2.54, bh)}

    for lid, base_name in extends_map.items():
        base_d = raw.get(base_name)
        if base_d is None and ":" in lid:
            base_d = raw.get(f"{lid.split(':', 1)[0]}:{base_name}")
        if base_d is not None:
            raw[lid]["pins"] = list(base_d["pins"]) + raw[lid]["pins"]
            raw[lid]["w"] = max(raw[lid]["w"], base_d["w"])
            raw[lid]["h"] = max(raw[lid]["h"], base_d["h"])
    return raw


def _parse_sch_tree_rich(sch_root_path: Path, max_sheets: int = 24) -> Optional[Dict[str, Any]]:
    """Parse hierarchical KiCad schematic tree, extracting per-sheet positions, bboxes, and pin electrical types."""
    if not sch_root_path.exists():
        return None
    base_dir = sch_root_path.parent
    visited: Set[Tuple[str, str]] = set()
    # ref -> list of placements
    by_ref: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    sheet_count = 0

    def _visit(rel_path: str, hier_prefix: str) -> None:
        nonlocal sheet_count
        if sheet_count >= max_sheets:
            return
        norm_rel = posixpath.normpath(rel_path.replace("\\", "/"))
        if (norm_rel, hier_prefix) in visited:
            return
        visited.add((norm_rel, hier_prefix))
        cand = (base_dir / norm_rel).resolve()
        if not cand.exists() or not cand.is_file() or cand.stat().st_size > 5_000_000:
            return
        txt = cand.read_text(encoding="utf-8", errors="replace")
        if "(kicad_sch" not in txt[:1024]:
            return
        tree = parse_sexpr_fast(txt)
        if not isinstance(tree, list) or not tree or tree[0] != "kicad_sch":
            return

        sheet_count += 1
        root_uuid = ""
        paper_diag: Optional[float] = None
        lib_map = _parse_sch_lib_symbols(tree)
        child_sheets: List[Tuple[str, Optional[str]]] = []

        for item in tree[1:]:
            if not isinstance(item, list) or not item:
                continue
            if item[0] == "uuid" and len(item) >= 2:
                root_uuid = str(item[1]).strip()
            elif item[0] == "paper" and len(item) >= 2:
                kind = str(item[1]).strip().lower()
                if kind == "user" and len(item) >= 4:
                    pw, ph = _to_float(item[2]), _to_float(item[3])
                    if pw > 10 and ph > 10:
                        paper_diag = math.hypot(pw, ph)
                elif kind in PAPER_DIMS_MM:
                    paper_diag = math.hypot(*PAPER_DIMS_MM[kind])

        cur_hier = hier_prefix if hier_prefix else (f"/{root_uuid}" if root_uuid else "")
        sheet_id = f"{norm_rel}|{cur_hier}" if hier_prefix else norm_rel

        local_entries: List[Dict[str, Any]] = []
        for item in tree[1:]:
            if not isinstance(item, list) or not item:
                continue
            tag = item[0]
            if tag == "sheet":
                sf = suuid = None
                for s in item[1:]:
                    if not isinstance(s, list) or not s:
                        continue
                    if s[0] == "uuid" and len(s) >= 2:
                        suuid = str(s[1]).strip()
                    elif s[0] == "property" and len(s) >= 3 and str(s[1]).strip().lower() in ("sheetfile", "sheet file"):
                        sf = str(s[2]).strip()
                if sf:
                    child_sheets.append((sf, suuid))
            elif tag == "symbol":
                lib_id = lib_name = prop_ref = value = ""
                sx = sy = srot = 0.0
                unit = 1
                convert = 1
                has_at = False
                dnp = False
                on_board = True
                inst_refs: List[Tuple[str, str, Optional[int]]] = []
                for sub in item[1:]:
                    if not isinstance(sub, list) or not sub:
                        continue
                    st = sub[0]
                    if st == "lib_id" and len(sub) >= 2:
                        lib_id = str(sub[1]).strip()
                    elif st == "lib_name" and len(sub) >= 2:
                        lib_name = str(sub[1]).strip()
                    elif st == "at" and len(sub) >= 3:
                        sx, sy = _to_float(sub[1]), _to_float(sub[2])
                        srot = _to_float(sub[3], 0.0) if len(sub) >= 4 else 0.0
                        has_at = True
                    elif st == "unit" and len(sub) >= 2:
                        unit = int(_to_float(sub[1], 1.0))
                    elif st == "convert" and len(sub) >= 2:
                        convert = int(_to_float(sub[1], 1.0))
                    elif st == "dnp" and len(sub) >= 2 and str(sub[1]).lower() in ("yes", "true", "1"):
                        dnp = True
                    elif st == "on_board" and len(sub) >= 2 and str(sub[1]).lower() in ("no", "false", "0"):
                        on_board = False
                    elif st == "property" and len(sub) >= 3:
                        pk = str(sub[1]).strip().lower()
                        pv = str(sub[2]).strip()
                        if pk == "reference":
                            prop_ref = pv
                        elif pk == "value":
                            value = pv
                        elif pk == "dnp" and pv.lower() in ("yes", "true", "1", "dnp"):
                            dnp = True
                    elif st == "instances":
                        for proj in sub[1:]:
                            if not isinstance(proj, list) or not proj or proj[0] != "project":
                                continue
                            for pn in proj[2:]:
                                if not isinstance(pn, list) or len(pn) < 2 or pn[0] != "path":
                                    continue
                                ip = str(pn[1]).strip()
                                ir = ""
                                iu = None
                                for ps in pn[2:]:
                                    if isinstance(ps, list) and len(ps) >= 2:
                                        if ps[0] == "reference":
                                            ir = str(ps[1]).strip()
                                        elif ps[0] == "unit":
                                            iu = int(_to_float(ps[1], 1.0))
                                if ir:
                                    inst_refs.append((ip, ir, iu))
                if not has_at or dnp or not on_board or lib_id.lower().startswith("power:"):
                    continue
                ref = prop_ref
                eff_unit = unit
                if inst_refs:
                    exact = [(r, u) for p, r, u in inst_refs if p == cur_hier]
                    if exact:
                        ref, eu = exact[0]
                        if eu is not None:
                            eff_unit = eu
                    elif len(inst_refs) == 1:
                        ref = inst_refs[0][1]
                        if inst_refs[0][2] is not None:
                            eff_unit = inst_refs[0][2]
                    elif cur_hier:
                        tail = cur_hier.rsplit("/", 1)[-1]
                        suf = [(r, u) for p, r, u in inst_refs if tail and p.endswith(tail)]
                        if suf:
                            ref = suf[0][0]
                            if suf[0][1] is not None:
                                eff_unit = suf[0][1]
                ref = ref.strip()
                if not ref or ref.startswith("#") or ref.endswith("?"):
                    continue
                if value.lower() in ("dnp", "dni", "no_populate", "not populated"):
                    continue

                linfo = lib_map.get(lib_name) if lib_name else None
                if linfo is None:
                    linfo = lib_map.get(lib_id)
                pin_etypes: Dict[str, str] = {}
                bw, bh = 5.08, 5.08
                if linfo is not None:
                    bw, bh = linfo["w"], linfo["h"]
                    if int(round((srot % 180.0) / 90.0)) % 2 == 1:
                        bw, bh = bh, bw
                    for pu, pst, pnum, etype, _, _ in linfo["pins"]:
                        if pu not in (0, eff_unit):
                            continue
                        if pst not in (0, convert):
                            continue
                        pin_etypes[pnum] = etype

                local_entries.append(
                    {
                        "ref": ref,
                        "sheet_id": sheet_id,
                        "x": sx,
                        "y": sy,
                        "w": bw,
                        "h": bh,
                        "pin_etypes": pin_etypes,
                    }
                )

        if local_entries:
            xs = [e["x"] for e in local_entries]
            ys = [e["y"] for e in local_entries]
            span = math.hypot(max(xs) - min(xs), max(ys) - min(ys)) if len(local_entries) >= 2 else 0.0
            diag = paper_diag if (paper_diag is not None and paper_diag >= 50.0) else max(250.0, span)
            for e in local_entries:
                e["sheet_diag"] = diag
                by_ref[e["ref"]].append(e)
                up = e["ref"].upper()
                if up != e["ref"]:
                    by_ref[up].append(e)

        parent_dir = posixpath.dirname(norm_rel)
        for sf, suuid in child_sheets:
            sf_norm = sf.replace("\\", "/")
            child_rel = posixpath.normpath(posixpath.join(parent_dir, sf_norm)) if parent_dir else posixpath.normpath(sf_norm)
            child_hier = f"{cur_hier}/{suuid}" if suuid else cur_hier
            _visit(child_rel, child_hier)

    _visit(sch_root_path.name, "")
    if not by_ref:
        return None
    return {"by_ref": dict(by_ref), "sheet_count": sheet_count}


def _tarjan_scc_longest_depth(n_nodes: int, adj_dir: List[Set[int]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tarjan SCC compression + condensation DAG longest-predecessor normalized depth [0, 1]."""
    index_counter = 0
    stack: List[int] = []
    on_stack = [False] * n_nodes
    indices = [-1] * n_nodes
    lowlink = [0] * n_nodes
    comp_id = [-1] * n_nodes
    scc_count = 0

    # Iterative Tarjan to avoid recursion depth limits on 400-node graphs
    for start in range(n_nodes):
        if indices[start] != -1:
            continue
        call_stack: List[Tuple[int, Any]] = [(start, iter(sorted(adj_dir[start])))]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack[start] = True
        while call_stack:
            v, it = call_stack[-1]
            try:
                w = next(it)
                if indices[w] == -1:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, iter(sorted(adj_dir[w]))))
                elif on_stack[w]:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            except StopIteration:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp_id[w] = scc_count
                        if w == v:
                            break
                    scc_count += 1

    # Build condensation DAG
    dag_adj: List[Set[int]] = [set() for _ in range(scc_count)]
    indeg = [0] * scc_count
    in_dir_cnt = np.zeros(n_nodes, dtype=np.float32)
    out_dir_cnt = np.zeros(n_nodes, dtype=np.float32)
    for u in range(n_nodes):
        for v in adj_dir[u]:
            out_dir_cnt[u] += 1.0
            in_dir_cnt[v] += 1.0
            cu, cv = comp_id[u], comp_id[v]
            if cu != cv and cv not in dag_adj[cu]:
                dag_adj[cu].add(cv)
                indeg[cv] += 1

    # Kahn topological longest path
    q = deque(c for c in range(scc_count) if indeg[c] == 0)
    scc_depth = [0] * scc_count
    while q:
        c = q.popleft()
        for nxt in dag_adj[c]:
            if scc_depth[c] + 1 > scc_depth[nxt]:
                scc_depth[nxt] = scc_depth[c] + 1
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)

    max_d = max(scc_depth) if scc_depth else 0
    node_depth = np.zeros(n_nodes, dtype=np.float32)
    if max_d > 0:
        for u in range(n_nodes):
            # Only assign non-zero depth if node participates in directed DAG
            if in_dir_cnt[u] > 0 or out_dir_cnt[u] > 0:
                node_depth[u] = float(scc_depth[comp_id[u]]) / float(max_d)
    return node_depth, in_dir_cnt, out_dir_cnt


def build_schematic_weak_relations(
    comps: List[RawComp],
    net_comp_lists: Dict[int, List[int]],
    net_classes: Dict[int, int],
    net_comp_pads: Dict[int, Dict[int, List[str]]],  # net_id -> comp_idx -> [pad_nums]
    sch_data: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Extract Paper 8 §4.4 3 schematic weak relations: A_near, non-public-net cluster, trusted DAG flow."""
    V = len(comps)
    Xs = np.zeros((V, 12), dtype=np.float32)
    sch_valid = np.zeros(V, dtype=np.uint8)
    sch_q = np.zeros(V, dtype=np.float32)
    empty_out = {
        "has_sch": False,
        "sch_match_ratio": 0.0,
        "Xs": Xs,
        "sch_valid": sch_valid,
        "sch_q": sch_q,
        "sch_edge_index": np.zeros((2, 0), dtype=np.int32),
        "sch_edge_attr": np.zeros((0, 6), dtype=np.float16),
    }
    if sch_data is None:
        return empty_out

    by_ref = sch_data["by_ref"]
    matched_entries: Dict[int, List[Dict[str, Any]]] = {}
    for i, c in enumerate(comps):
        pls = by_ref.get(c.ref) or by_ref.get(c.ref.upper())
        if pls:
            matched_entries[i] = pls

    match_ratio = len(matched_entries) / max(1, V)
    if match_ratio < 0.45 or len(matched_entries) < 4:
        return empty_out

    # Group placements by sheet_id (NEVER average XY across different sheets!)
    sheet_items: Dict[str, List[Tuple[int, float, float, float, float, float]]] = defaultdict(list)
    comp_primary_sheet: Dict[int, str] = {}
    comp_pin_etypes: Dict[int, Dict[str, str]] = defaultdict(dict)
    for i, pls in matched_entries.items():
        # Pick primary placement deterministically (sorted by sheet_id)
        pls_s = sorted(pls, key=lambda e: (e["sheet_id"], e["x"], e["y"]))
        comp_primary_sheet[i] = pls_s[0]["sheet_id"]
        for pl in pls_s:
            sheet_items[pl["sheet_id"]].append((i, pl["x"], pl["y"], pl["w"], pl["h"], pl["sheet_diag"]))
            for pn, et in pl["pin_etypes"].items():
                if pn not in comp_pin_etypes[i]:
                    comp_pin_etypes[i][pn] = et

    # 1. Intra-sheet k=6 spatial proximity A_near + normalized sheet coords
    near_pairs: Dict[Tuple[int, int], float] = {}
    same_sheet_pairs: Set[Tuple[int, int]] = set()
    comp_xy_acc: Dict[int, Tuple[float, float, float, float, float]] = {}
    comp_near_dist: Dict[int, List[float]] = defaultdict(list)

    for sid, items in sheet_items.items():
        # Deduplicate multi-unit placements of same comp on same sheet by median within that SAME sheet
        by_c: Dict[int, List[Tuple[float, float, float, float, float]]] = defaultdict(list)
        for ci, x, y, w, h, diag in items:
            by_c[ci].append((x, y, w, h, diag))
        cids = sorted(by_c.keys())
        if len(cids) < 2:
            for ci in cids:
                vs = by_c[ci]
                diag = vs[0][4]
                if ci not in comp_xy_acc:
                    comp_xy_acc[ci] = (0.0, 0.0, vs[0][2] / diag, vs[0][3] / diag, 0.0)
            continue

        xs = np.array([float(np.median([v[0] for v in by_c[c]])) for c in cids], dtype=np.float64)
        ys = np.array([float(np.median([v[1] for v in by_c[c]])) for c in cids], dtype=np.float64)
        ws = np.array([max(v[2] for v in by_c[c]) for c in cids], dtype=np.float64)
        hs = np.array([max(v[3] for v in by_c[c]) for c in cids], dtype=np.float64)
        diag = float(by_c[cids[0]][0][4])
        med_x, med_y = float(np.median(xs)), float(np.median(ys))
        nx = (xs - med_x) / max(diag, 1.0)
        ny = (ys - med_y) / max(diag, 1.0)

        # Pairwise distances within sheet
        dx = xs[:, None] - xs[None, :]
        dy = ys[:, None] - ys[None, :]
        dist = np.hypot(dx, dy)
        np.fill_diagonal(dist, np.inf)
        k_nb = min(6, len(cids) - 1)
        nb_idx = np.argsort(dist, axis=1)[:, :k_nb]
        nb_dists = np.take_along_axis(dist, nb_idx, axis=1)
        nz = nb_dists[nb_dists > 1e-3]
        sigma = float(np.median(nz)) if nz.size > 0 else 0.0
        sheet_ok = sigma > 1e-3

        for r, ci in enumerate(cids):
            if comp_primary_sheet.get(ci) == sid or ci not in comp_xy_acc:
                comp_xy_acc[ci] = (
                    float(np.clip(nx[r], -2.0, 2.0)),
                    float(np.clip(ny[r], -2.0, 2.0)),
                    float(np.clip(ws[r] / diag, 0.0, 1.0)),
                    float(np.clip(hs[r] / diag, 0.0, 1.0)),
                    1.0 if sheet_ok else 0.0,
                )
            if sheet_ok:
                for col in range(k_nb):
                    cj = cids[int(nb_idx[r, col])]
                    d_ij = float(nb_dists[r, col])
                    comp_near_dist[ci].append(d_ij / max(diag, 1.0))
                    w_near = math.exp(-(d_ij * d_ij) / (2.0 * sigma * sigma))
                    for a, b in ((ci, cj), (cj, ci)):
                        same_sheet_pairs.add((a, b))
                        if w_near > near_pairs.get((a, b), 0.0):
                            near_pairs[(a, b)] = w_near

    # 2. Non-public-net clustering (2 rounds max-weight label propagation, GND/high-fanout-power excluded)
    lp_adj: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    cross_sheet_sig_pairs: Set[Tuple[int, int]] = set()
    for nid, clist in net_comp_lists.items():
        ncls = net_classes[nid]
        if ncls == NET_CLASS_TO_IDX["gnd"]:
            continue
        deg = len(clist)
        if deg < 2:
            continue
        # Exclude public high-fanout power rails (> 8 components) from merging everything into one cluster
        if ncls == NET_CLASS_TO_IDX["power"] and deg > 8:
            continue
        if deg > 24:
            continue
        w_net = 1.0 / max(1, deg - 1)
        if ncls == NET_CLASS_TO_IDX["power"]:
            w_net *= 0.25
        for idx_a in range(deg):
            u = clist[idx_a]
            if u not in matched_entries:
                continue
            for idx_b in range(idx_a + 1, deg):
                v = clist[idx_b]
                if v not in matched_entries:
                    continue
                lp_adj[u][v] += w_net
                lp_adj[v][u] += w_net
                if comp_primary_sheet.get(u) != comp_primary_sheet.get(v):
                    cross_sheet_sig_pairs.add((u, v))
                    cross_sheet_sig_pairs.add((v, u))

    for (u, v), w_near in near_pairs.items():
        lp_adj[u][v] += 0.25 * w_near

    # Deterministic 2-round max-weight label propagation seeded by component index (sorted ref order)
    labels = {i: i for i in range(V)}
    for _ in range(2):
        new_labels = dict(labels)
        for u in sorted(matched_entries.keys()):
            nbs = lp_adj.get(u)
            if not nbs:
                continue
            score_by_lbl: Dict[int, float] = defaultdict(float)
            score_by_lbl[labels[u]] += 0.35  # mild self-inertia
            for v, w in nbs.items():
                # Do not cross different sheets unless explicitly linked by a signal net
                if comp_primary_sheet.get(u) == comp_primary_sheet.get(v):
                    w = w + 0.10
                score_by_lbl[labels[v]] += w
            best_lbl = min(score_by_lbl.keys(), key=lambda lb: (-round(score_by_lbl[lb], 6), lb))
            new_labels[u] = best_lbl
        labels = new_labels

    cluster_sizes = Counter(labels[i] for i in matched_entries)

    # 3. Trusted DAG flow depth from KiCad lib_symbols pin electrical types
    SRC_TYPES = {"output", "power_out", "open_collector", "open_emitter"}
    SNK_TYPES = {"input", "power_in"}
    adj_dir: List[Set[int]] = [set() for _ in range(V)]
    comp_dir_conf = np.zeros(V, dtype=np.float32)

    for i in matched_entries:
        et_map = comp_pin_etypes.get(i, {})
        if et_map:
            trusted = sum(1 for et in et_map.values() if et in SRC_TYPES or et in SNK_TYPES)
            comp_dir_conf[i] = float(trusted) / float(len(et_map))

    for nid, cmap in net_comp_pads.items():
        ncls = net_classes[nid]
        if ncls == NET_CLASS_TO_IDX["gnd"]:
            continue
        if len(cmap) < 2 or len(cmap) > 128:
            continue
        srcs: List[int] = []
        snks: List[int] = []
        for ci, pnums in cmap.items():
            if ci not in matched_entries:
                continue
            et_map = comp_pin_etypes.get(ci, {})
            is_s = any(et_map.get(pn, "") in SRC_TYPES for pn in pnums)
            is_k = any(et_map.get(pn, "") in SNK_TYPES for pn in pnums)
            if is_s and not is_k:
                srcs.append(ci)
            elif is_k and not is_s:
                snks.append(ci)
        if srcs and snks:
            for u in srcs:
                for v in snks:
                    if u != v:
                        adj_dir[u].add(v)

    flow_depth, in_dir_cnt, out_dir_cnt = _tarjan_scc_longest_depth(V, adj_dir)

    # Populate Xs [V, 12]
    log_c = math.log1p(max(V, 1))
    for i in matched_entries:
        sch_valid[i] = 1
        sch_q[i] = float(match_ratio)
        nx, ny, bw, bh, s_ok = comp_xy_acc.get(i, (0.0, 0.0, 0.0, 0.0, 0.0))
        nd_list = comp_near_dist.get(i, [])
        mean_nd = float(np.mean(nd_list)) if nd_list else 0.0
        Xs[i, 0] = nx
        Xs[i, 1] = ny
        Xs[i, 2] = bw
        Xs[i, 3] = bh
        Xs[i, 4] = float(flow_depth[i])
        Xs[i, 5] = math.log1p(float(in_dir_cnt[i])) / 4.0
        Xs[i, 6] = math.log1p(float(out_dir_cnt[i])) / 4.0
        Xs[i, 7] = math.log1p(float(cluster_sizes[labels[i]])) / max(log_c, 1e-4)
        Xs[i, 8] = min(mean_nd, 2.0)
        Xs[i, 9] = float(comp_dir_conf[i])
        Xs[i, 10] = s_ok
        Xs[i, 11] = float(match_ratio)

    # Assemble sparse schematic edges I_sch [2, E] and R_sch [E, 6]
    edge_pairs: Set[Tuple[int, int]] = set(near_pairs.keys()) | cross_sheet_sig_pairs
    # Add directed flow edges (both directions so both endpoints receive fwd/rev cues)
    for u in range(V):
        for v in adj_dir[u]:
            edge_pairs.add((u, v))
            edge_pairs.add((v, u))
    # Add same-cluster edges among non-public-net neighbors
    for u, nbs in lp_adj.items():
        for v in nbs:
            if labels[u] == labels[v]:
                edge_pairs.add((u, v))

    sorted_edges = sorted(edge_pairs)
    E = len(sorted_edges)
    if E > 0:
        edge_idx = np.empty((2, E), dtype=np.int32)
        edge_attr = np.zeros((E, 6), dtype=np.float32)
        for k, (u, v) in enumerate(sorted_edges):
            edge_idx[0, k] = u
            edge_idx[1, k] = v
            same_cl = 1.0 if labels[u] == labels[v] else 0.0
            a_near = near_pairs.get((u, v), 0.0)
            fwd = 1.0 if v in adj_dir[u] else 0.0
            rev = 1.0 if u in adj_dir[v] else 0.0
            same_sh = 1.0 if comp_primary_sheet.get(u) == comp_primary_sheet.get(v) else 0.0
            econf = float(match_ratio) * (1.0 if (a_near > 0 or fwd > 0 or rev > 0) else 0.7)
            edge_attr[k] = (same_cl, a_near, fwd, rev, same_sh, econf)
    else:
        edge_idx = np.zeros((2, 0), dtype=np.int32)
        edge_attr = np.zeros((0, 6), dtype=np.float32)

    return {
        "has_sch": True,
        "sch_match_ratio": round(match_ratio, 4),
        "Xs": Xs,
        "sch_valid": sch_valid,
        "sch_q": sch_q,
        "sch_edge_index": edge_idx,
        "sch_edge_attr": edge_attr.astype(np.float16),
    }


# ---------------------------------------------------------------------------
# Topology-Only Module Partitioning & Intrinsic 4-Side Halo Labels
# ---------------------------------------------------------------------------

def partition_modules_topology_only(
    comps: List[RawComp],
    net_comp_lists: Dict[int, List[int]],
    net_classes: Dict[int, int],
) -> Tuple[np.ndarray, np.ndarray, Dict[int, int]]:
    """Deterministic, permutation-invariant, GT-FREE module grouping (global GND excluded!).

    Returns:
      group: [V] int32 module id in 0..K-1
      is_anchor: [V] uint8 (1 for IC/CONN/multi-pin anchors)
      passive_to_anchor: dict mapping passive comp idx -> primary anchor comp idx (for Halo labels)
    """
    V = len(comps)
    is_anchor = np.zeros(V, dtype=np.uint8)
    anchor_ids: List[int] = []
    for i, c in enumerate(comps):
        if c.category in ("IC", "CONN") or c.pin_count >= 5:
            is_anchor[i] = 1
            anchor_ids.append(i)

    # Build non-GND weighted adjacency
    adj: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for nid, clist in net_comp_lists.items():
        ncls = net_classes[nid]
        if ncls == NET_CLASS_TO_IDX["gnd"]:
            continue
        deg = len(clist)
        if deg < 2 or deg > 64:
            continue
        w = 1.0 / max(1, deg - 1)
        if ncls == NET_CLASS_TO_IDX["power"]:
            w *= 0.15
        for a in range(deg):
            u = clist[a]
            for b in range(a + 1, deg):
                v = clist[b]
                adj[u][v] += w
                adj[v][u] += w

    # Assign each non-anchor component to its strongest connected anchor (1-hop or 2-hop non-GND)
    passive_to_anchor: Dict[int, int] = {}
    anchor_set = set(anchor_ids)
    for i in range(V):
        if i in anchor_set:
            continue
        scores: Dict[int, float] = defaultdict(float)
        for nb, w in adj.get(i, {}).items():
            if nb in anchor_set:
                scores[nb] += w
            else:
                # 2-hop decay for series RC/filter chains
                for nb2, w2 in adj.get(nb, {}).items():
                    if nb2 in anchor_set:
                        scores[nb2] += 0.35 * min(w, w2)
        if scores:
            best_a = min(scores.keys(), key=lambda a: (-round(scores[a], 6), comps[a].ref))
            passive_to_anchor[i] = best_a

    # Build module groups (cap at ~24 modules per board by merging small modules or connected components)
    if anchor_ids:
        # Initially each anchor starts its own module; merge anchors if > 24 by strongest signal coupling
        anchor_mod = {a: idx for idx, a in enumerate(anchor_ids)}
        if len(anchor_ids) > 24:
            # Sort anchor pairs by signal affinity and merge greedily until <= 24 modules
            parent = {a: a for a in anchor_ids}

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            pairs = []
            for a in anchor_ids:
                for b, w in adj.get(a, {}).items():
                    if b in anchor_set and a < b:
                        pairs.append((-w, a, b))
            pairs.sort()
            num_m = len(anchor_ids)
            for _, a, b in pairs:
                if num_m <= 24:
                    break
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    if ra < rb:
                        parent[rb] = ra
                    else:
                        parent[ra] = rb
                    num_m -= 1
            roots = sorted({_find(a) for a in anchor_ids})
            r2m = {r: idx for idx, r in enumerate(roots)}
            anchor_mod = {a: r2m[_find(a)] for a in anchor_ids}

        group = np.full(V, -1, dtype=np.int32)
        for a, mid in anchor_mod.items():
            group[a] = mid
        for p, a in passive_to_anchor.items():
            group[p] = anchor_mod[a]

        # Residual unassigned components: connected components on non-GND graph
        next_m = max(anchor_mod.values()) + 1
        for i in range(V):
            if group[i] != -1:
                continue
            q = deque([i])
            group[i] = next_m
            while q:
                u = q.popleft()
                for v in adj.get(u, {}):
                    if group[v] == -1:
                        group[v] = next_m
                        q.append(v)
            next_m += 1
    else:
        # Board with 0 ICs/CONNs: non-GND connected components
        group = np.full(V, -1, dtype=np.int32)
        next_m = 0
        for i in range(V):
            if group[i] != -1:
                continue
            q = deque([i])
            group[i] = next_m
            while q:
                u = q.popleft()
                for v in adj.get(u, {}):
                    if group[v] == -1:
                        group[v] = next_m
                        q.append(v)
            next_m += 1

    # Compress module IDs cleanly to 0..K-1
    uniq = sorted(set(group.tolist()))
    remap = {old: new for new, old in enumerate(uniq)}
    group = np.array([remap[int(g)] for g in group], dtype=np.int32)
    return group, is_anchor, passive_to_anchor


def compute_intrinsic_halo_labels(
    comps: List[RawComp],
    passive_to_anchor: Dict[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute intrinsic 4-side peripheral Halo (left, right, bottom, top in mm) on LABEL SIDE ONLY."""
    V = len(comps)
    Y_halo = np.zeros((V, 4), dtype=np.float32)
    halo_mask = np.zeros(V, dtype=np.uint8)

    anchor_periphs: Dict[int, List[int]] = defaultdict(list)
    for p, a in passive_to_anchor.items():
        anchor_periphs[a].append(p)

    for a, plist in anchor_periphs.items():
        ca = comps[a]
        ax_min, ax_max = -0.5 * ca.w_mm, 0.5 * ca.w_mm
        ay_min, ay_max = -0.5 * ca.h_mm, 0.5 * ca.h_mm
        bx_min, bx_max = ax_min, ax_max
        by_min, by_max = ay_min, ay_max
        valid_p = 0
        for p in plist:
            cp = comps[p]
            # Only count genuinely local peripherals (within 25 mm + half anchor diag)
            dist = math.hypot(cp.x - ca.x, cp.y - ca.y)
            if dist > 25.0 + 0.5 * math.hypot(ca.w_mm, ca.h_mm):
                continue
            # Transform passive center + conservative half-extent into anchor's intrinsic frame
            lx, ly = inv_continuous_pose(cp.x - ca.x, cp.y - ca.y, ca.rot_canon, ca.is_bottom)
            r_half = 0.5 * max(cp.w_mm, cp.h_mm)
            bx_min = min(bx_min, lx - r_half)
            bx_max = max(bx_max, lx + r_half)
            by_min = min(by_min, ly - r_half)
            by_max = max(by_max, ly + r_half)
            valid_p += 1
        if valid_p > 0:
            Y_halo[a, 0] = min(30.0, max(0.0, ax_min - bx_min))  # left
            Y_halo[a, 1] = min(30.0, max(0.0, bx_max - ax_max))  # right
            Y_halo[a, 2] = min(30.0, max(0.0, ay_min - by_min))  # bottom
            Y_halo[a, 3] = min(30.0, max(0.0, by_max - ay_max))  # top
            halo_mask[a] = 1
    return Y_halo, halo_mask


# ---------------------------------------------------------------------------
# Edge-Lock Identification & Inward Boundary Normals
# ---------------------------------------------------------------------------

def identify_edge_locks(
    comps: List[RawComp],
    bbox: Tuple[float, float, float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Identify rigid locked edge connectors / mounting holes & their inward unit normals."""
    V = len(comps)
    xmin, xmax, ymin, ymax = bbox
    W = max(xmax - xmin, 1.0)
    H = max(ymax - ymin, 1.0)
    edge_thresh = max(4.5, 0.12 * min(W, H))

    lock_mask = np.zeros(V, dtype=np.uint8)
    inward_n = np.zeros((V, 2), dtype=np.float32)

    candidates: List[Tuple[int, float, int]] = []  # (priority, -area, comp_idx)
    for i, c in enumerate(comps):
        d_left = abs(c.x - xmin)
        d_right = abs(xmax - c.x)
        d_bot = abs(c.y - ymin)
        d_top = abs(ymax - c.y)
        d_min = min(d_left, d_right, d_bot, d_top)
        is_edge_near = d_min <= edge_thresh + 0.5 * max(c.w_mm, c.h_mm)

        # Compute inward normal from nearest board edge
        if d_min == d_left:
            nx, ny = 1.0, 0.0
        elif d_min == d_right:
            nx, ny = -1.0, 0.0
        elif d_min == d_bot:
            nx, ny = 0.0, 1.0
        else:
            nx, ny = 0.0, -1.0

        if c.explicit_locked:
            candidates.append((0, -(c.w_mm * c.h_mm), i))
            inward_n[i] = (nx, ny)
        elif c.is_mounting:
            candidates.append((1, -(c.w_mm * c.h_mm), i))
            inward_n[i] = (nx, ny)
        elif c.category == "CONN" and is_edge_near:
            candidates.append((2, -(c.w_mm * c.h_mm), i))
            inward_n[i] = (nx, ny)

    # Cap locked fraction so board retains >= 5 movable components (and <= 40% locked)
    max_locks = max(0, min(int(0.40 * V), V - 5))
    candidates.sort()
    for _, _, i in candidates[:max_locks]:
        lock_mask[i] = 1
    # Zero inward normals on non-locked parts to prevent GT leakage
    inward_n[lock_mask == 0] = 0.0
    return lock_mask, inward_n


# ---------------------------------------------------------------------------
# Single-Board Complete Tensor Builder
# ---------------------------------------------------------------------------

def extract_single_board(entry: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
    """Parse one KiCad board (+ optional matched schematic) into compact BoardFlow-HG tensors."""
    bid = entry["board_id"]
    pcb_path = GNN_LAB_ROOT / entry["local_file"]
    if not pcb_path.exists():
        return None, "missing_pcb"

    try:
        parsed = parse_pcb_macro(pcb_path)
    except Exception:
        return None, "parse_error"

    if parsed is None:
        return None, "parse_none"
    if not parsed["has_real_outline"]:
        return None, "no_real_outline"

    comps: List[RawComp] = parsed["comps"]
    V = len(comps)
    if V < 10:
        return None, "too_few_comps(<10)"
    if V > 400:
        return None, "too_many_comps(>400)"

    W, H, D = parsed["W"], parsed["H"], parsed["D"]
    cx, cy = parsed["cx"], parsed["cy"]
    if D < 5.0 or D > 2000.0 or W < 2.0 or H < 2.0:
        return None, "degenerate_dims"

    # Sort components deterministically by RefDes so node indexing has zero file-order bias
    comps.sort(key=lambda c: c.ref)

    # Build canonical active nets (nets with >= 1 connected pad on active comps)
    raw_net_to_pads: Dict[int, List[Tuple[int, RawPad]]] = defaultdict(list)
    net_names: Dict[int, str] = parsed["net_names"]
    for ci, c in enumerate(comps):
        for pad in c.pads:
            if pad.net_id > 0:
                raw_net_to_pads[pad.net_id].append((ci, pad))

    active_raw_nids = sorted(nid for nid, plist in raw_net_to_pads.items() if len(plist) >= 2)
    if len(active_raw_nids) < 2:
        return None, "too_few_nets"

    nid_to_u = {nid: u for u, nid in enumerate(active_raw_nids)}
    U = len(active_raw_nids)

    net_comp_lists: Dict[int, List[int]] = {}
    net_comp_pads: Dict[int, Dict[int, List[str]]] = {}
    net_classes_by_u: Dict[int, int] = {}
    net_deg_pad = np.zeros(U, dtype=np.int32)
    net_deg_comp = np.zeros(U, dtype=np.int32)

    for nid in active_raw_nids:
        u = nid_to_u[nid]
        plist = raw_net_to_pads[nid]
        cset = sorted({ci for ci, _ in plist})
        net_comp_lists[u] = cset
        cp_map: Dict[int, List[str]] = defaultdict(list)
        for ci, pad in plist:
            cp_map[ci].append(pad.pad_num)
        net_comp_pads[u] = dict(cp_map)
        nname = net_names.get(nid, plist[0][1].net_name)
        net_classes_by_u[u] = classify_macro_net(nname, len(cset))
        net_deg_pad[u] = len(plist)
        net_deg_comp[u] = len(cset)

    # Topology-only module grouping (global GND excluded!)
    group, is_anchor, passive_to_anchor = partition_modules_topology_only(comps, net_comp_lists, net_classes_by_u)
    K = int(group.max()) + 1
    mod_sizes = Counter(group.tolist())

    net_deg_mod = np.zeros(U, dtype=np.int32)
    for u in range(U):
        net_deg_mod[u] = len({int(group[ci]) for ci in net_comp_lists[u]})

    # Edge locks + inward normals
    lock_mask, inward_n = identify_edge_locks(comps, parsed["bbox"])
    if int(lock_mask.sum()) >= V - 2:
        return None, "all_locked"

    # Ground-truth targets (LABEL SIDE ONLY)
    Y_q = np.zeros((V, 2), dtype=np.float32)
    Y_pose = np.zeros(V, dtype=np.uint8)
    Y_rot_deg = np.zeros(V, dtype=np.float32)
    comp_size_mm = np.zeros((V, 2), dtype=np.float32)
    for i, c in enumerate(comps):
        Y_q[i, 0] = (c.x - cx) / D
        Y_q[i, 1] = (c.y - cy) / D
        Y_pose[i] = c.pose_z
        Y_rot_deg[i] = c.rot_canon
        comp_size_mm[i, 0] = c.w_mm
        comp_size_mm[i, 1] = c.h_mm

    # Filter out corrupted boards where components sit absurdly far outside Edge.Cuts (> 3*D away)
    if float(np.max(np.abs(Y_q))) > 2.5:
        return None, "comps_outside_outline"

    Y_halo, halo_mask = compute_intrinsic_halo_labels(comps, passive_to_anchor)

    # Locked pose arrays (strictly 0 on movable!)
    q_lock = np.where(lock_mask[:, None] == 1, Y_q, 0.0).astype(np.float32)
    pose_lock = np.where(lock_mask == 1, Y_pose, 0).astype(np.uint8)

    # Per-component incident net counts & domain classification (PCB netlist only)
    comp_sig_nets = np.zeros(V, dtype=np.int32)
    comp_pwr_nets = np.zeros(V, dtype=np.int32)
    comp_gnd_pads = np.zeros(V, dtype=np.int32)
    comp_tot_pads = np.zeros(V, dtype=np.int32)
    comp_ana_hits = np.zeros(V, dtype=np.int32)
    comp_dig_hits = np.zeros(V, dtype=np.int32)
    comp_has_locked_nb = np.zeros(U, dtype=np.uint8)

    for u in range(U):
        ncls = net_classes_by_u[u]
        cset = net_comp_lists[u]
        if any(lock_mask[ci] == 1 for ci in cset):
            comp_has_locked_nb[u] = 1
        nname = net_names.get(active_raw_nids[u], "")
        is_ana_net = (ncls == NET_CLASS_TO_IDX["analog"]) or bool(_ANA_RE.search(nname))
        is_dig_net = (ncls in (NET_CLASS_TO_IDX["clock"], NET_CLASS_TO_IDX["diff_pair"], NET_CLASS_TO_IDX["bus"])) or bool(_DIG_NOISY_RE.search(nname))
        for ci in cset:
            if ncls == NET_CLASS_TO_IDX["power"]:
                comp_pwr_nets[ci] += 1
            elif ncls != NET_CLASS_TO_IDX["gnd"]:
                comp_sig_nets[ci] += 1
            if is_ana_net:
                comp_ana_hits[ci] += 1
            if is_dig_net:
                comp_dig_hits[ci] += 1

    for nid in active_raw_nids:
        u = nid_to_u[nid]
        is_gnd = net_classes_by_u[u] == NET_CLASS_TO_IDX["gnd"]
        for ci, _ in raw_net_to_pads[nid]:
            comp_tot_pads[ci] += 1
            if is_gnd:
                comp_gnd_pads[ci] += 1

    # Component domain & dimensionless thermal proxy (Paper 7 §4.5 — from intrinsic metadata only)
    domain_id = np.zeros(V, dtype=np.uint8)  # 0=neutral, 1=analog, 2=digital_noisy
    heat_weight = np.zeros(V, dtype=np.float32)
    for i, c in enumerate(comps):
        if comp_ana_hits[i] > comp_dig_hits[i]:
            domain_id[i] = 1
        elif comp_dig_hits[i] > 0:
            domain_id[i] = 2
        comb = f"{c.value} {c.fp_name}".lower()
        area = c.w_mm * c.h_mm
        if c.category == "IC" or any(kw in comb for kw in _HEAT_KW):
            base_p = 1.0 if any(kw in comb for kw in _REG_KW) else 0.5
            heat_weight[i] = base_p * math.sqrt(max(area, 1.0)) * (1.0 + 0.3 * min(comp_pwr_nets[i], 4))

    # Build Xv [V, 32] (ZERO movable GT info!)
    Xv = np.zeros((V, 32), dtype=np.float32)
    for i, c in enumerate(comps):
        cidx = COMP_CAT_TO_IDX.get(c.category, COMP_CAT_TO_IDX["OTHER"])
        Xv[i, cidx] = 1.0
        Xv[i, 9] = float(is_anchor[i])
        Xv[i, 10] = math.log1p(c.w_mm) / 4.0
        Xv[i, 11] = math.log1p(c.h_mm) / 4.0
        Xv[i, 12] = c.w_mm / D
        Xv[i, 13] = c.h_mm / D
        Xv[i, 14] = math.log1p(c.w_mm * c.h_mm) / 6.0
        Xv[i, 15] = math.log1p(c.pin_count) / 5.0
        Xv[i, 16] = 1.0 if c.has_tht else 0.0
        Xv[i, 17] = 0.0 if (c.has_tht and c.category == "CONN") else 1.0
        if lock_mask[i] == 1:
            Xv[i, 18] = 1.0
            Xv[i, 19] = q_lock[i, 0]
            Xv[i, 20] = q_lock[i, 1]
            rad = math.radians(c.rot_canon)
            Xv[i, 21] = math.cos(rad)
            Xv[i, 22] = math.sin(rad)
            Xv[i, 23] = 1.0 if c.is_bottom else 0.0
            Xv[i, 24] = float(inward_n[i, 0])
            Xv[i, 25] = float(inward_n[i, 1])
        Xv[i, 26] = math.log1p(float(comp_sig_nets[i])) / 4.0
        Xv[i, 27] = math.log1p(float(comp_pwr_nets[i])) / 3.0
        Xv[i, 28] = 1.0 if comp_gnd_pads[i] > 0 else 0.0
        Xv[i, 29] = float(comp_gnd_pads[i]) / max(1.0, float(comp_tot_pads[i]))
        Xv[i, 30] = math.log1p(float(mod_sizes[int(group[i])])) / 4.0
        Xv[i, 31] = 1.0 if domain_id[i] == 1 else (-1.0 if domain_id[i] == 2 else 0.0)

    # Build deduplicated physical pad->net incidence arrays (Xp [P, 16], roles [P, 3], local/lock offsets)
    pad_comp_list: List[int] = []
    pad_net_list: List[int] = []
    xp_rows: List[List[float]] = []
    role_rows: List[Tuple[float, float, float]] = []
    pad_local_rows: List[Tuple[float, float]] = []
    pad_lock_abs_rows: List[Tuple[float, float]] = []
    net_src_est = np.zeros(U, dtype=np.float32)

    for nid in active_raw_nids:
        u = nid_to_u[nid]
        ncls = net_classes_by_u[u]
        plist = raw_net_to_pads[nid]
        # PCB-only conservative role heuristic (NO fake driver by RefDes! Unknown when ambiguous)
        # Identify clear power-source candidates (regulator / connector on power rail)
        for ci, pad in plist:
            c = comps[ci]
            comb = f"{c.value} {c.fp_name}".lower()
            is_reg = (c.category == "IC") and any(kw in comb for kw in _REG_KW)
            if ncls == NET_CLASS_TO_IDX["power"]:
                if is_reg or c.category == "CONN":
                    pi_s, pi_k, pi_u = 0.65, 0.15, 0.20
                    net_src_est[u] += 0.65
                elif c.category in ("IC", "C", "R", "L", "FB"):
                    pi_s, pi_k, pi_u = 0.05, 0.80, 0.15
                else:
                    pi_s, pi_k, pi_u = 0.10, 0.40, 0.50
            elif ncls == NET_CLASS_TO_IDX["clock"]:
                if c.category == "XTAL":
                    pi_s, pi_k, pi_u = 0.85, 0.05, 0.10
                    net_src_est[u] += 0.85
                else:
                    pi_s, pi_k, pi_u = 0.15, 0.60, 0.25
            elif ncls == NET_CLASS_TO_IDX["gnd"]:
                pi_s, pi_k, pi_u = 0.0, 0.0, 1.0
            else:
                # General signal: multi-pin IC/CONN vs 2-pin passive (never assume single driver!)
                if c.category in ("IC", "CONN") and net_deg_comp[u] >= 2:
                    pi_s, pi_k, pi_u = 0.35, 0.35, 0.30
                else:
                    pi_s, pi_k, pi_u = 0.10, 0.30, 0.60

            cdiag = max(1.0, math.hypot(c.w_mm, c.h_mm))
            plen = math.hypot(pad.lx_lib, pad.ly_lib)
            pnx = (pad.lx_lib / plen) if plen > 1e-4 else 0.0
            pny = (pad.ly_lib / plen) if plen > 1e-4 else 0.0
            is_lk = float(lock_mask[ci])
            qlx = ((pad.abs_x - cx) / D) if lock_mask[ci] == 1 else 0.0
            qly = ((pad.abs_y - cy) / D) if lock_mask[ci] == 1 else 0.0

            pad_comp_list.append(ci)
            pad_net_list.append(u)
            role_rows.append((pi_s, pi_k, pi_u))
            pad_local_rows.append((pad.lx_lib, pad.ly_lib))
            pad_lock_abs_rows.append((pad.abs_x if lock_mask[ci] == 1 else 0.0, pad.abs_y if lock_mask[ci] == 1 else 0.0))
            xp_rows.append([
                pad.lx_lib / cdiag,
                pad.ly_lib / cdiag,
                pad.lx_lib / D,
                pad.ly_lib / D,
                pnx,
                pny,
                math.log1p(pad.sx) / 3.0,
                math.log1p(pad.sy) / 3.0,
                pi_s,
                pi_k,
                pi_u,
                pi_s + pi_k,
                1.0 if pad.is_tht else 0.0,
                is_lk,
                qlx,
                qly,
            ])

    P = len(pad_comp_list)
    if P == 0:
        return None, "no_active_pads"

    # Build Xu [U, 16]
    prio_map = {0: 0.6, 1: 0.4, 2: 0.0, 3: 1.0, 4: 1.0, 5: 0.7, 6: 0.85, 7: 0.75, 8: 0.3}
    Xu = np.zeros((U, 16), dtype=np.float32)
    net_type = np.zeros(U, dtype=np.uint8)
    for u in range(U):
        ncls = net_classes_by_u[u]
        net_type[u] = ncls
        Xu[u, ncls] = 1.0
        Xu[u, 9] = prio_map[ncls]
        Xu[u, 10] = math.log1p(float(net_deg_pad[u])) / 6.0
        Xu[u, 11] = math.log1p(float(net_deg_comp[u])) / 6.0
        Xu[u, 12] = math.log1p(float(net_deg_mod[u])) / 5.0
        Xu[u, 13] = math.log1p(float(net_src_est[u])) / 3.0
        Xu[u, 14] = 1.0 if (ncls in (1, 3) and net_src_est[u] > 0.5) else 0.25
        Xu[u, 15] = float(comp_has_locked_nb[u])

    # Build board condition b [72]
    b_vec = np.zeros(72, dtype=np.float32)
    b_vec[:64] = parsed["grid8"].reshape(-1)
    avail_area_mm2 = max(1.0, W * H * parsed["avail_ratio"])
    comp_area_sum = sum(c.w_mm * c.h_mm for c in comps)
    b_vec[64] = W / D
    b_vec[65] = H / D
    b_vec[66] = math.log(max(D, 1.0)) / 6.0
    b_vec[67] = math.log1p(float(V)) / 6.0
    b_vec[68] = min(2.0, comp_area_sum / avail_area_mm2)
    b_vec[69] = float(parsed["avail_ratio"])
    b_vec[70] = float(lock_mask.sum()) / float(V)
    b_vec[71] = float(parsed["copper_layers"]) / 8.0

    # Decoupling cap -> IC power-pin evaluation pairs (strictly from PCB topology!)
    # A 2-pin C connected to a power net + GND net, paired with the closest IC on the same power net (in topology; wait:
    # if multiple ICs share a power rail, pick the IC sharing the same topology module if any, else record up to 1 per cap
    # ONLY if unique IC on that power net OR same module — NO GT distance used to choose the IC!)
    decoup_pairs: List[Tuple[int, int, int]] = []  # (cap_idx, ic_idx, pwr_net_u)
    for ci, c in enumerate(comps):
        if c.category != "C" or c.pin_count > 3:
            continue
        c_pwr_u = [u for u in range(U) if net_type[u] == NET_CLASS_TO_IDX["power"] and ci in net_comp_pads[u]]
        c_has_gnd = comp_gnd_pads[ci] > 0
        if not c_pwr_u or not c_has_gnd:
            continue
        u_pwr = c_pwr_u[0]
        ics_on_net = [j for j in net_comp_lists[u_pwr] if comps[j].category == "IC"]
        if not ics_on_net:
            continue
        same_mod_ics = [j for j in ics_on_net if group[j] == group[ci]]
        if len(same_mod_ics) == 1:
            decoup_pairs.append((ci, same_mod_ics[0], u_pwr))
        elif len(ics_on_net) == 1:
            decoup_pairs.append((ci, ics_on_net[0], u_pwr))

    # Extract paired schematic 3 weak relations (strictly isolated in Xs/sch_edge_*)
    sch_data = None
    if entry.get("sch_matched") and entry.get("sch_root_file"):
        sch_p = GNN_LAB_ROOT / entry["sch_root_file"]
        try:
            sch_data = _parse_sch_tree_rich(sch_p)
        except Exception:
            sch_data = None
    sch_out = build_schematic_weak_relations(comps, net_comp_lists, net_classes_by_u, net_comp_pads, sch_data)

    # Max non-GND and overall net degrees for exact bucketed evaluation (<=32 / 33-199 / 200+)
    max_pad_deg = int(net_deg_pad.max()) if U > 0 else 0
    max_comp_deg = int(net_deg_comp.max()) if U > 0 else 0
    non_gnd_mask = net_type != NET_CLASS_TO_IDX["gnd"]
    max_pwr_sig_pad_deg = int(net_deg_pad[non_gnd_mask].max()) if non_gnd_mask.any() else 0
    max_pwr_sig_comp_deg = int(net_deg_comp[non_gnd_mask].max()) if non_gnd_mask.any() else 0
    ar = max(W / H, H / W)

    board_dict = {
        "meta": {
            "board_id": bid,
            "repo": entry.get("repo", ""),
            "struct_fp": entry.get("struct_fp") or entry.get("struct_fingerprint") or "",
            "split": entry["split"],
            "W_mm": round(W, 3),
            "H_mm": round(H, 3),
            "D_mm": round(D, 3),
            "cx_mm": round(cx, 3),
            "cy_mm": round(cy, 3),
            "aspect_ratio": round(ar, 3),
            "avail_ratio": round(float(parsed["avail_ratio"]), 4),
            "is_concave_or_cutout": bool(parsed["is_concave_or_cutout"]),
            "num_cutouts": int(parsed["num_cutouts"]),
            "num_holes": int(parsed["num_holes"]),
            "copper_layers": int(parsed["copper_layers"]),
            "num_comps": V,
            "num_nets": U,
            "num_pads": P,
            "num_modules": K,
            "num_locked": int(lock_mask.sum()),
            "lock_ratio": round(float(lock_mask.sum()) / float(V), 4),
            "max_net_pad_deg": max_pad_deg,
            "max_net_comp_deg": max_comp_deg,
            "max_pwr_sig_pad_deg": max_pwr_sig_pad_deg,
            "max_pwr_sig_comp_deg": max_pwr_sig_comp_deg,
            "has_sch": bool(sch_out["has_sch"]),
            "sch_match_ratio": float(sch_out["sch_match_ratio"]),
            "num_sch_edges": int(sch_out["sch_edge_index"].shape[1]),
            "num_decoup_pairs": len(decoup_pairs),
        },
        "Xv": Xv.astype(np.float16),
        "Xu": Xu.astype(np.float16),
        "Xp": np.asarray(xp_rows, dtype=np.float16),
        "b": b_vec.astype(np.float32),
        "pad_comp": np.asarray(pad_comp_list, dtype=np.int32),
        "pad_net": np.asarray(pad_net_list, dtype=np.int32),
        "pad_role": np.asarray(role_rows, dtype=np.float16),
        "pad_local_xy": np.asarray(pad_local_rows, dtype=np.float32),
        "pad_lock_abs_xy": np.asarray(pad_lock_abs_rows, dtype=np.float32),
        "group": group,
        "net_type": net_type,
        "net_deg_pad": net_deg_pad,
        "net_deg_comp": net_deg_comp,
        "net_deg_mod": net_deg_mod,
        "lock_mask": lock_mask,
        "q_lock": q_lock,
        "pose_lock": pose_lock,
        "Y_q": Y_q,
        "Y_pose": Y_pose,
        "Y_rot_deg": Y_rot_deg,
        "Y_halo": Y_halo,
        "halo_mask": halo_mask,
        "comp_size_mm": comp_size_mm,
        "heat_weight": heat_weight,
        "domain_id": domain_id,
        "decoup_pairs": np.asarray(decoup_pairs, dtype=np.int32).reshape(-1, 3) if decoup_pairs else np.zeros((0, 3), dtype=np.int32),
        "Xs": sch_out["Xs"].astype(np.float16),
        "sch_valid": sch_out["sch_valid"],
        "sch_q": sch_out["sch_q"].astype(np.float16),
        "sch_edge_index": sch_out["sch_edge_index"],
        "sch_edge_attr": sch_out["sch_edge_attr"],
    }
    return board_dict, "ok"


def pack_boards_csr(boards: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pack a list of board dicts into compact contiguous CSR tensors (< 150 MB total)."""
    B = len(boards)
    v_ptr = np.zeros(B + 1, dtype=np.int64)
    u_ptr = np.zeros(B + 1, dtype=np.int64)
    p_ptr = np.zeros(B + 1, dtype=np.int64)
    e_ptr = np.zeros(B + 1, dtype=np.int64)
    d_ptr = np.zeros(B + 1, dtype=np.int64)
    for i, b in enumerate(boards):
        v_ptr[i + 1] = v_ptr[i] + b["Xv"].shape[0]
        u_ptr[i + 1] = u_ptr[i] + b["Xu"].shape[0]
        p_ptr[i + 1] = p_ptr[i] + b["Xp"].shape[0]
        e_ptr[i + 1] = e_ptr[i] + b["sch_edge_index"].shape[1]
        d_ptr[i + 1] = d_ptr[i] + b["decoup_pairs"].shape[0]

    def _cat(key: str, axis: int = 0) -> torch.Tensor:
        arrs = [b[key] for b in boards]
        return torch.from_numpy(np.concatenate(arrs, axis=axis))

    packed = {
        "num_boards": B,
        "metas": [b["meta"] for b in boards],
        "v_ptr": torch.from_numpy(v_ptr),
        "u_ptr": torch.from_numpy(u_ptr),
        "p_ptr": torch.from_numpy(p_ptr),
        "e_ptr": torch.from_numpy(e_ptr),
        "d_ptr": torch.from_numpy(d_ptr),
        "b": torch.from_numpy(np.stack([b["b"] for b in boards], axis=0)),
        "Xv": _cat("Xv"),
        "Xu": _cat("Xu"),
        "Xp": _cat("Xp"),
        "pad_comp": _cat("pad_comp"),
        "pad_net": _cat("pad_net"),
        "pad_role": _cat("pad_role"),
        "pad_local_xy": _cat("pad_local_xy"),
        "pad_lock_abs_xy": _cat("pad_lock_abs_xy"),
        "group": _cat("group"),
        "net_type": _cat("net_type"),
        "net_deg_pad": _cat("net_deg_pad"),
        "net_deg_comp": _cat("net_deg_comp"),
        "net_deg_mod": _cat("net_deg_mod"),
        "lock_mask": _cat("lock_mask"),
        "q_lock": _cat("q_lock"),
        "pose_lock": _cat("pose_lock"),
        "Y_q": _cat("Y_q"),
        "Y_pose": _cat("Y_pose"),
        "Y_rot_deg": _cat("Y_rot_deg"),
        "Y_halo": _cat("Y_halo"),
        "halo_mask": _cat("halo_mask"),
        "comp_size_mm": _cat("comp_size_mm"),
        "heat_weight": _cat("heat_weight"),
        "domain_id": _cat("domain_id"),
        "decoup_pairs": _cat("decoup_pairs"),
        "Xs": _cat("Xs"),
        "sch_valid": _cat("sch_valid"),
        "sch_q": _cat("sch_q"),
        "sch_edge_index": _cat("sch_edge_index", axis=1),
        "sch_edge_attr": _cat("sch_edge_attr"),
    }
    return packed


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract BoardFlow-HG macro hypergraph dataset (CPU-only).")
    parser.add_argument("--out-dir", type=str, default=str(MACRO_LAB_ROOT / "data"))
    parser.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 4) - 1)))
    parser.add_argument("--limit", type=int, default=0, help="Debug limit (0 = all 6,000 boards)")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mf = json.loads((GNN_LAB_ROOT / "data" / "manifest_v2.json").read_text(encoding="utf-8"))
    sp = json.loads((GNN_LAB_ROOT / "data" / "splits_v2.json").read_text(encoding="utf-8"))

    b2s: Dict[str, str] = {}
    for sname, bids in sp["board_splits"].items():
        for bid in bids:
            b2s[bid] = sname

    entries = []
    for b in mf["boards"]:
        bid = b["board_id"]
        s = b2s.get(bid)
        if s not in ("train", "val", "test"):
            continue
        e = dict(b)
        e["split"] = s
        entries.append(e)

    if args.limit > 0:
        entries = entries[: args.limit]

    print(f"[extract] Starting CPU extraction of {len(entries)} KiCad boards with {args.workers} workers...")
    by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    status_counts: Counter = Counter()

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, (res, status) in enumerate(ex.map(extract_single_board, entries, chunksize=16), 1):
            status_counts[status] += 1
            if res is not None:
                by_split[res["meta"]["split"]].append(res)
            if idx % 1000 == 0 or idx == len(entries):
                ok_tot = sum(len(v) for v in by_split.values())
                print(f"  [{idx}/{len(entries)}] valid={ok_tot} elapsed={time.time()-t0:.1f}s statuses={dict(status_counts)}")

    # Strict anti-leakage verification across splits
    repos = {s: {b["meta"]["repo"] for b in by_split[s] if b["meta"]["repo"]} for s in by_split}
    sfps = {s: {b["meta"]["struct_fp"] for b in by_split[s] if b["meta"]["struct_fp"]} for s in by_split}
    leak_report = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        r_ov = len(repos[a] & repos[b])
        f_ov = len(sfps[a] & sfps[b])
        leak_report[f"{a}_{b}"] = {"repo_overlap": r_ov, "struct_fp_overlap": f_ov}
        assert r_ov == 0 and f_ov == 0, f"DATA LEAKAGE DETECTED between {a} and {b}: {r_ov} repos, {f_ov} fps!"

    # Save compact compressed bundle (< 150 MB for fast Colab upload)
    import gzip
    bundle = {s: pack_boards_csr(by_split[s]) for s in ("train", "val", "test")}
    bundle_path = out_dir / "boardflow_macro_v1.pt.gz"
    with gzip.open(bundle_path, "wb", compresslevel=4) as gz:
        torch.save(bundle, gz)
    size_mb = bundle_path.stat().st_size / (1024 * 1024)

    # Rich summary statistics
    summary: Dict[str, Any] = {
        "total_input_boards": len(entries),
        "total_valid_boards": sum(len(v) for v in by_split.values()),
        "status_counts": dict(status_counts),
        "leakage_audit": leak_report,
        "bundle_path": str(bundle_path),
        "bundle_size_mb": round(size_mb, 2),
        "elapsed_sec": round(time.time() - t0, 2),
        "splits": {},
    }
    for s in ("train", "val", "test"):
        ms = [b["meta"] for b in by_split[s]]
        n = len(ms)
        if n == 0:
            continue
        summary["splits"][s] = {
            "boards": n,
            "sch_paired": sum(1 for m in ms if m["has_sch"]),
            "concave_or_cutout": sum(1 for m in ms if m["is_concave_or_cutout"]),
            "has_edge_locks": sum(1 for m in ms if m["num_locked"] > 0),
            "zero_lock_boards": sum(1 for m in ms if m["num_locked"] == 0),
            "total_comps": sum(m["num_comps"] for m in ms),
            "total_nets": sum(m["num_nets"] for m in ms),
            "total_pads": sum(m["num_pads"] for m in ms),
            "total_decoup_pairs": sum(m["num_decoup_pairs"] for m in ms),
            "comp_buckets": {
                "10-79": sum(1 for m in ms if m["num_comps"] <= 79),
                "80-199": sum(1 for m in ms if 80 <= m["num_comps"] <= 199),
                "200-400": sum(1 for m in ms if m["num_comps"] >= 200),
            },
            "ar_buckets": {
                "[1,1.5)": sum(1 for m in ms if m["aspect_ratio"] < 1.5),
                "[1.5,3)": sum(1 for m in ms if 1.5 <= m["aspect_ratio"] < 3.0),
                ">=3": sum(1 for m in ms if m["aspect_ratio"] >= 3.0),
            },
            "max_net_pad_deg_buckets": {
                "<=32": sum(1 for m in ms if m["max_net_pad_deg"] <= 32),
                "33-199": sum(1 for m in ms if 33 <= m["max_net_pad_deg"] <= 199),
                "200+": sum(1 for m in ms if m["max_net_pad_deg"] >= 200),
            },
            "max_pwr_sig_pad_deg_buckets": {
                "<=32": sum(1 for m in ms if m["max_pwr_sig_pad_deg"] <= 32),
                "33-199": sum(1 for m in ms if 33 <= m["max_pwr_sig_pad_deg"] <= 199),
                "200+": sum(1 for m in ms if m["max_pwr_sig_pad_deg"] >= 200),
            },
        }

    summary_path = out_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[extract] DONE! Saved {bundle_path} ({size_mb:.2f} MB) in {time.time()-t0:.1f}s")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
