"""KiCad 6/7/8/9 S-expression schematic (.kicad_sch) parser with hierarchical sheet support.

Extracts placed symbol coordinates (ref -> list[(sheet_id, sch_x_mm, sch_y_mm, sheet_diag_mm)]),
ignoring power symbols (#PWR*, #FLG*, power:*), unannotated refs (*?), and DNP parts.
Validates RefDes overlap >= 60% against parsed .kicad_pcb before attaching schematic features.
"""

from __future__ import annotations

import math
import posixpath
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .kicad_parser import parse_sexpr_fast
from .schema import BoardIR

PASSIVE_AND_IC_CATS = {"IC", "R", "C", "L", "FB", "XTAL", "TVS"}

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


@dataclass
class SchPlacement:
    ref: str
    sheet_id: str
    x_mm: float
    y_mm: float
    sheet_diag_mm: float
    pin_coords: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    pin_wire_comp: Dict[str, int] = field(default_factory=dict)


@dataclass
class SchematicData:
    placements: Dict[str, List[SchPlacement]]
    sheet_count: int
    symbol_count: int


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_paper_diag(item: List[Any]) -> Optional[float]:
    if len(item) < 2:
        return None
    kind = str(item[1]).strip().lower()
    if kind == "user" and len(item) >= 4:
        w = _to_float(item[2], 0.0)
        h = _to_float(item[3], 0.0)
        if w > 10.0 and h > 10.0:
            return math.hypot(w, h)
    dims = PAPER_DIMS_MM.get(kind)
    if dims is not None:
        return math.hypot(dims[0], dims[1])
    return None


def _extract_sheetfile_and_uuid(sheet_node: List[Any]) -> Tuple[Optional[str], Optional[str]]:
    sheetfile: Optional[str] = None
    uuid_val: Optional[str] = None
    for sub in sheet_node[1:]:
        if not isinstance(sub, list) or not sub:
            continue
        if sub[0] == "uuid" and len(sub) >= 2:
            uuid_val = str(sub[1]).strip()
        elif sub[0] == "property" and len(sub) >= 3:
            pname = str(sub[1]).strip().lower()
            if pname in ("sheetfile", "sheet file"):
                sheetfile = str(sub[2]).strip()
    return sheetfile, uuid_val


def find_referenced_sheetfiles(text: str) -> List[str]:
    """Quickly extract all hierarchical child Sheetfile paths from a .kicad_sch file."""
    if "(kicad_sch" not in text[:1024]:
        return []
    tree = parse_sexpr_fast(text)
    if not isinstance(tree, list) or not tree or tree[0] != "kicad_sch":
        return []
    out: List[str] = []
    for item in tree[1:]:
        if isinstance(item, list) and item and item[0] == "sheet":
            sf, _ = _extract_sheetfile_and_uuid(item)
            if sf and sf not in out:
                out.append(sf)
    return out


def _parse_lib_symbols(tree: List[Any]) -> Dict[str, List[Tuple[int, int, str, float, float]]]:
    """Parse (lib_symbols ...) -> {lib_id: [(unit, style, pin_num, px, py), ...]}."""
    raw_pins: Dict[str, List[Tuple[int, int, str, float, float]]] = {}
    extends_map: Dict[str, str] = {}

    def _collect_pins(nodes: List[Any], unit: int, style: int, out: List[Tuple[int, int, str, float, float]]) -> None:
        for item in nodes:
            if not isinstance(item, list) or not item:
                continue
            if item[0] == "pin":
                px, py = 0.0, 0.0
                has_at = False
                pnum = ""
                for sub in item[1:]:
                    if not isinstance(sub, list) or not sub:
                        continue
                    if sub[0] == "at" and len(sub) >= 3:
                        px = _to_float(sub[1])
                        py = _to_float(sub[2])
                        has_at = True
                    elif sub[0] == "number" and len(sub) >= 2:
                        pnum = str(sub[1]).strip()
                if has_at and pnum:
                    out.append((unit, style, pnum, px, py))

    for top in tree[1:]:
        if not isinstance(top, list) or not top or top[0] != "lib_symbols":
            continue
        for sym in top[1:]:
            if not isinstance(sym, list) or len(sym) < 2 or sym[0] != "symbol":
                continue
            lid = str(sym[1]).strip()
            plist: List[Tuple[int, int, str, float, float]] = []
            _collect_pins(sym[2:], 0, 0, plist)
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
                    _collect_pins(sub[2:], u, st, plist)
            raw_pins[lid] = plist

    # Resolve (extends "Base") inheritance if any
    if extends_map:
        for lid, base_name in extends_map.items():
            base_pins = raw_pins.get(base_name)
            if not base_pins and ":" in lid:
                pref = lid.split(":", 1)[0]
                base_pins = raw_pins.get(f"{pref}:{base_name}")
            if base_pins:
                raw_pins[lid] = list(base_pins) + raw_pins.get(lid, [])

    return raw_pins


def _transform_pin_to_sheet(
    px: float,
    py: float,
    sx: float,
    sy: float,
    rot_deg: float,
    mirror: Optional[str],
) -> Tuple[float, float]:
    """Exact KiCad 6/7/8/9 lib-symbol (Y-up) -> schematic sheet (Y-down) pin transform."""
    a = math.radians(rot_deg)
    ca = math.cos(a)
    sa = math.sin(a)
    xr = px * ca - py * sa
    yr = px * sa + py * ca
    if mirror == "y":
        xr = -xr
    elif mirror == "x":
        yr = -yr
    return round(sx + xr, 3), round(sy - yr, 3)


def _extract_symbol_placement(
    sym_node: List[Any],
    hier_path: str,
    lib_pins_map: Optional[Dict[str, List[Tuple[int, int, str, float, float]]]] = None,
) -> Optional[Tuple[str, float, float, Dict[str, Tuple[float, float]]]]:
    lib_id = ""
    lib_name = ""
    sx, sy, srot = 0.0, 0.0, 0.0
    mirror: Optional[str] = None
    unit = 1
    convert = 1
    has_at = False
    dnp = False
    on_board = True
    prop_ref = ""
    value = ""
    inst_refs: List[Tuple[str, str, Optional[int]]] = []  # (path, ref, unit)

    for sub in sym_node[1:]:
        if not isinstance(sub, list) or not sub:
            continue
        tag = sub[0]
        if tag == "lib_id" and len(sub) >= 2:
            lib_id = str(sub[1]).strip()
        elif tag == "lib_name" and len(sub) >= 2:
            lib_name = str(sub[1]).strip()
        elif tag == "at" and len(sub) >= 3:
            sx = _to_float(sub[1])
            sy = _to_float(sub[2])
            srot = _to_float(sub[3], 0.0) if len(sub) >= 4 else 0.0
            has_at = True
        elif tag == "mirror" and len(sub) >= 2:
            mirror = str(sub[1]).strip().lower()
        elif tag == "unit" and len(sub) >= 2:
            unit = int(_to_float(sub[1], 1.0))
        elif tag == "convert" and len(sub) >= 2:
            convert = int(_to_float(sub[1], 1.0))
        elif tag == "dnp" and len(sub) >= 2:
            if str(sub[1]).lower() in ("yes", "true", "1"):
                dnp = True
        elif tag == "on_board" and len(sub) >= 2:
            if str(sub[1]).lower() in ("no", "false", "0"):
                on_board = False
        elif tag == "property" and len(sub) >= 3:
            pname = str(sub[1]).strip().lower()
            pval = str(sub[2]).strip()
            if pname == "reference":
                prop_ref = pval
            elif pname == "value":
                value = pval
            elif pname == "dnp" and pval.lower() in ("yes", "true", "1", "dnp"):
                dnp = True
        elif tag == "instances":
            # (instances (project "proj" (path "/uuid1/uuid2" (reference "U1") (unit 1))))
            for proj in sub[1:]:
                if not isinstance(proj, list) or not proj or proj[0] != "project":
                    continue
                for pnode in proj[2:]:
                    if not isinstance(pnode, list) or len(pnode) < 2 or pnode[0] != "path":
                        continue
                    ipath = str(pnode[1]).strip()
                    iref = ""
                    iunit: Optional[int] = None
                    for psub in pnode[2:]:
                        if isinstance(psub, list) and len(psub) >= 2:
                            if psub[0] == "reference":
                                iref = str(psub[1]).strip()
                            elif psub[0] == "unit":
                                iunit = int(_to_float(psub[1], 1.0))
                    if iref:
                        inst_refs.append((ipath, iref, iunit))

    if not has_at or dnp or not on_board:
        return None
    if lib_id.lower().startswith("power:"):
        return None

    # Resolve reference matching current hierarchical path if available
    ref = prop_ref
    eff_unit = unit
    if inst_refs:
        exact = [(r, u) for p, r, u in inst_refs if p == hier_path]
        if exact:
            ref = exact[0][0]
            if exact[0][1] is not None:
                eff_unit = exact[0][1]
        elif len(inst_refs) == 1:
            ref = inst_refs[0][1]
            if inst_refs[0][2] is not None:
                eff_unit = inst_refs[0][2]
        elif hier_path:
            # Suffix match on sheet uuid
            tail = hier_path.rsplit("/", 1)[-1]
            suf = [(r, u) for p, r, u in inst_refs if tail and p.endswith(tail)]
            if suf:
                ref = suf[0][0]
                if suf[0][1] is not None:
                    eff_unit = suf[0][1]

    ref = ref.strip()
    if not ref or ref.startswith("#") or ref.endswith("?"):
        return None
    vlow = value.lower()
    if vlow in ("dnp", "dni", "no_populate", "not populated") or vlow.startswith(("dnp_", "dni_")):
        return None

    pin_coords: Dict[str, Tuple[float, float]] = {}
    if lib_pins_map:
        lpins = lib_pins_map.get(lib_name) if lib_name else None
        if lpins is None:
            lpins = lib_pins_map.get(lib_id)
        if lpins:
            for pu, pst, pnum, px, py in lpins:
                if pu not in (0, eff_unit):
                    continue
                if pst not in (0, convert):
                    continue
                pin_coords[pnum] = _transform_pin_to_sheet(px, py, sx, sy, srot, mirror)

    return ref, sx, sy, pin_coords


def _build_sheet_wire_components(
    tree: List[Any],
    local_syms: List[Tuple[str, float, float, Dict[str, Tuple[float, float]]]],
) -> Dict[Tuple[int, int], int]:
    """Compute direct-copper wire connected component IDs on a single sheet (ignoring power:* symbols).

    Points are quantized to 0.05 mm integer grid units (int(round(v * 20))).
    Also connects direct pin-to-pin touches and T-junctions on axis-aligned wires.
    """
    segs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    juncs: List[Tuple[int, int]] = []
    h_segs: Dict[int, List[Tuple[int, int, Tuple[int, int]]]] = defaultdict(list)  # y -> [(x_min, x_max, rep_pt)]
    v_segs: Dict[int, List[Tuple[int, int, Tuple[int, int]]]] = defaultdict(list)  # x -> [(y_min, y_max, rep_pt)]

    def _q(x: float, y: float) -> Tuple[int, int]:
        return (int(round(x * 20.0)), int(round(y * 20.0)))

    for item in tree[1:]:
        if not isinstance(item, list) or not item:
            continue
        tag = item[0]
        if tag == "wire":
            for sub in item[1:]:
                if isinstance(sub, list) and sub and sub[0] == "pts":
                    pts = [
                        _q(_to_float(p[1]), _to_float(p[2]))
                        for p in sub[1:]
                        if isinstance(p, list) and len(p) >= 3 and p[0] == "xy"
                    ]
                    for a, b in zip(pts, pts[1:]):
                        if a == b:
                            continue
                        segs.append((a, b))
                        if a[1] == b[1]:
                            h_segs[a[1]].append((min(a[0], b[0]), max(a[0], b[0]), a))
                        elif a[0] == b[0]:
                            v_segs[a[0]].append((min(a[1], b[1]), max(a[1], b[1]), a))
        elif tag == "junction":
            for sub in item[1:]:
                if isinstance(sub, list) and len(sub) >= 3 and sub[0] == "at":
                    juncs.append(_q(_to_float(sub[1]), _to_float(sub[2])))

    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}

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

    for a, b in segs:
        if a not in parent:
            parent[a] = a
        if b not in parent:
            parent[b] = b
        _union(a, b)

    # Connect junctions (and pins sitting on T-junctions) to passing horizontal/vertical wires
    for jx, jy in juncs:
        jpt = (jx, jy)
        if jpt not in parent:
            parent[jpt] = jpt
        for dy in (-1, 0, 1):
            for xlo, xhi, rep in h_segs.get(jy + dy, ()):
                if xlo - 1 <= jx <= xhi + 1:
                    _union(jpt, rep)
        for dx in (-1, 0, 1):
            for ylo, yhi, rep in v_segs.get(jx + dx, ()):
                if ylo - 1 <= jy <= yhi + 1:
                    _union(jpt, rep)

    # Register pin points (enables direct pin-to-pin touch even with zero wire segment!)
    pin_pts: Set[Tuple[int, int]] = set()
    for _, _, _, pcoords in local_syms:
        for px, py in pcoords.values():
            qp = _q(px, py)
            pin_pts.add(qp)
            if qp not in parent:
                parent[qp] = qp

    # Assign compact integer component IDs
    root_to_id: Dict[Tuple[int, int], int] = {}
    pt_to_cid: Dict[Tuple[int, int], int] = {}
    for qp in pin_pts:
        r = _find(qp)
        cid = root_to_id.get(r)
        if cid is None:
            cid = len(root_to_id) + 1
            root_to_id[r] = cid
        pt_to_cid[qp] = cid
    return pt_to_cid


def parse_kicad_sch_tree(
    root_path: str,
    text_loader: Callable[[str], Optional[str]],
    max_sheets: int = 48,
) -> SchematicData:
    """Parse root .kicad_sch and recursively load child hierarchical sheets."""
    placements: Dict[str, List[SchPlacement]] = defaultdict(list)
    visited_sheet_states: Set[Tuple[str, str]] = set()
    sheet_count = 0
    symbol_count = 0

    def _visit(rel_path: str, hier_prefix: str) -> None:
        nonlocal sheet_count, symbol_count
        if sheet_count >= max_sheets:
            return
        norm_rel = posixpath.normpath(rel_path.replace("\\", "/"))
        if (norm_rel, hier_prefix) in visited_sheet_states:
            return
        visited_sheet_states.add((norm_rel, hier_prefix))

        text = text_loader(norm_rel)
        if not text or "(kicad_sch" not in text[:1024]:
            return
        tree = parse_sexpr_fast(text)
        if not isinstance(tree, list) or not tree or tree[0] != "kicad_sch":
            return

        sheet_count += 1
        root_uuid = ""
        paper_diag: Optional[float] = None
        lib_pins_map = _parse_lib_symbols(tree)
        local_syms: List[Tuple[str, float, float, Dict[str, Tuple[float, float]]]] = []
        child_sheets: List[Tuple[str, Optional[str]]] = []

        for item in tree[1:]:
            if not isinstance(item, list) or not item:
                continue
            tag = item[0]
            if tag == "uuid" and len(item) >= 2:
                root_uuid = str(item[1]).strip()
            elif tag == "paper":
                paper_diag = _parse_paper_diag(item)

        # Effective hierarchical path for root sheet vs child sheet
        cur_hier = hier_prefix if hier_prefix else (f"/{root_uuid}" if root_uuid else "")
        sheet_id = f"{norm_rel}|{cur_hier}" if hier_prefix else norm_rel

        for item in tree[1:]:
            if not isinstance(item, list) or not item:
                continue
            tag = item[0]
            if tag == "symbol":
                parsed = _extract_symbol_placement(item, cur_hier, lib_pins_map)
                if parsed is not None:
                    local_syms.append(parsed)
            elif tag == "sheet":
                sf, suuid = _extract_sheetfile_and_uuid(item)
                if sf:
                    child_sheets.append((sf, suuid))

        if local_syms:
            if paper_diag is None:
                xs = [s[1] for s in local_syms]
                ys = [s[2] for s in local_syms]
                paper_diag = max(250.0, math.hypot(max(xs) - min(xs), max(ys) - min(ys)))
            pt_to_cid = _build_sheet_wire_components(tree, local_syms)
            for ref, sx, sy, pcoords in local_syms:
                symbol_count += 1
                pwc: Dict[str, int] = {}
                for pnum, (px, py) in pcoords.items():
                    cid = pt_to_cid.get((int(round(px * 20.0)), int(round(py * 20.0))))
                    if cid is not None:
                        pwc[pnum] = cid
                pl = SchPlacement(
                    ref=ref,
                    sheet_id=sheet_id,
                    x_mm=sx,
                    y_mm=sy,
                    sheet_diag_mm=paper_diag,
                    pin_coords=pcoords,
                    pin_wire_comp=pwc,
                )
                placements[ref].append(pl)
                up = ref.upper()
                if up != ref:
                    placements[up].append(pl)

        parent_dir = posixpath.dirname(norm_rel)
        for sf, suuid in child_sheets:
            sf_norm = sf.replace("\\", "/")
            child_rel = posixpath.normpath(posixpath.join(parent_dir, sf_norm)) if parent_dir else posixpath.normpath(sf_norm)
            child_hier = f"{cur_hier}/{suuid}" if suuid else cur_hier
            _visit(child_rel, child_hier)

    _visit(root_path, "")
    return SchematicData(
        placements=dict(placements),
        sheet_count=sheet_count,
        symbol_count=symbol_count,
    )


def parse_kicad_sch_file(path: str | Path) -> SchematicData:
    """Convenience loader for a local .kicad_sch file and its hierarchical subsheets."""
    root_p = Path(path).resolve()
    base_dir = root_p.parent

    def _loader(rel: str) -> Optional[str]:
        cand = (base_dir / rel).resolve()
        try:
            cand.relative_to(base_dir.parent.parent if base_dir.parent.parent.exists() else base_dir)
        except ValueError:
            pass
        if not cand.exists() or not cand.is_file():
            return None
        if cand.stat().st_size > 4_500_000:
            return None
        return cand.read_text(encoding="utf-8", errors="replace")

    return parse_kicad_sch_tree(root_p.name, _loader)


def match_schematic_to_board(
    board: BoardIR,
    sch: SchematicData,
    min_match_ratio: float = 0.60,
) -> Tuple[bool, float, Dict[str, List[SchPlacement]]]:
    """Validate RefDes overlap >= 60% between BoardIR ICs/passives and parsed schematic."""
    target_refs: List[str] = []
    matched: Dict[str, List[SchPlacement]] = {}
    for comp in board.components:
        if comp.dnp or comp.category not in PASSIVE_AND_IC_CATS:
            continue
        ref = comp.ref.strip()
        if not ref:
            continue
        target_refs.append(ref)
        pls = sch.placements.get(ref) or sch.placements.get(ref.upper())
        if pls:
            matched[ref] = pls

    if not target_refs:
        return False, 0.0, {}
    ratio = len(matched) / len(target_refs)
    return ratio >= min_match_ratio, round(ratio, 4), matched
