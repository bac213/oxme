"""Independent Primitive-Readback Union-Find MATCH Certifier (sch_match_verifier.py).

Strictly separates `expected` (approved electrical intent E*) from `observed`
(reconstructed purely from drawn geometric primitives S: pin anchors, wire segments,
junction dots, scoped labels, power symbols, and no-connect markers).

NEVER trusts copied `sheet.nets`, `pin.net_name`, `pin.wire_cluster_id`,
`label.wire_cluster_id`, or `power_symbol.wire_cluster_id` on the observed side.

Certification condition (paper4 §4.1, paper9 §4.3):
    MATCH <=> complete AND (P* == P') AND (Pi* == Pi') AND (A* == A')
              AND (Q* == Q') AND (B* == B') AND geom_clean

Where:
  - P : full set of physical terminals (comp_key, pin_number), including isolated pins
  - Pi: full equivalence partition of P via geometric Union-Find
        (un-dotted X crossings remain independent channels; dotted X / valid T split & merge)
  - A : explicit net names & scopes (local per sheet, global, hierarchical per path, power)
        anonymous Net-(...) / unconnected-... / empty names never merged or compared
  - Q : no-connect (NC) / open / hidden states (NC touching any wire/label/power/pin -> conflict)
  - B : component inventory & pin mapping (ref, value, lib_id, unit, sorted pin numbers)
"""

from __future__ import annotations

import bisect
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from .sch_parser import (
    SchCompInst,
    SchLabelInst,
    SchPowerInst,
    SchSheetData,
)
from .sch_schema import clean_net_name, is_explicit_net_name

# Lossless integer coordinate scale: 1 unit = 1 micrometer (0.001 mm)
COORD_SCALE: int = 1000
MAX_INTERSECTION_EVENTS: int = 1_000_000

Pt = Tuple[int, int]
PinKey = Tuple[str, str]  # (stable_comp_key, pin_number)
ScopedName = Tuple[str, str]  # (scope_tag, clean_net_name)


def q_um(x_mm: float, y_mm: float) -> Pt:
    """Quantize mm coordinates to lossless integer micrometers."""
    return (int(round(x_mm * COORD_SCALE)), int(round(y_mm * COORD_SCALE)))


def stable_comp_key(comp: SchCompInst, sheet_path: str = "/") -> str:
    """Stable physical component instance key independent of list ordering."""
    if comp.instance_id:
        return f"{sheet_path}::{comp.instance_id}"
    return f"{sheet_path}::{comp.ref}#u{comp.unit}#{comp.idx}"


def _label_scope_name(lb: SchLabelInst, sheet_path: str) -> Optional[ScopedName]:
    nm = clean_net_name(lb.text)
    if not nm or not is_explicit_net_name(nm):
        return None
    if lb.kind == "global_label":
        return ("global", nm)
    if lb.kind == "hierarchical_label":
        return (f"hier:{sheet_path}", nm)
    return (f"local:{sheet_path}", nm)


def _power_scope_name(pw: SchPowerInst) -> Optional[ScopedName]:
    if pw.is_pwr_flag:
        return None
    nm = clean_net_name(pw.value)
    if not nm or not is_explicit_net_name(nm):
        return None
    return ("global_power", nm)


class _UnionFind:
    """Path-compressed Union-Find over hashable node IDs."""

    def __init__(self) -> None:
        self.parent: Dict[Any, Any] = {}

    def add(self, x: Any) -> None:
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x: Any) -> Any:
        if x not in self.parent:
            self.parent[x] = x
            return x
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        cur = x
        while self.parent[cur] != root:
            nxt = self.parent[cur]
            self.parent[cur] = root
            cur = nxt
        return root

    def union(self, a: Any, b: Any) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


@dataclass(frozen=True)
class CanonicalNetlistModel:
    """Canonical electrical model (P, Pi, A, Q, B) for exact equality & hashing."""

    terminals: Tuple[PinKey, ...]  # sorted P
    partition: Tuple[Tuple[PinKey, ...], ...]  # sorted Pi (each group sorted)
    explicit_names: Tuple[Tuple[Tuple[PinKey, ...], Tuple[ScopedName, ...]], ...]  # A per group
    nc_pins: Tuple[PinKey, ...]  # sorted pins with NC flag (Q)
    bom: Tuple[Tuple[str, str, str, str, int, Tuple[str, ...]], ...]  # B
    canonical_hash: str


@dataclass
class ObservedReconstruction:
    """Result of independent primitive-only netlist reconstruction."""

    model: CanonicalNetlistModel
    complete: bool
    event_count: int
    wrong_t_violations: List[Dict[str, Any]] = field(default_factory=list)
    missing_junction_3way: List[Dict[str, Any]] = field(default_factory=list)
    ambiguous_label_crossings: List[Dict[str, Any]] = field(default_factory=list)
    pin_on_wire_interior_no_junc: List[Dict[str, Any]] = field(default_factory=list)
    explicit_name_conflicts: List[Dict[str, Any]] = field(default_factory=list)
    nc_conflicts: List[Dict[str, Any]] = field(default_factory=list)
    dangling_ncs: List[Dict[str, Any]] = field(default_factory=list)
    dangling_wire_clusters: int = 0
    orphan_labels: List[Dict[str, Any]] = field(default_factory=list)
    duplicate_components: List[str] = field(default_factory=list)
    non_orthogonal_wires: int = 0


@dataclass
class MatchCertificate:
    """Structured MATCH certification result."""

    status: str  # "MATCH", "PARTIAL", "ERROR", "UNKNOWN"
    is_match: bool
    expected_hash: str
    actual_hash: str
    checks: Dict[str, bool]
    diff: Dict[str, Any]
    diagnostics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "is_match": self.is_match,
            "expected_hash": self.expected_hash,
            "actual_hash": self.actual_hash,
            "checks": dict(self.checks),
            "diff": self.diff,
            "diagnostics": self.diagnostics,
        }


def _normalize_sheets_input(
    sheets: Union[SchSheetData, Dict[str, SchSheetData]],
) -> Dict[str, SchSheetData]:
    if isinstance(sheets, dict):
        return dict(sorted(sheets.items(), key=lambda kv: kv[0]))
    return {"/": sheets}


def _build_canonical_model(
    all_pins: Set[PinKey],
    pin_groups: Dict[Any, List[PinKey]],
    group_names: Dict[Any, Set[ScopedName]],
    nc_pins: Set[PinKey],
    bom_entries: List[Tuple[str, str, str, str, int, Tuple[str, ...]]],
) -> CanonicalNetlistModel:
    sorted_pins = tuple(sorted(all_pins))
    canon_groups: List[Tuple[PinKey, ...]] = []
    name_map: Dict[Tuple[PinKey, ...], Tuple[ScopedName, ...]] = {}

    assigned: Set[PinKey] = set()
    for root, pks in pin_groups.items():
        grp = tuple(sorted(set(pks)))
        if not grp:
            continue
        assigned.update(grp)
        canon_groups.append(grp)
        nms = tuple(sorted(group_names.get(root, set())))
        if nms:
            name_map[grp] = nms

    # Ensure every isolated pin is its own singleton equivalence class
    for pk in sorted_pins:
        if pk not in assigned:
            canon_groups.append((pk,))

    canon_groups.sort()
    canon_partition = tuple(canon_groups)
    canon_names = tuple((g, name_map[g]) for g in canon_partition if g in name_map)
    canon_nc = tuple(sorted(nc_pins))
    canon_bom = tuple(sorted(bom_entries))

    payload = json.dumps(
        {
            "P": sorted_pins,
            "Pi": canon_partition,
            "A": canon_names,
            "Q": canon_nc,
            "B": canon_bom,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()

    return CanonicalNetlistModel(
        terminals=sorted_pins,
        partition=canon_partition,
        explicit_names=canon_names,
        nc_pins=canon_nc,
        bom=canon_bom,
        canonical_hash=digest,
    )


# ---------------------------------------------------------------------------
# EXPECTED SIDE: Build E* from approved schematic netlist / intent
# ---------------------------------------------------------------------------


def extract_expected_netlist(
    sheets: Union[SchSheetData, Dict[str, SchSheetData]],
    hier_bindings: Optional[Sequence[Tuple[Tuple[str, str], Tuple[str, str]]]] = None,
    include_implicit_single_pin_labels: bool = True,
) -> CanonicalNetlistModel:
    """Build expected electrical contract (P*, Pi*, A*, Q*, B*) from approved E*.

    Uses `sheet.nets`, component pin lists, scoped labels/power symbols on the
    source sheet, and no_connect markers on source pins.
    """
    sheet_map = _normalize_sheets_input(sheets)
    uf = _UnionFind()
    all_pins: Set[PinKey] = set()
    bom_entries: List[Tuple[str, str, str, str, int, Tuple[str, ...]]] = []
    nc_pins: Set[PinKey] = set()
    # Track explicit names per UF element
    elem_names: Dict[Any, Set[ScopedName]] = defaultdict(set)
    # Cross-sheet global / power / hier merging
    scoped_key_to_elems: Dict[ScopedName, List[Any]] = defaultdict(list)

    for spath, sh in sheet_map.items():
        comp_key_by_idx: Dict[int, str] = {}
        pin_by_pt: Dict[Pt, List[PinKey]] = defaultdict(list)
        pin_key_by_idx_num: Dict[Tuple[int, str], PinKey] = {}
        cluster_to_pins: Dict[int, List[PinKey]] = defaultdict(list)

        for comp in sh.components:
            ck = stable_comp_key(comp, spath)
            comp_key_by_idx[comp.idx] = ck
            pnums = tuple(sorted(p.number for p in comp.pins))
            bom_entries.append((ck, comp.ref, comp.value, comp.lib_id, comp.unit, pnums))
            for sp in comp.pins:
                pk: PinKey = (ck, sp.number)
                all_pins.add(pk)
                uf.add(pk)
                pin_key_by_idx_num[(comp.idx, sp.number)] = pk
                pin_by_pt[q_um(sp.x_mm, sp.y_mm)].append(pk)
                if sp.wire_cluster_id:
                    cluster_to_pins[sp.wire_cluster_id].append(pk)

        # NC markers on pins in E*
        nc_pt_set = {q_um(nx, ny) for nx, ny in sh.no_connects}
        for comp in sh.components:
            ck = comp_key_by_idx[comp.idx]
            for sp in comp.pins:
                pk = (ck, sp.number)
                pt = q_um(sp.x_mm, sp.y_mm)
                if pt in nc_pt_set:
                    nc_pins.add(pk)
                else:
                    # Allow 0.05 mm match on legacy KiCad source files
                    for nx, ny in nc_pt_set:
                        if abs(nx - pt[0]) <= 50 and abs(ny - pt[1]) <= 50:
                            nc_pins.add(pk)
                            break

        # Build net-level connectivity from approved E*.nets
        net_name_to_rep: Dict[str, PinKey] = {}
        net_cid_to_rep: Dict[int, PinKey] = {}
        for net in sh.nets:
            net_pks: List[PinKey] = []
            for ci, pnum in net.pin_refs:
                pk = pin_key_by_idx_num.get((ci, pnum))
                if pk is not None:
                    net_pks.append(pk)
            if not net_pks:
                continue
            first_pk = net_pks[0]
            for other_pk in net_pks[1:]:
                uf.union(first_pk, other_pk)
            net_name_to_rep[clean_net_name(net.name)] = first_pk
            for cid in net.wire_cluster_ids:
                net_cid_to_rep[cid] = first_pk

        # Attach explicit label scopes from source sheet labels onto their pins/nets
        same_sheet_by_name: Dict[str, List[Any]] = defaultdict(list)
        for lb in sh.labels:
            sn = _label_scope_name(lb, spath)
            if sn is None:
                continue
            rep: Optional[PinKey] = None
            if lb.wire_cluster_id and cluster_to_pins.get(lb.wire_cluster_id):
                rep = cluster_to_pins[lb.wire_cluster_id][0]
            elif lb.wire_cluster_id and lb.wire_cluster_id in net_cid_to_rep:
                rep = net_cid_to_rep[lb.wire_cluster_id]
            else:
                pt = q_um(lb.x_mm, lb.y_mm)
                if pin_by_pt.get(pt):
                    rep = pin_by_pt[pt][0]
                elif sn[1] in net_name_to_rep:
                    rep = net_name_to_rep[sn[1]]
            if rep is not None and (include_implicit_single_pin_labels or True):
                elem_names[rep].add(sn)
                same_sheet_by_name[sn[1]].append(rep)
                if sn[0] in ("global", "global_power") or sn[0].startswith("hier:"):
                    scoped_key_to_elems[sn].append(rep)

        # Attach power symbol scopes from source sheet power symbols
        for pw in sh.power_symbols:
            sn = _power_scope_name(pw)
            if sn is None:
                continue
            rep = None
            if pw.wire_cluster_id and cluster_to_pins.get(pw.wire_cluster_id):
                rep = cluster_to_pins[pw.wire_cluster_id][0]
            elif pw.wire_cluster_id and pw.wire_cluster_id in net_cid_to_rep:
                rep = net_cid_to_rep[pw.wire_cluster_id]
            else:
                pt = q_um(pw.x_mm, pw.y_mm)
                if pin_by_pt.get(pt):
                    rep = pin_by_pt[pt][0]
                elif sn[1] in net_name_to_rep:
                    rep = net_name_to_rep[sn[1]]
            if rep is not None:
                elem_names[rep].add(sn)
                same_sheet_by_name[sn[1]].append(rep)
                scoped_key_to_elems[sn].append(rep)

        # Within the same sheet, labels/power symbols sharing the same clean name connect
        for nm, elems in same_sheet_by_name.items():
            if len(elems) >= 2:
                head = elems[0]
                for other in elems[1:]:
                    uf.union(head, other)

    # Merge elements sharing global / global_power scope across sheets
    for sn, elems in scoped_key_to_elems.items():
        if sn[0] in ("global", "global_power") and len(elems) >= 2:
            head = elems[0]
            for other in elems[1:]:
                uf.union(head, other)

    # Optional explicit hierarchical port bindings across sheets
    if hier_bindings:
        for (p_sheet, p_name), (c_sheet, c_name) in hier_bindings:
            sn_p = (f"hier:{p_sheet}", clean_net_name(p_name))
            sn_c = (f"hier:{c_sheet}", clean_net_name(c_name))
            ep = scoped_key_to_elems.get(sn_p, [])
            ec = scoped_key_to_elems.get(sn_c, [])
            if ep and ec:
                uf.union(ep[0], ec[0])

    pin_groups: Dict[Any, List[PinKey]] = defaultdict(list)
    for pk in all_pins:
        pin_groups[uf.find(pk)].append(pk)

    group_names: Dict[Any, Set[ScopedName]] = defaultdict(set)
    for elem, nms in elem_names.items():
        group_names[uf.find(elem)].update(nms)

    return _build_canonical_model(all_pins, pin_groups, group_names, nc_pins, bom_entries)


# ---------------------------------------------------------------------------
# OBSERVED SIDE: Reconstruct S strictly from drawn geometric primitives!
# ---------------------------------------------------------------------------


def reconstruct_observed_from_primitives(
    sheets: Union[SchSheetData, Dict[str, SchSheetData]],
    hier_bindings: Optional[Sequence[Tuple[Tuple[str, str], Tuple[str, str]]]] = None,
    max_events: int = MAX_INTERSECTION_EVENTS,
) -> ObservedReconstruction:
    """Independently reconstruct electrical connectivity strictly from drawn primitives.

    NEVER inspects `sheet.nets`, `pin.net_name`, or `*.wire_cluster_id`.
    Un-dotted X crossings remain strictly isolated channels via per-segment node IDs.
    """
    sheet_map = _normalize_sheets_input(sheets)
    uf = _UnionFind()

    all_pins: Set[PinKey] = set()
    nc_pins: Set[PinKey] = set()
    bom_entries: List[Tuple[str, str, str, str, int, Tuple[str, ...]]] = []
    seen_comp_keys: Set[str] = set()
    duplicate_components: List[str] = []

    wrong_t_violations: List[Dict[str, Any]] = []
    missing_junction_3way: List[Dict[str, Any]] = []
    ambiguous_label_crossings: List[Dict[str, Any]] = []
    pin_on_wire_interior_no_junc: List[Dict[str, Any]] = []
    explicit_name_conflicts: List[Dict[str, Any]] = []
    nc_conflicts: List[Dict[str, Any]] = []
    dangling_ncs: List[Dict[str, Any]] = []
    orphan_labels: List[Dict[str, Any]] = []

    scoped_nodes: Dict[ScopedName, List[Any]] = defaultdict(list)
    same_sheet_name_nodes: Dict[Tuple[str, str], List[Any]] = defaultdict(list)
    node_to_scoped_names: Dict[Any, Set[ScopedName]] = defaultdict(set)
    all_wire_nodes: List[Any] = []
    all_label_records: List[Tuple[str, int, Any, Optional[ScopedName], Pt]] = []

    total_events = 0
    non_ortho_count = 0
    complete = True

    for spath, sh in sheet_map.items():
        # 1. Collect physical pins & BOM purely from sh.components
        pin_at_pt: Dict[Pt, List[PinKey]] = defaultdict(list)
        for comp in sh.components:
            ck = stable_comp_key(comp, spath)
            if ck in seen_comp_keys:
                duplicate_components.append(ck)
            seen_comp_keys.add(ck)
            pnums = tuple(sorted(p.number for p in comp.pins))
            bom_entries.append((ck, comp.ref, comp.value, comp.lib_id, comp.unit, pnums))
            for sp in comp.pins:
                pk: PinKey = (ck, sp.number)
                all_pins.add(pk)
                pnode = ("pin", pk)
                uf.add(pnode)
                pt = q_um(sp.x_mm, sp.y_mm)
                pin_at_pt[pt].append(pk)
                pt_node = ("pt", spath, pt)
                uf.add(pt_node)
                uf.union(pnode, pt_node)

        junc_pts: Set[Pt] = {q_um(jx, jy) for jx, jy in sh.junctions}
        nc_pts_list: List[Pt] = [q_um(nx, ny) for nx, ny in sh.no_connects]
        nc_pts_set: Set[Pt] = set(nc_pts_list)

        # 2. Index orthogonal and non-orthogonal wire segments
        # Each segment s_idx has endpoints (a, b) and per-segment cut points!
        segs: List[Tuple[Pt, Pt, str]] = []  # (a, b, kind: 'H'|'V'|'D')
        h_segs_by_y: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)  # y -> [(x0, x1, s_idx)]
        v_segs_by_x: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)  # x -> [(y0, y1, s_idx)]
        endpoint_segs: Dict[Pt, List[int]] = defaultdict(list)
        seg_cut_pts: Dict[int, Set[Pt]] = defaultdict(set)

        for x1, y1, x2, y2 in sh.wire_segs:
            pa, pb = q_um(x1, y1), q_um(x2, y2)
            if pa == pb:
                continue
            s_idx = len(segs)
            if pa[1] == pb[1]:
                kind = "H"
                x0, x1_i = (pa[0], pb[0]) if pa[0] <= pb[0] else (pb[0], pa[0])
                h_segs_by_y[pa[1]].append((x0, x1_i, s_idx))
            elif pa[0] == pb[0]:
                kind = "V"
                y0, y1_i = (pa[1], pb[1]) if pa[1] <= pb[1] else (pb[1], pa[1])
                v_segs_by_x[pa[0]].append((y0, y1_i, s_idx))
            else:
                kind = "D"
                non_ortho_count += 1
            segs.append((pa, pb, kind))
            endpoint_segs[pa].append(s_idx)
            endpoint_segs[pb].append(s_idx)
            seg_cut_pts[s_idx].add(pa)
            seg_cut_pts[s_idx].add(pb)

        # Prepare sorted H-seg index for O((S+K) log S) orthogonal sweeps
        sorted_hy = sorted(h_segs_by_y.keys())
        sorted_vx = sorted(v_segs_by_x.keys())

        # Helper: find all segments whose STRICT interior contains pt
        def _segs_strictly_containing(pt: Pt) -> Tuple[List[int], List[int]]:
            px, py = pt
            hits_h = [s_i for x0, x1_i, s_i in h_segs_by_y.get(py, ()) if x0 < px < x1_i]
            hits_v = [s_i for y0, y1_i, s_i in v_segs_by_x.get(px, ()) if y0 < py < y1_i]
            return hits_h, hits_v

        # 3a. Collinear overlaps (H-H on same y, V-V on same x) -> split & union
        collinear_unions: List[Tuple[int, int, Pt]] = []
        for y, lst in h_segs_by_y.items():
            if len(lst) < 2:
                continue
            lst_sorted = sorted(lst, key=lambda t: (t[0], t[1]))
            for i in range(len(lst_sorted)):
                x0_a, x1_a, sa = lst_sorted[i]
                for j in range(i + 1, len(lst_sorted)):
                    x0_b, x1_b, sb = lst_sorted[j]
                    if x0_b >= x1_a:
                        break
                    # Genuine positive-length collinear overlap!
                    total_events += 1
                    if total_events > max_events:
                        complete = False
                        break
                    ov_lo = max(x0_a, x0_b)
                    ov_hi = min(x1_a, x1_b)
                    p_lo, p_hi = (ov_lo, y), (ov_hi, y)
                    seg_cut_pts[sa].update((p_lo, p_hi))
                    seg_cut_pts[sb].update((p_lo, p_hi))
                    collinear_unions.append((sa, sb, p_lo))
                    collinear_unions.append((sa, sb, p_hi))
                if not complete:
                    break

        for x, lst in v_segs_by_x.items():
            if len(lst) < 2 or not complete:
                continue
            lst_sorted = sorted(lst, key=lambda t: (t[0], t[1]))
            for i in range(len(lst_sorted)):
                y0_a, y1_a, sa = lst_sorted[i]
                for j in range(i + 1, len(lst_sorted)):
                    y0_b, y1_b, sb = lst_sorted[j]
                    if y0_b >= y1_a:
                        break
                    total_events += 1
                    if total_events > max_events:
                        complete = False
                        break
                    ov_lo = max(y0_a, y0_b)
                    ov_hi = min(y1_a, y1_b)
                    p_lo, p_hi = (x, ov_lo), (x, ov_hi)
                    seg_cut_pts[sa].update((p_lo, p_hi))
                    seg_cut_pts[sb].update((p_lo, p_hi))
                    collinear_unions.append((sa, sb, p_lo))
                    collinear_unions.append((sa, sb, p_hi))
                if not complete:
                    break

        # 3b. H vs V orthogonal intersections (strict interior X, T-junctions)
        dotted_x_unions: List[Tuple[int, int, Pt]] = []
        valid_t_unions: List[Tuple[int, int, Pt]] = []
        if complete:
            for vx in sorted_vx:
                for vy0, vy1, sv in v_segs_by_x[vx]:
                    lo = bisect.bisect_left(sorted_hy, vy0)
                    hi = bisect.bisect_right(sorted_hy, vy1)
                    for k in range(lo, hi):
                        hy = sorted_hy[k]
                        for hx0, hx1, sh_idx in h_segs_by_y[hy]:
                            if not (hx0 <= vx <= hx1):
                                continue
                            total_events += 1
                            if total_events > max_events:
                                complete = False
                                break
                            pt = (vx, hy)
                            v_interior = vy0 < hy < vy1
                            h_interior = hx0 < vx < hx1
                            if v_interior and h_interior:
                                # Strict X crossing: ONLY merge if explicit junction dot exists!
                                if pt in junc_pts:
                                    seg_cut_pts[sv].add(pt)
                                    seg_cut_pts[sh_idx].add(pt)
                                    dotted_x_unions.append((sv, sh_idx, pt))
                                # Else: un-dotted X -> DO NOT CUT OR UNION! Keep independent channels!
                            elif v_interior != h_interior:
                                # T-junction: one segment ends strictly inside the other!
                                if pt in junc_pts:
                                    seg_cut_pts[sv].add(pt)
                                    seg_cut_pts[sh_idx].add(pt)
                                    valid_t_unions.append((sv, sh_idx, pt))
                                else:
                                    # Un-dotted T-junction -> illegal wrong_t! Do NOT merge!
                                    wrong_t_violations.append({
                                        "sheet": spath,
                                        "pt_mm": (round(vx / COORD_SCALE, 3), round(hy / COORD_SCALE, 3)),
                                        "v_seg": sv,
                                        "h_seg": sh_idx,
                                    })
                            # Else: endpoint-to-endpoint corner -> handled in step 4 via endpoint_segs!
                        if not complete:
                            break
                    if not complete:
                        break
                if not complete:
                    break

        # 3c. Junction dots sitting on interior of a single wire (e.g. pin/label attached via junction)
        junc_interior_segs: Dict[Pt, List[int]] = defaultdict(list)
        for jpt in junc_pts:
            hh, vv = _segs_strictly_containing(jpt)
            for s_i in hh + vv:
                seg_cut_pts[s_i].add(jpt)
                junc_interior_segs[jpt].append(s_i)

        # 3d. Check pins sitting strictly inside wire segments (without endpoint or junction)
        for pt, pks in pin_at_pt.items():
            if pt in endpoint_segs or pt in junc_pts:
                continue
            hh, vv = _segs_strictly_containing(pt)
            if hh or vv:
                pin_on_wire_interior_no_junc.append({
                    "sheet": spath,
                    "pt_mm": (round(pt[0] / COORD_SCALE, 3), round(pt[1] / COORD_SCALE, 3)),
                    "pins": list(pks),
                })

        # 3e. Labels sitting on wire interiors (valid in KiCad unless at un-dotted X crossing!)
        label_seg_attachments: List[Tuple[Any, int, Pt]] = []
        for l_idx, lb in enumerate(sh.labels):
            lpt = q_um(lb.x_mm, lb.y_mm)
            lnode = ("lbl", spath, l_idx)
            uf.add(lnode)
            sn = _label_scope_name(lb, spath)
            all_label_records.append((spath, l_idx, lnode, sn, lpt))
            if sn is not None:
                scoped_nodes[sn].append(lnode)
                same_sheet_name_nodes[(spath, sn[1])].append(lnode)
                node_to_scoped_names[lnode].add(sn)

            # Attach to exact point node (handles pin+label at same pt, wire endpoint, or dotted junction)
            pt_node = ("pt", spath, lpt)
            uf.add(pt_node)
            uf.union(lnode, pt_node)

            if lpt not in endpoint_segs and lpt not in junc_pts:
                hh, vv = _segs_strictly_containing(lpt)
                if hh and vv:
                    # Label dropped directly on an un-dotted X crossing -> ambiguous!
                    ambiguous_label_crossings.append({
                        "sheet": spath,
                        "label": lb.text,
                        "pt_mm": (round(lpt[0] / COORD_SCALE, 3), round(lpt[1] / COORD_SCALE, 3)),
                    })
                elif len(hh) + len(vv) >= 1:
                    for s_i in hh + vv:
                        seg_cut_pts[s_i].add(lpt)
                        label_seg_attachments.append((lnode, s_i, lpt))

        # 3f. Power symbols (skip PWR_FLAG)
        for p_idx, pw in enumerate(sh.power_symbols):
            if pw.is_pwr_flag:
                continue
            ppt = q_um(pw.x_mm, pw.y_mm)
            pwnode = ("pwr", spath, p_idx)
            uf.add(pwnode)
            sn = _power_scope_name(pw)
            if sn is not None:
                scoped_nodes[sn].append(pwnode)
                same_sheet_name_nodes[(spath, sn[1])].append(pwnode)
                node_to_scoped_names[pwnode].add(sn)
            pt_node = ("pt", spath, ppt)
            uf.add(pt_node)
            uf.union(pwnode, pt_node)
            if ppt not in endpoint_segs and ppt not in junc_pts:
                hh, vv = _segs_strictly_containing(ppt)
                if hh or vv:
                    if hh and vv:
                        ambiguous_label_crossings.append({
                            "sheet": spath,
                            "power": pw.value,
                            "pt_mm": (round(ppt[0] / COORD_SCALE, 3), round(ppt[1] / COORD_SCALE, 3)),
                        })
                    else:
                        for s_i in hh + vv:
                            seg_cut_pts[s_i].add(ppt)
                            label_seg_attachments.append((pwnode, s_i, ppt))

        # 4. Build per-segment split chain in Union-Find
        for s_idx, (pa, pb, kind) in enumerate(segs):
            pts_on_seg = list(seg_cut_pts[s_idx])
            if kind == "H":
                pts_on_seg.sort(key=lambda p: p[0])
            elif kind == "V":
                pts_on_seg.sort(key=lambda p: p[1])
            else:
                pts_on_seg.sort()
            prev_node = None
            for pt in pts_on_seg:
                snode = ("seg", spath, s_idx, pt)
                uf.add(snode)
                if prev_node is not None:
                    uf.union(prev_node, snode)
                prev_node = snode
            all_wire_nodes.append(("seg", spath, s_idx, pts_on_seg[0]))

        # 5. Union shared endpoints & verify 3-way+ endpoints have junction dots
        for pt, s_list in endpoint_segs.items():
            pt_node = ("pt", spath, pt)
            uf.add(pt_node)
            for s_i in s_list:
                uf.union(pt_node, ("seg", spath, s_i, pt))
            if len(s_list) >= 3 and pt not in junc_pts:
                missing_junction_3way.append({
                    "sheet": spath,
                    "pt_mm": (round(pt[0] / COORD_SCALE, 3), round(pt[1] / COORD_SCALE, 3)),
                    "degree": len(s_list),
                })

        # 6. Apply collinear, dotted-X, valid-T, junction-interior, and label-interior unions
        for sa, sb, pt in collinear_unions:
            uf.union(("seg", spath, sa, pt), ("seg", spath, sb, pt))
        for sv, sh_idx, pt in dotted_x_unions:
            pt_node = ("pt", spath, pt)
            uf.add(pt_node)
            uf.union(pt_node, ("seg", spath, sv, pt))
            uf.union(pt_node, ("seg", spath, sh_idx, pt))
        for sv, sh_idx, pt in valid_t_unions:
            pt_node = ("pt", spath, pt)
            uf.add(pt_node)
            uf.union(pt_node, ("seg", spath, sv, pt))
            uf.union(pt_node, ("seg", spath, sh_idx, pt))
        for jpt, s_list in junc_interior_segs.items():
            pt_node = ("pt", spath, jpt)
            uf.add(pt_node)
            for s_i in s_list:
                uf.union(pt_node, ("seg", spath, s_i, jpt))
        for lnode, s_i, pt in label_seg_attachments:
            uf.union(lnode, ("seg", spath, s_i, pt))

        # 7. NC markers: bind to exact pin & detect any wire/label/power conflict!
        lbl_pt_set = {q_um(lb.x_mm, lb.y_mm) for lb in sh.labels}
        pwr_pt_set = {q_um(pw.x_mm, pw.y_mm) for pw in sh.power_symbols if not pw.is_pwr_flag}
        for npt in nc_pts_set:
            pks_here = pin_at_pt.get(npt, [])
            if not pks_here:
                dangling_ncs.append({
                    "sheet": spath,
                    "pt_mm": (round(npt[0] / COORD_SCALE, 3), round(npt[1] / COORD_SCALE, 3)),
                })
                continue
            for pk in pks_here:
                nc_pins.add(pk)
            hh, vv = _segs_strictly_containing(npt)
            touches_geom = (
                npt in endpoint_segs
                or npt in junc_pts
                or npt in lbl_pt_set
                or npt in pwr_pt_set
                or bool(hh)
                or bool(vv)
            )
            if touches_geom:
                nc_conflicts.append({
                    "sheet": spath,
                    "pt_mm": (round(npt[0] / COORD_SCALE, 3), round(npt[1] / COORD_SCALE, 3)),
                    "pins": list(pks_here),
                    "reason": "nc_marker_touches_conductor",
                })

    # 8. Merge within same sheet by clean name, and across sheets ONLY for global / global_power!
    #    Cross-sheet local labels and unbound hierarchical labels NEVER merge!
    for (_spath, _nm), nodes in same_sheet_name_nodes.items():
        if len(nodes) >= 2:
            head = nodes[0]
            for other in nodes[1:]:
                uf.union(head, other)

    for sn, nodes in scoped_nodes.items():
        if sn[0] in ("global", "global_power") and len(nodes) >= 2:
            head = nodes[0]
            for other in nodes[1:]:
                uf.union(head, other)

    # Optional explicit hierarchical bindings
    if hier_bindings:
        for (p_sheet, p_name), (c_sheet, c_name) in hier_bindings:
            sn_p = (f"hier:{p_sheet}", clean_net_name(p_name))
            sn_c = (f"hier:{c_sheet}", clean_net_name(c_name))
            np_list = scoped_nodes.get(sn_p, [])
            nc_list = scoped_nodes.get(sn_c, [])
            if np_list and nc_list:
                uf.union(np_list[0], nc_list[0])

    # 9. Extract final observed equivalence classes, explicit names, and conflict checks
    pin_groups: Dict[Any, List[PinKey]] = defaultdict(list)
    for pk in all_pins:
        pin_groups[uf.find(("pin", pk))].append(pk)

    group_names: Dict[Any, Set[ScopedName]] = defaultdict(set)
    for node, nms in node_to_scoped_names.items():
        group_names[uf.find(node)].update(nms)

    # Check if any NC pin ended up electrically connected to another pin or named net
    for pk in nc_pins:
        root = uf.find(("pin", pk))
        if len(pin_groups[root]) > 1 or bool(group_names.get(root)):
            nc_conflicts.append({
                "pin": pk,
                "connected_pins": sorted(pin_groups[root]),
                "names": sorted(group_names.get(root, set())),
                "reason": "nc_pin_connected_to_net",
            })

    # Check explicit net name conflicts (two distinct explicit names on same physical/logical net)
    for root, nms in group_names.items():
        distinct_clean = sorted({nm for _, nm in nms})
        if len(distinct_clean) >= 2:
            explicit_name_conflicts.append({
                "names": sorted(nms),
                "pins": sorted(pin_groups.get(root, [])),
            })

    # Hygiene: dangling wire clusters (no pins & no names) and orphan labels (no pins)
    wire_roots_seen: Set[Any] = set()
    dangling_wire_clusters = 0
    for wn in all_wire_nodes:
        r = uf.find(wn)
        if r in wire_roots_seen:
            continue
        wire_roots_seen.add(r)
        if not pin_groups.get(r) and not group_names.get(r):
            dangling_wire_clusters += 1

    for spath, l_idx, lnode, sn, lpt in all_label_records:
        r = uf.find(lnode)
        if not pin_groups.get(r):
            orphan_labels.append({
                "sheet": spath,
                "label": sn[1] if sn else "",
                "pt_mm": (round(lpt[0] / COORD_SCALE, 3), round(lpt[1] / COORD_SCALE, 3)),
            })

    model = _build_canonical_model(all_pins, pin_groups, group_names, nc_pins, bom_entries)
    return ObservedReconstruction(
        model=model,
        complete=complete and not ambiguous_label_crossings,
        event_count=total_events,
        wrong_t_violations=wrong_t_violations,
        missing_junction_3way=missing_junction_3way,
        ambiguous_label_crossings=ambiguous_label_crossings,
        pin_on_wire_interior_no_junc=pin_on_wire_interior_no_junc,
        explicit_name_conflicts=explicit_name_conflicts,
        nc_conflicts=nc_conflicts,
        dangling_ncs=dangling_ncs,
        dangling_wire_clusters=dangling_wire_clusters,
        orphan_labels=orphan_labels,
        duplicate_components=duplicate_components,
        non_orthogonal_wires=non_ortho_count,
    )


# ---------------------------------------------------------------------------
# BIJECTION & CERTIFICATION: MATCH <=> complete ^ P*=P' ^ Pi*=Pi' ^ A*=A' ^ Q*=Q' ^ B*=B'
# ---------------------------------------------------------------------------


def verify_schematic_match(
    expected_sheets: Union[SchSheetData, Dict[str, SchSheetData]],
    observed_sheets: Union[SchSheetData, Dict[str, SchSheetData]],
    hier_bindings: Optional[Sequence[Tuple[Tuple[str, str], Tuple[str, str]]]] = None,
    strict_geometry: bool = True,
    strict_explicit_names: bool = True,
    strict_nc: bool = True,
    expected_model: Optional[CanonicalNetlistModel] = None,
) -> MatchCertificate:
    """Certify observed schematic primitives against expected electrical contract E*.

    Computes O(|P|) bijection between expected and observed terminal equivalence classes
    to identify exact splits, shorts, missing/extra pins, scope/name mismatches, NC conflicts,
    BOM drift, and geometric legality violations.
    """
    exp = expected_model if expected_model is not None else extract_expected_netlist(
        expected_sheets, hier_bindings=hier_bindings
    )
    obs_rec = reconstruct_observed_from_primitives(
        observed_sheets, hier_bindings=hier_bindings
    )
    obs = obs_rec.model

    # 1. P* == P'
    exp_p = set(exp.terminals)
    obs_p = set(obs.terminals)
    missing_pins = sorted(exp_p - obs_p)
    extra_pins = sorted(obs_p - exp_p)
    p_equal = (len(missing_pins) == 0 and len(extra_pins) == 0)

    # 2. Pi* == Pi' via O(|P|) bidirectional root bijection
    exp_root_of: Dict[PinKey, int] = {}
    for gi, grp in enumerate(exp.partition):
        for pk in grp:
            exp_root_of[pk] = gi

    obs_root_of: Dict[PinKey, int] = {}
    for gi, grp in enumerate(obs.partition):
        for pk in grp:
            obs_root_of[pk] = gi

    exp_to_obs: Dict[int, Dict[int, PinKey]] = defaultdict(dict)
    obs_to_exp: Dict[int, Dict[int, PinKey]] = defaultdict(dict)
    for pk in sorted(exp_p & obs_p):
        er = exp_root_of[pk]
        orr = obs_root_of[pk]
        if orr not in exp_to_obs[er]:
            exp_to_obs[er][orr] = pk
        if er not in obs_to_exp[orr]:
            obs_to_exp[orr][er] = pk

    splits: List[Dict[str, Any]] = []
    for er, obs_map in exp_to_obs.items():
        if len(obs_map) > 1:
            splits.append({
                "expected_group_size": len(exp.partition[er]),
                "observed_fragments": len(obs_map),
                "witness_pins": [obs_map[k] for k in sorted(obs_map.keys())[:4]],
            })

    shorts: List[Dict[str, Any]] = []
    for orr, exp_map in obs_to_exp.items():
        if len(exp_map) > 1:
            shorts.append({
                "observed_group_size": len(obs.partition[orr]),
                "merged_expected_nets": len(exp_map),
                "witness_pins": [exp_map[k] for k in sorted(exp_map.keys())[:4]],
            })

    pi_equal = p_equal and (len(splits) == 0) and (len(shorts) == 0) and (exp.partition == obs.partition)

    # 3. A* == A' (explicit scoped net names + zero NEW explicit name conflicts)
    exp_a_map = dict(exp.explicit_names)
    obs_a_map = dict(obs.explicit_names)
    exp_multi_alias_sets = {
        tuple(sorted({nm for _, nm in nms}))
        for nms in exp_a_map.values()
        if len({nm for _, nm in nms}) >= 2
    }
    new_explicit_name_conflicts = [
        c for c in obs_rec.explicit_name_conflicts
        if tuple(sorted({nm for _, nm in c["names"]})) not in exp_multi_alias_sets
    ]
    name_mismatches: List[Dict[str, Any]] = []
    for grp in sorted(set(exp_a_map.keys()) | set(obs_a_map.keys())):
        en = exp_a_map.get(grp, ())
        on = obs_a_map.get(grp, ())
        if en != on:
            name_mismatches.append({
                "group_head": grp[0] if grp else None,
                "expected_names": list(en),
                "observed_names": list(on),
            })
    a_equal = (
        (exp.explicit_names == obs.explicit_names)
        and len(new_explicit_name_conflicts) == 0
    ) if strict_explicit_names else (len(new_explicit_name_conflicts) == 0)

    # 4. Q* == Q' (NC states + zero NC conflicts / dangling NC)
    exp_q = set(exp.nc_pins)
    obs_q = set(obs.nc_pins)
    missing_nc = sorted(exp_q - obs_q)
    extra_nc = sorted(obs_q - exp_q)
    q_equal = (
        len(missing_nc) == 0
        and len(extra_nc) == 0
        and len(obs_rec.nc_conflicts) == 0
        and len(obs_rec.dangling_ncs) == 0
    ) if strict_nc else (len(obs_rec.nc_conflicts) == 0)

    # 5. B* == B' (component & pin inventory + zero duplicate components)
    b_equal = (exp.bom == obs.bom) and (len(obs_rec.duplicate_components) == 0)

    # 6. Geometric cleanliness
    geom_clean = (
        len(obs_rec.wrong_t_violations) == 0
        and len(obs_rec.missing_junction_3way) == 0
        and len(obs_rec.ambiguous_label_crossings) == 0
        and len(obs_rec.pin_on_wire_interior_no_junc) == 0
        and len(new_explicit_name_conflicts) == 0
    ) if strict_geometry else (len(obs_rec.ambiguous_label_crossings) == 0)

    checks = {
        "complete": obs_rec.complete,
        "P_equal": p_equal,
        "Pi_equal": pi_equal,
        "A_equal": a_equal,
        "Q_equal": q_equal,
        "B_equal": b_equal,
        "geom_clean": geom_clean,
    }

    is_match = all(checks.values())
    if not obs_rec.complete:
        status = "UNKNOWN"
    elif is_match:
        status = "MATCH"
    elif p_equal and b_equal and (len(splits) > 0 or len(shorts) > 0 or not a_equal or not q_equal or not geom_clean):
        status = "PARTIAL" if (len(shorts) == 0 and len(obs_rec.nc_conflicts) == 0 and len(obs_rec.explicit_name_conflicts) == 0) else "ERROR"
    else:
        status = "ERROR"

    diff = {
        "missing_pins": missing_pins[:20],
        "extra_pins": extra_pins[:20],
        "splits": splits[:20],
        "shorts": shorts[:20],
        "name_mismatches": name_mismatches[:20],
        "explicit_name_conflicts": new_explicit_name_conflicts[:20],
        "missing_nc": missing_nc[:20],
        "extra_nc": extra_nc[:20],
        "nc_conflicts": obs_rec.nc_conflicts[:20],
        "dangling_ncs": obs_rec.dangling_ncs[:20],
        "bom_mismatch": not b_equal,
        "duplicate_components": obs_rec.duplicate_components[:20],
        "wrong_t_violations": obs_rec.wrong_t_violations[:20],
        "missing_junction_3way": obs_rec.missing_junction_3way[:20],
        "ambiguous_label_crossings": obs_rec.ambiguous_label_crossings[:20],
        "pin_on_wire_interior_no_junc": obs_rec.pin_on_wire_interior_no_junc[:20],
    }
    diagnostics = {
        "n_terminals": len(obs.terminals),
        "n_groups": len(obs.partition),
        "event_count": obs_rec.event_count,
        "dangling_wire_clusters": obs_rec.dangling_wire_clusters,
        "orphan_label_count": len(obs_rec.orphan_labels),
        "non_orthogonal_wires": obs_rec.non_orthogonal_wires,
    }

    return MatchCertificate(
        status=status,
        is_match=is_match,
        expected_hash=exp.canonical_hash,
        actual_hash=obs.canonical_hash,
        checks=checks,
        diff=diff,
        diagnostics=diagnostics,
    )
