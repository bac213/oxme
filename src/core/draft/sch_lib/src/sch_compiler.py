"""V3 Deterministic Weave + SchLayoutGPS Schematic Compiler & Critic Refiner.

Implements:
  - Fixed P0 spacing decoder: g = 2.54 * ceil(max(2, 8 * clip(t, 0, 1))) mm
    (t=0.25/0.5/1.0 -> 5.08/10.16/20.32 mm) with strict zero forced-commit on collision
  - 6-tier Weave deterministic fallback:
    full -> noRemoteFB -> noFB -> noDivider -> noShunt -> wideDAG
  - 6-slot SchLayoutGPS injection into Sugiyama layering + 4-pass stable Barycenter/Median
    sweep (lambda = 0.2*q, mu = 0.1*r; dummy nodes lambda=mu=0)
  - Local-tree inter-cluster net cutting with grid-step cost function J(a) + 4-pt hysteresis:
    J(a) = L + 3B + 12X + 8T + 20F + 6U + 4I - 2*clip(Delta, -3, 3)*1[cut]
  - Hard inter-net geometric legality gate (fixed exact pin coords, zero wrong-T / shorts,
    exact scoped label & NC coordinate preservation)
  - Mandatory independent primitive Union-Find MATCH certification at every stage & move!
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .sch_dataset import extract_directed_flow_dag
from .sch_match_verifier import (
    COORD_SCALE,
    CanonicalNetlistModel,
    MatchCertificate,
    extract_expected_netlist,
    q_um,
    verify_schematic_match,
)
from .sch_parser import (
    SchCompInst,
    SchLabelInst,
    SchNetInfo,
    SchPinInst,
    SchPowerInst,
    SchSheetData,
    _transform_point,
    _transform_vec,
)
from .sch_schema import SCH_GRID_MM, clean_net_name, is_explicit_net_name

WEAVE_STAGES: Tuple[str, ...] = (
    "full",
    "noRemoteFB",
    "noFB",
    "noDivider",
    "noShunt",
    "wideDAG",
)

STAGE_CONFIGS: Dict[str, Dict[str, Any]] = {
    "full":       {"remote_fb": True,  "local_fb": True,  "divider": True,  "shunt": True,  "wide_scale": 1.00, "use_gps": True},
    "noRemoteFB": {"remote_fb": False, "local_fb": True,  "divider": True,  "shunt": True,  "wide_scale": 1.05, "use_gps": True},
    "noFB":       {"remote_fb": False, "local_fb": False, "divider": True,  "shunt": True,  "wide_scale": 1.15, "use_gps": True},
    "noDivider":  {"remote_fb": False, "local_fb": False, "divider": False, "shunt": True,  "wide_scale": 1.25, "use_gps": True},
    "noShunt":    {"remote_fb": False, "local_fb": False, "divider": False, "shunt": False, "wide_scale": 1.45, "use_gps": True},
    "wideDAG":    {"remote_fb": False, "local_fb": False, "divider": False, "shunt": False, "wide_scale": 1.85, "use_gps": False},
}


def _snap(v: float, grid: float = SCH_GRID_MM) -> float:
    return round(round(v / grid) * grid, 3)


def decode_slot_spacing_mm(t: float) -> float:
    """Decode normalized slot clearance t in [0, 1] -> g = 2.54 * ceil(max(2, 8 * clip(t, 0, 1))) mm.

    Guarantees exact 3-tier mapping:
      t = 0.25 ->  5.08 mm
      t = 0.50 -> 10.16 mm
      t = 1.00 -> 20.32 mm
    """
    t_clip = max(0.0, min(1.0, float(t)))
    steps = math.ceil(max(2.0, 8.0 * t_clip))
    return round(SCH_GRID_MM * float(steps), 3)


def compute_net_cut_cost(
    length_steps: float,
    bends: int,
    crossings: int,
    added_labels: int,
    broken_local_trees: int,
    channel_occ_sq: float,
    island_jumps: int,
    delta_logit: float,
    is_cut: bool,
) -> float:
    """Grid-step net cutting objective J(a) from paper4_followup §1.3 & V3 brief.

    J(a) = L + 3B + 12X + 8T + 20F + 6U + 4I - 2 * clip(Delta, -3, 3) * 1[cut]
    """
    delta_clip = max(-3.0, min(3.0, float(delta_logit)))
    gps_bonus = (2.0 * delta_clip) if is_cut else 0.0
    return (
        float(length_steps)
        + 3.0 * float(bends)
        + 12.0 * float(crossings)
        + 8.0 * float(added_labels)
        + 20.0 * float(broken_local_trees)
        + 6.0 * float(channel_occ_sq)
        + 4.0 * float(island_jumps)
        - gps_bonus
    )


def should_cut_net(cost_direct: float, cost_cut: float, hysteresis: float = 4.0) -> bool:
    """Cut only when cutting saves strictly >= hysteresis (default 4.0) points vs direct wire."""
    return (cost_direct - cost_cut) >= float(hysteresis)


def compute_barycenter_key(
    neighbor_positions: Sequence[Tuple[float, float]],
    gps_y: Optional[float],
    anchor_pos: Optional[float],
    q: float = 0.8,
    r: float = 0.5,
    old_pos: float = 0.5,
    is_dummy: bool = False,
) -> float:
    """Sugiyama row ordering key with GPS soft bias (paper4_followup §2.2).

    key = (b + lambda * g + mu * a) / (1 + lambda + mu)
    where g = (1 - y) / 2, lambda = 0.2*q, mu = 0.1*r; dummy nodes have lambda = mu = 0.
    """
    if neighbor_positions:
        w_sum = sum(max(0.0, float(w)) for _, w in neighbor_positions)
        if w_sum > 1e-8:
            b = sum(float(p) * max(0.0, float(w)) for p, w in neighbor_positions) / w_sum
        else:
            b = float(old_pos)
    else:
        b = float(old_pos)

    if is_dummy:
        return b

    lam = (0.2 * max(0.0, min(1.0, float(q)))) if gps_y is not None else 0.0
    mu = (0.1 * max(0.0, min(1.0, float(r)))) if anchor_pos is not None else 0.0
    g = 0.5 * (1.0 - max(-1.0, min(1.0, float(gps_y)))) if gps_y is not None else b
    a = max(0.0, min(1.0, float(anchor_pos))) if anchor_pos is not None else b
    return (b + lam * g + mu * a) / (1.0 + lam + mu)


def compute_weighted_median_key(
    neighbor_positions: Sequence[Tuple[float, float]],
    gps_y: Optional[float],
    anchor_pos: Optional[float],
    q: float = 0.8,
    r: float = 0.5,
    old_pos: float = 0.5,
    is_dummy: bool = False,
) -> float:
    """True weighted median adding GPS/anchor as pseudo-votes (paper4_followup §2.2)."""
    votes: List[Tuple[float, float]] = []
    if neighbor_positions:
        w_sum = sum(max(0.0, float(w)) for _, w in neighbor_positions)
        if w_sum > 1e-8:
            for p, w in neighbor_positions:
                if w > 0.0:
                    votes.append((float(p), float(w) / w_sum))
    if not votes:
        votes.append((float(old_pos), 1.0))

    if not is_dummy:
        if gps_y is not None and q > 0.0:
            lam = 0.2 * max(0.0, min(1.0, float(q)))
            votes.append((0.5 * (1.0 - max(-1.0, min(1.0, float(gps_y)))), lam))
        if anchor_pos is not None and r > 0.0:
            mu = 0.1 * max(0.0, min(1.0, float(r)))
            votes.append((max(0.0, min(1.0, float(anchor_pos))), mu))

    votes.sort(key=lambda t: t[0])
    tot = sum(w for _, w in votes)
    half = 0.5 * tot
    acc = 0.0
    for val, w in votes:
        acc += w
        if acc >= half:
            return val
    return votes[-1][0]


@dataclass
class CompiledComp:
    idx: int
    ref: str
    value: str
    category: str
    x_mm: float
    y_mm: float
    rot_deg: float
    mirror: Optional[str]
    body_bbox: Tuple[float, float, float, float]
    full_bbox: Tuple[float, float, float, float]
    ref_text_bbox: Tuple[float, float, float, float]
    val_text_bbox: Tuple[float, float, float, float]
    pins: List[SchPinInst]
    block_id: int


@dataclass
class CompiledResult:
    sheet: SchSheetData
    metrics: Dict[str, Any]


@dataclass
class _NetMeta:
    """Immutable electrical & naming metadata extracted from source sheet E*."""
    net_id: int
    name: str
    is_power: bool
    is_gnd: bool
    is_neg_rail: bool
    pin_refs: List[Tuple[int, str]]
    comp_indices: List[int]
    explicit_labels: List[Tuple[str, str]]  # unique (kind, clean_text) from source labels
    explicit_powers: List[str]              # unique clean power symbol values from source power_symbols
    has_explicit_name: bool
    is_protected_local: bool


def _recompute_comp_geometry(
    src_comp: SchCompInst,
    x_mm: float,
    y_mm: float,
    rot_deg: float,
    mirror: Optional[str],
    block_id: int,
) -> CompiledComp:
    """Compute exact sheet-space pins, body bbox, and text bboxes at (x_mm, y_mm, rot, mirror)."""
    pins: List[SchPinInst] = []
    for sp in src_comp.pins:
        px, py = _transform_point(sp.lib_lx, sp.lib_ly, x_mm, y_mm, rot_deg, mirror)
        ox, oy = _transform_vec(sp.lib_out_dx, sp.lib_out_dy, rot_deg, mirror)
        pins.append(
            SchPinInst(
                number=sp.number,
                name=sp.name,
                elec_type=sp.elec_type,
                x_mm=px,
                y_mm=py,
                out_dx=ox,
                out_dy=oy,
                lib_lx=sp.lib_lx,
                lib_ly=sp.lib_ly,
                lib_out_dx=sp.lib_out_dx,
                lib_out_dy=sp.lib_out_dy,
                net_name=sp.net_name,
                wire_cluster_id=0,
            )
        )

    if len(pins) == 2:
        p0, p1 = pins[0], pins[1]
        cx = 0.5 * (p0.x_mm + p1.x_mm)
        cy = 0.5 * (p0.y_mm + p1.y_mm)
        dx = abs(p1.x_mm - p0.x_mm)
        dy = abs(p1.y_mm - p0.y_mm)
        thick = max(1.27, min(src_comp.body_thickness_mm, 3.81))
        if dx >= dy:
            bw = max(2.54, dx - 2.0)
            bh = thick
        else:
            bw = thick
            bh = max(2.54, dy - 2.0)
        body_bbox = (round(cx - bw * 0.5, 3), round(cy - bh * 0.5, 3), round(cx + bw * 0.5, 3), round(cy + bh * 0.5, 3))
    else:
        bw, bh = src_comp.lib_body_w_mm, src_comp.lib_body_h_mm
        if int(round(rot_deg)) % 180 == 90:
            bw, bh = bh, bw
        if pins:
            pxs = [p.x_mm for p in pins]
            pys = [p.y_mm for p in pins]
            pcx, pcy = 0.5 * (min(pxs) + max(pxs)), 0.5 * (min(pys) + max(pys))
            bw = max(bw * 0.85, max(pxs) - min(pxs) - 2.54, 2.54)
            bh = max(bh * 0.85, max(pys) - min(pys) - 2.54, 2.54)
            body_bbox = (round(pcx - bw * 0.5, 3), round(pcy - bh * 0.5, 3), round(pcx + bw * 0.5, 3), round(pcy + bh * 0.5, 3))
        else:
            body_bbox = (round(x_mm - bw * 0.5, 3), round(y_mm - bh * 0.5, 3), round(x_mm + bw * 0.5, 3), round(y_mm + bh * 0.5, 3))

    if pins:
        fx0 = min(body_bbox[0], min(p.x_mm for p in pins))
        fy0 = min(body_bbox[1], min(p.y_mm for p in pins))
        fx1 = max(body_bbox[2], max(p.x_mm for p in pins))
        fy1 = max(body_bbox[3], max(p.y_mm for p in pins))
        full_bbox = (round(fx0, 3), round(fy0, 3), round(fx1, 3), round(fy1, 3))
    else:
        full_bbox = body_bbox

    rw = max(2.54, len(src_comp.ref) * 1.0)
    vw = max(2.54, len(src_comp.value) * 0.95)
    th = 1.6
    bx0, by0, bx1, by1 = body_bbox
    if len(pins) == 2 and abs(pins[1].y_mm - pins[0].y_mm) > abs(pins[1].x_mm - pins[0].x_mm):
        ref_tb = (round(bx1 + 0.6, 3), round(0.5 * (by0 + by1) - th - 0.3, 3), round(bx1 + 0.6 + rw, 3), round(0.5 * (by0 + by1) - 0.3, 3))
        val_tb = (round(bx1 + 0.6, 3), round(0.5 * (by0 + by1) + 0.3, 3), round(bx1 + 0.6 + vw, 3), round(0.5 * (by0 + by1) + 0.3 + th, 3))
    else:
        bcx = 0.5 * (bx0 + bx1)
        ref_tb = (round(bcx - rw * 0.5, 3), round(by0 - th - 0.8, 3), round(bcx + rw * 0.5, 3), round(by0 - 0.8, 3))
        val_tb = (round(bcx - vw * 0.5, 3), round(by1 + 0.8, 3), round(bcx + vw * 0.5, 3), round(by1 + 0.8 + th, 3))

    return CompiledComp(
        idx=src_comp.idx,
        ref=src_comp.ref,
        value=src_comp.value,
        category=src_comp.category,
        x_mm=round(x_mm, 3),
        y_mm=round(y_mm, 3),
        rot_deg=rot_deg,
        mirror=mirror,
        body_bbox=body_bbox,
        full_bbox=full_bbox,
        ref_text_bbox=ref_tb,
        val_text_bbox=val_tb,
        pins=pins,
        block_id=block_id,
    )


def choose_symbol_invariant_pose(
    comp: SchCompInst,
    axis_intent: int,
    polarity_flip: int,
    suggest_mirror: bool,
    net_roles: Dict[str, Tuple[bool, bool, bool]],
    bridge_prefer_vertical: Optional[bool] = None,
) -> Tuple[float, Optional[str]]:
    """Convert symbol-agnostic Pin-Axis Intent into exact (rot_deg, mirror) for ANY EDA symbol.

    Guaranteed 100% invariant to 90-deg default symbol rotation (G5):
    handles bridge_between_pins (class 3) on both axes and breaks ties strictly in sheet space.
    """
    if len(comp.pins) != 2:
        best_rot = 0.0
        best_mir = "y" if suggest_mirror else None
        best_score = -1e9
        for rot in (0.0, 180.0):
            for mir in ((None, "y") if suggest_mirror else (None,)):
                sc = 0.0
                if mir == ("y" if suggest_mirror else None):
                    sc += 2.0
                for sp in comp.pins:
                    _, oy = _transform_vec(sp.lib_out_dx, sp.lib_out_dy, rot, mir)
                    isp, isg, isn = net_roles.get(sp.net_name, (False, False, False))
                    if isp and not isn:
                        sc += -oy
                    elif isg or isn:
                        sc += oy
                if rot == 0.0:
                    sc += 0.1
                if sc > best_score:
                    best_score = sc
                    best_rot = rot
                    best_mir = mir
        return best_rot, best_mir

    p0, p1 = comp.pins[0], comp.pins[1]
    if axis_intent == 3:
        # Bridge between pins: choose axis from anchor pin side geometry (100% G5 safe!)
        want_vertical = bool(bridge_prefer_vertical) if bridge_prefer_vertical is not None else False
    else:
        want_vertical = axis_intent in (1, 2, 4)

    r0 = net_roles.get(p0.net_name, (False, False, False))
    r1 = net_roles.get(p1.net_name, (False, False, False))
    p0_priority = (2 if (r0[0] and not r0[2]) else 0) - (2 if (r0[1] or r0[2]) else 0)
    p1_priority = (2 if (r1[0] and not r1[2]) else 0) - (2 if (r1[1] or r1[2]) else 0)
    if p0_priority > p1_priority:
        pin0_first = True
    elif p1_priority > p0_priority:
        pin0_first = False
    else:
        pin0_first = (polarity_flip == 0)

    best_rot = 0.0
    best_key: Optional[Tuple[float, float, float, float, float]] = None
    for rot in (0.0, 90.0, 180.0, 270.0):
        x0, y0 = _transform_point(p0.lib_lx, p0.lib_ly, 0.0, 0.0, rot, None)
        x1, y1 = _transform_point(p1.lib_lx, p1.lib_ly, 0.0, 0.0, rot, None)
        dx = x1 - x0
        dy = y1 - y0
        is_vert = abs(dy) > abs(dx)
        if is_vert != want_vertical:
            continue
        if want_vertical:
            ok_dir = (y0 < y1) if pin0_first else (y1 < y0)
        else:
            ok_dir = (x0 < x1) if pin0_first else (x1 < x0)
        # Sheet-space deterministic tie-breaker (NEVER depends on raw rot!)
        cand_key = (1.0 if ok_dir else 0.0, -x0, -y0, -x1, -y1)
        if best_key is None or cand_key > best_key:
            best_key = cand_key
            best_rot = rot
    return best_rot, None


def _bboxes_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float], pad: float = 1.27) -> bool:
    return (a[0] - pad < b[2]) and (a[2] + pad > b[0]) and (a[1] - pad < b[3]) and (a[3] + pad > b[1])


# ---------------------------------------------------------------------------
# Extract immutable net metadata (exact scoped labels, power symbols, NC pins)
# ---------------------------------------------------------------------------


def _extract_source_net_metadata(
    sheet: SchSheetData,
) -> Tuple[List[_NetMeta], List[Tuple[int, str]], Dict[Tuple[int, str], List[Tuple[str, str]]], Dict[Tuple[int, str], List[str]]]:
    """Extract immutable net labels/power scopes & NC pin mappings from source sheet E*.

    Ensures compiled sheets preserve A* (all explicit scoped labels/power symbols,
    including single-pin nets!) and Q* (exact NC pin positions).
    """
    comps = sheet.components
    cluster_to_pins: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
    pin_by_pt: Dict[Tuple[int, int], List[Tuple[int, str]]] = defaultdict(list)
    for c in comps:
        for sp in c.pins:
            if sp.wire_cluster_id:
                cluster_to_pins[sp.wire_cluster_id].append((c.idx, sp.number))
            pin_by_pt[q_um(sp.x_mm, sp.y_mm)].append((c.idx, sp.number))

    # Map NC coordinates -> exact (comp_idx, pin_num)
    nc_pin_refs: List[Tuple[int, str]] = []
    nc_pts = [q_um(nx, ny) for nx, ny in sheet.no_connects]
    seen_nc: Set[Tuple[int, str]] = set()
    for c in comps:
        for sp in c.pins:
            pt = q_um(sp.x_mm, sp.y_mm)
            for npt in nc_pts:
                if abs(pt[0] - npt[0]) <= 50 and abs(pt[1] - npt[1]) <= 50:
                    if (c.idx, sp.number) not in seen_nc:
                        seen_nc.add((c.idx, sp.number))
                        nc_pin_refs.append((c.idx, sp.number))
                    break

    # Map net_id -> cid set & pin_ref set
    cid_to_net_idx: Dict[int, int] = {}
    pin_to_net_idx: Dict[Tuple[int, str], int] = {}
    name_to_net_idx: Dict[str, int] = {}
    for ni, net in enumerate(sheet.nets):
        for cid in net.wire_cluster_ids:
            cid_to_net_idx[cid] = ni
        for pr in net.pin_refs:
            pin_to_net_idx[pr] = ni
        cn = clean_net_name(net.name)
        if cn:
            name_to_net_idx[cn] = ni

    net_labels: List[List[Tuple[str, str]]] = [[] for _ in sheet.nets]
    net_powers: List[List[str]] = [[] for _ in sheet.nets]
    single_pin_labels: Dict[Tuple[int, str], List[Tuple[str, str]]] = defaultdict(list)
    single_pin_powers: Dict[Tuple[int, str], List[str]] = defaultdict(list)

    for lb in sheet.labels:
        cn = clean_net_name(lb.text)
        if not cn or not is_explicit_net_name(cn):
            continue
        item = (lb.kind, cn)
        ni_hit: Optional[int] = None
        if lb.wire_cluster_id and lb.wire_cluster_id in cid_to_net_idx:
            ni_hit = cid_to_net_idx[lb.wire_cluster_id]
        else:
            pt = q_um(lb.x_mm, lb.y_mm)
            prs = pin_by_pt.get(pt, [])
            if prs and prs[0] in pin_to_net_idx:
                ni_hit = pin_to_net_idx[prs[0]]
            elif prs:
                if item not in single_pin_labels[prs[0]]:
                    single_pin_labels[prs[0]].append(item)
                continue
            elif cn in name_to_net_idx:
                ni_hit = name_to_net_idx[cn]
        if ni_hit is not None:
            if item not in net_labels[ni_hit]:
                net_labels[ni_hit].append(item)

    for pw in sheet.power_symbols:
        if pw.is_pwr_flag:
            continue
        cn = clean_net_name(pw.value)
        if not cn or not is_explicit_net_name(cn):
            continue
        ni_hit = None
        if pw.wire_cluster_id and pw.wire_cluster_id in cid_to_net_idx:
            ni_hit = cid_to_net_idx[pw.wire_cluster_id]
        else:
            pt = q_um(pw.x_mm, pw.y_mm)
            prs = pin_by_pt.get(pt, [])
            if prs and prs[0] in pin_to_net_idx:
                ni_hit = pin_to_net_idx[prs[0]]
            elif prs:
                if cn not in single_pin_powers[prs[0]]:
                    single_pin_powers[prs[0]].append(cn)
                continue
            elif cn in name_to_net_idx:
                ni_hit = name_to_net_idx[cn]
        if ni_hit is not None:
            if cn not in net_powers[ni_hit]:
                net_powers[ni_hit].append(cn)

    metas: List[_NetMeta] = []
    for ni, net in enumerate(sheet.nets):
        lbls = sorted(set(net_labels[ni]))
        pwrs = sorted(set(net_powers[ni]))
        has_exp = bool(lbls or pwrs)
        # Protected short local trees: crystal nets, 2-comp passive-only midpoints, feedback/sense 2-3 comp nets
        cats = {comps[ci].category for ci in net.comp_indices if 0 <= ci < len(comps)}
        is_prot = (
            (not net.is_power and not net.is_gnd)
            and (
                "XTAL" in cats
                or (len(net.comp_indices) == 2 and all(len(comps[ci].pins) == 2 for ci in net.comp_indices))
            )
        )
        metas.append(
            _NetMeta(
                net_id=net.net_id,
                name=net.name,
                is_power=net.is_power,
                is_gnd=net.is_gnd,
                is_neg_rail=net.is_neg_rail,
                pin_refs=list(net.pin_refs),
                comp_indices=list(net.comp_indices),
                explicit_labels=lbls,
                explicit_powers=pwrs,
                has_explicit_name=has_exp,
                is_protected_local=is_prot,
            )
        )

    return metas, nc_pin_refs, single_pin_labels, single_pin_powers


# ---------------------------------------------------------------------------
# Pattern extraction for Weave 6-tier fallback (leaves E* immutable!)
# ---------------------------------------------------------------------------


def _extract_weave_patterns(
    sheet: SchSheetData,
    cfg: Dict[str, Any],
    dag_edges: Sequence[Tuple[int, int]],
) -> Dict[int, Dict[str, Any]]:
    """Identify local patterns (shunts, dividers, local/remote feedback) without mutating E*.

    Returns map: comp_idx -> {"role": ..., "anchor": ic_idx, "side_hint": ..., "sub_rank": ...}
    """
    comps = sheet.components
    nets = sheet.nets
    n_c = len(comps)
    net_by_name = {n.name: n for n in nets}
    patterns: Dict[int, Dict[str, Any]] = {}

    ic_indices = [i for i, c in enumerate(comps) if len(c.pins) >= 3]
    ic_set = set(ic_indices)

    # Map component -> non-power signal nets & power/GND flags
    comp_sig_nets: List[List[SchNetInfo]] = [[] for _ in range(n_c)]
    comp_has_pwr = [False] * n_c
    comp_has_gnd = [False] * n_c
    for net in nets:
        for ci in net.comp_indices:
            if not (0 <= ci < n_c):
                continue
            if net.is_gnd or net.is_neg_rail:
                comp_has_gnd[ci] = True
            elif net.is_power:
                comp_has_pwr[ci] = True
            else:
                comp_sig_nets[ci].append(net)

    # 1. Local & Remote Feedback: 2-pin R/C bridging an output/R pin to input/L pin
    if cfg["local_fb"] or cfg["remote_fb"]:
        for ci, c in enumerate(comps):
            if len(c.pins) != 2 or c.category not in ("R", "C"):
                continue
            if comp_has_pwr[ci] or comp_has_gnd[ci] or len(comp_sig_nets[ci]) != 2:
                continue
            n0, n1 = comp_sig_nets[ci][0], comp_sig_nets[ci][1]
            ics0 = [x for x in n0.comp_indices if x in ic_set]
            ics1 = [x for x in n1.comp_indices if x in ic_set]
            common_ics = sorted(set(ics0) & set(ics1))
            if common_ics and cfg["local_fb"]:
                anc = common_ics[0]
                patterns[ci] = {"role": "local_fb", "anchor": anc, "side_hint": "T"}
            elif ics0 and ics1 and cfg["remote_fb"]:
                # Remote feedback between upstream IC and downstream IC
                edge_set = set(dag_edges)
                for u in ics0:
                    for v in ics1:
                        if (u, v) in edge_set or (v, u) in edge_set:
                            patterns[ci] = {"role": "remote_fb", "anchor": u, "peer": v, "side_hint": "T"}
                            break
                    if ci in patterns:
                        break

    # 2. Voltage Divider: (R_hi, R_lo) sharing midpoint net connected to an IC sense/FB pin
    if cfg["divider"]:
        for net in nets:
            if net.is_power or net.is_gnd or not (2 <= len(net.comp_indices) <= 4):
                continue
            r_hi_cands: List[int] = []
            r_lo_cands: List[int] = []
            ic_cands: List[int] = []
            for ci in net.comp_indices:
                if ci in patterns:
                    continue
                c = comps[ci]
                if len(c.pins) >= 3:
                    ic_cands.append(ci)
                elif len(c.pins) == 2 and c.category == "R":
                    if comp_has_gnd[ci] and not comp_has_pwr[ci]:
                        r_lo_cands.append(ci)
                    elif comp_has_pwr[ci] and not comp_has_gnd[ci]:
                        r_hi_cands.append(ci)
                    elif len(comp_sig_nets[ci]) == 2:
                        r_hi_cands.append(ci)
            if len(r_hi_cands) == 1 and len(r_lo_cands) == 1 and len(ic_cands) == 1:
                rh, rl, anc = r_hi_cands[0], r_lo_cands[0], ic_cands[0]
                if rh != rl:
                    patterns[rh] = {"role": "divider_hi", "anchor": anc, "pair": rl, "mid_net": net.name, "side_hint": "R"}
                    patterns[rl] = {"role": "divider_lo", "anchor": anc, "pair": rh, "mid_net": net.name, "side_hint": "R"}

    # 3. Shunts / Decoupling caps & hanging pull-up / pull-down passives
    if cfg["shunt"]:
        for ci, c in enumerate(comps):
            if ci in patterns or len(c.pins) != 2:
                continue
            if comp_has_pwr[ci] and comp_has_gnd[ci]:
                # Decoupling cap / TVS across power & GND: attach to nearest shared-power IC
                best_ic = -1
                best_pins = -1
                my_pwr_nets = {
                    net_by_name[sp.net_name].net_id
                    for sp in c.pins
                    if sp.net_name in net_by_name and net_by_name[sp.net_name].is_power
                }
                for ic_i in ic_indices:
                    ic_pwr = {
                        net_by_name[sp.net_name].net_id
                        for sp in comps[ic_i].pins
                        if sp.net_name in net_by_name and net_by_name[sp.net_name].is_power
                    }
                    if my_pwr_nets & ic_pwr and len(comps[ic_i].pins) > best_pins:
                        best_pins = len(comps[ic_i].pins)
                        best_ic = ic_i
                if best_ic >= 0:
                    patterns[ci] = {"role": "shunt_decouple", "anchor": best_ic, "side_hint": "T"}
            elif (comp_has_pwr[ci] or comp_has_gnd[ci]) and len(comp_sig_nets[ci]) == 1:
                snet = comp_sig_nets[ci][0]
                anc_ics = [x for x in snet.comp_indices if x in ic_set]
                if anc_ics:
                    anc = max(anc_ics, key=lambda x: len(comps[x].pins))
                    patterns[ci] = {
                        "role": "shunt_pullup" if comp_has_pwr[ci] else "shunt_pulldown",
                        "anchor": anc,
                        "sig_net": snet.name,
                        "side_hint": "T" if comp_has_pwr[ci] else "B",
                    }

    return patterns


# ---------------------------------------------------------------------------
# Hard-Legality Orthogonal Router (zero accidental cross-net shorts / wrong-T!)
# ---------------------------------------------------------------------------


class _OrthoGridLedger:
    """Tracks committed wire segments & points by net_id to guarantee zero cross-net shorts."""

    def __init__(self, all_pin_owner: Dict[Tuple[int, int], int], nc_pts: Set[Tuple[int, int]]) -> None:
        # Exact micrometer integer indices per net
        self.h_by_y: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)  # y -> [(x0, x1, net_id)]
        self.v_by_x: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)  # x -> [(y0, y1, net_id)]
        self.endpoints: Dict[Tuple[int, int], Set[int]] = defaultdict(set)      # pt -> {net_ids}
        self.juncs: Dict[Tuple[int, int], int] = {}                             # pt -> net_id
        self.all_pin_owner = all_pin_owner                                      # pt -> net_id (-1 if unconnected/isolated)
        self.nc_pts = nc_pts
        self.channel_occ_h: Dict[int, int] = defaultdict(int)
        self.channel_occ_v: Dict[int, int] = defaultdict(int)

    def segment_illegal(self, net_id: int, pa: Tuple[int, int], pb: Tuple[int, int]) -> bool:
        """Return True iff segment pa->pb violates hard inter-net legality (short / wrong-T / pin hit / NC hit)."""
        if pa == pb:
            return False
        ax, ay = pa
        bx, by = pb

        # 1. Endpoints cannot touch another net's endpoint, junction, wire, pin, or NC!
        for pt in (pa, pb):
            if pt in self.nc_pts:
                return True
            owner = self.all_pin_owner.get(pt)
            if owner is not None and owner != net_id:
                return True
            others = self.endpoints.get(pt)
            if others and any(o != net_id for o in others):
                return True
            j_own = self.juncs.get(pt)
            if j_own is not None and j_own != net_id:
                return True
            # Endpoint landing strictly inside another net's wire -> wrong-T / short!
            for hx0, hx1, nid in self.h_by_y.get(pt[1], ()):
                if nid != net_id and hx0 <= pt[0] <= hx1:
                    return True
            for vy0, vy1, nid in self.v_by_x.get(pt[0], ()):
                if nid != net_id and vy0 <= pt[1] <= vy1:
                    return True

        # 2. Segment interior checks
        if ay == by:
            x0, x1 = (ax, bx) if ax <= bx else (bx, ax)
            # Collinear overlap with another net's H-seg
            for hx0, hx1, nid in self.h_by_y.get(ay, ()):
                if nid != net_id and max(x0, hx0) <= min(x1, hx1):
                    return True
            # Other net's endpoint / pin / NC / junction lying strictly inside [x0, x1] at y=ay
            for vx, vlist in self.v_by_x.items():
                if x0 < vx < x1:
                    for vy0, vy1, nid in vlist:
                        if nid != net_id and (vy0 == ay or vy1 == ay):
                            return True  # Would create wrong-T on other net's endpoint!
                    j_own = self.juncs.get((vx, ay))
                    if j_own is not None and j_own != net_id:
                        return True
            # Check pins/NCs strictly inside segment
            for (px, py), own in self.all_pin_owner.items():
                if py == ay and x0 < px < x1:
                    return True  # Even same-net pin in interior without junction is forbidden!
            for nx, ny in self.nc_pts:
                if ny == ay and x0 <= nx <= x1:
                    return True
        elif ax == bx:
            y0, y1 = (ay, by) if ay <= by else (by, ay)
            for vy0, vy1, nid in self.v_by_x.get(ax, ()):
                if nid != net_id and max(y0, vy0) <= min(y1, vy1):
                    return True
            for hy, hlist in self.h_by_y.items():
                if y0 < hy < y1:
                    for hx0, hx1, nid in hlist:
                        if nid != net_id and (hx0 == ax or hx1 == ax):
                            return True
                    j_own = self.juncs.get((ax, hy))
                    if j_own is not None and j_own != net_id:
                        return True
            for (px, py), own in self.all_pin_owner.items():
                if px == ax and y0 < py < y1:
                    return True
            for nx, ny in self.nc_pts:
                if nx == ax and y0 <= ny <= y1:
                    return True
        return False

    def count_crossings(self, net_id: int, pa: Tuple[int, int], pb: Tuple[int, int]) -> int:
        ax, ay = pa
        bx, by = pb
        cross = 0
        if ay == by:
            x0, x1 = (ax, bx) if ax <= bx else (bx, ax)
            for vx, vlist in self.v_by_x.items():
                if x0 < vx < x1:
                    for vy0, vy1, nid in vlist:
                        if nid != net_id and vy0 < ay < vy1:
                            cross += 1
        elif ax == bx:
            y0, y1 = (ay, by) if ay <= by else (by, ay)
            for hy, hlist in self.h_by_y.items():
                if y0 < hy < y1:
                    for hx0, hx1, nid in hlist:
                        if nid != net_id and hx0 < ax < hx1:
                            cross += 1
        return cross

    def commit_net(
        self,
        net_id: int,
        segs_um: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]],
        juncs_um: Sequence[Tuple[int, int]],
        anchor_pts_um: Sequence[Tuple[int, int]] = (),
    ) -> None:
        for pa, pb in segs_um:
            if pa == pb:
                continue
            self.endpoints[pa].add(net_id)
            self.endpoints[pb].add(net_id)
            if pa[1] == pb[1]:
                x0, x1 = (pa[0], pb[0]) if pa[0] <= pb[0] else (pb[0], pa[0])
                self.h_by_y[pa[1]].append((x0, x1, net_id))
                self.channel_occ_h[pa[1] // 2540] += 1
            elif pa[0] == pb[0]:
                y0, y1 = (pa[1], pb[1]) if pa[1] <= pb[1] else (pb[1], pa[1])
                self.v_by_x[pa[0]].append((y0, y1, net_id))
                self.channel_occ_v[pa[0] // 2540] += 1
        for jp in juncs_um:
            self.juncs[jp] = net_id
            self.endpoints[jp].add(net_id)
        for ap in anchor_pts_um:
            self.endpoints[ap].add(net_id)


def _normalize_same_net_segments(
    raw_segs: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]],
    mandatory_pts: Sequence[Tuple[int, int]] = (),
) -> Tuple[List[Tuple[Tuple[int, int], Tuple[int, int]]], List[Tuple[int, int]]]:
    """Merge collinear same-net overlaps, split at same-net T/X & mandatory pin points, and emit exact junctions."""
    h_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    v_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)

    for pa, pb in raw_segs:
        if pa == pb:
            continue
        if pa[1] == pb[1]:
            h_by_y[pa[1]].append((min(pa[0], pb[0]), max(pa[0], pb[0])))
        elif pa[0] == pb[0]:
            v_by_x[pa[0]].append((min(pa[1], pb[1]), max(pa[1], pb[1])))

    # 1. Merge touching/overlapping collinear segments on same axis
    merged_h: Dict[int, List[Tuple[int, int]]] = {}
    for y, ivs in h_by_y.items():
        ivs.sort()
        cur_s, cur_e = ivs[0]
        out: List[Tuple[int, int]] = []
        for s, e in ivs[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                out.append((cur_s, cur_e))
                cur_s, cur_e = s, e
        out.append((cur_s, cur_e))
        merged_h[y] = out

    merged_v: Dict[int, List[Tuple[int, int]]] = {}
    for x, ivs in v_by_x.items():
        ivs.sort()
        cur_s, cur_e = ivs[0]
        out = []
        for s, e in ivs[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                out.append((cur_s, cur_e))
                cur_s, cur_e = s, e
        out.append((cur_s, cur_e))
        merged_v[x] = out

    # 2. Split H and V segments at EVERY H-V intersection AND every mandatory pin/anchor point!
    h_cuts: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    v_cuts: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for y, ivs in merged_h.items():
        for idx, (x0, x1) in enumerate(ivs):
            h_cuts[(y, idx)].update((x0, x1))
    for x, ivs in merged_v.items():
        for idx, (y0, y1) in enumerate(ivs):
            v_cuts[(x, idx)].update((y0, y1))

    for y, hivs in merged_h.items():
        for hi, (x0, x1) in enumerate(hivs):
            for x, vivs in merged_v.items():
                if not (x0 <= x <= x1):
                    continue
                for vi, (y0, y1) in enumerate(vivs):
                    if y0 <= y <= y1:
                        h_cuts[(y, hi)].add(x)
                        v_cuts[(x, vi)].add(y)

    # Preserve every pin/anchor coordinate as an explicit segment endpoint (never swallowed into interior!)
    for mx, my in mandatory_pts:
        for hi, (x0, x1) in enumerate(merged_h.get(my, ())):
            if x0 < mx < x1:
                h_cuts[(my, hi)].add(mx)
        for vi, (y0, y1) in enumerate(merged_v.get(mx, ())):
            if y0 < my < y1:
                v_cuts[(mx, vi)].add(my)

    final_segs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    deg_at_pt: Dict[Tuple[int, int], int] = defaultdict(int)
    for (y, _), xs in h_cuts.items():
        sxs = sorted(xs)
        for a, b in zip(sxs, sxs[1:]):
            if a < b:
                pa, pb = (a, y), (b, y)
                final_segs.append((pa, pb))
                deg_at_pt[pa] += 1
                deg_at_pt[pb] += 1
    for (x, _), ys in v_cuts.items():
        sys_ = sorted(ys)
        for a, b in zip(sys_, sys_[1:]):
            if a < b:
                pa, pb = (x, a), (x, b)
                final_segs.append((pa, pb))
                deg_at_pt[pa] += 1
                deg_at_pt[pb] += 1

    # Emit junction dot at every vertex of degree >= 3
    juncs = sorted(pt for pt, d in deg_at_pt.items() if d >= 3)
    return final_segs, juncs


def _pin_escape_candidates(
    pin_pt: Tuple[int, int],
    pin_obj: Optional[SchPinInst],
    net_id: int,
    ledger: _OrthoGridLedger,
    blocked_boxes: Sequence[Tuple[float, float, float, float]] = (),
) -> List[Tuple[int, int]]:
    """Generate clean outward escape points strictly away from component bodies & pin columns."""
    px, py = pin_pt
    clear_out: List[Tuple[int, int]] = []
    fallback_out: List[Tuple[int, int]] = []
    dirs: List[Tuple[int, int]] = []
    if pin_obj is not None:
        if abs(pin_obj.out_dx) >= abs(pin_obj.out_dy):
            sx = -1 if pin_obj.out_dx < 0 else 1
            dirs.extend([(sx, 0), (0, -1), (0, 1), (-sx, 0)])
        else:
            sy = -1 if pin_obj.out_dy < 0 else 1
            dirs.extend([(0, sy), (1, 0), (-1, 0), (0, -sy)])
    else:
        dirs = [(1, 0), (-1, 0), (0, -1), (0, 1)]

    def _hits_any_body(pa: Tuple[int, int], pb: Tuple[int, int]) -> bool:
        if not blocked_boxes:
            return False
        x1, y1 = pa[0] / COORD_SCALE, pa[1] / COORD_SCALE
        x2, y2 = pb[0] / COORD_SCALE, pb[1] / COORD_SCALE
        sx0, sx1 = min(x1, x2), max(x1, x2)
        sy0, sy1 = min(y1, y2), max(y1, y2)
        for bx0, by0, bx1, by1 in blocked_boxes:
            if abs(y1 - y2) <= 0.01:
                if by0 + 0.35 < y1 < by1 - 0.35 and sx0 < bx1 - 0.35 and sx1 > bx0 + 0.35:
                    return True
            else:
                if bx0 + 0.35 < x1 < bx1 - 0.35 and sy0 < by1 - 0.35 and sy1 > by0 + 0.35:
                    return True
        return False

    # Try staggered escape lengths across primary & perpendicular escape dirs, prioritizing zero-body-hit
    for dx, dy in dirs[:3]:
        for step_mm in (2.54, 5.08, 7.62, 10.16):
            st = int(round(step_mm * COORD_SCALE))
            cand = (px + dx * st, py + dy * st)
            if not ledger.segment_illegal(net_id, pin_pt, cand):
                if not _hits_any_body(pin_pt, cand):
                    clear_out.append(cand)
                    if len(clear_out) >= 4:
                        return clear_out
                else:
                    fallback_out.append(cand)
    return clear_out if clear_out else fallback_out[:4]


def _plan_orthogonal_tree(
    net_id: int,
    pin_items: Sequence[Tuple[float, float, Optional[SchPinInst]]],
    blocked_boxes: Sequence[Tuple[float, float, float, float]],
    ledger: _OrthoGridLedger,
    use_detour: bool = True,
    extra_escape_offsets: Sequence[float] = (5.08, -5.08, 10.16, -10.16, 17.78, -17.78, 25.4, -25.4, 35.56, -35.56),
) -> Optional[Dict[str, Any]]:
    """Plan a strictly legal orthogonal MST over exact pin coordinates with outward pin escapes."""
    uniq_um: List[Tuple[int, int]] = []
    uniq_pins: List[Optional[SchPinInst]] = []
    seen: Set[Tuple[int, int]] = set()
    for x, y, sp in pin_items:
        pt = q_um(x, y)
        if pt not in seen:
            seen.add(pt)
            uniq_um.append(pt)
            uniq_pins.append(sp)
    if len(uniq_um) < 2:
        return {"segs_um": [], "juncs_um": [], "length_steps": 0.0, "bends": 0, "crossings": 0, "occ_sq": 0.0}

    # Prim's MST over exact Manhattan distance
    n = len(uniq_um)
    in_tree = [False] * n
    in_tree[0] = True
    edges: List[Tuple[int, int]] = []
    for _ in range(n - 1):
        best_d = 10**18
        best_pair = (0, 1)
        for u in range(n):
            if not in_tree[u]:
                continue
            ux, uy = uniq_um[u]
            for v in range(n):
                if in_tree[v]:
                    continue
                vx, vy = uniq_um[v]
                d = abs(ux - vx) + abs(uy - vy)
                if d < best_d:
                    best_d = d
                    best_pair = (u, v)
        in_tree[best_pair[1]] = True
        edges.append(best_pair)

    raw_segs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    total_cross = 0
    total_bends = 0

    # Precompute outward escape tips per pin for clean IC fanout!
    esc_tips: List[List[Tuple[int, int]]] = [
        _pin_escape_candidates(uniq_um[i], uniq_pins[i], net_id, ledger, blocked_boxes=blocked_boxes) for i in range(n)
    ]

    def _seg_body_penalty(pa: Tuple[int, int], pb: Tuple[int, int]) -> float:
        x1, y1 = pa[0] / COORD_SCALE, pa[1] / COORD_SCALE
        x2, y2 = pb[0] / COORD_SCALE, pb[1] / COORD_SCALE
        sx0, sx1 = min(x1, x2), max(x1, x2)
        sy0, sy1 = min(y1, y2), max(y1, y2)
        pen = 0.0
        for bx0, by0, bx1, by1 in blocked_boxes:
            if abs(y1 - y2) <= 0.01:
                if by0 + 0.35 < y1 < by1 - 0.35 and sx0 < bx1 - 0.35 and sx1 > bx0 + 0.35:
                    pen += 5000.0
            else:
                if bx0 + 0.35 < x1 < bx1 - 0.35 and sy0 < by1 - 0.35 and sy1 > by0 + 0.35:
                    pen += 5000.0
        return pen

    def _eval_path(pts_path: Sequence[Tuple[int, int]]) -> Optional[Tuple[float, int, int]]:
        clean_pts = [pts_path[0]]
        for p in pts_path[1:]:
            if p != clean_pts[-1]:
                clean_pts.append(p)
        if len(clean_pts) < 2:
            return (0.0, 0, 0)
        cost = 0.0
        cr_tot = 0
        for a, b in zip(clean_pts, clean_pts[1:]):
            if a[0] != b[0] and a[1] != b[1]:
                return None
            if ledger.segment_illegal(net_id, a, b):
                return None
            cr = ledger.count_crossings(net_id, a, b)
            cr_tot += cr
            length_steps = (abs(b[0] - a[0]) + abs(b[1] - a[1])) / (SCH_GRID_MM * COORD_SCALE)
            cost += length_steps + 12.0 * cr + _seg_body_penalty(a, b)
        bends = max(0, len(clean_pts) - 2)
        cost += 3.0 * bends
        return (cost, cr_tot, bends)

    for u, v in edges:
        pa, pb = uniq_um[u], uniq_um[v]
        x1, y1 = pa
        x2, y2 = pb
        candidates: List[List[Tuple[int, int]]] = []

        # 1. Direct straight / L / Z candidates
        if x1 == x2 or y1 == y2:
            candidates.append([pa, pb])
            for step_mm in (2.54, -2.54, 5.08, -5.08, 10.16, -10.16, 15.24, -15.24, 22.86, -22.86):
                if y1 == y2:
                    oy = int(round(_snap((y1 / COORD_SCALE) + step_mm) * COORD_SCALE))
                    candidates.append([pa, (x1, oy), (x2, oy), pb])
                else:
                    ox = int(round(_snap((x1 / COORD_SCALE) + step_mm) * COORD_SCALE))
                    candidates.append([pa, (ox, y1), (ox, y2), pb])
        else:
            candidates.append([pa, (x2, y1), pb])
            candidates.append([pa, (x1, y2), pb])
            mx = int(round(_snap(0.5 * (x1 + x2) / COORD_SCALE) * COORD_SCALE))
            my = int(round(_snap(0.5 * (y1 + y2) / COORD_SCALE) * COORD_SCALE))
            candidates.append([pa, (mx, y1), (mx, y2), pb])
            candidates.append([pa, (x1, my), (x2, my), pb])
            offsets_use = extra_escape_offsets if use_detour else (5.08, -5.08, 10.16, -10.16)
            for step_mm in offsets_use:
                oy_mm = _snap((min(y1, y2) / COORD_SCALE) + step_mm) if step_mm < 0 else _snap((max(y1, y2) / COORD_SCALE) + step_mm)
                ox_mm = _snap((min(x1, x2) / COORD_SCALE) + step_mm) if step_mm < 0 else _snap((max(x1, x2) / COORD_SCALE) + step_mm)
                oy = int(round(oy_mm * COORD_SCALE))
                ox = int(round(ox_mm * COORD_SCALE))
                candidates.append([pa, (x1, oy), (x2, oy), pb])
                candidates.append([pa, (ox, y1), (ox, y2), pb])
            # Add exact bounding-box perimeter bypass channels around any blocking box between pa and pb
            px_lo, px_hi = min(x1, x2) / COORD_SCALE, max(x1, x2) / COORD_SCALE
            py_lo, py_hi = min(y1, y2) / COORD_SCALE, max(y1, y2) / COORD_SCALE
            for bx0, by0, bx1, by1 in blocked_boxes:
                if bx1 >= px_lo - 1.0 and bx0 <= px_hi + 1.0 and by1 >= py_lo - 1.0 and by0 <= py_hi + 1.0:
                    for det_y in (_snap(by0 - 2.54), _snap(by1 + 2.54)):
                        dy_u = int(round(det_y * COORD_SCALE))
                        candidates.append([pa, (x1, dy_u), (x2, dy_u), pb])
                    for det_x in (_snap(bx0 - 2.54), _snap(bx1 + 2.54)):
                        dx_u = int(round(det_x * COORD_SCALE))
                        candidates.append([pa, (dx_u, y1), (dx_u, y2), pb])

        # 2. Outward pin-escape channel candidates (solves dense multi-pin IC fanout cleanly!)
        ea_list = esc_tips[u][:3] if esc_tips[u] else [pa]
        eb_list = esc_tips[v][:3] if esc_tips[v] else [pb]
        for ea in ea_list:
            for eb in eb_list:
                ex1, ey1 = ea
                ex2, ey2 = eb
                if ex1 == ex2 or ey1 == ey2:
                    candidates.append([pa, ea, eb, pb])
                else:
                    candidates.append([pa, ea, (ex2, ey1), eb, pb])
                    candidates.append([pa, ea, (ex1, ey2), eb, pb])
                # U-detours outside bounding box via outer highway lanes
                for ch_mm in (7.62, -7.62, 15.24, -15.24, 25.4, -25.4, 40.64, -40.64):
                    cy = int(round(_snap((min(ey1, ey2) if ch_mm < 0 else max(ey1, ey2)) / COORD_SCALE + ch_mm) * COORD_SCALE))
                    cx = int(round(_snap((min(ex1, ex2) if ch_mm < 0 else max(ex1, ex2)) / COORD_SCALE + ch_mm) * COORD_SCALE))
                    candidates.append([pa, ea, (ex1, cy), (ex2, cy), eb, pb])
                    candidates.append([pa, ea, (cx, ey1), (cx, ey2), eb, pb])

        best_path: Optional[List[Tuple[int, int]]] = None
        best_cost = 1e18
        best_cr = 0
        best_bends = 0
        for cand in candidates:
            res = _eval_path(cand)
            if res is None:
                continue
            c_val, cr_val, b_val = res
            if c_val < best_cost:
                best_cost = c_val
                best_path = cand
                best_cr = cr_val
                best_bends = b_val

        # 3. Guaranteed outer-perimeter corridor fallback if dense local channels were full
        if best_path is None:
            all_xs = [bx[0] for bx in blocked_boxes] + [bx[2] for bx in blocked_boxes] + [x1 / COORD_SCALE, x2 / COORD_SCALE]
            all_ys = [bx[1] for bx in blocked_boxes] + [bx[3] for bx in blocked_boxes] + [y1 / COORD_SCALE, y2 / COORD_SCALE]
            min_bx, max_bx = min(all_xs), max(all_xs)
            min_by, max_by = min(all_ys), max(all_ys)
            for ea in ea_list[:2]:
                for eb in eb_list[:2]:
                    ex1, ey1 = ea
                    ex2, ey2 = eb
                    for k in range(1, 14):
                        pad_mm = 7.62 + k * 5.08
                        top_y = int(round(_snap(min_by - pad_mm) * COORD_SCALE))
                        bot_y = int(round(_snap(max_by + pad_mm) * COORD_SCALE))
                        lft_x = int(round(_snap(min_bx - pad_mm) * COORD_SCALE))
                        rgt_x = int(round(_snap(max_bx + pad_mm) * COORD_SCALE))
                        for cand in (
                            [pa, ea, (ex1, top_y), (ex2, top_y), eb, pb],
                            [pa, ea, (ex1, bot_y), (ex2, bot_y), eb, pb],
                            [pa, ea, (lft_x, ey1), (lft_x, ey2), eb, pb],
                            [pa, ea, (rgt_x, ey1), (rgt_x, ey2), eb, pb],
                        ):
                            res = _eval_path(cand)
                            if res is not None:
                                c_val, cr_val, b_val = res
                                if c_val < best_cost:
                                    best_cost = c_val
                                    best_path = cand
                                    best_cr = cr_val
                                    best_bends = b_val
                        if best_path is not None:
                            break
                    if best_path is not None:
                        break
                if best_path is not None:
                    break

        if best_path is None:
            return None
        clean_p = [best_path[0]]
        for p in best_path[1:]:
            if p != clean_p[-1]:
                clean_p.append(p)
        for a, b in zip(clean_p, clean_p[1:]):
            raw_segs.append((a, b))
        total_cross += best_cr
        total_bends += best_bends

    norm_segs, norm_juncs = _normalize_same_net_segments(raw_segs, mandatory_pts=uniq_um)
    for a, b in norm_segs:
        if ledger.segment_illegal(net_id, a, b):
            return None

    len_steps = sum((abs(b[0] - a[0]) + abs(b[1] - a[1])) / (SCH_GRID_MM * COORD_SCALE) for a, b in norm_segs)
    occ_sq = 0.0
    for a, b in norm_segs:
        if a[1] == b[1]:
            occ = ledger.channel_occ_h[a[1] // 2540] + 1
            occ_sq += float(occ * occ) * 0.05
        else:
            occ = ledger.channel_occ_v[a[0] // 2540] + 1
            occ_sq += float(occ * occ) * 0.05

    return {
        "segs_um": norm_segs,
        "juncs_um": norm_juncs,
        "length_steps": len_steps,
        "bends": total_bends,
        "crossings": total_cross,
        "occ_sq": occ_sq,
    }


def _find_legal_stub(
    net_id: int,
    pin: SchPinInst,
    ledger: _OrthoGridLedger,
    prefer_vertical_dir: Optional[int] = None,  # -1 UP, +1 DOWN, None = outward pin direction
    length_mm: float = 5.08,
    blocked_boxes: Sequence[Tuple[float, float, float, float]] = (),
) -> Tuple[List[Tuple[Tuple[int, int], Tuple[int, int]]], Tuple[int, int], float]:
    """Find a legal short orthogonal stub from pin anchor avoiding wires AND component bodies.

    Returns (segs_um, anchor_pt_um, rot_deg). Falls back to 0-length direct pin anchor if all stubs collide.
    """
    p0 = q_um(pin.x_mm, pin.y_mm)
    cand_paths: List[Tuple[List[Tuple[Tuple[int, int], Tuple[int, int]]], Tuple[int, int], float]] = []

    if prefer_vertical_dir is not None:
        dy_sign = -1.0 if prefer_vertical_dir < 0 else 1.0
        for st_len in (length_mm, 2.54, 7.62, 10.16):
            if pin.sheet_side in ("L", "R"):
                dx_sign = -1.0 if pin.sheet_side == "L" else 1.0
                for ex_step in (2.54, 5.08, 7.62, 1.27):
                    ex = int(round((pin.x_mm + dx_sign * ex_step) * COORD_SCALE))
                    fy = int(round((pin.y_mm + dy_sign * st_len) * COORD_SCALE))
                    cand_paths.append(([(p0, (ex, p0[1])), ((ex, p0[1]), (ex, fy))], (ex, fy), 0.0))
            else:
                fy = int(round((pin.y_mm + dy_sign * st_len) * COORD_SCALE))
                cand_paths.append(([(p0, (p0[0], fy))], (p0[0], fy), 0.0))
                for ex_step in (2.54, -2.54, 5.08, -5.08):
                    ex = int(round((pin.x_mm + ex_step) * COORD_SCALE))
                    cand_paths.append(([(p0, (ex, p0[1])), ((ex, p0[1]), (ex, fy))], (ex, fy), 0.0))
    else:
        ox = pin.out_dx
        oy = pin.out_dy
        dirs: List[Tuple[float, float, float]] = []
        if abs(ox) >= abs(oy):
            s = -1.0 if ox < 0 else 1.0
            dirs.extend([(s, 0.0, 180.0 if s < 0 else 0.0), (0.0, -1.0, 90.0), (0.0, 1.0, 270.0), (-s, 0.0, 0.0 if s < 0 else 180.0)])
        else:
            s = -1.0 if oy < 0 else 1.0
            dirs.extend([(0.0, s, 90.0 if s < 0 else 270.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 180.0), (0.0, -s, 270.0 if s < 0 else 90.0)])
        for st_len in (length_mm, 2.54, 7.62):
            for dx, dy, rot in dirs:
                p1 = (
                    int(round((pin.x_mm + dx * st_len) * COORD_SCALE)),
                    int(round((pin.y_mm + dy * st_len) * COORD_SCALE)),
                )
                cand_paths.append(([(p0, p1)], p1, rot))

    def _stub_hits_body(segs: List[Tuple[Tuple[int, int], Tuple[int, int]]], end_pt: Tuple[int, int]) -> bool:
        if not blocked_boxes:
            return False
        ex, ey = end_pt[0] / COORD_SCALE, end_pt[1] / COORD_SCALE
        # Approximate text/flag clearance around end_pt
        flag_box = (ex - 2.2, ey - 1.8, ex + 2.2, ey + 1.8)
        for bx0, by0, bx1, by1 in blocked_boxes:
            if min(flag_box[2], bx1) - max(flag_box[0], bx0) > 0.25 and min(flag_box[3], by1) - max(flag_box[1], by0) > 0.25:
                return True
            for a, b in segs:
                x1, y1 = a[0] / COORD_SCALE, a[1] / COORD_SCALE
                x2, y2 = b[0] / COORD_SCALE, b[1] / COORD_SCALE
                sx0, sx1 = min(x1, x2), max(x1, x2)
                sy0, sy1 = min(y1, y2), max(y1, y2)
                if abs(y1 - y2) <= 0.01:
                    if by0 + 0.35 < y1 < by1 - 0.35 and sx0 < bx1 - 0.35 and sx1 > bx0 + 0.35:
                        return True
                else:
                    if bx0 + 0.35 < x1 < bx1 - 0.35 and sy0 < by1 - 0.35 and sy1 > by0 + 0.35:
                        return True
        return False

    best_legal: Optional[Tuple[List[Tuple[Tuple[int, int], Tuple[int, int]]], Tuple[int, int], float]] = None
    for segs, end_pt, rot in cand_paths:
        if all(not ledger.segment_illegal(net_id, a, b) for a, b in segs):
            if not _stub_hits_body(segs, end_pt):
                return segs, end_pt, rot
            if best_legal is None:
                best_legal = (segs, end_pt, rot)

    if best_legal is not None:
        return best_legal
    # 100% safe fallback: attach label/power symbol directly on the pin anchor itself (valid KiCad!)
    return [], p0, 0.0


# ---------------------------------------------------------------------------
# 6-Slot SchLayoutGPS Sugiyama Layering & 4-Pass Stable Ordering
# ---------------------------------------------------------------------------


def _acyclic_block_merge(
    n_c: int,
    nets: Sequence[SchNetInfo],
    dag_edges: Sequence[Tuple[int, int]],
    block_pair_logits: Optional[np.ndarray],
    max_block_size: int = 16,
) -> List[int]:
    """Slot 1: Merge strongly affiliated non-power neighbors ONLY if merging keeps condensed DAG acyclic."""
    if block_pair_logits is None:
        return list(range(n_c))

    # Symmetrize defensively
    bp = 0.5 * (block_pair_logits[:n_c, :n_c] + block_pair_logits[:n_c, :n_c].T)
    prob = 1.0 / (1.0 + np.exp(-np.clip(bp, -15.0, 15.0)))

    parent = list(range(n_c))
    sizes = [1] * n_c

    def _find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    # Maintain directed super-node graph to reject cycle-creating merges
    out_edges: Dict[int, Set[int]] = {i: set() for i in range(n_c)}
    for u, v in dag_edges:
        if 0 <= u < n_c and 0 <= v < n_c and u != v:
            out_edges[u].add(v)

    def _can_reach(src: int, dst: int) -> bool:
        vis: Set[int] = {src}
        dq: deque[int] = deque([src])
        while dq:
            cur = dq.popleft()
            if cur == dst:
                return True
            for nxt in out_edges.get(cur, ()):
                r_nxt = _find(nxt)
                if r_nxt == dst:
                    return True
                if r_nxt not in vis:
                    vis.add(r_nxt)
                    dq.append(r_nxt)
        return False

    pairs: List[Tuple[float, int, int]] = []
    for net in nets:
        if net.is_power or net.is_gnd or len(net.comp_indices) > 10:
            continue
        cidxs = net.comp_indices
        for a_i in range(len(cidxs)):
            for b_i in range(a_i + 1, len(cidxs)):
                u, v = cidxs[a_i], cidxs[b_i]
                if 0 <= u < n_c and 0 <= v < n_c:
                    pairs.append((float(prob[u, v]), u, v))
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))

    for p_val, u, v in pairs:
        if p_val < 0.52:
            break
        ru, rv = _find(u), _find(v)
        if ru == rv or sizes[ru] + sizes[rv] > max_block_size:
            continue
        # Reject merge if there is a path ru -> ... -> rv of length >= 2 (would create cycle upon contraction)
        # Direct 1-hop edge ru -> rv is allowed only if no alternate path through another block creates a cycle
        ru_to_rv = any(_find(x) != rv and _can_reach(_find(x), rv) for x in out_edges.get(ru, ()))
        rv_to_ru = any(_find(x) != ru and _can_reach(_find(x), ru) for x in out_edges.get(rv, ()))
        if ru_to_rv or rv_to_ru:
            continue
        # Contract rv into ru
        parent[rv] = ru
        sizes[ru] += sizes[rv]
        merged_out = {_find(x) for x in (out_edges[ru] | out_edges[rv]) if _find(x) != ru}
        out_edges[ru] = merged_out
        out_edges[rv] = set()

    rmap: Dict[int, int] = {}
    return [rmap.setdefault(_find(i), len(rmap)) for i in range(n_c)]


def _sugiyama_layer_and_order(
    members: List[int],
    dag_edges: Sequence[Tuple[int, int]],
    sig_neighbors: Dict[int, Set[int]],
    flow_coords: np.ndarray,
    use_gps: bool,
    gps_reliability_q: float = 0.85,
) -> List[List[int]]:
    """Slots 2 & 3: Longest-path Sugiyama layering + 4-pass stable Barycenter sweep with GPS soft bias.

    Returns list of columns (layers), each containing ordered member comp_indices top-to-bottom.
    """
    if len(members) <= 1:
        return [list(members)] if members else []

    mset = set(members)
    local_out: Dict[int, Set[int]] = {u: set() for u in members}
    local_in: Dict[int, Set[int]] = {u: set() for u in members}
    for u, v in dag_edges:
        if u in mset and v in mset and u != v:
            local_out[u].add(v)
            local_in[v].add(u)

    # Topological layering (earliest layer l(v), latest layer L_max - r(v))
    in_deg = {u: len(local_in[u]) for u in members}
    dq: deque[int] = deque(sorted(u for u in members if in_deg[u] == 0))
    topo: List[int] = []
    while dq:
        u = dq.popleft()
        topo.append(u)
        for v in sorted(local_out[u]):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                dq.append(v)
    # Any remaining cyclic nodes appended stably
    for u in sorted(members):
        if u not in set(topo):
            topo.append(u)

    earliest: Dict[int, int] = {u: 0 for u in members}
    for u in topo:
        for v in local_out[u]:
            if earliest[u] + 1 > earliest[v]:
                earliest[v] = earliest[u] + 1

    max_l = max(earliest.values()) if earliest else 0
    latest: Dict[int, int] = {u: max_l for u in members}
    for u in reversed(topo):
        for v in local_out[u]:
            if latest[v] - 1 < latest[u]:
                latest[u] = latest[v] - 1

    # Slot 2: Within legal slack [earliest, latest], align layer to GPS flow_x (never violates DAG order!)
    n_cols = max(1, min(max_l + 1, 5))
    layer_of: Dict[int, int] = {}
    if max_l == 0 and use_gps and len(members) >= 4:
        # Purely undirected block: partition into 2..3 columns softly by flow_x
        xs = [float(flow_coords[u, 0]) for u in members]
        if max(xs) - min(xs) > 0.15:
            q33, q66 = float(np.quantile(xs, 0.33)), float(np.quantile(xs, 0.67))
            for u in members:
                fx = float(flow_coords[u, 0])
                layer_of[u] = 0 if fx <= q33 else (1 if fx <= q66 else 2)
        else:
            for u in members:
                layer_of[u] = 0
    else:
        for u in topo:
            lo = earliest[u]
            hi = max(lo, latest[u])
            if use_gps and hi > lo and max_l > 0:
                pref = int(round(float(flow_coords[u, 0]) * float(max_l)))
                # Keep strictly after all predecessors
                min_after_pred = max((layer_of[p] + 1 for p in local_in[u] if p in layer_of), default=lo)
                lo_eff = max(lo, min_after_pred)
                hi_eff = max(lo_eff, hi)
                layer_of[u] = max(lo_eff, min(hi_eff, pref))
            else:
                layer_of[u] = lo

    # Group into columns
    col_map: Dict[int, List[int]] = defaultdict(list)
    for u in members:
        col_map[layer_of[u]].append(u)
    cols: List[List[int]] = [col_map[k] for k in sorted(col_map.keys())]

    # Initial vertical order inside each column: GPS y (top = +1 -> smaller row index) or stable ID
    for c_i in range(len(cols)):
        if use_gps:
            cols[c_i].sort(key=lambda u: (-float(flow_coords[u, 1]), u))
        else:
            cols[c_i].sort()

    if len(cols) <= 1:
        return cols

    # Helper: count real inter-layer edge inversions across adjacent layers
    def _count_inversions(cur_cols: List[List[int]]) -> int:
        inv = 0
        for ci in range(len(cur_cols) - 1):
            left = cur_cols[ci]
            right = cur_cols[ci + 1]
            r_pos = {u: idx for idx, u in enumerate(right)}
            edges_lr: List[Tuple[int, int]] = []
            for li, u in enumerate(left):
                for v in sig_neighbors.get(u, ()):
                    if v in r_pos:
                        edges_lr.append((li, r_pos[v]))
            for i in range(len(edges_lr)):
                a1, b1 = edges_lr[i]
                for j in range(i + 1, len(edges_lr)):
                    a2, b2 = edges_lr[j]
                    if (a1 - a2) * (b1 - b2) < 0:
                        inv += 1
        return inv

    def _gps_deviation(cur_cols: List[List[int]]) -> float:
        dev = 0.0
        for col in cur_cols:
            denom = max(1, len(col) - 1)
            for idx, u in enumerate(col):
                p_row = idx / float(denom) if len(col) > 1 else 0.5
                g = 0.5 * (1.0 - float(flow_coords[u, 1]))
                dev += abs(p_row - g)
        return dev

    def _run_sweeps(q_val: float) -> List[List[int]]:
        work = [list(col) for col in cols]
        best_snap = [list(col) for col in work]
        best_inv = _count_inversions(work)
        best_dev = _gps_deviation(work)

        for p_idx in range(4):
            # Alternating left-to-right and right-to-left passes
            rng_c = range(1, len(work)) if (p_idx % 2 == 0) else range(len(work) - 2, -1, -1)
            for ci in rng_c:
                ref_col = work[ci - 1] if (p_idx % 2 == 0) else work[ci + 1]
                ref_denom = max(1, len(ref_col) - 1)
                ref_pos = {u: (idx / float(ref_denom) if len(ref_col) > 1 else 0.5) for idx, u in enumerate(ref_col)}
                cur_col = work[ci]
                cur_denom = max(1, len(cur_col) - 1)
                old_pos = {u: (idx / float(cur_denom) if len(cur_col) > 1 else 0.5) for idx, u in enumerate(cur_col)}
                keys: Dict[int, Tuple[float, float, int]] = {}
                for u in cur_col:
                    nb_votes = [(ref_pos[v], 1.0) for v in sig_neighbors.get(u, ()) if v in ref_pos]
                    k_val = compute_barycenter_key(
                        neighbor_positions=nb_votes,
                        gps_y=(float(flow_coords[u, 1]) if q_val > 0.0 else None),
                        anchor_pos=None,
                        q=q_val,
                        r=0.0,
                        old_pos=old_pos[u],
                        is_dummy=False,
                    )
                    keys[u] = (round(k_val, 6), old_pos[u], u)
                work[ci] = sorted(cur_col, key=lambda u: keys[u])

            cur_inv = _count_inversions(work)
            cur_dev = _gps_deviation(work)
            if cur_inv < best_inv or (cur_inv == best_inv and q_val > 0.0 and cur_dev < best_dev - 1e-6):
                best_inv = cur_inv
                best_dev = cur_dev
                best_snap = [list(col) for col in work]
        return best_snap

    # Always compare GPS-biased sweeps against lambda=mu=0 baseline (paper4_followup §2.2)
    base_snap = _run_sweeps(0.0)
    if not use_gps:
        return base_snap
    gps_snap = _run_sweeps(gps_reliability_q)
    inv_b, inv_g = _count_inversions(base_snap), _count_inversions(gps_snap)
    if inv_g < inv_b or (inv_g == inv_b and _gps_deviation(gps_snap) <= _gps_deviation(base_snap)):
        return gps_snap
    return base_snap


# ---------------------------------------------------------------------------
# Main Compiler Entrypoint
# ---------------------------------------------------------------------------


def compile_schematic(
    sheet: SchSheetData,
    gps_preds: Optional[Dict[str, np.ndarray]] = None,
    critic_fn: Optional[Callable[[SchSheetData], Tuple[float, np.ndarray]]] = None,
    sa_iters: int = 12,
) -> CompiledResult:
    """Compile an orthogonal schematic using Weave 6-tier fallback + 6-slot GPS + independent MATCH.

    When `gps_preds is None` and `critic_fn is None`, runs the deterministic
    topology-only Heuristic Baseline (also certified via independent MATCH!).
    """
    comps = sheet.components
    nets = sheet.nets
    n_c = len(comps)
    net_roles = {n.name: (n.is_power, n.is_gnd, n.is_neg_rail) for n in nets}

    # Pre-extract immutable electrical contract E* ONCE for fast per-stage MATCH certification
    expected_model: CanonicalNetlistModel = extract_expected_netlist(sheet)
    net_metas, nc_pin_refs, single_pin_labels, single_pin_powers = _extract_source_net_metadata(sheet)
    dag_info = extract_directed_flow_dag(sheet)
    dag_edges: List[Tuple[int, int]] = dag_info["dag_edges"]

    # Undirected signal adjacency for Sugiyama neighbor sweeps & local-tree grouping
    sig_neighbors: Dict[int, Set[int]] = {i: set() for i in range(n_c)}
    comp_nets: List[List[SchNetInfo]] = [[] for _ in range(n_c)]
    for net in nets:
        for ci in net.comp_indices:
            if 0 <= ci < n_c:
                comp_nets[ci].append(net)
        if not net.is_power and not net.is_gnd and len(net.comp_indices) <= 10:
            for a in net.comp_indices:
                for b in net.comp_indices:
                    if a != b and 0 <= a < n_c and 0 <= b < n_c:
                        sig_neighbors[a].add(b)

    # Precompute G5-invariant bridge axis hints from multi-pin IC pin sides
    ic_set = {i for i, c in enumerate(comps) if len(c.pins) >= 3}
    bridge_vert_hint: Dict[int, bool] = {}
    for ci, c in enumerate(comps):
        if len(c.pins) != 2:
            continue
        p0_n, p1_n = c.pins[0].net_name, c.pins[1].net_name
        n0 = next((n for n in nets if n.name == p0_n), None)
        n1 = next((n for n in nets if n.name == p1_n), None)
        if n0 is not None and n1 is not None and n0.net_id != n1.net_id:
            shared_ics = (set(n0.comp_indices) & set(n1.comp_indices)) & ic_set
            for ic_i in sorted(shared_ics):
                s0 = {sp.lib_side for sp in comps[ic_i].pins if sp.net_name == n0.name}
                s1 = {sp.lib_side for sp in comps[ic_i].pins if sp.net_name == n1.name}
                if ("L" in s0 and "L" in s1) or ("R" in s0 and "R" in s1):
                    bridge_vert_hint[ci] = True
                    break
                if ("T" in s0 and "T" in s1) or ("B" in s0 and "B" in s1):
                    bridge_vert_hint[ci] = False
                    break

    # ------------------------------------------------------------------
    # Helper: Build full certified sheet primitives with J(a) net cutting
    # ------------------------------------------------------------------
    def _route_and_build_sheet(
        cur_comps: List[CompiledComp],
        cur_block_rects: List[Tuple[float, float, float, float]],
        net_policy_logits_arr: Optional[np.ndarray],
        forced_policies: Optional[Dict[int, str]] = None,
        use_detour: bool = True,
        allow_cut_eval: bool = True,
    ) -> Optional[Tuple[SchSheetData, List[str]]]:
        comp_by_idx = {cc.idx: cc for cc in cur_comps}
        blocked_boxes = [cc.body_bbox for cc in cur_comps]

        # Build exact pin -> net_id ownership map & NC coordinate map
        pin_to_net_id: Dict[Tuple[int, str], int] = {}
        for nm in net_metas:
            for pr in nm.pin_refs:
                pin_to_net_id[pr] = nm.net_id

        all_pin_owner: Dict[Tuple[int, int], int] = {}
        for cc in cur_comps:
            for sp in cc.pins:
                pt = q_um(sp.x_mm, sp.y_mm)
                nid = pin_to_net_id.get((cc.idx, sp.number), -(cc.idx * 1000 + 1))
                all_pin_owner[pt] = nid

        compiled_nc_pts_mm: List[Tuple[float, float]] = []
        nc_pts_um: Set[Tuple[int, int]] = set()
        for ci, pnum in nc_pin_refs:
            cc = comp_by_idx.get(ci)
            if cc is None:
                continue
            sp = next((p for p in cc.pins if p.number == pnum), None)
            if sp is not None:
                compiled_nc_pts_mm.append((sp.x_mm, sp.y_mm))
                nc_pts_um.add(q_um(sp.x_mm, sp.y_mm))

        ledger = _OrthoGridLedger(all_pin_owner=all_pin_owner, nc_pts=nc_pts_um)
        all_wires_um: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        all_juncs_um: List[Tuple[int, int]] = []
        all_pwrs: List[SchPowerInst] = []
        all_labels: List[SchLabelInst] = []
        out_nets: List[SchNetInfo] = []
        chosen_policies: List[str] = ["direct_wire"] * len(net_metas)

        def _emit_label_at(pt_um: Tuple[int, int], rot_deg: float, kind: str, text: str) -> None:
            lx, ly = round(pt_um[0] / COORD_SCALE, 3), round(pt_um[1] / COORD_SCALE, 3)
            lw = max(2.54, len(text) * 0.92)
            tb = (lx, ly - 0.8, lx + lw, ly + 0.8) if rot_deg == 0.0 else (lx - lw, ly - 0.8, lx, ly + 0.8)
            all_labels.append(SchLabelInst(kind, text, lx, ly, rot_deg, tb))

        def _emit_power_at(pt_um: Tuple[int, int], nm: _NetMeta, pwr_val: str) -> None:
            fx, fy = round(pt_um[0] / COORD_SCALE, 3), round(pt_um[1] / COORD_SCALE, 3)
            is_down = nm.is_gnd or nm.is_neg_rail
            dy_flag = 2.0 if is_down else -2.0
            lw = max(2.54, len(pwr_val) * 0.9)
            tb = (fx - lw * 0.5, fy + (1.0 if is_down else -2.6), fx + lw * 0.5, fy + (2.6 if is_down else -1.0))
            all_pwrs.append(
                SchPowerInst(
                    lib_id=f"power:{pwr_val}",
                    ref="#PWR",
                    value=pwr_val,
                    is_power=nm.is_power,
                    is_gnd=nm.is_gnd,
                    is_neg_rail=nm.is_neg_rail,
                    is_pwr_flag=False,
                    x_mm=fx,
                    y_mm=fy,
                    rot_deg=0.0,
                    mirror=None,
                    dir_dx=0.0,
                    dir_dy=dy_flag,
                    text_bbox=tb,
                )
            )

        # Route shorter / lower-fanout direct nets first, then higher-fanout nets
        net_order = sorted(
            range(len(net_metas)),
            key=lambda i: (1 if (net_metas[i].is_power or net_metas[i].is_gnd) else 0, len(net_metas[i].pin_refs), i),
        )
        net_out_by_idx: Dict[int, SchNetInfo] = {}

        for net_i in net_order:
            nm = net_metas[net_i]
            pin_pts: List[Tuple[float, float, SchPinInst, int]] = []
            for ci, pnum in nm.pin_refs:
                cc = comp_by_idx.get(ci)
                if cc is None:
                    continue
                sp = next((p for p in cc.pins if p.number == pnum), None)
                if sp is not None:
                    pin_pts.append((sp.x_mm, sp.y_mm, sp, ci))

            if not pin_pts:
                continue

            # Case 1: Net carries source power symbols -> local_power_flag per pin (preserving exact power values & extra labels!)
            if nm.explicit_powers and (nm.is_power or nm.is_gnd or len(nm.explicit_powers) >= 1 and len(pin_pts) >= 2):
                pol = "local_power_flag"
                chosen_policies[net_i] = pol
                primary_pwr = nm.explicit_powers[0]
                is_down = nm.is_gnd or nm.is_neg_rail
                p_dir = 1 if is_down else -1
                net_segs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
                net_anchors: List[Tuple[int, int]] = []
                pin_pts_um = [q_um(px, py) for px, py, _, _ in pin_pts]
                first_anchor: Optional[Tuple[int, int]] = None
                for idx_p, (px, py, sp, _) in enumerate(pin_pts):
                    segs, end_pt, _ = _find_legal_stub(nm.net_id, sp, ledger, prefer_vertical_dir=p_dir, length_mm=5.08, blocked_boxes=blocked_boxes)
                    net_segs.extend(segs)
                    net_anchors.append(end_pt)
                    _emit_power_at(end_pt, nm, primary_pwr)
                    if idx_p == 0:
                        first_anchor = end_pt
                # Preserve any additional power symbol aliases or explicit labels on this net (A* == A'!)
                if first_anchor is not None:
                    for extra_pw in nm.explicit_powers[1:]:
                        _emit_power_at(first_anchor, nm, extra_pw)
                    for lkind, ltext in nm.explicit_labels:
                        _emit_label_at(first_anchor, 0.0, lkind, ltext)
                norm_segs, norm_juncs = _normalize_same_net_segments(net_segs, mandatory_pts=pin_pts_um + net_anchors)
                ledger.commit_net(nm.net_id, norm_segs, norm_juncs, anchor_pts_um=pin_pts_um + net_anchors)
                all_wires_um.extend(norm_segs)
                all_juncs_um.extend(norm_juncs)
                net_out_by_idx[net_i] = SchNetInfo(
                    net_id=nm.net_id, name=nm.name, is_power=nm.is_power, is_gnd=nm.is_gnd, is_neg_rail=nm.is_neg_rail,
                    pin_refs=list(nm.pin_refs), comp_indices=list(nm.comp_indices),
                    wire_cluster_ids={nm.net_id + 1}, label_count=len(nm.explicit_labels),
                    power_flag_count=len(pin_pts), policy=pol,
                    pin_wire_cluster_ids={nm.net_id + 1}, annotation_count=len(nm.explicit_labels), needs_cut=False,
                )
                continue

            # Case 2: Single-pin explicitly named net (preserve exact label/power without routing)
            if len(pin_pts) == 1:
                px, py, sp, _ = pin_pts[0]
                segs, end_pt, rot = _find_legal_stub(nm.net_id, sp, ledger, prefer_vertical_dir=None, length_mm=5.08, blocked_boxes=blocked_boxes)
                for lkind, ltext in nm.explicit_labels:
                    _emit_label_at(end_pt, rot, lkind, ltext)
                for pval in nm.explicit_powers:
                    _emit_power_at(end_pt, nm, pval)
                p_um = q_um(px, py)
                norm_segs, norm_juncs = _normalize_same_net_segments(segs, mandatory_pts=[p_um, end_pt])
                ledger.commit_net(nm.net_id, norm_segs, norm_juncs, anchor_pts_um=[p_um, end_pt])
                all_wires_um.extend(norm_segs)
                all_juncs_um.extend(norm_juncs)
                pol = "local_power_flag" if nm.explicit_powers else "net_label"
                chosen_policies[net_i] = pol
                net_out_by_idx[net_i] = SchNetInfo(
                    net_id=nm.net_id, name=nm.name, is_power=nm.is_power, is_gnd=nm.is_gnd, is_neg_rail=nm.is_neg_rail,
                    pin_refs=list(nm.pin_refs), comp_indices=list(nm.comp_indices),
                    wire_cluster_ids={nm.net_id + 1}, label_count=len(nm.explicit_labels),
                    power_flag_count=len(nm.explicit_powers), policy=pol,
                    pin_wire_cluster_ids={nm.net_id + 1}, annotation_count=len(nm.explicit_labels), needs_cut=False,
                )
                continue

            # Case 3: Multi-pin signal (or label-only power) net -> Local-Tree Cut Decision via J(a)!
            # Partition pins into spatial/block local trees (< 45 mm within same block)
            local_groups: List[List[Tuple[float, float, SchPinInst, int]]] = []
            by_blk: Dict[int, List[Tuple[float, float, SchPinInst, int]]] = defaultdict(list)
            for item in pin_pts:
                by_blk[comp_by_idx[item[3]].block_id].append(item)
            for bid in sorted(by_blk.keys()):
                items_b = by_blk[bid]
                # Connected components under 45 mm spatial distance inside block
                used_b = [False] * len(items_b)
                for i in range(len(items_b)):
                    if used_b[i]:
                        continue
                    grp = [items_b[i]]
                    used_b[i] = True
                    q_g = [i]
                    while q_g:
                        u = q_g.pop()
                        ux, uy = items_b[u][0], items_b[u][1]
                        for v in range(len(items_b)):
                            if not used_b[v] and math.hypot(items_b[v][0] - ux, items_b[v][1] - uy) <= 45.0:
                                used_b[v] = True
                                grp.append(items_b[v])
                                q_g.append(v)
                    local_groups.append(grp)

            # Can ONLY legally cut when the net ALREADY has an explicit name mapping (paper4_followup §1.3!)
            # AND there are >= 2 local trees!
            can_cut = nm.has_explicit_name and (len(local_groups) >= 2)
            # Plan direct_wire candidate
            direct_plan = _plan_orthogonal_tree(
                nm.net_id, [(p[0], p[1], p[2]) for p in pin_pts], blocked_boxes, ledger, use_detour=use_detour
            )

            # Plan cut candidate (per-local-tree wiring + 1 explicit label stub per local tree)
            cut_plan: Optional[Dict[str, Any]] = None
            if can_cut and allow_cut_eval:
                cut_segs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
                cut_juncs: List[Tuple[int, int]] = []
                cut_anchors: List[Tuple[Tuple[int, int], float]] = []
                cut_len = 0.0
                cut_bends = 0
                cut_cross = 0
                cut_occ = 0.0
                cut_ok = True
                for grp in local_groups:
                    if len(grp) >= 2:
                        gp = _plan_orthogonal_tree(
                            nm.net_id, [(g[0], g[1], g[2]) for g in grp], blocked_boxes, ledger, use_detour=use_detour
                        )
                        if gp is None:
                            cut_ok = False
                            break
                        cut_segs.extend(gp["segs_um"])
                        cut_juncs.extend(gp["juncs_um"])
                        cut_len += gp["length_steps"]
                        cut_bends += gp["bends"]
                        cut_cross += gp["crossings"]
                        cut_occ += gp["occ_sq"]
                    st_segs, st_pt, st_rot = _find_legal_stub(nm.net_id, grp[0][2], ledger, length_mm=5.08, blocked_boxes=blocked_boxes)
                    cut_segs.extend(st_segs)
                    cut_len += sum((abs(b[0] - a[0]) + abs(b[1] - a[1])) / (SCH_GRID_MM * COORD_SCALE) for a, b in st_segs)
                    cut_anchors.append((st_pt, st_rot))
                if cut_ok:
                    cut_plan = {
                        "segs_um": cut_segs,
                        "juncs_um": cut_juncs,
                        "anchors": cut_anchors,
                        "length_steps": cut_len,
                        "bends": cut_bends,
                        "crossings": cut_cross,
                        "occ_sq": cut_occ,
                    }

            # Evaluate J(a) with 4-point hysteresis (paper4_followup §1.3)
            delta_val = 0.0
            if net_policy_logits_arr is not None and net_i < len(net_policy_logits_arr):
                delta_val = float(net_policy_logits_arr[net_i, 1] - net_policy_logits_arr[net_i, 0])

            force_pol = forced_policies.get(net_i) if forced_policies else None
            choose_cut = False
            if force_pol == "net_label" and cut_plan is not None:
                choose_cut = True
            elif force_pol == "direct_wire" and direct_plan is not None:
                choose_cut = False
            elif direct_plan is None and cut_plan is not None:
                choose_cut = True
            elif direct_plan is not None and cut_plan is not None:
                j_direct = compute_net_cut_cost(
                    length_steps=direct_plan["length_steps"],
                    bends=direct_plan["bends"],
                    crossings=direct_plan["crossings"],
                    added_labels=1 if nm.explicit_labels else 0,
                    broken_local_trees=0,
                    channel_occ_sq=direct_plan["occ_sq"],
                    island_jumps=0,
                    delta_logit=delta_val,
                    is_cut=False,
                )
                j_cut = compute_net_cut_cost(
                    length_steps=cut_plan["length_steps"],
                    bends=cut_plan["bends"],
                    crossings=cut_plan["crossings"],
                    added_labels=len(local_groups),
                    broken_local_trees=(1 if nm.is_protected_local else 0),
                    channel_occ_sq=cut_plan["occ_sq"],
                    island_jumps=max(0, len(local_groups) - 1),
                    delta_logit=delta_val,
                    is_cut=True,
                )
                choose_cut = should_cut_net(j_direct, j_cut, hysteresis=4.0)
            elif direct_plan is None and cut_plan is None:
                # If explicit name exists, fall back to per-pin legal stubs + labels; otherwise routing infeasible!
                if nm.has_explicit_name:
                    per_pin_segs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
                    per_pin_anchors: List[Tuple[Tuple[int, int], float]] = []
                    for _, _, sp, _ in pin_pts:
                        st_segs, st_pt, st_rot = _find_legal_stub(nm.net_id, sp, ledger, length_mm=2.54, blocked_boxes=blocked_boxes)
                        per_pin_segs.extend(st_segs)
                        per_pin_anchors.append((st_pt, st_rot))
                    cut_plan = {"segs_um": per_pin_segs, "juncs_um": [], "anchors": per_pin_anchors}
                    choose_cut = True
                else:
                    return None

            if choose_cut and cut_plan is not None:
                pol = "net_label"
                chosen_policies[net_i] = pol
                primary_lbl = nm.explicit_labels[0] if nm.explicit_labels else None
                primary_pwr = nm.explicit_powers[0] if nm.explicit_powers else None
                for a_idx, (a_pt, a_rot) in enumerate(cut_plan["anchors"]):
                    if primary_lbl is not None:
                        _emit_label_at(a_pt, a_rot, primary_lbl[0], primary_lbl[1])
                    elif primary_pwr is not None:
                        _emit_power_at(a_pt, nm, primary_pwr)
                    if a_idx == 0:
                        for extra_l in nm.explicit_labels[1:]:
                            _emit_label_at(a_pt, a_rot, extra_l[0], extra_l[1])
                        if primary_lbl is not None:
                            for extra_p in nm.explicit_powers:
                                _emit_power_at(a_pt, nm, extra_p)
                        else:
                            for extra_p in nm.explicit_powers[1:]:
                                _emit_power_at(a_pt, nm, extra_p)
                pin_pts_um = [q_um(p[0], p[1]) for p in pin_pts]
                anc_pts_um = [a_pt for a_pt, _ in cut_plan["anchors"]]
                norm_segs, norm_juncs = _normalize_same_net_segments(cut_plan["segs_um"], mandatory_pts=pin_pts_um + anc_pts_um)
                ledger.commit_net(nm.net_id, norm_segs, norm_juncs, anchor_pts_um=pin_pts_um + anc_pts_um)
                all_wires_um.extend(norm_segs)
                all_juncs_um.extend(norm_juncs)
                net_out_by_idx[net_i] = SchNetInfo(
                    net_id=nm.net_id, name=nm.name, is_power=nm.is_power, is_gnd=nm.is_gnd, is_neg_rail=nm.is_neg_rail,
                    pin_refs=list(nm.pin_refs), comp_indices=list(nm.comp_indices),
                    wire_cluster_ids={nm.net_id + 1}, label_count=len(cut_plan["anchors"]),
                    power_flag_count=0, policy=pol,
                    pin_wire_cluster_ids=set(range(1, len(cut_plan["anchors"]) + 1)),
                    annotation_count=len(cut_plan["anchors"]), needs_cut=True,
                )
            else:
                assert direct_plan is not None
                pol = "direct_wire"
                chosen_policies[net_i] = pol
                net_segs = list(direct_plan["segs_um"])
                pin_pts_um = [q_um(p[0], p[1]) for p in pin_pts]
                anc_pts_um: List[Tuple[int, int]] = []
                # Preserve exact explicit scoped labels/power symbols on direct-wired nets (A* == A'!)
                if nm.explicit_labels or nm.explicit_powers:
                    st_segs, st_pt, st_rot = _find_legal_stub(nm.net_id, pin_pts[0][2], ledger, length_mm=2.54, blocked_boxes=blocked_boxes)
                    test_segs, test_juncs = _normalize_same_net_segments(
                        net_segs + st_segs, mandatory_pts=pin_pts_um + [st_pt]
                    )
                    if all(not ledger.segment_illegal(nm.net_id, a, b) for a, b in test_segs):
                        norm_segs, norm_juncs = test_segs, test_juncs
                        label_pt, label_rot = st_pt, st_rot
                    else:
                        # Attach label directly on pin[0] without extra stub segment (100% legal!)
                        norm_segs, norm_juncs = direct_plan["segs_um"], direct_plan["juncs_um"]
                        label_pt, label_rot = pin_pts_um[0], 0.0
                    anc_pts_um.append(label_pt)
                    for lkind, ltext in nm.explicit_labels:
                        _emit_label_at(label_pt, label_rot, lkind, ltext)
                    for pval in nm.explicit_powers:
                        _emit_power_at(label_pt, nm, pval)
                else:
                    norm_segs, norm_juncs = direct_plan["segs_um"], direct_plan["juncs_um"]
                ledger.commit_net(nm.net_id, norm_segs, norm_juncs, anchor_pts_um=pin_pts_um + anc_pts_um)
                all_wires_um.extend(norm_segs)
                all_juncs_um.extend(norm_juncs)
                net_out_by_idx[net_i] = SchNetInfo(
                    net_id=nm.net_id, name=nm.name, is_power=nm.is_power, is_gnd=nm.is_gnd, is_neg_rail=nm.is_neg_rail,
                    pin_refs=list(nm.pin_refs), comp_indices=list(nm.comp_indices),
                    wire_cluster_ids={nm.net_id + 1}, label_count=len(nm.explicit_labels),
                    power_flag_count=len(nm.explicit_powers), policy=pol,
                    pin_wire_cluster_ids={nm.net_id + 1}, annotation_count=len(nm.explicit_labels), needs_cut=False,
                )

        # Preserve single-pin labels/power symbols that were not part of sheet.nets
        for (ci, pnum), lbls in single_pin_labels.items():
            cc = comp_by_idx.get(ci)
            if cc is None:
                continue
            sp = next((p for p in cc.pins if p.number == pnum), None)
            if sp is not None:
                pt = q_um(sp.x_mm, sp.y_mm)
                for lkind, ltext in lbls:
                    _emit_label_at(pt, 0.0, lkind, ltext)
        for (ci, pnum), pwrs in single_pin_powers.items():
            cc = comp_by_idx.get(ci)
            if cc is None:
                continue
            sp = next((p for p in cc.pins if p.number == pnum), None)
            if sp is not None:
                pt = q_um(sp.x_mm, sp.y_mm)
                dummy_nm = _NetMeta(-1, pwrs[0], True, False, False, [], [], [], pwrs, True, False)
                for pval in pwrs:
                    _emit_power_at(pt, dummy_nm, pval)

        out_nets = [net_out_by_idx[i] for i in range(len(net_metas)) if i in net_out_by_idx]

        # Build output SchCompInst list preserving original indices & stable instance_ids
        out_comps: List[SchCompInst] = []
        for cc in cur_comps:
            orig = comps[cc.idx]
            out_comps.append(
                SchCompInst(
                    idx=orig.idx, instance_id=orig.instance_id, ref=orig.ref, value=orig.value,
                    lib_id=orig.lib_id, category=orig.category, unit=orig.unit,
                    x_mm=cc.x_mm, y_mm=cc.y_mm, rot_deg=cc.rot_deg, mirror=cc.mirror,
                    is_multi_unit=orig.is_multi_unit, is_polarized=orig.is_polarized,
                    val_feats=orig.val_feats, body_bbox=cc.body_bbox, full_bbox=cc.full_bbox,
                    ref_text_bbox=cc.ref_text_bbox, val_text_bbox=cc.val_text_bbox,
                    pins=cc.pins, lib_body_w_mm=orig.lib_body_w_mm, lib_body_h_mm=orig.lib_body_h_mm,
                    lib_pin_side_fracs=orig.lib_pin_side_fracs, lib_pin_elec_fracs=orig.lib_pin_elec_fracs,
                    pin_span_mm=orig.pin_span_mm, body_thickness_mm=orig.body_thickness_mm,
                    block_id=cc.block_id,
                )
            )

        all_wires_mm = [
            (round(a[0] / COORD_SCALE, 3), round(a[1] / COORD_SCALE, 3),
             round(b[0] / COORD_SCALE, 3), round(b[1] / COORD_SCALE, 3))
            for a, b in all_wires_um
        ]
        all_juncs_mm = [
            (round(pt[0] / COORD_SCALE, 3), round(pt[1] / COORD_SCALE, 3))
            for pt in sorted(set(all_juncs_um))
        ]

        max_x = max([cc.full_bbox[2] for cc in cur_comps] + [297.0]) + 25.0
        max_y = max([cc.full_bbox[3] for cc in cur_comps] + [210.0]) + 25.0
        built = SchSheetData(
            path=sheet.path,
            paper_w_mm=max(297.0, max_x),
            paper_h_mm=max(210.0, max_y),
            components=out_comps,
            power_symbols=all_pwrs,
            labels=all_labels,
            wire_segs=all_wires_mm,
            junctions=all_juncs_mm,
            no_connects=compiled_nc_pts_mm,
            block_rects=list(cur_block_rects),
            subsheet_rects=[],
            nets=out_nets,
        )
        return built, chosen_policies

    # ------------------------------------------------------------------
    # Helper: Placement for one Weave stage (returns None on ANY collision!)
    # ------------------------------------------------------------------
    def _place_stage(stage_name: str) -> Optional[Tuple[List[CompiledComp], List[Tuple[float, float, float, float]], Optional[np.ndarray]]]:
        cfg = STAGE_CONFIGS[stage_name]
        use_gps = (gps_preds is not None) and bool(cfg["use_gps"])
        wide_scale = float(cfg["wide_scale"])

        if use_gps and gps_preds is not None:
            flow_coords = gps_preds["flow_coords"][:n_c]
            pin_axis_logits = gps_preds["pin_axis_logits"][:n_c]
            net_pol_logits = gps_preds["net_policy_logits"][n_c : n_c + len(nets)]
            slot_prior = gps_preds["slot_prior"][:n_c]
            block_ids = _acyclic_block_merge(
                n_c, nets, dag_edges, gps_preds.get("block_pair_logits"), max_block_size=16
            )
        else:
            # Heuristic-only / wideDAG fallback
            flow_coords = np.zeros((n_c, 2), dtype=np.float32)
            for i, c in enumerate(comps):
                flow_coords[i, 0] = 0.15 if c.category == "CONN" else (0.50 if len(c.pins) >= 4 else 0.55)
            pin_axis_logits = np.zeros((n_c, 8), dtype=np.float32)
            net_pol_logits = None
            slot_prior = np.zeros((n_c, 8), dtype=np.float32)
            ic_conns = [i for i, c in enumerate(comps) if len(c.pins) >= 4]
            block_ids = [0] * n_c
            if ic_conns:
                for i in range(n_c):
                    if i in ic_conns:
                        block_ids[i] = ic_conns.index(i)
                    else:
                        best_ic, best_sh = 0, -1
                        my_nets = {n.net_id for n in comp_nets[i] if not n.is_power and not n.is_gnd}
                        for ic_k, ic_i in enumerate(ic_conns):
                            ic_nets = {n.net_id for n in comp_nets[ic_i] if not n.is_power and not n.is_gnd}
                            sh = len(my_nets & ic_nets)
                            if sh > best_sh:
                                best_sh = sh
                                best_ic = ic_k
                        block_ids[i] = best_ic

        # Extract Weave pattern reservations (disabled progressively across fallback tiers)
        patterns = _extract_weave_patterns(sheet, cfg, dag_edges) if (gps_preds is not None) else {}
        # Ensure pattern members join their anchor's block so they stay cleanly localized
        for ci, pinfo in patterns.items():
            anc = pinfo.get("anchor", -1)
            if 0 <= anc < n_c:
                block_ids[ci] = block_ids[anc]

        blocks: Dict[int, List[int]] = defaultdict(list)
        for i, b in enumerate(block_ids):
            blocks[b].append(i)

        block_order = sorted(
            blocks.keys(),
            key=lambda b: (
                float(np.mean([flow_coords[i, 0] for i in blocks[b]])),
                -float(np.mean([flow_coords[i, 1] for i in blocks[b]])),
                b,
            ),
        )

        # Symbol-invariant poses (100% G5 invariant!)
        poses: List[Tuple[float, Optional[str]]] = []
        for i, c in enumerate(comps):
            if use_gps:
                axis_intent = int(np.argmax(pin_axis_logits[i, :5]))
                pol_flip = int(np.argmax(pin_axis_logits[i, 5:7]))
                sug_mir = bool(pin_axis_logits[i, 7] > 0.0)
            else:
                has_pwr = any(net_roles.get(sp.net_name, (False, False, False))[0] for sp in c.pins)
                has_gnd = any(net_roles.get(sp.net_name, (False, False, False))[1] for sp in c.pins)
                axis_intent = 2 if has_gnd else (1 if has_pwr else 0)
                pol_flip = 0
                sug_mir = False
            # Pattern overrides for dividers & shunts (still 100% G5 invariant!)
            pinfo = patterns.get(i)
            if pinfo is not None and len(c.pins) == 2:
                role = pinfo["role"]
                if role in ("divider_hi", "divider_lo", "shunt_decouple", "shunt_pullup", "shunt_pulldown"):
                    axis_intent = 2 if role in ("divider_lo", "shunt_pulldown") else 1
                elif role in ("local_fb", "remote_fb"):
                    axis_intent = 0
            poses.append(
                choose_symbol_invariant_pose(
                    c, axis_intent, pol_flip, sug_mir, net_roles,
                    bridge_prefer_vertical=bridge_vert_hint.get(i),
                )
            )

        compiled_comps: List[Optional[CompiledComp]] = [None] * n_c
        placed_boxes: List[Tuple[float, float, float, float]] = []
        min_pad = round(2.54 * min(1.5, wide_scale), 3)

        def _has_collision(cand_cc: CompiledComp) -> bool:
            check_boxes = [cand_cc.full_bbox, cand_cc.ref_text_bbox, cand_cc.val_text_bbox]
            for bx in check_boxes:
                for ob in placed_boxes:
                    if _bboxes_overlap(bx, ob, pad=min_pad):
                        return True
            return False

        def _commit_comp(cand_cc: CompiledComp) -> None:
            compiled_comps[cand_cc.idx] = cand_cc
            placed_boxes.append(cand_cc.full_bbox)
            placed_boxes.append(cand_cc.ref_text_bbox)
            placed_boxes.append(cand_cc.val_text_bbox)

        def _find_free_slot(
            c_obj: SchCompInst,
            bx: float,
            by: float,
            rot: float,
            mir: Optional[str],
            bid: int,
            max_rings: int = 24,
        ) -> Optional[CompiledComp]:
            """Find strictly collision-free slot; returns None on exhaustion (NEVER force-commits!)."""
            cand0 = _recompute_comp_geometry(c_obj, bx, by, rot, mir, bid)
            if not _has_collision(cand0):
                return cand0
            step_base = _snap(5.08 * wide_scale)
            for ring in range(1, max_rings + 1):
                st = ring * step_base
                offsets = (
                    (0.0, st), (0.0, -st), (st, 0.0), (-st, 0.0),
                    (st, st), (-st, st), (st, -st), (-st, -st),
                    (st, 0.5 * st), (-st, 0.5 * st), (0.5 * st, st), (0.5 * st, -st),
                )
                for ox, oy in offsets:
                    cand = _recompute_comp_geometry(c_obj, _snap(bx + ox), _snap(by + oy), rot, mir, bid)
                    if not _has_collision(cand):
                        return cand
            return None

        cur_blk_x = 30.48
        cur_blk_y = 35.56
        row_max_h = 0.0
        max_row_w = max(260.0, min(460.0, (140.0 + n_c * 3.6) * wide_scale))
        block_rects: List[Tuple[float, float, float, float]] = []

        for blk_id in block_order:
            members = blocks[blk_id]
            # Split block into core Sugiyama members vs pattern-reserved satellites
            core_members = [m for m in members if m not in patterns]
            pat_members = [m for m in members if m in patterns]
            if not core_members:
                core_members = list(members)
                pat_members = []

            bx_start = cur_blk_x
            by_start = cur_blk_y
            block_pin_by_net: Dict[str, List[SchPinInst]] = defaultdict(list)

            if gps_preds is None:
                # Heuristic baseline: simple anchor + row-col grid without Sugiyama or pin alignment
                members_sorted = sorted(members, key=lambda i: (-len(comps[i].pins), i))
                anchor_i = members_sorted[0]
                anc_half_w = 0.5 * comps[anchor_i].lib_body_w_mm
                anc_half_h = 0.5 * comps[anchor_i].lib_body_h_mm
                anc_x = _snap(bx_start + max(25.40, anc_half_w + 15.24) * wide_scale)
                anc_y = _snap(by_start + max(20.32, anc_half_h + 12.70) * wide_scale)
                anc_cc = _find_free_slot(comps[anchor_i], anc_x, anc_y, poses[anchor_i][0], poses[anchor_i][1], blk_id, max_rings=32)
                if anc_cc is None:
                    return None
                _commit_comp(anc_cc)
                for idx_m, mi in enumerate(members_sorted[1:]):
                    col = idx_m % 4
                    row = idx_m // 4
                    base_x = _snap(bx_start + col * 25.40 * wide_scale)
                    base_y = _snap(anc_y + anc_half_h + (17.78 + row * 17.78) * wide_scale)
                    cc = _find_free_slot(comps[mi], base_x, base_y, poses[mi][0], poses[mi][1], blk_id, max_rings=32)
                    if cc is None:
                        return None
                    _commit_comp(cc)
            else:
                # Full Weave + 6-Slot SchLayoutGPS Sugiyama placement!
                # First place multi-pin anchors / Sugiyama layered core
                cols = _sugiyama_layer_and_order(
                    core_members, dag_edges, sig_neighbors, flow_coords, use_gps=use_gps, gps_reliability_q=0.85
                )
                # Order placement: largest multi-pin anchor first inside its Sugiyama column, then column neighbors!
                col_x_cur = bx_start
                col_x_centers: List[float] = []
                # Pre-estimate width of each Sugiyama column (body + text + flags + decoded gap!)
                col_widths: List[float] = []
                for col in cols:
                    w_max = 20.32
                    for u in col:
                        tmp = _recompute_comp_geometry(comps[u], 0.0, 0.0, poses[u][0], poses[u][1], blk_id)
                        ubw = max(tmp.full_bbox[2] - tmp.full_bbox[0], tmp.ref_text_bbox[2] - tmp.ref_text_bbox[0])
                        gap_x = decode_slot_spacing_mm(float(slot_prior[u, 6])) if use_gps else 10.16
                        w_max = max(w_max, ubw + gap_x)
                    col_widths.append(w_max * wide_scale)

                for cw in col_widths:
                    col_x_centers.append(_snap(col_x_cur + 0.5 * cw))
                    col_x_cur = _snap(col_x_cur + cw + 12.70 * wide_scale)

                # Flatten placement order: multi-pin ICs first (establishing pin coordinates!), then remaining core
                core_with_col: List[Tuple[int, int, int]] = []
                for c_idx, col in enumerate(cols):
                    for r_idx, u in enumerate(col):
                        core_with_col.append((0 if len(comps[u].pins) >= 4 else 1, -len(comps[u].pins), c_idx * 1000 + r_idx))
                flat_order: List[Tuple[int, int, int]] = []
                for c_idx, col in enumerate(cols):
                    for r_idx, u in enumerate(col):
                        flat_order.append((u, c_idx, r_idx))
                flat_order.sort(key=lambda t: (0 if len(comps[t[0]].pins) >= 4 else 1, -len(comps[t[0]].pins), t[1], t[2]))

                # Place core members with exact pin-side alignment + P0 decoded spacing!
                for u, c_idx, r_idx in flat_order:
                    c_obj = comps[u]
                    rot_m, mir_m = poses[u]
                    spacing_x = _snap(decode_slot_spacing_mm(float(slot_prior[u, 6])) * wide_scale) if use_gps else _snap(7.62 * wide_scale)
                    spacing_y = _snap(decode_slot_spacing_mm(float(slot_prior[u, 7])) * wide_scale) if use_gps else _snap(7.62 * wide_scale)

                    shared_pins: List[SchPinInst] = []
                    for sp in c_obj.pins:
                        if sp.net_name in block_pin_by_net and not net_roles.get(sp.net_name, (False, False, False))[1]:
                            shared_pins.extend(block_pin_by_net[sp.net_name])
                    if not shared_pins:
                        for sp in c_obj.pins:
                            if sp.net_name in block_pin_by_net:
                                shared_pins.extend(block_pin_by_net[sp.net_name])

                    if shared_pins and len(c_obj.pins) <= 3:
                        # Align directly opposite best connected pin (minimizing Manhattan wirelength!)
                        target_pin = shared_pins[0]
                        side = target_pin.sheet_side
                        dx_dir = -1.0 if side == "L" else (1.0 if side == "R" else 0.0)
                        dy_dir = -1.0 if side == "T" else (1.0 if side == "B" else 0.0)
                        if dx_dir == 0.0 and dy_dir == 0.0:
                            dx_dir = 1.0
                        base_x = _snap(target_pin.x_mm + dx_dir * (spacing_x + 5.08))
                        base_y = _snap(target_pin.y_mm + dy_dir * (spacing_y + 5.08))
                        tmp_cc = _recompute_comp_geometry(c_obj, base_x, base_y, rot_m, mir_m, blk_id)
                        m_pin = next((p for p in tmp_cc.pins if p.net_name == target_pin.net_name), None)
                        if m_pin is not None:
                            if abs(dx_dir) > 0.5:
                                base_y = _snap(base_y + (target_pin.y_mm - m_pin.y_mm))
                            else:
                                base_x = _snap(base_x + (target_pin.x_mm - m_pin.x_mm))
                    else:
                        base_x = col_x_centers[c_idx]
                        base_y = _snap(by_start + 20.32 * wide_scale + r_idx * (17.78 + 0.5 * spacing_y) * wide_scale)

                    cc = _find_free_slot(c_obj, base_x, base_y, rot_m, mir_m, blk_id, max_rings=28)
                    if cc is None:
                        return None
                    _commit_comp(cc)
                    for sp in cc.pins:
                        if sp.net_name:
                            block_pin_by_net[sp.net_name].append(sp)

                # Place pattern-reserved satellites (dividers, feedback, shunts) right beside their anchor pins!
                # Order: divider_hi -> divider_lo -> local_fb -> remote_fb -> shunts
                pat_prio = {"divider_hi": 0, "divider_lo": 1, "local_fb": 2, "remote_fb": 3, "shunt_pullup": 4, "shunt_pulldown": 5, "shunt_decouple": 6}
                pat_members.sort(key=lambda m: (pat_prio.get(patterns[m]["role"], 9), m))
                for mi in pat_members:
                    pinfo = patterns[mi]
                    role = pinfo["role"]
                    anc_i = pinfo.get("anchor", -1)
                    anc_cc = compiled_comps[anc_i] if (0 <= anc_i < n_c) else None
                    c_obj = comps[mi]
                    rot_m, mir_m = poses[mi]
                    spacing_x = _snap(decode_slot_spacing_mm(float(slot_prior[mi, 6])) * wide_scale) if use_gps else _snap(7.62 * wide_scale)
                    spacing_y = _snap(decode_slot_spacing_mm(float(slot_prior[mi, 7])) * wide_scale) if use_gps else _snap(7.62 * wide_scale)

                    if anc_cc is None:
                        base_x, base_y = _snap(bx_start + 20.32), _snap(by_start + 20.32)
                    elif role in ("local_fb", "remote_fb"):
                        # Feedback lane cleanly ABOVE anchor IC body!
                        base_x = _snap(0.5 * (anc_cc.body_bbox[0] + anc_cc.body_bbox[2]))
                        base_y = _snap(anc_cc.full_bbox[1] - (10.16 + 0.5 * spacing_y) * wide_scale)
                    elif role == "divider_hi":
                        mid_net = pinfo.get("mid_net", "")
                        t_pin = next((p for p in anc_cc.pins if p.net_name == mid_net), None)
                        if t_pin is not None:
                            dx_s = -1.0 if t_pin.sheet_side == "L" else 1.0
                            base_x = _snap(t_pin.x_mm + dx_s * (spacing_x + 5.08))
                            base_y = _snap(t_pin.y_mm - 7.62)
                        else:
                            base_x = _snap(anc_cc.full_bbox[2] + spacing_x + 5.08)
                            base_y = _snap(anc_cc.y_mm - 7.62)
                    elif role == "divider_lo":
                        hi_cc = compiled_comps[pinfo.get("pair", -1)] if (0 <= pinfo.get("pair", -1) < n_c) else None
                        if hi_cc is not None:
                            base_x = hi_cc.x_mm
                            base_y = _snap(hi_cc.full_bbox[3] + 10.16)
                        else:
                            base_x = _snap(anc_cc.full_bbox[2] + spacing_x + 5.08)
                            base_y = _snap(anc_cc.y_mm + 7.62)
                    elif role in ("shunt_pullup", "shunt_pulldown"):
                        snet_name = pinfo.get("sig_net", "")
                        t_pin = next((p for p in anc_cc.pins if p.net_name == snet_name), None)
                        if t_pin is not None:
                            dx_s = -1.0 if t_pin.sheet_side == "L" else (1.0 if t_pin.sheet_side == "R" else 0.0)
                            dy_s = -1.0 if role == "shunt_pullup" else 1.0
                            base_x = _snap(t_pin.x_mm + dx_s * (spacing_x + 5.08))
                            base_y = _snap(t_pin.y_mm + dy_s * 7.62)
                        else:
                            base_x = _snap(anc_cc.full_bbox[2] + spacing_x + 5.08)
                            base_y = _snap(anc_cc.y_mm + (-10.16 if role == "shunt_pullup" else 10.16))
                    else:
                        # shunt_decouple: cluster cleanly above/beside anchor IC's power rail corner
                        base_x = _snap(anc_cc.full_bbox[0] - spacing_x - 5.08)
                        base_y = _snap(anc_cc.full_bbox[1] - 5.08)

                    cc = _find_free_slot(c_obj, base_x, base_y, rot_m, mir_m, blk_id, max_rings=28)
                    if cc is None:
                        return None
                    _commit_comp(cc)
                    for sp in cc.pins:
                        if sp.net_name:
                            block_pin_by_net[sp.net_name].append(sp)

            blk_comps = [compiled_comps[m] for m in members if compiled_comps[m] is not None]
            bx0 = min(cc.full_bbox[0] for cc in blk_comps) - 7.62
            by0 = min(cc.full_bbox[1] for cc in blk_comps) - 7.62
            bx1 = max(cc.full_bbox[2] for cc in blk_comps) + 7.62
            by1 = max(cc.full_bbox[3] for cc in blk_comps) + 7.62
            block_rects.append((round(bx0, 3), round(by0, 3), round(bx1, 3), round(by1, 3)))

            bh = by1 - by0
            row_max_h = max(row_max_h, bh)
            cur_blk_x = _snap(bx1 + 17.78 * wide_scale)
            if cur_blk_x - 30.48 > max_row_w:
                cur_blk_x = 30.48
                cur_blk_y = _snap(cur_blk_y + row_max_h + 20.32 * wide_scale)
                row_max_h = 0.0

        final_comps: List[CompiledComp] = [cc for cc in compiled_comps if cc is not None]
        if len(final_comps) != n_c:
            return None

        # Shift all components so min_x >= 25.4 mm, min_y >= 25.4 mm cleanly
        if final_comps:
            min_x = min(cc.full_bbox[0] for cc in final_comps)
            min_y = min(cc.full_bbox[1] for cc in final_comps)
            shift_x = _snap(25.4 - min_x) if min_x < 20.0 else 0.0
            shift_y = _snap(25.4 - min_y) if min_y < 20.0 else 0.0
            if abs(shift_x) > 0.1 or abs(shift_y) > 0.1:
                final_comps = [
                    _recompute_comp_geometry(
                        comps[cc.idx], cc.x_mm + shift_x, cc.y_mm + shift_y, cc.rot_deg, cc.mirror, cc.block_id
                    )
                    for cc in final_comps
                ]
                block_rects = [(round(x0 + shift_x, 3), round(y0 + shift_y, 3), round(x1 + shift_x, 3), round(y1 + shift_y, 3)) for x0, y0, x1, y1 in block_rects]

        # Verify hard zero-overlap across ALL component bodies
        for i in range(len(final_comps)):
            ax0, ay0, ax1, ay1 = final_comps[i].body_bbox
            for j in range(i + 1, len(final_comps)):
                bx0, by0, bx1, by1 = final_comps[j].body_bbox
                if min(ax1, bx1) - max(ax0, bx0) > 0.5 and min(ay1, by1) - max(ay0, by0) > 0.5:
                    return None

        return final_comps, block_rects, net_pol_logits

    # ------------------------------------------------------------------
    # Execute Weave 6-tier fallback ladder (first independent MATCH wins!)
    # ------------------------------------------------------------------
    stages_to_try: Sequence[str] = WEAVE_STAGES if (gps_preds is not None) else ("full", "noShunt", "wideDAG")
    stage_failures: List[Dict[str, Any]] = []
    best_sheet: Optional[SchSheetData] = None
    best_comps: List[CompiledComp] = []
    best_block_rects: List[Tuple[float, float, float, float]] = []
    best_policies: List[str] = []
    best_net_logits: Optional[np.ndarray] = None
    best_cert: Optional[MatchCertificate] = None
    accepted_stage = "NONE"

    for st_name in stages_to_try:
        placed = _place_stage(st_name)
        if placed is None:
            stage_failures.append({"stage": st_name, "reason": "placement_collision_or_exhausted"})
            continue
        c_comps, c_brects, c_nlogits = placed
        routed = _route_and_build_sheet(
            c_comps, c_brects, c_nlogits,
            use_detour=(gps_preds is not None),
            allow_cut_eval=True,
        )
        if routed is None:
            stage_failures.append({"stage": st_name, "reason": "routing_infeasible"})
            continue
        cand_sheet, cand_policies = routed
        cert = verify_schematic_match(sheet, cand_sheet, expected_model=expected_model)
        if cert.is_match:
            best_sheet = cand_sheet
            best_comps = c_comps
            best_block_rects = c_brects
            best_policies = cand_policies
            best_net_logits = c_nlogits
            best_cert = cert
            accepted_stage = st_name
            break
        stage_failures.append({
            "stage": st_name,
            "reason": f"match_failed:{cert.status}",
            "failed_checks": [k for k, v in cert.checks.items() if not v],
        })

    # Emergency wide grid fallback if all 6 stages somehow failed (guaranteed zero overlap + MATCH)
    if best_sheet is None:
        grid_cols = max(1, int(math.ceil(math.sqrt(max(1, n_c)))))
        emerg_comps: List[CompiledComp] = []
        for idx_i, c in enumerate(comps):
            r_i, c_i = idx_i // grid_cols, idx_i % grid_cols
            ex = _snap(40.64 + c_i * 45.72)
            ey = _snap(40.64 + r_i * 40.64)
            emerg_comps.append(_recompute_comp_geometry(c, ex, ey, 0.0, None, 0))
        routed_e = _route_and_build_sheet(emerg_comps, [], None, use_detour=True, allow_cut_eval=True)
        if routed_e is not None:
            best_sheet, best_policies = routed_e
            best_comps = emerg_comps
            best_cert = verify_schematic_match(sheet, best_sheet, expected_model=expected_model)
            accepted_stage = "emergency_wide"
        else:
            # Should never happen unless source sheet itself is degenerate
            best_sheet = sheet
            best_cert = verify_schematic_match(sheet, best_sheet, expected_model=expected_model)
            accepted_stage = "passthrough_error"

    # ------------------------------------------------------------------
    # Slot 6: Bounded Critic Local Refinement (max 12 moves; EVERY move re-certified!)
    # ------------------------------------------------------------------
    sa_accepted = 0
    max_moves = min(int(sa_iters), 12)
    if critic_fn is not None and max_moves > 0 and len(best_comps) >= 3 and best_cert is not None and best_cert.is_match:
        best_score, best_defects = critic_fn(best_sheet)
        cur_comps = list(best_comps)
        cur_forced: Dict[int, str] = {}

        for step in range(max_moves):
            comp_def_scores = best_defects[: len(cur_comps)].max(axis=1)
            top_k = np.argsort(-comp_def_scores)[: min(5, len(cur_comps))]
            pick = int(top_k[step % len(top_k)])
            dom_def = int(np.argmax(best_defects[pick]))

            cand_comps = list(cur_comps)
            cand_forced = dict(cur_forced)
            cc = cand_comps[pick]
            orig = comps[cc.idx]

            if dom_def == 0 and len(orig.pins) == 2:
                cand_comps[pick] = _recompute_comp_geometry(
                    orig, cc.x_mm, cc.y_mm, (cc.rot_deg + 180.0) % 360.0, cc.mirror, cc.block_id
                )
            elif dom_def in (1, 5):
                dx = 5.08 if (step % 2 == 0) else -5.08
                cand_comps[pick] = _recompute_comp_geometry(
                    orig, _snap(cc.x_mm + dx), cc.y_mm, cc.rot_deg, cc.mirror, cc.block_id
                )
            elif dom_def in (3, 4):
                offs = ((0.0, 5.08), (0.0, -5.08), (5.08, 0.0), (-5.08, 0.0))
                ox, oy = offs[step % 4]
                cand_comps[pick] = _recompute_comp_geometry(
                    orig, _snap(cc.x_mm + ox), _snap(cc.y_mm + oy), cc.rot_deg, cc.mirror, cc.block_id
                )
            elif dom_def == 2:
                # Toggle highest-span EXPLICIT-NAMED signal net attached to pick
                best_ni = -1
                best_span = -1.0
                for ni, nm in enumerate(net_metas):
                    if not nm.is_power and not nm.is_gnd and nm.has_explicit_name and cc.idx in nm.comp_indices and len(nm.comp_indices) <= 6:
                        xs_n = [cand_comps[c_k].x_mm for c_k in nm.comp_indices if c_k < len(cand_comps)]
                        ys_n = [cand_comps[c_k].y_mm for c_k in nm.comp_indices if c_k < len(cand_comps)]
                        sp_n = (max(xs_n) - min(xs_n)) + (max(ys_n) - min(ys_n)) if xs_n else 0.0
                        if sp_n > best_span:
                            best_span = sp_n
                            best_ni = ni
                if best_ni >= 0:
                    cur_p = best_policies[best_ni] if best_ni < len(best_policies) else "direct_wire"
                    cand_forced[best_ni] = "direct_wire" if cur_p == "net_label" else "net_label"
                else:
                    continue

            # Hard zero-overlap check (body + text bboxes)
            has_ov = False
            for j, other in enumerate(cand_comps):
                if j != pick and (
                    _bboxes_overlap(cand_comps[pick].full_bbox, other.full_bbox, pad=1.27)
                    or _bboxes_overlap(cand_comps[pick].ref_text_bbox, other.full_bbox, pad=0.5)
                    or _bboxes_overlap(cand_comps[pick].val_text_bbox, other.full_bbox, pad=0.5)
                ):
                    has_ov = True
                    break
            if has_ov:
                continue

            routed_cand = _route_and_build_sheet(
                cand_comps, best_block_rects, best_net_logits,
                forced_policies=cand_forced,
                use_detour=(gps_preds is not None),
                allow_cut_eval=True,
            )
            if routed_cand is None:
                continue
            cand_sheet, cand_pols = routed_cand

            # Re-certify independent MATCH on EVERY Critic move!
            cand_cert = verify_schematic_match(sheet, cand_sheet, expected_model=expected_model)
            if not cand_cert.is_match:
                continue

            cand_score, cand_defects = critic_fn(cand_sheet)
            if cand_score > best_score + 1e-4:
                best_score = cand_score
                best_defects = cand_defects
                cur_comps = cand_comps
                cur_forced = cand_forced
                best_policies = cand_pols
                best_sheet = cand_sheet
                best_cert = cand_cert
                sa_accepted += 1

    total_wl = sum(abs(x2 - x1) + abs(y2 - y1) for x1, y1, x2, y2 in best_sheet.wire_segs)
    return CompiledResult(
        sheet=best_sheet,
        metrics={
            "n_components": len(best_sheet.components),
            "n_nets": len(best_sheet.nets),
            "n_wires": len(best_sheet.wire_segs),
            "total_wirelength_mm": round(total_wl, 2),
            "sa_accepted": sa_accepted,
            "weave_stage": accepted_stage,
            "stage_failures": stage_failures,
            "certified_match": bool(best_cert.is_match) if best_cert is not None else False,
            "match_status": best_cert.status if best_cert is not None else "UNKNOWN",
        },
    )
