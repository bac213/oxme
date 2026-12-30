"""SchCriticGNN Geometry Graph Extractor & 6-Mode Schematic Defect Generator.

Generates realistic hard-negative schematic readability failures across 6 modes:
  0: power_gnd_inverted
  1: signal_backflow
  2: torn_wire_vs_label
  3: wire_through_body_or_4way_cross
  4: label_text_or_flag_collision
  5: symmetry_or_alignment_broken

Extracts 36-dim placed geometry node features & 5-relation geometric graph [5, N, N]
used identically during offline Critic training, evaluation, and online Compiler SA.
"""

from __future__ import annotations

import argparse
import bisect
import copy
import json
import math
import pickle
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .sch_parser import (
    SchCompInst,
    SchLabelInst,
    SchNetInfo,
    SchPinInst,
    SchPowerInst,
    SchSheetData,
    parse_kicad_sch_sheet,
)
from .sch_schema import (
    CRITIC_DEFECT_MODES,
    CRITIC_NODE_FEAT_DIM,
    CRITIC_NUM_RELATIONS,
    NUM_CRITIC_DEFECTS,
    SCH_CAT_TO_IDX,
)
from .status import update_status

LAB_ROOT = Path(__file__).resolve().parent.parent


def _q(v: float) -> int:
    return int(round(v * 20.0))


def _box_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float], shrink: float = 0.2) -> bool:
    return (
        min(a[2], b[2]) - max(a[0], b[0]) > shrink
        and min(a[3], b[3]) - max(a[1], b[1]) > shrink
    )


def _seg_hits_box(x1: float, y1: float, x2: float, y2: float, box: Tuple[float, float, float, float], inset: float = 0.4) -> bool:
    bx0, by0, bx1, by1 = box[0] + inset, box[1] + inset, box[2] - inset, box[3] - inset
    if bx1 <= bx0 or by1 <= by0:
        return False
    sx0, sx1 = min(x1, x2), max(x1, x2)
    sy0, sy1 = min(y1, y2), max(y1, y2)
    if sx1 < bx0 or sx0 > bx1 or sy1 < by0 or sy0 > by1:
        return False
    if abs(y1 - y2) <= 0.1:
        return by0 < y1 < by1 and sx0 < bx1 and sx1 > bx0
    if abs(x1 - x2) <= 0.1:
        return bx0 < x1 < bx1 and sy0 < by1 and sy1 > by0
    return True


def extract_critic_graph(sheet: SchSheetData) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (geom_node_feats [N, 36], geom_adj [5, N, N]) over placed schematic components."""
    comps = sheet.components
    n_c = len(comps)
    if n_c == 0:
        return np.zeros((1, CRITIC_NODE_FEAT_DIM), dtype=np.float32), np.zeros((CRITIC_NUM_RELATIONS, 1, 1), dtype=np.float32)

    feats = np.zeros((n_c, CRITIC_NODE_FEAT_DIM), dtype=np.float32)
    adj = np.zeros((CRITIC_NUM_RELATIONS, n_c, n_c), dtype=np.float32)

    xs = [c.x_mm for c in comps]
    ys = [c.y_mm for c in comps]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(25.4, max_x - min_x)
    span_y = max(25.4, max_y - min_y)

    net_by_name: Dict[str, SchNetInfo] = {n.name: n for n in sheet.nets}
    comp_nets: List[List[SchNetInfo]] = [[] for _ in range(n_c)]
    for net in sheet.nets:
        for ci in net.comp_indices:
            if 0 <= ci < n_c:
                comp_nets[ci].append(net)

    # Map wire segments to H/V & crossings & 4-way junctions
    h_segs: List[Tuple[int, int, int, int]] = []  # (y, x0, x1, seg_idx)
    v_segs: List[Tuple[int, int, int, int]] = []
    h_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    v_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for si, (x1, y1, x2, y2) in enumerate(sheet.wire_segs):
        qx1, qy1, qx2, qy2 = _q(x1), _q(y1), _q(x2), _q(y2)
        if abs(qy1 - qy2) <= 1 and abs(qx1 - qx2) >= 2:
            ym = (qy1 + qy2) // 2
            h_segs.append((ym, min(qx1, qx2), max(qx1, qx2), si))
            h_by_y[ym].append((min(qx1, qx2), max(qx1, qx2)))
        elif abs(qx1 - qx2) <= 1 and abs(qy1 - qy2) >= 2:
            xm = (qx1 + qx2) // 2
            v_segs.append((xm, min(qy1, qy2), max(qy1, qy2), si))
            v_by_x[xm].append((min(qy1, qy2), max(qy1, qy2)))

    junc_set = {(_q(jx), _q(jy)) for jx, jy in sheet.junctions}
    four_way_pts: List[Tuple[float, float]] = []
    for jx, jy in sheet.junctions:
        qjx, qjy = _q(jx), _q(jy)
        has_l = has_r = has_u = has_d = False
        for dy in (-1, 0, 1):
            for x0, x1 in h_by_y.get(qjy + dy, ()):
                if x0 <= qjx - 4 and x1 >= qjx - 1:
                    has_l = True
                if x1 >= qjx + 4 and x0 <= qjx + 1:
                    has_r = True
        for dx in (-1, 0, 1):
            for y0, y1 in v_by_x.get(qjx + dx, ()):
                if y0 <= qjy - 4 and y1 >= qjy - 1:
                    has_u = True
                if y1 >= qjy + 4 and y0 <= qjy + 1:
                    has_d = True
        if has_l and has_r and has_u and has_d:
            four_way_pts.append((jx, jy))

    # Crossing segments set
    seg_crossing_cnt: Dict[int, int] = defaultdict(int)
    h_sorted = sorted(h_segs, key=lambda t: t[0])
    hy_keys = [t[0] for t in h_sorted]
    for vx, vy0, vy1, vsi in v_segs:
        lo = bisect.bisect_right(hy_keys, vy0 + 2)
        hi = bisect.bisect_left(hy_keys, vy1 - 2)
        for k in range(lo, hi):
            hy, hx0, hx1, hsi = h_sorted[k]
            if hx0 + 2 < vx < hx1 - 2:
                if not any((vx + dx, hy + dy) in junc_set for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                    seg_crossing_cnt[vsi] += 1
                    seg_crossing_cnt[hsi] += 1

    # Map pin positions to wire segments
    pin_seg_map: List[List[int]] = [[] for _ in range(n_c)]
    comp_pin_pts: List[Set[Tuple[int, int]]] = [
        {(_q(sp.x_mm), _q(sp.y_mm)) for sp in c.pins} for c in comps
    ]
    for si, (x1, y1, x2, y2) in enumerate(sheet.wire_segs):
        qa, qb = (_q(x1), _q(y1)), (_q(x2), _q(y2))
        for ci in range(n_c):
            if qa in comp_pin_pts[ci] or qb in comp_pin_pts[ci]:
                pin_seg_map[ci].append(si)

    # Map power symbols & labels near each component pin
    pwr_by_cluster: Dict[int, List[SchPowerInst]] = defaultdict(list)
    for pw in sheet.power_symbols:
        if not pw.is_pwr_flag:
            pwr_by_cluster[pw.wire_cluster_id].append(pw)
    lbl_by_cluster: Dict[int, List[SchLabelInst]] = defaultdict(list)
    for lb in sheet.labels:
        lbl_by_cluster[lb.wire_cluster_id].append(lb)

    # Collect all text bboxes for collision checks
    all_text_boxes: List[Tuple[int, Tuple[float, float, float, float]]] = []  # (owner_comp_idx or -1, bbox)
    for ci, c in enumerate(comps):
        if c.ref_text_bbox is not None:
            all_text_boxes.append((ci, c.ref_text_bbox))
        if c.val_text_bbox is not None:
            all_text_boxes.append((ci, c.val_text_bbox))
    for lb in sheet.labels:
        all_text_boxes.append((-1, lb.text_bbox))
    for pw in sheet.power_symbols:
        if pw.text_bbox is not None:
            all_text_boxes.append((-1, pw.text_bbox))

    # Build peer groups (same category + same pin_count + sharing a rail/IC)
    peer_groups: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    for ci, c in enumerate(comps):
        peer_groups[(c.category, len(c.pins))].append(ci)

    # Compute per-component 36-dim geometry & defect-aware features
    for ci, c in enumerate(comps):
        # [0..3]: Normalized sheet position & size
        feats[ci, 0] = (c.x_mm - min_x) / span_x
        feats[ci, 1] = (c.y_mm - min_y) / span_y
        bw = max(1.0, c.body_bbox[2] - c.body_bbox[0])
        bh = max(1.0, c.body_bbox[3] - c.body_bbox[1])
        feats[ci, 2] = min(bw / 40.0, 2.0)
        feats[ci, 3] = min(bh / 40.0, 2.0)
        # [4..6]: Orientation summary (is_horiz, is_vert, log_pin_cnt)
        if len(c.pins) == 2:
            dxp = abs(c.pins[1].x_mm - c.pins[0].x_mm)
            dyp = abs(c.pins[1].y_mm - c.pins[0].y_mm)
            feats[ci, 4] = 1.0 if dxp >= dyp else 0.0
            feats[ci, 5] = 1.0 if dyp > dxp else 0.0
        else:
            feats[ci, 4] = 1.0 if bw >= bh else 0.0
            feats[ci, 5] = 1.0 if bh > bw else 0.0
        feats[ci, 6] = math.log1p(len(c.pins)) / 5.0
        # [7..10]: Category subset summary (IC, R, C, CONN/D/Q)
        cat_i = SCH_CAT_TO_IDX.get(c.category, 11)
        feats[ci, 7] = 1.0 if c.category == "IC" else 0.0
        feats[ci, 8] = 1.0 if c.category == "R" else 0.0
        feats[ci, 9] = 1.0 if c.category == "C" else 0.0
        feats[ci, 10] = 1.0 if c.category in ("CONN", "D", "Q", "L") else 0.0

        # Mode 0 features: Power / GND orientation checks [11..14]
        wrong_pwr_flag = 0
        tot_pwr_flag = 0
        inv_2pin_pwr = 0.0
        pwr_pin_down = 0.0
        gnd_pin_up = 0.0
        for sp in c.pins:
            # Check attached power symbols in same wire cluster or very near pin
            attached_pwrs = list(pwr_by_cluster.get(sp.wire_cluster_id, ()))
            for pw in attached_pwrs:
                if math.hypot(pw.x_mm - sp.x_mm, pw.y_mm - sp.y_mm) > 35.0:
                    continue
                tot_pwr_flag += 1
                if pw.is_gnd or pw.is_neg_rail:
                    if not (pw.dir_dy > 0.3 and abs(pw.dir_dy) >= abs(pw.dir_dx) * 0.8):
                        wrong_pwr_flag += 1
                elif pw.is_power:
                    if not (pw.dir_dy < -0.3 and abs(pw.dir_dy) >= abs(pw.dir_dx) * 0.8):
                        wrong_pwr_flag += 1
            no = net_by_name.get(sp.net_name)
            if no is not None:
                if no.is_power and not no.is_neg_rail and sp.out_dy > 0.5:
                    pwr_pin_down += 1.0
                if (no.is_gnd or no.is_neg_rail) and sp.out_dy < -0.5:
                    gnd_pin_up += 1.0

        if len(c.pins) == 2:
            p0, p1 = c.pins[0], c.pins[1]
            no0 = net_by_name.get(p0.net_name)
            no1 = net_by_name.get(p1.net_name)
            if no0 and no1:
                p0_pwr = no0.is_power and not no0.is_neg_rail
                p1_pwr = no1.is_power and not no1.is_neg_rail
                p0_gnd = no0.is_gnd or no0.is_neg_rail
                p1_gnd = no1.is_gnd or no1.is_neg_rail
                if (p0_pwr and p0.y_mm > p1.y_mm + 1.0) or (p1_pwr and p1.y_mm > p0.y_mm + 1.0):
                    inv_2pin_pwr = 1.0
                if (p0_gnd and p0.y_mm < p1.y_mm - 1.0) or (p1_gnd and p1.y_mm < p0.y_mm - 1.0):
                    inv_2pin_pwr = 1.0

        feats[ci, 11] = wrong_pwr_flag / max(1, tot_pwr_flag)
        feats[ci, 12] = inv_2pin_pwr
        feats[ci, 13] = min(1.0, pwr_pin_down / max(1, len(c.pins)))
        feats[ci, 14] = min(1.0, gnd_pin_up / max(1, len(c.pins)))

        # Mode 1 features: Signal flow direction & backflow [15..18]
        input_from_right = 0
        output_to_left = 0
        tot_sig_pins = 0
        dx_to_sig_neighbors: List[float] = []
        for sp in c.pins:
            no = net_by_name.get(sp.net_name)
            if no is None or no.is_power or no.is_gnd:
                continue
            tot_sig_pins += 1
            other_xs = [comps[cj].x_mm for cj in no.comp_indices if cj != ci]
            if other_xs:
                mean_ox = sum(other_xs) / len(other_xs)
                dx_to_sig_neighbors.append(mean_ox - c.x_mm)
                if sp.elec_type in ("input", "tri_state") and mean_ox > c.x_mm + 5.0:
                    input_from_right += 1
                if sp.elec_type in ("output", "open_collector", "open_emitter") and mean_ox < c.x_mm - 5.0:
                    output_to_left += 1
                # Also check pin outward side vs neighbor side (backwards exit!)
                if sp.out_dx > 0.5 and mean_ox < c.x_mm - 5.0:
                    output_to_left += 1
                if sp.out_dx < -0.5 and mean_ox > c.x_mm + 5.0:
                    input_from_right += 1
        feats[ci, 15] = input_from_right / max(1, tot_sig_pins)
        feats[ci, 16] = output_to_left / max(1, tot_sig_pins)
        feats[ci, 17] = float(np.clip(np.mean(dx_to_sig_neighbors) / 50.0, -1.0, 1.0)) if dx_to_sig_neighbors else 0.0
        feats[ci, 18] = 1.0 if (c.category == "CONN" and c.x_mm > min_x + 0.75 * span_x and feats[ci, 17] < -0.2) else 0.0

        # Mode 2 features: Torn wire vs label & long slashing wires [19..22]
        torn_lbls = 0
        long_wires = 0
        tot_sig_nets = 0
        lbl_nets = 0
        inc_wire_len = 0.0
        for net in comp_nets[ci]:
            if net.is_power or net.is_gnd:
                continue
            tot_sig_nets += 1
            if net.policy == "net_label":
                lbl_nets += 1
                # Check if neighbor is actually close (< 50 mm) -> torn local connection!
                if 2 <= len(net.comp_indices) <= 4:
                    dists = [math.hypot(comps[cj].x_mm - c.x_mm, comps[cj].y_mm - c.y_mm) for cj in net.comp_indices if cj != ci]
                    if dists and min(dists) < 52.0:
                        torn_lbls += 1
            elif net.policy == "direct_wire":
                dists = [math.hypot(comps[cj].x_mm - c.x_mm, comps[cj].y_mm - c.y_mm) for cj in net.comp_indices if cj != ci]
                if dists and max(dists) > 85.0:
                    long_wires += 1
        for si in pin_seg_map[ci]:
            x1, y1, x2, y2 = sheet.wire_segs[si]
            inc_wire_len += abs(x2 - x1) + abs(y2 - y1)
        feats[ci, 19] = min(1.0, torn_lbls / 3.0)
        feats[ci, 20] = min(1.0, long_wires / 2.0)
        feats[ci, 21] = lbl_nets / max(1, tot_sig_nets)
        feats[ci, 22] = min(1.0, math.log1p(inc_wire_len) / 6.0)

        # Mode 3 features: Wire through body / overlap / 4-way cross / wire crossing [23..26]
        wtb = 0
        for x1, y1, x2, y2 in sheet.wire_segs:
            if (_q(x1), _q(y1)) in comp_pin_pts[ci] or (_q(x2), _q(y2)) in comp_pin_pts[ci]:
                continue
            if _seg_hits_box(x1, y1, x2, y2, c.body_bbox, inset=0.5):
                wtb += 1
        comp_ov = 0
        for cj, other in enumerate(comps):
            if cj != ci and _box_overlap(c.body_bbox, other.body_bbox, shrink=0.5):
                comp_ov += 1
        near_4way = sum(1 for jx, jy in four_way_pts if math.hypot(jx - c.x_mm, jy - c.y_mm) < 28.0)
        inc_cross = sum(seg_crossing_cnt.get(si, 0) for si in pin_seg_map[ci])
        feats[ci, 23] = min(1.0, wtb / 3.0)
        feats[ci, 24] = min(1.0, comp_ov / 2.0)
        feats[ci, 25] = min(1.0, near_4way / 2.0)
        feats[ci, 26] = min(1.0, inc_cross / 4.0)

        # Mode 4 features: Label / Text / PowerFlag collision & crowding [27..30]
        txt_col = 0
        own_tboxes = [b for b in (c.ref_text_bbox, c.val_text_bbox) if b is not None]
        for tb in own_tboxes:
            for cj, other in enumerate(comps):
                if cj != ci and _box_overlap(tb, other.body_bbox, shrink=0.3):
                    txt_col += 1
            for owner, otb in all_text_boxes:
                if owner != ci and _box_overlap(tb, otb, shrink=0.3):
                    txt_col += 1
            for x1, y1, x2, y2 in sheet.wire_segs:
                if _seg_hits_box(x1, y1, x2, y2, tb, inset=0.15):
                    txt_col += 1
        # Check power symbols attached to ci colliding with ci body or other bodies/texts
        pwr_col = 0
        for sp in c.pins:
            for pw in pwr_by_cluster.get(sp.wire_cluster_id, ()):
                if math.hypot(pw.x_mm - sp.x_mm, pw.y_mm - sp.y_mm) > 20.0:
                    continue
                if pw.text_bbox is not None:
                    for cj, other in enumerate(comps):
                        if _box_overlap(pw.text_bbox, other.body_bbox, shrink=0.3):
                            pwr_col += 1
        min_gap = 25.0
        for cj, other in enumerate(comps):
            if cj == ci:
                continue
            gx = max(0.0, max(c.body_bbox[0] - other.body_bbox[2], other.body_bbox[0] - c.body_bbox[2]))
            gy = max(0.0, max(c.body_bbox[1] - other.body_bbox[3], other.body_bbox[1] - c.body_bbox[3]))
            min_gap = min(min_gap, math.hypot(gx, gy))
        feats[ci, 27] = min(1.0, txt_col / 4.0)
        feats[ci, 28] = min(1.0, pwr_col / 2.0)
        feats[ci, 29] = float(np.clip(min_gap / 10.0, 0.0, 2.0)) / 2.0
        feats[ci, 30] = min(1.0, (len(c.ref) + len(c.value)) / 24.0)

        # Mode 5 features: Symmetry / Parallel bank alignment [31..35]
        peers = [pj for pj in peer_groups[(c.category, len(c.pins))] if pj != ci]
        if peers:
            # Nearest peers within 45mm
            near_peers = [pj for pj in peers if math.hypot(comps[pj].x_mm - c.x_mm, comps[pj].y_mm - c.y_mm) < 48.0]
            if not near_peers:
                near_peers = sorted(peers, key=lambda pj: math.hypot(comps[pj].x_mm - c.x_mm, comps[pj].y_mm - c.y_mm))[:2]
            my_is_h = feats[ci, 4]
            orient_mis = sum(
                1.0
                for pj in near_peers
                if ((abs(comps[pj].pins[1].x_mm - comps[pj].pins[0].x_mm) >= abs(comps[pj].pins[1].y_mm - comps[pj].pins[0].y_mm)) if len(comps[pj].pins) == 2 else (comps[pj].body_bbox[2] - comps[pj].body_bbox[0] >= comps[pj].body_bbox[3] - comps[pj].body_bbox[1])) != (my_is_h > 0.5)
            ) / max(1, len(near_peers))
            align_errs = [min(abs(comps[pj].x_mm - c.x_mm), abs(comps[pj].y_mm - c.y_mm)) for pj in near_peers]
            min_align_err = min(align_errs) if align_errs else 0.0
            med_align_err = float(np.median(align_errs)) if align_errs else 0.0
            feats[ci, 31] = orient_mis
            feats[ci, 32] = min(1.0, min_align_err / 10.0)
            feats[ci, 33] = min(1.0, med_align_err / 15.0)
            feats[ci, 34] = 1.0 if len(near_peers) >= 1 else 0.0
        # Grid snap alignment residual
        gx_res = abs(c.x_mm - round(c.x_mm / 1.27) * 1.27)
        gy_res = abs(c.y_mm - round(c.y_mm / 1.27) * 1.27)
        feats[ci, 35] = min(1.0, (gx_res + gy_res) / 1.27)

    # Build 5-Relation Geometric Adjacency [5, n_c, n_c]
    # 0: direct_wire_adj, 1: net_label_adj, 2: spatial_knn_adj, 3: collision_or_crossing_adj, 4: same_block_or_peer
    for net in sheet.nets:
        if len(net.comp_indices) > 12 or len(net.comp_indices) < 2:
            continue
        rel_idx = 1 if net.policy == "net_label" else 0
        w = 1.0 / max(1.0, len(net.comp_indices) - 1.0)
        for a in range(len(net.comp_indices)):
            for b in range(a + 1, len(net.comp_indices)):
                u, v = net.comp_indices[a], net.comp_indices[b]
                adj[rel_idx, u, v] = max(adj[rel_idx, u, v], w)
                adj[rel_idx, v, u] = max(adj[rel_idx, v, u], w)

    # Spatial kNN (k=4) + collision edges + peer edges
    for ci in range(n_c):
        dists = []
        for cj in range(n_c):
            if cj == ci:
                continue
            d = math.hypot(comps[cj].x_mm - comps[ci].x_mm, comps[cj].y_mm - comps[ci].y_mm)
            dists.append((d, cj))
            if _box_overlap(comps[ci].full_bbox, comps[cj].full_bbox, shrink=0.0):
                adj[3, ci, cj] = 1.0
                adj[3, cj, ci] = 1.0
            if comps[ci].category == comps[cj].category and len(comps[ci].pins) == len(comps[cj].pins) and d < 45.0:
                adj[4, ci, cj] = 1.0
                adj[4, cj, ci] = 1.0
        dists.sort()
        for d, cj in dists[:4]:
            w_k = math.exp(-d / 35.0)
            adj[2, ci, cj] = max(adj[2, ci, cj], w_k)
            adj[2, cj, ci] = max(adj[2, cj, ci], w_k)

    return feats, adj


# ---------------------------------------------------------------------------
# 6 Schematic-Specific Readability Failure Mutators (Hard Negative Generator)
# ---------------------------------------------------------------------------

def _clone_sheet(sheet: SchSheetData) -> SchSheetData:
    return copy.deepcopy(sheet)


def _shift_comp(c: SchCompInst, dx: float, dy: float) -> None:
    c.x_mm = round(c.x_mm + dx, 3)
    c.y_mm = round(c.y_mm + dy, 3)
    bx0, by0, bx1, by1 = c.body_bbox
    c.body_bbox = (bx0 + dx, by0 + dy, bx1 + dx, by1 + dy)
    fx0, fy0, fx1, fy1 = c.full_bbox
    c.full_bbox = (fx0 + dx, fy0 + dy, fx1 + dx, fy1 + dy)
    if c.ref_text_bbox:
        rt = c.ref_text_bbox
        c.ref_text_bbox = (rt[0] + dx, rt[1] + dy, rt[2] + dx, rt[3] + dy)
    if c.val_text_bbox:
        vt = c.val_text_bbox
        c.val_text_bbox = (vt[0] + dx, vt[1] + dy, vt[2] + dx, vt[3] + dy)
    for sp in c.pins:
        sp.x_mm = round(sp.x_mm + dx, 3)
        sp.y_mm = round(sp.y_mm + dy, 3)


def _rotate_comp_90(c: SchCompInst, times: int = 1) -> None:
    cx, cy = c.x_mm, c.y_mm
    for _ in range(times % 4):
        for sp in c.pins:
            rx, ry = sp.x_mm - cx, sp.y_mm - cy
            sp.x_mm = round(cx - ry, 3)
            sp.y_mm = round(cy + rx, 3)
            sp.out_dx, sp.out_dy = -sp.out_dy, sp.out_dx
        bx0, by0, bx1, by1 = c.body_bbox
        corners = [(bx0 - cx, by0 - cy), (bx0 - cx, by1 - cy), (bx1 - cx, by0 - cy), (bx1 - cx, by1 - cy)]
        rc = [(-y + cx, x + cy) for x, y in corners]
        c.body_bbox = (min(p[0] for p in rc), min(p[1] for p in rc), max(p[0] for p in rc), max(p[1] for p in rc))
        fx0, fy0, fx1, fy1 = c.full_bbox
        fc = [(fx0 - cx, fy0 - cy), (fx0 - cx, fy1 - cy), (fx1 - cx, fy0 - cy), (fx1 - cx, fy1 - cy)]
        rfc = [(-y + cx, x + cy) for x, y in fc]
        c.full_bbox = (min(p[0] for p in rfc), min(p[1] for p in rfc), max(p[0] for p in rfc), max(p[1] for p in rfc))


def apply_defect_mode(
    sheet: SchSheetData,
    mode_idx: int,
    rng: random.Random,
    defect_mask: np.ndarray,
) -> bool:
    """Mutate `sheet` in-place with defect mode_idx (0..5) and mark affected nodes in defect_mask."""
    comps = sheet.components
    n_c = len(comps)
    if n_c < 3:
        return False

    if mode_idx == 0:  # power_gnd_inverted
        changed = False
        valid_pwrs = [pw for pw in sheet.power_symbols if not pw.is_pwr_flag and (pw.is_power or pw.is_gnd)]
        if valid_pwrs:
            rng.shuffle(valid_pwrs)
            for pw in valid_pwrs[: max(2, len(valid_pwrs) // 2)]:
                pw.dir_dy = -pw.dir_dy
                pw.rot_deg = (pw.rot_deg + 180.0) % 360.0
                changed = True
                # Mark connected components
                for ci, c in enumerate(comps):
                    if any(sp.wire_cluster_id == pw.wire_cluster_id for sp in c.pins):
                        defect_mask[ci, 0] = 1.0
        # Also flip 2-pin passives attached to power/GND
        net_by_name = {n.name: n for n in sheet.nets}
        pwr_2pins = [
            ci for ci, c in enumerate(comps)
            if len(c.pins) == 2 and any(
                (no := net_by_name.get(sp.net_name)) is not None and (no.is_power or no.is_gnd)
                for sp in c.pins
            )
        ]
        if pwr_2pins:
            rng.shuffle(pwr_2pins)
            for ci in pwr_2pins[: max(1, len(pwr_2pins) // 2)]:
                _rotate_comp_90(comps[ci], times=2)
                defect_mask[ci, 0] = 1.0
                changed = True
        return changed

    elif mode_idx == 1:  # signal_backflow
        # Mirror sheet X coordinates of a subset or whole signal chain so L->R signal flow reverses!
        mean_x = sum(c.x_mm for c in comps) / n_c
        picks = rng.sample(range(n_c), k=max(2, min(6, n_c // 2)))
        for ci in picks:
            c = comps[ci]
            new_x = round(2.0 * mean_x - c.x_mm, 3)
            dx = new_x - c.x_mm
            _shift_comp(c, dx, 0.0)
            for sp in c.pins:
                sp.out_dx = -sp.out_dx
            defect_mask[ci, 1] = 1.0
        return True

    elif mode_idx == 2:  # torn_wire_vs_label
        changed = False
        local_wired = [n for n in sheet.nets if not n.is_power and not n.is_gnd and n.policy == "direct_wire" and 2 <= len(n.comp_indices) <= 4]
        if local_wired:
            rng.shuffle(local_wired)
            for net in local_wired[: max(2, len(local_wired) // 2)]:
                net.policy = "net_label"
                for ci in net.comp_indices:
                    defect_mask[ci, 2] = 1.0
                # Drop wires in net's cluster and attach labels
                cids = net.wire_cluster_ids
                drop_pts = {
                    (_q(sp.x_mm), _q(sp.y_mm))
                    for c in comps for sp in c.pins if sp.wire_cluster_id in cids
                }
                if drop_pts:
                    sheet.wire_segs = [
                        seg for seg in sheet.wire_segs
                        if (_q(seg[0]), _q(seg[1])) not in drop_pts and (_q(seg[2]), _q(seg[3])) not in drop_pts
                    ]
                for ci, pnum in net.pin_refs:
                    sp = next((p for p in comps[ci].pins if p.number == pnum), None)
                    if sp:
                        tb = (sp.x_mm, sp.y_mm - 0.8, sp.x_mm + 8.0, sp.y_mm + 0.8)
                        sheet.labels.append(SchLabelInst("label", net.name, sp.x_mm, sp.y_mm, 0.0, tb, sp.wire_cluster_id))
                changed = True
        else:
            # Force long cross-sheet wire on net_label net
            lbl_nets = [n for n in sheet.nets if not n.is_power and not n.is_gnd and n.policy == "net_label" and len(n.comp_indices) >= 2]
            if lbl_nets:
                net = rng.choice(lbl_nets)
                net.policy = "direct_wire"
                pts = [comps[ci].pins[0] for ci in net.comp_indices[:3] if comps[ci].pins]
                for a, b in zip(pts, pts[1:]):
                    sheet.wire_segs.append((a.x_mm, a.y_mm, b.x_mm, a.y_mm))
                    sheet.wire_segs.append((b.x_mm, a.y_mm, b.x_mm, b.y_mm))
                for ci in net.comp_indices:
                    defect_mask[ci, 2] = 1.0
                changed = True
        return changed

    elif mode_idx == 3:  # wire_through_body_or_4way_cross
        picks = rng.sample(range(n_c), k=max(1, min(3, n_c // 4)))
        for ci in picks:
            c = comps[ci]
            bx0, by0, bx1, by1 = c.body_bbox
            cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            # Slash unattached wire right through component body + add 4-way cross nearby
            sheet.wire_segs.append((bx0 - 10.16, cy, bx1 + 10.16, cy))
            sheet.wire_segs.append((cx, by0 - 10.16, cx, by1 + 10.16))
            jx, jy = round(cx + 5.08, 3), round(cy, 3)
            sheet.wire_segs.append((jx - 7.62, jy, jx + 7.62, jy))
            sheet.wire_segs.append((jx, jy - 7.62, jx, jy + 7.62))
            sheet.junctions.append((jx, jy))
            defect_mask[ci, 3] = 1.0
        return True

    elif mode_idx == 4:  # label_text_or_flag_collision
        picks = rng.sample(range(n_c), k=max(2, min(4, n_c // 3)))
        for k_i, ci in enumerate(picks):
            c = comps[ci]
            # Find nearest neighbor and crowd onto its body/text!
            other_i = min(
                [j for j in range(n_c) if j != ci],
                key=lambda j: math.hypot(comps[j].x_mm - c.x_mm, comps[j].y_mm - c.y_mm),
            )
            other = comps[other_i]
            # Slide text bbox directly over other's body bbox
            ob = other.body_bbox
            ocx, ocy = 0.5 * (ob[0] + ob[2]), 0.5 * (ob[1] + ob[3])
            c.ref_text_bbox = (ocx - 4.0, ocy - 1.0, ocx + 4.0, ocy + 1.0)
            c.val_text_bbox = (ocx - 4.5, ocy - 0.5, ocx + 4.5, ocy + 1.5)
            # Also push component slightly toward neighbor
            dx = (other.x_mm - c.x_mm) * 0.55
            dy = (other.y_mm - c.y_mm) * 0.55
            _shift_comp(c, dx, dy)
            defect_mask[ci, 4] = 1.0
        return True

    elif mode_idx == 5:  # symmetry_or_alignment_broken
        # Find peers of same category & pin count
        by_cat: Dict[Tuple[str, int], List[int]] = defaultdict(list)
        for ci, c in enumerate(comps):
            by_cat[(c.category, len(c.pins))].append(ci)
        cands = [grp for grp in by_cat.values() if len(grp) >= 2]
        if cands:
            grp = max(cands, key=len)
            picks = grp[: min(4, len(grp))]
        else:
            picks = rng.sample(range(n_c), k=min(3, n_c))
        for k_i, ci in enumerate(picks):
            c = comps[ci]
            if k_i % 2 == 0:
                _rotate_comp_90(c, times=1)
            _shift_comp(c, rng.choice([-6.35, 6.35, 8.89]), rng.choice([-5.08, 5.08, 7.62]))
            defect_mask[ci, 5] = 1.0
        return True

    return False


def build_critic_datasets(negatives_per_sheet: int = 6, seed: int = 42) -> Dict[str, int]:
    t0 = time.time()
    update_status("stage3_building_critic_dataset")
    rng = random.Random(seed)

    curated = json.loads((LAB_ROOT / "data" / "curated_sheets.json").read_text(encoding="utf-8"))
    kept = curated["kept_sheets"]

    out_dir = LAB_ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for idx, rec in enumerate(kept, 1):
        sheet = parse_kicad_sch_sheet(rec["path"])
        if sheet is None or len(sheet.components) < 5:
            continue
        sp = rec["split"]
        nf_clean, adj_clean = extract_critic_graph(sheet)
        n_c = len(sheet.components)

        neg_items: List[Dict[str, Any]] = []
        for k in range(negatives_per_sheet):
            mut = _clone_sheet(sheet)
            dmask = np.zeros((n_c, NUM_CRITIC_DEFECTS), dtype=np.float32)
            # First 6 negatives cover each of the 6 exact modes; extra ones combine 2 modes
            modes = [k] if k < NUM_CRITIC_DEFECTS else rng.sample(range(NUM_CRITIC_DEFECTS), 2)
            ok = False
            for m in modes:
                if apply_defect_mode(mut, m, rng, dmask):
                    ok = True
            if not ok or dmask.sum() < 0.5:
                # Guarantee at least one mode succeeds
                apply_defect_mode(mut, (k + 3) % NUM_CRITIC_DEFECTS, rng, dmask)
            nf_neg, adj_neg = extract_critic_graph(mut)
            neg_items.append({
                "node_feats": nf_neg,
                "adj": adj_neg,
                "defect_targets": dmask,
                "modes": modes,
            })

        splits[sp].append({
            "board_id": rec["board_id"],
            "repo": rec["repo"],
            "path": rec["path"],
            "clean": {
                "node_feats": nf_clean,
                "adj": adj_clean,
                "defect_targets": np.zeros((n_c, NUM_CRITIC_DEFECTS), dtype=np.float32),
            },
            "negatives": neg_items,
        })
        if idx % 400 == 0:
            print(f"[{idx}/{len(kept)}] critic pairs: train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")

    for sp, items in splits.items():
        with open(out_dir / f"critic_{sp}.pkl", "wb") as fh:
            pickle.dump(items, fh, protocol=pickle.HIGHEST_PROTOCOL)

    counts = {sp: len(items) for sp, items in splits.items()}
    print(f"Saved critic dataset in {time.time()-t0:.1f}s: {counts} (x{negatives_per_sheet} negatives/sheet)")
    update_status("stage3_critic_dataset_done", extra={"critic_dataset_counts": counts})
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--neg-per-sheet", type=int, default=6)
    args = ap.parse_args()
    build_critic_datasets(negatives_per_sheet=args.neg_per_sheet)
