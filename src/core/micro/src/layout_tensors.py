"""Canonical IC-intrinsic layout sample extraction, D4 geometric augmentation, and GNN prior helper."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .common import (
    aabb_overlap_mm,
    classify_ic_family,
    comp_center_of_envelope_up,
    comp_pad_envelope_up_mm,
    get_ic_pin_outward_normal_canonical,
    global_up_to_ic_local,
    kicad_pt_to_up,
    load_gnn_lab_module,
    mm_to_nm,
    nm_to_mm,
    pad_bounds_up_mm,
    rotated_rect_half_extents,
)
from .topology import detect_topology_pairs_and_chains

# Conditional feature dimension constants (shared between Critic & Flow models)
NODE_FEAT_32_DIM = 32
NODE_TYPE_DIM = 4       # [anchor, movable, exit_corridor, fixed_obstacle]
GEOM_STATIC_DIM = 14    # [lw(2), pad_span(1), pin_xy(2), pin_norm(2), topo(5), anchor_hw(2)]
GNN_PRIOR_DIM = 16      # [role_probs(10), placement_prior(6)]
COND_DIM = NODE_FEAT_32_DIM + NODE_TYPE_DIM + GEOM_STATIC_DIM + GNN_PRIOR_DIM  # 66
FLOW_EXTRA_DIM = 6      # [pin_grp_idx, pin_grp_cnt, chain_step, has_other_on_anc, other_dx, other_dy]
FLOW_COND_DIM = COND_DIM + FLOW_EXTRA_DIM  # 72
NUM_RELATIONS_GEN = 6   # [comp-sig, comp-pwr, comp-gnd, adj-pin-sig, sym-pair, same-chain-or-pin]

# Target-pad matching confidence modes (prevents pseudo-polarity labels on 2-hop fallbacks)
PAD_MATCH_FALLBACK = 0        # owner_net missing on component pads -> deterministic fallback, do NOT supervise polarity
PAD_MATCH_MULTI_SAME_NET = 1  # multiple pads share owner_net -> ambiguous polarity, do NOT supervise directed polarity
PAD_MATCH_EXACT = 2           # unique unambiguous target_pad match -> supervise polarity


def world_pad_transform(cx: int, cy: int, dx: int, dy: int, z: int) -> Tuple[int, int]:
    """Canonical C_4 x Z_2 pose transform A_z = R(k*pi/2) * M^b (mirror FIRST, then CCW rotate).

    z = k + 4*b where k in {0,1,2,3} (CCW 90-deg steps) and b in {0,1} (0=Top, 1=Bottom mirror X).
    Golden test (paper7 §4.4): offset (2, 1) with z=5 (b=1, k=1) -> mirror (-2, 1) -> rot90 (-1, -2).
    """
    if not (0 <= int(z) < 8):
        raise ValueError(f"Invalid pose token z={z}; expected 0..7")
    zi = int(z)
    x = int(dx)
    y = int(dy)
    if zi & 4:
        x = -x
    k = zi & 3
    if k == 0:
        a, b = x, y
    elif k == 1:
        a, b = -y, x
    elif k == 2:
        a, b = -x, -y
    else:
        a, b = y, -x
    return (int(cx) + a, int(cy) + b)


def pose_to_token_z(cos_r: float, sin_r: float, same_layer: float, anchor_layer: int = 1) -> int:
    """Quantize canonical (cos_r, sin_r, same_layer) to absolute C_4 x Z_2 token z = k + 4*b in 0..7."""
    # k in {0:(1,0), 1:(0,1), 2:(-1,0), 3:(0,-1)}
    if abs(cos_r) >= abs(sin_r):
        k = 0 if cos_r >= 0.0 else 2
    else:
        k = 1 if sin_r >= 0.0 else 3
    # b=0 -> Top (layer 1), b=1 -> Bottom (layer 2)
    is_same = same_layer >= 0.0
    abs_layer = anchor_layer if is_same else (2 if anchor_layer == 1 else 1)
    b = 0 if abs_layer == 1 else 1
    return k + 4 * b


def token_z_to_pose(z: int, anchor_layer: int = 1) -> Tuple[float, float, float]:
    """Decode absolute token z in 0..7 -> (cos_r, sin_r, same_layer_sign)."""
    if not (0 <= int(z) < 8):
        raise ValueError(f"Invalid pose token z={z}; expected 0..7")
    k = int(z) & 3
    b = (int(z) >> 2) & 1
    cs_table = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
    cos_r, sin_r = cs_table[k]
    abs_layer = 1 if b == 0 else 2
    same_layer = 1.0 if abs_layer == anchor_layer else -1.0
    return (cos_r, sin_r, same_layer)


def compute_sample_input_hash(sample: Dict[str, Any]) -> str:
    """Deterministic SHA-256 hash of ALL inference-visible inputs of a LayoutSample (zero GT fields)."""
    cond, adj = build_flow_cond_and_adj(sample)
    h = hashlib.sha256()
    for arr in (
        np.ascontiguousarray(cond, dtype=np.float32),
        np.ascontiguousarray(adj, dtype=np.float32),
        np.ascontiguousarray(sample["fixed_pose"], dtype=np.float32),
        np.ascontiguousarray(sample["node_feats_32"], dtype=np.float32),
        np.ascontiguousarray(sample["node_type"], dtype=np.uint8),
        np.ascontiguousarray(sample["intrinsic_lw"], dtype=np.float32),
        np.ascontiguousarray(sample["pad_span"], dtype=np.float32),
        np.ascontiguousarray(sample["pin_xy"], dtype=np.float32),
        np.ascontiguousarray(sample["pin_normal"], dtype=np.float32),
        np.ascontiguousarray(sample["topo_feats"], dtype=np.float32),
        np.ascontiguousarray(sample.get("flow_extra", np.zeros((sample["n_total"], FLOW_EXTRA_DIM), dtype=np.float32)), dtype=np.float32),
        np.ascontiguousarray(sample["anchor_hw"], dtype=np.float32),
        np.ascontiguousarray(sample["edges_u8"], dtype=np.uint8),
    ):
        h.update(arr.tobytes())
    meta_str = (
        f"|refs={','.join(sample.get('mov_refs', []))}"
        f"|pairs={sample.get('pairs', [])}"
        f"|chains={sample.get('chains', [])}"
        f"|n={sample['n_mov']},{sample['n_exit']},{sample['n_obs']}"
    )
    h.update(meta_str.encode("utf-8"))
    return h.hexdigest()


def _encode_comp_32_safe(comp: Any, comp_nets: set, nets: Dict[int, Any]) -> np.ndarray:
    gf = load_gnn_lab_module("graph_features")
    return gf._encode_comp_node(comp, is_anchor=False, comp_nets=comp_nets, nets=nets)


def extract_canonical_layout_sample(
    board: Any,
    rec: Dict[str, Any],
    ic: Any,
    gt_map: Dict[str, Any],
    preindexed: Tuple[Any, Any, Any, Any],
    ic_pins_cache: Dict[str, Any],
    sch_placements: Optional[Dict[str, Any]] = None,
    min_parts: int = 3,
    max_parts: int = 32,
    check_gt_clean: bool = True,
) -> Optional[Dict[str, Any]]:
    """Extract a canonical IC-centric LayoutSample + optional SubcircuitGPS v2 input dict."""
    gf = load_gnn_lab_module("graph_features")
    gf2 = load_gnn_lab_module("graph_features_v2")
    comp_by_ref, net_to_comps, comp_to_nets, _ = preindexed

    owned_pairs: List[Tuple[Any, Any]] = []
    for ref, gt in gt_map.items():
        c = comp_by_ref.get(ref)
        if c is None or c.category not in gf.PASSIVE_CATS or c.pin_count != 2 or len(c.pads) < 2:
            continue
        if gt.owner_ic_ref == ic.ref and gt.owner_pin_num is not None and 0.0 <= gt.pin_dist_mm <= 15.0:
            owned_pairs.append((c, gt))

    if not (min_parts <= len(owned_pairs) <= max_parts):
        return None

    # Check clean GT (zero absurd overlap < 0.05 mm) when building training datasets
    if check_gt_clean:
        ic_env = comp_pad_envelope_up_mm(ic)
        part_envs = [(c.layer, comp_pad_envelope_up_mm(c)) for c, _ in owned_pairs]
        for lay, box in part_envs:
            if lay == ic.layer and aabb_overlap_mm(box, ic_env) > 0.05:
                return None
        for i in range(len(part_envs)):
            for j in range(i + 1, len(part_envs)):
                if part_envs[i][0] == part_envs[j][0] and aabb_overlap_mm(part_envs[i][1], part_envs[j][1]) > 0.05:
                    return None

    # Anchor IC canonical frame
    ic_x_up, ic_y_up = kicad_pt_to_up(ic.x, ic.y)
    ic_rot = float(ic.rot_deg)
    anchor_layer = 1 if ic.layer == "F" else 2

    ic_pin_centers: Dict[str, List[Tuple[float, float, int]]] = defaultdict(list)
    ax0, ay0, ax1, ay1 = 1e9, 1e9, -1e9, -1e9
    for pd in ic.pads:
        gx, gy = kicad_pt_to_up(pd.abs_x, pd.abs_y)
        lx, ly = global_up_to_ic_local(gx, gy, ic_x_up, ic_y_up, ic_rot)
        hx, hy = rotated_rect_half_extents(max(0.05, float(pd.size_x)), max(0.05, float(pd.size_y)), 0.0)
        ax0, ay0 = min(ax0, lx - hx), min(ay0, ly - hy)
        ax1, ay1 = max(ax1, lx + hx), max(ay1, ly + hy)
        ic_pin_centers[str(pd.pad_num)].append((lx, ly, int(pd.net_id)))

    if not ic_pin_centers:
        return None
    anchor_w_mm = max(0.5, ax1 - ax0)
    anchor_h_mm = max(0.5, ay1 - ay0)
    anchor_cx_c = 0.5 * (ax0 + ax1)
    anchor_cy_c = 0.5 * (ay0 + ay1)

    ipins = ic_pins_cache.get(ic.ref)
    if ipins is None:
        ipins = gf.compute_ic_intrinsic_pins(ic, board.nets)
        ic_pins_cache[ic.ref] = ipins

    # Build movable passive records (sorted deterministically by pin angle, then ref — zero GT leakage!)
    mov_raw: List[Dict[str, Any]] = []
    topo_entries: List[Dict[str, Any]] = []
    attached_pins = set()

    for c, gt in owned_pairs:
        # Split confidence mask: exact unique match (2) vs multi same-net (1) vs missing fallback (0)
        p_t = [pd for pd in c.pads if pd.net_id == gt.owner_net_id and gt.owner_net_id > 0]
        if len(p_t) == 1:
            pad_match_mode = PAD_MATCH_EXACT
            polarity_valid = 1.0
            target_pad = p_t[0]
        elif len(p_t) > 1:
            pad_match_mode = PAD_MATCH_MULTI_SAME_NET
            polarity_valid = 0.0
            target_pad = sorted(p_t, key=lambda pd: str(pd.pad_num))[0]
        else:
            pad_match_mode = PAD_MATCH_FALLBACK
            polarity_valid = 0.0
            target_pad = sorted(c.pads, key=lambda pd: str(pd.pad_num))[0]

        other_cands = [pd for pd in c.pads if pd is not target_pad and pd.pad_num != target_pad.pad_num]
        if not other_cands:
            other_cands = [pd for pd in c.pads if pd is not target_pad]
        if not other_cands:
            return None
        other_pad = sorted(other_cands, key=lambda pd: str(pd.pad_num))[0]

        tpx_u, tpy_u = kicad_pt_to_up(target_pad.abs_x, target_pad.abs_y)
        opx_u, opy_u = kicad_pt_to_up(other_pad.abs_x, other_pad.abs_y)
        tpx_c, tpy_c = global_up_to_ic_local(tpx_u, tpy_u, ic_x_up, ic_y_up, ic_rot)
        opx_c, opy_c = global_up_to_ic_local(opx_u, opy_u, ic_x_up, ic_y_up, ic_rot)
        ux, uy = tpx_c - opx_c, tpy_c - opy_c
        world_pad_span_mm = math.hypot(ux, uy)
        if world_pad_span_mm < 0.05:
            return None
        gt_cos = ux / world_pad_span_mm
        gt_sin = uy / world_pad_span_mm

        # Compute footprint-intrinsic pad span & dimensions strictly from local pad geometry (zero GT pose drift!)
        loc_ux = float(target_pad.local_x - other_pad.local_x)
        loc_uy = float(other_pad.local_y - target_pad.local_y)
        loc_span_mm = math.hypot(loc_ux, loc_uy)
        pad_span_mm = loc_span_mm if loc_span_mm >= 0.05 else world_pad_span_mm
        if abs(loc_ux) >= abs(loc_uy):
            pad_along = 0.5 * (float(target_pad.size_x) + float(other_pad.size_x))
            pad_perp = max(float(target_pad.size_y), float(other_pad.size_y))
        else:
            pad_along = 0.5 * (float(target_pad.size_y) + float(other_pad.size_y))
            pad_perp = max(float(target_pad.size_x), float(other_pad.size_x))

        body_len_mm = max(float(c.length_mm), pad_span_mm + pad_along)
        body_wid_mm = max(float(c.width_mm), pad_perp)
        gt_cx_mm = 0.5 * (tpx_c + opx_c)
        gt_cy_mm = 0.5 * (tpy_c + opy_c)

        pin_cands = ic_pin_centers.get(str(gt.owner_pin_num), [])
        if not pin_cands:
            return None
        # Deterministic inference-visible IC pin selection (zero hidden GT coordinate lookup!)
        net_matched_pins = [pt for pt in pin_cands if pt[2] == gt.owner_net_id]
        pin_pool = net_matched_pins if net_matched_pins else pin_cands
        pin_lx, pin_ly, _ = min(pin_pool, key=lambda pt: (round(pt[0], 4), round(pt[1], 4), pt[2]))
        out_nx, out_ny = get_ic_pin_outward_normal_canonical(pin_lx, pin_ly, ax0, ay0, ax1, ay1)
        attached_pins.add(str(gt.owner_pin_num))

        t_nid = int(target_pad.net_id if target_pad.net_id > 0 else gt.owner_net_id)
        o_nid = int(other_pad.net_id)
        same_layer = 1.0 if (c.layer == ic.layer) else -1.0
        pin_angle = math.atan2(pin_ly - anchor_cy_c, pin_lx - anchor_cx_c)

        mov_raw.append(
            {
                "comp": c,
                "gt": gt,
                "pin_num": str(gt.owner_pin_num),
                "pin_angle": pin_angle,
                "pin_lx": pin_lx,
                "pin_ly": pin_ly,
                "out_nx": out_nx,
                "out_ny": out_ny,
                "body_len_mm": body_len_mm,
                "body_wid_mm": body_wid_mm,
                "pad_span_mm": pad_span_mm,
                "gt_cx_mm": gt_cx_mm,
                "gt_cy_mm": gt_cy_mm,
                "gt_cos": gt_cos,
                "gt_sin": gt_sin,
                "same_layer": same_layer,
                "t_nid": t_nid,
                "o_nid": o_nid,
                "pad_match_mode": pad_match_mode,
                "polarity_valid": polarity_valid,
            }
        )
        topo_entries.append(
            {
                "comp": c,
                "owner_pin_num": str(gt.owner_pin_num),
                "target_net_id": t_nid,
                "other_net_id": o_nid,
            }
        )

    # Sort movables deterministically by intrinsic IC pin angle + ref (zero placement leakage!)
    mov_raw.sort(key=lambda m: (round(m["pin_angle"], 4), m["comp"].ref))
    ref_to_mov_idx = {m["comp"].ref: idx for idx, m in enumerate(mov_raw)}

    pairs_ref, chains_ref = detect_topology_pairs_and_chains(board, ic, topo_entries, ipins)
    pair_idx_list = [(ref_to_mov_idx[a], ref_to_mov_idx[b]) for a, b in pairs_ref if a in ref_to_mov_idx and b in ref_to_mov_idx]
    chain_idx_list = [
        [ref_to_mov_idx[r] for r in ch if r in ref_to_mov_idx]
        for ch in chains_ref
    ]
    chain_idx_list = [ch for ch in chain_idx_list if len(ch) >= 2]

    feed_set = {ch[-1] for ch in chain_idx_list if mov_raw[ch[-1]]["comp"].category in ("R", "FB", "L")}
    hf_chain_set = {ch[0] for ch in chain_idx_list if mov_raw[ch[0]]["comp"].category == "C"}
    bulk_chain_set = {
        idx for ch in chain_idx_list for idx in ch[1:] if idx not in feed_set and mov_raw[idx]["comp"].category == "C"
    }
    pair_member_set = {i for a, b in pair_idx_list for i in (a, b)}

    # Exit corridor nodes (<= 12 unoccupied signal/clock IC pins)
    exit_raw: List[Dict[str, Any]] = []
    seen_exit = set()
    for pnum, pts in sorted(ic_pin_centers.items()):
        if pnum in attached_pins or pnum in seen_exit:
            continue
        lx, ly, nid = pts[0]
        ni = board.nets.get(nid)
        if ni is None or ni.is_gnd or ni.is_power:
            continue
        seen_exit.add(pnum)
        nx, ny = get_ic_pin_outward_normal_canonical(lx, ly, ax0, ay0, ax1, ay1)
        exit_raw.append({"pnum": pnum, "lx": lx, "ly": ly, "nx": nx, "ny": ny, "nid": nid})
    exit_raw = exit_raw[:12]

    # Fixed context obstacle nodes (<= 12: prioritize signal-connected IC/CONN/XTAL <= 35 mm, then nearby <= 15 mm)
    owned_refs = {m["comp"].ref for m in mov_raw}
    mov_sig_nets = {
        nid
        for m in mov_raw
        for nid in (m["t_nid"], m["o_nid"])
        if nid > 0 and nid in board.nets and not board.nets[nid].is_gnd and not board.nets[nid].is_power
    }
    obs_raw: List[Dict[str, Any]] = []
    for c in board.components:
        if c.dnp or c.ref == ic.ref or c.ref in owned_refs:
            continue
        cx_u, cy_u = comp_center_of_envelope_up(c)
        lx, ly = global_up_to_ic_local(cx_u, cy_u, ic_x_up, ic_y_up, ic_rot)
        d = math.hypot(lx, ly)
        cnets = comp_to_nets.get(c.ref, set())
        is_sig_ctx = (c.category in ("IC", "CONN", "XTAL")) and bool(cnets & mov_sig_nets)
        if d > (35.0 if is_sig_ctx else 15.0):
            continue
        x0, y0, x1, y1 = comp_pad_envelope_up_mm(c)
        corners = [global_up_to_ic_local(px, py, ic_x_up, ic_y_up, ic_rot) for px in (x0, x1) for py in (y0, y1)]
        ox0, oy0 = min(p[0] for p in corners), min(p[1] for p in corners)
        ox1, oy1 = max(p[0] for p in corners), max(p[1] for p in corners)
        same_l = 1.0 if c.layer == ic.layer else -1.0
        # NOTE (V3 P0 fix): Strictly inference-visible obstacle selection — NEVER peek at hidden GT movable poses!
        obs_raw.append(
            {
                "comp": c,
                "cx": 0.5 * (ox0 + ox1),
                "cy": 0.5 * (oy0 + oy1),
                "w": max(0.3, ox1 - ox0),
                "h": max(0.3, oy1 - oy0),
                "same_l": same_l,
                "is_sig_ctx": is_sig_ctx,
                "d": d,
            }
        )
    obs_raw.sort(key=lambda o: (0 if o["is_sig_ctx"] else 1, o["d"], o["comp"].ref))
    obs_raw = obs_raw[:12]

    n_p = len(mov_raw)
    n_exit = len(exit_raw)
    n_obs = len(obs_raw)
    n_tot = 1 + n_p + n_exit + n_obs

    node_feats_32 = np.zeros((n_tot, NODE_FEAT_32_DIM), dtype=np.float32)
    node_type = np.zeros(n_tot, dtype=np.uint8)
    intrinsic_lw = np.zeros((n_tot, 2), dtype=np.float32)
    pad_span = np.zeros(n_tot, dtype=np.float32)
    pin_xy = np.zeros((n_tot, 2), dtype=np.float32)
    pin_normal = np.zeros((n_tot, 2), dtype=np.float32)
    fixed_pose = np.zeros((n_tot, 5), dtype=np.float32)
    topo_feats = np.zeros((n_tot, 5), dtype=np.float32)
    anchor_hw = np.array([anchor_w_mm * 0.1, anchor_h_mm * 0.1], dtype=np.float32)

    # Index 0: Anchor IC
    node_feats_32[0] = _encode_comp_32_safe(ic, comp_to_nets.get(ic.ref, set()), board.nets)
    node_type[0] = 0
    intrinsic_lw[0] = anchor_hw
    fixed_pose[0] = [anchor_cx_c * 0.1, anchor_cy_c * 0.1, 1.0, 0.0, 1.0]

    # Indices 1..N_p: Movable passives
    y_gt = np.zeros((n_p, 5), dtype=np.float32)
    z_gt = np.zeros(n_p, dtype=np.int64)
    aux_pin_dot = np.zeros(n_p, dtype=np.float32)
    role_gt = np.zeros(n_p, dtype=np.uint8)
    pad_match_mode_arr = np.zeros(n_p, dtype=np.uint8)
    polarity_valid_arr = np.zeros(n_p, dtype=np.float32)
    mov_refs: List[str] = []

    for i, m in enumerate(mov_raw):
        ni_node = 1 + i
        c = m["comp"]
        gt = m["gt"]
        mov_refs.append(c.ref)
        node_feats_32[ni_node] = _encode_comp_32_safe(c, comp_to_nets.get(c.ref, set()), board.nets)
        node_type[ni_node] = 1
        intrinsic_lw[ni_node] = [m["body_len_mm"] * 0.1, m["body_wid_mm"] * 0.1]
        pad_span[ni_node] = m["pad_span_mm"] * 0.1
        pin_xy[ni_node] = [m["pin_lx"] * 0.1, m["pin_ly"] * 0.1]
        pin_normal[ni_node] = [m["out_nx"], m["out_ny"]]

        if i in hf_chain_set:
            prio, ch_role = 30.0 / 35.0, 1.0
        elif i in feed_set:
            prio, ch_role = -25.0 / 35.0, -1.0
        elif i in bulk_chain_set:
            prio, ch_role = -10.0 / 35.0, 0.5
        elif c.category == "C" and m["body_len_mm"] <= 1.8:
            prio, ch_role = 24.0 / 35.0, 0.0
        elif c.category == "C" and m["body_len_mm"] >= 2.2:
            prio, ch_role = -10.0 / 35.0, 0.0
        elif c.category == "R":
            prio, ch_role = 10.0 / 35.0, 0.0
        else:
            prio, ch_role = 5.0 / 35.0, 0.0

        t_ni = board.nets.get(m["t_nid"])
        is_sig = 1.0 if (t_ni is not None and not t_ni.is_power and not t_ni.is_gnd) else 0.0
        topo_feats[ni_node] = [
            1.0 if c.category == "C" else 0.0,
            prio,
            ch_role,
            1.0 if i in pair_member_set else 0.0,
            is_sig,
        ]

        dx_n = max(-2.0, min(2.0, (m["gt_cx_mm"] - m["pin_lx"]) * 0.1))
        dy_n = max(-2.0, min(2.0, (m["gt_cy_mm"] - m["pin_ly"]) * 0.1))
        y_gt[i] = [dx_n, dy_n, m["gt_cos"], m["gt_sin"], m["same_layer"]]
        z_gt[i] = pose_to_token_z(m["gt_cos"], m["gt_sin"], m["same_layer"], anchor_layer=anchor_layer)
        pad_match_mode_arr[i] = int(m["pad_match_mode"])
        polarity_valid_arr[i] = float(m["polarity_valid"])

        # Vector from passive center toward target pin
        vx, vy = m["pin_lx"] - m["gt_cx_mm"], m["pin_ly"] - m["gt_cy_mm"]
        vn = max(1e-4, math.hypot(vx, vy))
        aux_pin_dot[i] = m["gt_cos"] * (vx / vn) + m["gt_sin"] * (vy / vn)
        role_gt[i] = int(gt.role_idx)

    # Exit corridors (1+n_p .. 1+n_p+n_exit-1)
    for j, ex in enumerate(exit_raw):
        ni_node = 1 + n_p + j
        node_type[ni_node] = 2
        node_feats_32[ni_node, 30] = 1.0  # signal flag
        cx_cor = (ex["lx"] + 1.6 * ex["nx"]) * 0.1
        cy_cor = (ex["ly"] + 1.6 * ex["ny"]) * 0.1
        intrinsic_lw[ni_node] = [0.28, 0.06]  # 2.8mm x 0.6mm escape corridor
        pin_xy[ni_node] = [ex["lx"] * 0.1, ex["ly"] * 0.1]
        pin_normal[ni_node] = [ex["nx"], ex["ny"]]
        fixed_pose[ni_node] = [cx_cor, cy_cor, ex["nx"], ex["ny"], 1.0]

    # Fixed obstacles (1+n_p+n_exit .. n_tot-1)
    for j, ob in enumerate(obs_raw):
        ni_node = 1 + n_p + n_exit + j
        oc = ob["comp"]
        node_type[ni_node] = 3
        node_feats_32[ni_node] = _encode_comp_32_safe(oc, comp_to_nets.get(oc.ref, set()), board.nets)
        intrinsic_lw[ni_node] = [ob["w"] * 0.1, ob["h"] * 0.1]
        pin_xy[ni_node] = [ob["cx"] * 0.1, ob["cy"] * 0.1]
        fixed_pose[ni_node] = [ob["cx"] * 0.1, ob["cy"] * 0.1, 1.0, 0.0, ob["same_l"]]

    # Build sparse multi-relational edges (rel, u, v) for R = 6
    edge_set = set()
    def _add_bi(rel: int, u: int, v: int) -> None:
        if u != v:
            edge_set.add((rel, u, v))
            edge_set.add((rel, v, u))

    # Rel 0/1/2: shared signal / power / gnd net among component nodes (anchor, movables, obstacles)
    comp_nodes: List[Tuple[int, set]] = [(0, comp_to_nets.get(ic.ref, set()))]
    for i, m in enumerate(mov_raw):
        comp_nodes.append((1 + i, comp_to_nets.get(m["comp"].ref, set())))
    for j, ob in enumerate(obs_raw):
        comp_nodes.append((1 + n_p + n_exit + j, comp_to_nets.get(ob["comp"].ref, set())))

    by_net_nodes: Dict[int, List[int]] = defaultdict(list)
    for u, nids in comp_nodes:
        for nid in nids:
            if nid > 0:
                by_net_nodes[nid].append(u)
    for j, ex in enumerate(exit_raw):
        if ex["nid"] > 0:
            by_net_nodes[ex["nid"]].append(1 + n_p + j)

    for nid, nlist in by_net_nodes.items():
        ni_obj = board.nets.get(nid)
        if ni_obj is None or len(nlist) < 2:
            continue
        rel = 2 if ni_obj.is_gnd else (1 if ni_obj.is_power else 0)
        if rel == 2 and len(nlist) > 20:
            # Connect movables to anchor on GND, skip noisy all-to-all GND clique > 20
            if 0 in nlist:
                for u in nlist:
                    _add_bi(rel, 0, u)
            continue
        for a_i in range(len(nlist)):
            for b_i in range(a_i + 1, len(nlist)):
                _add_bi(rel, nlist[a_i], nlist[b_i])

    # Rel 3: Adjacent IC pin coupling (movable <-> movable, movable <-> exit corridor)
    pin_attached_nodes: List[Tuple[int, str, float, float]] = [
        (1 + i, m["pin_num"], m["pin_lx"], m["pin_ly"]) for i, m in enumerate(mov_raw)
    ] + [
        (1 + n_p + j, ex["pnum"], ex["lx"], ex["ly"]) for j, ex in enumerate(exit_raw)
    ]
    for a_i in range(len(pin_attached_nodes)):
        u, p1, x1, y1 = pin_attached_nodes[a_i]
        for b_i in range(a_i + 1, len(pin_attached_nodes)):
            v, p2, x2, y2 = pin_attached_nodes[b_i]
            if p1 != p2 and math.hypot(x1 - x2, y1 - y2) <= 1.8:
                _add_bi(3, u, v)

    # Rel 4: Symmetric / differential pair partner
    for a_idx, b_idx in pair_idx_list:
        _add_bi(4, 1 + a_idx, 1 + b_idx)

    # Rel 5: Same RC/LC filter chain or same (owner_pin_num, target_net_id)
    for ch in chain_idx_list:
        for k1 in range(len(ch)):
            for k2 in range(k1 + 1, len(ch)):
                _add_bi(5, 1 + ch[k1], 1 + ch[k2])
    by_pin_target = defaultdict(list)
    for i, m in enumerate(mov_raw):
        by_pin_target[(m["pin_num"], m["t_nid"])].append(1 + i)
    for grp in by_pin_target.values():
        if len(grp) >= 2:
            for k1 in range(len(grp)):
                for k2 in range(k1 + 1, len(grp)):
                    _add_bi(5, grp[k1], grp[k2])

    edges_u8 = np.array(sorted(edge_set), dtype=np.uint8) if edge_set else np.zeros((0, 3), dtype=np.uint8)

    chain_next_idx = np.full(n_p, -1, dtype=np.int16)
    chain_step_norm = np.full(n_p, -1.0, dtype=np.float32)
    for ch in chain_idx_list:
        clen = max(1, len(ch) - 1)
        for k in range(len(ch)):
            chain_step_norm[ch[k]] = float(k) / float(clen)
            if k < len(ch) - 1:
                chain_next_idx[ch[k]] = ch[k + 1]

    # Compute pure-topology pin-group slot rank + nearest other_net anchor pad offset
    ic_pts_by_net: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    for pts in ic_pin_centers.values():
        for lx, ly, nid in pts:
            if nid > 0:
                ic_pts_by_net[nid].append((lx, ly))

    pin_grp_buckets: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    for i, m in enumerate(mov_raw):
        pin_grp_buckets[(m["pin_num"], m["t_nid"])].append(i)
    pin_grp_idx = np.zeros(n_p, dtype=np.float32)
    pin_grp_cnt = np.zeros(n_p, dtype=np.float32)
    for grp in pin_grp_buckets.values():
        grp_sorted = sorted(grp, key=lambda idx: (-topo_feats[1 + idx, 1], mov_raw[idx]["body_len_mm"], mov_raw[idx]["comp"].ref))
        cnt = len(grp_sorted)
        for r_k, idx in enumerate(grp_sorted):
            pin_grp_idx[idx] = float(r_k) / float(max(1, cnt - 1)) if cnt > 1 else 0.0
            pin_grp_cnt[idx] = math.log1p(cnt) / 2.5

    flow_extra = np.zeros((n_tot, FLOW_EXTRA_DIM), dtype=np.float32)
    for i, m in enumerate(mov_raw):
        ni_node = 1 + i
        flow_extra[ni_node, 0] = pin_grp_idx[i]
        flow_extra[ni_node, 1] = pin_grp_cnt[i]
        flow_extra[ni_node, 2] = chain_step_norm[i]
        other_pts = ic_pts_by_net.get(m["o_nid"], [])
        if other_pts:
            ox, oy = min(other_pts, key=lambda pt: math.hypot(pt[0] - m["pin_lx"], pt[1] - m["pin_ly"]))
            flow_extra[ni_node, 3] = 1.0
            flow_extra[ni_node, 4] = max(-2.0, min(2.0, (ox - m["pin_lx"]) * 0.1))
            flow_extra[ni_node, 5] = max(-2.0, min(2.0, (oy - m["pin_ly"]) * 0.1))

    fam_meta = [{"role": m["gt"].role, "category": m["comp"].category} for m in mov_raw]
    family = classify_ic_family(ic, fam_meta, rec.get("domain_tags"))

    # Optional SubcircuitGPS v2 input subgraph for frozen priors
    sg_v2 = gf2.extract_ic_subgraph_v2(
        board,
        ic.ref,
        max_nodes=96,
        preindexed=preindexed,
        ic_pins_cache=ic_pins_cache,
        sch_placements=sch_placements,
    )
    gps_cache = None
    if sg_v2 is not None and sg_v2.pair_feats.shape[0] > 0:
        mov_gnn_idx = np.array([sg_v2.comp_to_idx.get(ref, 0) for ref in mov_refs], dtype=np.int64)
        # Store sparse adj edges for compact disk caching
        nz = np.argwhere(sg_v2.adj > 0.0).astype(np.uint16)
        nz_vals = sg_v2.adj[nz[:, 0], nz[:, 1], nz[:, 2]].astype(np.float16)
        gps_cache = {
            "node_feats": sg_v2.node_feats.astype(np.float16),
            "adj_idx": nz,
            "adj_vals": nz_vals,
            "n_gnn": int(sg_v2.node_feats.shape[0]),
            "pair_indices": sg_v2.pair_indices.astype(np.uint16),
            "pair_feats": sg_v2.pair_feats.astype(np.float16),
            "mov_gnn_idx": mov_gnn_idx.astype(np.uint8),
        }

    return {
        "board_id": rec["board_id"],
        "repo": rec.get("repo", ""),
        "ic_ref": ic.ref,
        "family": family or "general",
        "n_mov": n_p,
        "n_exit": n_exit,
        "n_obs": n_obs,
        "n_total": n_tot,
        "anchor_hw": anchor_hw,
        "node_feats_32": node_feats_32,
        "node_type": node_type,
        "intrinsic_lw": intrinsic_lw,
        "pad_span": pad_span,
        "pin_xy": pin_xy,
        "pin_normal": pin_normal,
        "fixed_pose": fixed_pose,
        "topo_feats": topo_feats,
        "flow_extra": flow_extra,
        "gnn_priors": np.zeros((n_p, GNN_PRIOR_DIM), dtype=np.float16),
        "edges_u8": edges_u8,
        "y_gt": y_gt,
        "z_gt": z_gt,
        "anchor_layer": anchor_layer,
        "pad_match_mode": pad_match_mode_arr,
        "polarity_valid": polarity_valid_arr,
        "aux_pin_dot": aux_pin_dot,
        "role_gt": role_gt,
        "pairs": pair_idx_list,
        "chains": chain_idx_list,
        "chain_next_idx": chain_next_idx,
        "mov_refs": mov_refs,
        "gps_cache": gps_cache,
    }


def compute_gnn_priors_for_samples(samples: List[Dict[str, Any]], onnx_path: Optional[Path]) -> None:
    """Run frozen SubcircuitGPS v2/v2.1 ONNX CPU inference to populate `gnn_priors` [N_p, 16]."""
    if onnx_path is None or not onnx_path.exists():
        return
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    for s in samples:
        gc = s.get("gps_cache")
        if gc is None:
            continue
        ng = gc["n_gnn"]
        adj = np.zeros((4, ng, ng), dtype=np.float32)
        idx = gc["adj_idx"]
        if len(idx) > 0:
            adj[idx[:, 0], idx[:, 1], idx[:, 2]] = gc["adj_vals"].astype(np.float32)
        feed = {
            "node_feats": gc["node_feats"].astype(np.float32),
            "adj": adj,
            "pair_indices": gc["pair_indices"].astype(np.int64),
            "pair_feats": gc["pair_feats"].astype(np.float32),
        }
        rl, _, _, pp = sess.run(None, feed)
        # Softmax role_logits
        rl_s = rl - np.max(rl, axis=-1, keepdims=True)
        rl_e = np.exp(rl_s)
        role_probs = rl_e / np.sum(rl_e, axis=-1, keepdims=True)
        m_idx = gc["mov_gnn_idx"].astype(np.int64)
        priors = np.concatenate([role_probs[m_idx], np.clip(pp[m_idx, :6], -5.0, 5.0)], axis=-1)
        s["gnn_priors"] = priors.astype(np.float16)


def _d4_transform_2d(arr: np.ndarray, rot_k: int, flip_x: bool) -> np.ndarray:
    """Apply D4 orthogonal transform (rotate CCW by rot_k*90 deg, optional flip X) to [..., 2]."""
    out = arr.copy()
    if flip_x:
        out[..., 0] = -out[..., 0]
    k = rot_k % 4
    if k == 1:
        x, y = out[..., 0].copy(), out[..., 1].copy()
        out[..., 0] = -y
        out[..., 1] = x
    elif k == 2:
        out[..., 0] = -out[..., 0]
        out[..., 1] = -out[..., 1]
    elif k == 3:
        x, y = out[..., 0].copy(), out[..., 1].copy()
        out[..., 0] = y
        out[..., 1] = -x
    return out


def apply_c4_rotation(sample: Dict[str, Any], rot_k: int) -> Dict[str, Any]:
    """Apply pure C4 proper rotation (rot_k in 0..3, det=+1) preserving layer chirality."""
    return apply_d4_sample(sample, int(rot_k) % 4, allow_mirror=False)


def apply_d4_sample(
    sample: Dict[str, Any],
    sym_id: int,
    allow_mirror: bool = False,
) -> Dict[str, Any]:
    """Return a shallow-copied LayoutSample transformed by exact C4 rotation (0..3) or mirrored D4 (4..7).

    Strictly separates proper rotations (sym_id in 0..3, always physically valid) from improper mirror
    reflections (sym_id in 4..7, det=-1). Mirror reflections require `allow_mirror=True` and explicitly
    synchronize board-side chirality (`anchor_layer` flipped 1<->2, `chirality_sign` negated, `is_mirrored`
    toggled, and `z_gt` updated consistently under A_z = R(k*pi/2)*M^b).
    """
    sym = int(sym_id) % 8
    if sym == 0:
        return sample
    rot_k = sym % 4
    flip_x = sym >= 4
    if flip_x and not allow_mirror:
        raise ValueError(
            f"Improper mirror sym_id={sym} requires allow_mirror=True with explicit chirality/layer sync; "
            f"use sym_id in 0..3 (or apply_c4_rotation) for safe pure-rotation augmentation."
        )

    out = dict(sample)
    out["pin_xy"] = _d4_transform_2d(sample["pin_xy"], rot_k, flip_x)
    out["pin_normal"] = _d4_transform_2d(sample["pin_normal"], rot_k, flip_x)
    swap_mask = (sample["node_type"] == 0) | (sample["node_type"] == 3)
    if rot_k % 2 == 1:
        ahw = sample["anchor_hw"]
        out["anchor_hw"] = np.array([ahw[1], ahw[0]], dtype=np.float32)
        ilw = sample["intrinsic_lw"].copy()
        ilw[swap_mask] = ilw[swap_mask][:, [1, 0]]
        out["intrinsic_lw"] = ilw
    if "flow_extra" in sample:
        fe = sample["flow_extra"].copy()
        fe[:, 4:6] = _d4_transform_2d(fe[:, 4:6], rot_k, flip_x)
        out["flow_extra"] = fe

    fp = sample["fixed_pose"].copy()
    fp[:, 0:2] = _d4_transform_2d(fp[:, 0:2], rot_k, flip_x)
    # S5 §2.4 fix: anchor (type=0) & fixed obstacles (type=3) store world AABB in intrinsic_lw
    # (already swapped on odd 90° rotations above), so their orientation MUST remain (1, 0) to
    # prevent 90°/270° double-swap in dynamic half-extent calculations! Only rotate non-AABB fixed nodes (e.g. exit corridors).
    non_aabb = ~swap_mask
    if np.any(non_aabb):
        fp[non_aabb, 2:4] = _d4_transform_2d(fp[non_aabb, 2:4], rot_k, flip_x)
    if np.any(swap_mask):
        fp[swap_mask, 2] = 1.0
        fp[swap_mask, 3] = 0.0
    out["fixed_pose"] = fp

    yg = sample["y_gt"].copy()
    yg[:, 0:2] = _d4_transform_2d(yg[:, 0:2], rot_k, flip_x)
    yg[:, 2:4] = _d4_transform_2d(yg[:, 2:4], rot_k, flip_x)
    out["y_gt"] = yg

    cur_anc_layer = int(sample.get("anchor_layer", 1))
    if flip_x:
        # Mirroring 2D X reverses board chirality (viewing board from opposite face -> flip absolute layer)
        new_anc_layer = 2 if cur_anc_layer == 1 else 1
        out["anchor_layer"] = new_anc_layer
        out["is_mirrored"] = not bool(sample.get("is_mirrored", False))
        out["chirality_sign"] = -int(sample.get("chirality_sign", 1))
        out["mirror_synced"] = True
    else:
        new_anc_layer = cur_anc_layer

    if "z_gt" in sample:
        n_p = int(sample["n_mov"])
        z_new = np.zeros(n_p, dtype=np.int64)
        for i in range(n_p):
            z_new[i] = pose_to_token_z(float(yg[i, 2]), float(yg[i, 3]), float(yg[i, 4]), anchor_layer=new_anc_layer)
        out["z_gt"] = z_new
    return out


def build_cond_and_adj(sample: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble dense cond_feats [N, COND_DIM] and row-normalized adj [6, N, N]."""
    n_tot = sample["n_total"]
    n_mov = sample["n_mov"]
    gnn_full = np.zeros((n_tot, GNN_PRIOR_DIM), dtype=np.float32)
    gnn_full[1 : 1 + n_mov] = sample["gnn_priors"].astype(np.float32)

    type_oh = np.zeros((n_tot, NODE_TYPE_DIM), dtype=np.float32)
    type_oh[np.arange(n_tot), sample["node_type"]] = 1.0

    ahw = np.broadcast_to(sample["anchor_hw"][None, :], (n_tot, 2)).astype(np.float32)
    cond = np.concatenate(
        [
            sample["node_feats_32"],
            type_oh,
            sample["intrinsic_lw"],
            sample["pad_span"][:, None],
            sample["pin_xy"],
            sample["pin_normal"],
            sample["topo_feats"],
            ahw,
            gnn_full,
        ],
        axis=-1,
    ).astype(np.float32)

    adj_raw = np.zeros((NUM_RELATIONS_GEN, n_tot, n_tot), dtype=np.float32)
    edges = sample["edges_u8"]
    if len(edges) > 0:
        adj_raw[edges[:, 0], edges[:, 1], edges[:, 2]] = 1.0
    deg = np.maximum(adj_raw.sum(axis=-1, keepdims=True), 1.0)
    adj = (adj_raw / deg).astype(np.float32)
    return cond, adj


def build_flow_cond_and_adj(sample: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble [N, 72] Flow conditional features (66 Critic base + 6 pin-slot/anchor-other features)."""
    cond66, adj = build_cond_and_adj(sample)
    fe = sample.get("flow_extra")
    if fe is None:
        fe = np.zeros((sample["n_total"], FLOW_EXTRA_DIM), dtype=np.float32)
    return np.concatenate([cond66, fe.astype(np.float32)], axis=-1).astype(np.float32), adj


def assemble_full_pose(sample: Dict[str, Any], mov_y: np.ndarray) -> np.ndarray:
    """Combine fixed_pose (anchor/exits/obs) + movable y [N_p, 5] -> full world pose [N, 5] (x, y, cos, sin, layer)."""
    n_tot = sample["n_total"]
    n_mov = sample["n_mov"]
    pose = sample["fixed_pose"].copy()
    # Movable center x = pin_x + dx, y = pin_y + dy
    pose[1 : 1 + n_mov, 0:2] = sample["pin_xy"][1 : 1 + n_mov] + mov_y[:, 0:2]
    pose[1 : 1 + n_mov, 2:5] = mov_y[:, 2:5]
    return pose


def fixture_to_layout_sample(fx: Dict[str, Any], onnx_path: Optional[Path] = None) -> Dict[str, Any]:
    """Convert a Stage A bench_100 fixture directly into a LayoutSample (zero train-eval skew!)."""
    n_p = len(fx["parts"])
    n_exit = min(12, len(fx["exit_pins"]))
    n_obs = min(12, len(fx["fixed_obstacles"]))
    n_tot = 1 + n_p + n_exit + n_obs

    gf = load_gnn_lab_module("graph_features")
    sch = load_gnn_lab_module("schema")

    # Reconstruct lightweight NetInfo/ComponentInfo for universal 32-dim features
    node_feats_32 = np.zeros((n_tot, NODE_FEAT_32_DIM), dtype=np.float32)
    node_type = np.zeros(n_tot, dtype=np.uint8)
    intrinsic_lw = np.zeros((n_tot, 2), dtype=np.float32)
    pad_span = np.zeros(n_tot, dtype=np.float32)
    pin_xy = np.zeros((n_tot, 2), dtype=np.float32)
    pin_normal = np.zeros((n_tot, 2), dtype=np.float32)
    fixed_pose = np.zeros((n_tot, 5), dtype=np.float32)
    topo_feats = np.zeros((n_tot, 5), dtype=np.float32)

    ab = fx["anchor_bounds_nm"]
    anchor_w_mm = nm_to_mm(ab.width())
    anchor_h_mm = nm_to_mm(ab.height())
    anchor_cx_mm = nm_to_mm((ab.min_x_nm + ab.max_x_nm) // 2)
    anchor_cy_mm = nm_to_mm((ab.min_y_nm + ab.max_y_nm) // 2)
    anchor_hw = np.array([anchor_w_mm * 0.1, anchor_h_mm * 0.1], dtype=np.float32)

    # Anchor 32-dim features
    node_feats_32[0, 0] = 1.0  # IC
    node_feats_32[0, 10] = 1.0 if fx["ic_pin_count"] >= 16 else 0.0
    node_feats_32[0, 11] = math.log1p(max(anchor_w_mm, anchor_h_mm))
    node_feats_32[0, 12] = math.log1p(min(anchor_w_mm, anchor_h_mm))
    node_feats_32[0, 13] = min(anchor_w_mm, anchor_h_mm) / max(anchor_w_mm, anchor_h_mm, 0.1)
    node_feats_32[0, 14] = math.log1p(max(1, fx["ic_pin_count"]))
    node_feats_32[0, 24] = 1.0
    node_feats_32[0, 25] = 1.0
    node_feats_32[0, 30] = 1.0
    intrinsic_lw[0] = anchor_hw
    fixed_pose[0] = [anchor_cx_mm * 0.1, anchor_cy_mm * 0.1, 1.0, 0.0, 1.0]

    ref_to_idx = {pm["ref"]: i for i, pm in enumerate(fx["parts"])}
    feed_set = {ref_to_idx[ch[-1]] for ch in fx["chains"] if len(ch) >= 2 and ch[-1] in ref_to_idx}
    hf_set = {ref_to_idx[ch[0]] for ch in fx["chains"] if len(ch) >= 2 and ch[0] in ref_to_idx}
    bulk_set = {
        ref_to_idx[r] for ch in fx["chains"] for r in ch[1:] if r in ref_to_idx and ref_to_idx[r] not in feed_set
    }
    pair_set = {ref_to_idx[r] for a, b in fx["pairs"] for r in (a, b) if r in ref_to_idx}

    y_gt = np.zeros((n_p, 5), dtype=np.float32)
    z_gt = np.zeros(n_p, dtype=np.int64)
    pad_match_mode_arr = np.full(n_p, PAD_MATCH_EXACT, dtype=np.uint8)
    polarity_valid_arr = np.ones(n_p, dtype=np.float32)
    aux_pin_dot = np.zeros(n_p, dtype=np.float32)
    role_gt = np.zeros(n_p, dtype=np.uint8)
    mov_refs = []

    for i, pm in enumerate(fx["parts"]):
        ni_node = 1 + i
        mov_refs.append(pm["ref"])
        node_type[ni_node] = 1
        cat = pm["category"]
        node_feats_32[ni_node, sch.COMP_CAT_TO_IDX.get(cat, 8)] = 1.0
        l_mm = nm_to_mm(pm["body_len_nm"])
        w_mm = nm_to_mm(pm["body_wid_nm"])
        node_feats_32[ni_node, 11] = math.log1p(max(0.1, l_mm))
        node_feats_32[ni_node, 12] = math.log1p(max(0.1, w_mm))
        node_feats_32[ni_node, 13] = min(l_mm, w_mm) / max(l_mm, w_mm, 0.1)
        node_feats_32[ni_node, 14] = math.log1p(2)
        node_feats_32[ni_node, 15] = 1.0
        node_feats_32[ni_node, 16], node_feats_32[ni_node, 17] = sch.norm_log10_cap(pm.get("cap_f"))
        node_feats_32[ni_node, 18], node_feats_32[ni_node, 19] = sch.norm_log10_res(pm.get("res_ohm"))
        # Net flags
        is_p_t, is_g_t = sch.classify_net(pm["target_net"])
        is_p_o, is_g_o = sch.classify_net(pm["other_net"])
        node_feats_32[ni_node, 24] = 1.0 if (is_p_t or is_p_o) else 0.0
        node_feats_32[ni_node, 25] = 1.0 if (is_g_t or is_g_o) else 0.0
        touches_sig = (not is_p_t and not is_g_t) or (not is_p_o and not is_g_o)
        node_feats_32[ni_node, 28] = math.log1p(2)
        node_feats_32[ni_node, 29] = 0.0 if touches_sig else 1.0
        node_feats_32[ni_node, 30] = 1.0 if touches_sig else 0.0
        node_feats_32[ni_node, 31] = 1.0 if (not is_p_t and not is_g_t and not is_p_o and not is_g_o) else 0.0

        intrinsic_lw[ni_node] = [l_mm * 0.1, w_mm * 0.1]
        pad_span[ni_node] = nm_to_mm(pm["pad_span_nm"]) * 0.1
        px_mm = nm_to_mm(pm["target_pin_x_nm"])
        py_mm = nm_to_mm(pm["target_pin_y_nm"])
        pin_xy[ni_node] = [px_mm * 0.1, py_mm * 0.1]
        pin_normal[ni_node] = [pm["outward_nx"], pm["outward_ny"]]

        ch_role = 1.0 if i in hf_set else (-1.0 if i in feed_set else (0.5 if i in bulk_set else 0.0))
        topo_feats[ni_node] = [
            1.0 if pm["is_cap"] else 0.0,
            max(-1.0, min(1.0, pm["priority"] / 35.0)),
            ch_role,
            1.0 if i in pair_set else 0.0,
            1.0 if (not is_p_t and not is_g_t) else 0.0,
        ]

        gt_cx = nm_to_mm(pm["gt_cx_nm"])
        gt_cy = nm_to_mm(pm["gt_cy_nm"])
        dx_n = max(-2.0, min(2.0, (gt_cx - px_mm) * 0.1))
        dy_n = max(-2.0, min(2.0, (gt_cy - py_mm) * 0.1))
        same_l = 1.0 if pm["gt_layer"] == fx["anchor_layer"] else -1.0
        y_gt[i] = [dx_n, dy_n, pm["gt_cos"], pm["gt_sin"], same_l]
        z_gt[i] = pose_to_token_z(pm["gt_cos"], pm["gt_sin"], same_l, anchor_layer=int(fx["anchor_layer"]))
        pad_match_mode_arr[i] = int(pm.get("pad_match_mode", PAD_MATCH_EXACT))
        polarity_valid_arr[i] = float(pm.get("polarity_valid", 1.0 if pad_match_mode_arr[i] == PAD_MATCH_EXACT else 0.0))
        vx, vy = px_mm - gt_cx, py_mm - gt_cy
        vn = max(1e-4, math.hypot(vx, vy))
        aux_pin_dot[i] = pm["gt_cos"] * (vx / vn) + pm["gt_sin"] * (vy / vn)
        role_gt[i] = sch.ROLE_TO_IDX.get(pm["role_gt"], 9)

    for j, ex in enumerate(fx["exit_pins"][:n_exit]):
        ni_node = 1 + n_p + j
        node_type[ni_node] = 2
        node_feats_32[ni_node, 30] = 1.0
        ex_x, ex_y = nm_to_mm(ex["x_nm"]), nm_to_mm(ex["y_nm"])
        cx_c = (ex_x + 1.6 * ex["nx"]) * 0.1
        cy_c = (ex_y + 1.6 * ex["ny"]) * 0.1
        intrinsic_lw[ni_node] = [0.28, 0.06]
        pin_xy[ni_node] = [ex_x * 0.1, ex_y * 0.1]
        pin_normal[ni_node] = [ex["nx"], ex["ny"]]
        fixed_pose[ni_node] = [cx_c, cy_c, ex["nx"], ex["ny"], 1.0]

    for j, ob in enumerate(fx["fixed_obstacles"][:n_obs]):
        ni_node = 1 + n_p + n_exit + j
        node_type[ni_node] = 3
        b = ob["bounds"]
        w_mm = max(0.3, nm_to_mm(b.width()))
        h_mm = max(0.3, nm_to_mm(b.height()))
        cx_c = nm_to_mm((b.min_x_nm + b.max_x_nm) // 2) * 0.1
        cy_c = nm_to_mm((b.min_y_nm + b.max_y_nm) // 2) * 0.1
        w_c = max(0.03, w_mm * 0.1)
        h_c = max(0.03, h_mm * 0.1)
        cat_ob = ob.get("category", "OTHER")
        pc_ob = int(ob.get("pin_count", 2))
        onets = ob.get("net_names", ())
        node_feats_32[ni_node, sch.COMP_CAT_TO_IDX.get(cat_ob, 8)] = 1.0
        node_feats_32[ni_node, 10] = 1.0 if pc_ob >= 16 else 0.0
        node_feats_32[ni_node, 11] = math.log1p(max(w_mm, h_mm))
        node_feats_32[ni_node, 12] = math.log1p(min(w_mm, h_mm))
        node_feats_32[ni_node, 13] = min(w_mm, h_mm) / max(w_mm, h_mm, 0.1)
        node_feats_32[ni_node, 14] = math.log1p(max(1, pc_ob))
        node_feats_32[ni_node, 15] = 1.0 if cat_ob in ("R", "C", "L", "D", "F") else 0.0
        has_p, has_g, has_s = False, False, False
        for onn in onets:
            if not onn:
                continue
            op, og = sch.classify_net(onn)
            has_p = has_p or op
            has_g = has_g or og
            has_s = has_s or (not op and not og)
        if has_p:
            node_feats_32[ni_node, 24] = 1.0
        if has_g:
            node_feats_32[ni_node, 25] = 1.0
        if onets:
            node_feats_32[ni_node, 28] = math.log1p(len(onets))
            node_feats_32[ni_node, 29] = 0.0 if has_s else 1.0
            node_feats_32[ni_node, 30] = 1.0 if has_s else 0.0
            node_feats_32[ni_node, 31] = 1.0 if (has_s and not has_p and not has_g) else 0.0
        intrinsic_lw[ni_node] = [w_c, h_c]
        pin_xy[ni_node] = [cx_c, cy_c]
        same_l = 1.0 if ob["layer"] == fx["anchor_layer"] else -1.0
        fixed_pose[ni_node] = [cx_c, cy_c, 1.0, 0.0, same_l]

    edge_set = set()
    def _add_bi(rel: int, u: int, v: int) -> None:
        if u != v:
            edge_set.add((rel, u, v))
            edge_set.add((rel, v, u))

    by_net = defaultdict(list)
    anchor_net_names = {ap.get("net_name", "") for ap in fx["anchor_pads"] if ap.get("net_name", "")}
    for an in anchor_net_names:
        by_net[an].append(0)
    for i, pm in enumerate(fx["parts"]):
        by_net[pm["target_net"]].append(1 + i)
        by_net[pm["other_net"]].append(1 + i)
    for j, ex in enumerate(fx["exit_pins"][:n_exit]):
        ename = ex.get("net_name", "")
        if ename:
            by_net[ename].append(1 + n_p + j)
    for j, ob in enumerate(fx["fixed_obstacles"][:n_obs]):
        for onn in ob.get("net_names", ()):
            if onn:
                by_net[onn].append(1 + n_p + n_exit + j)
    for nname, nlist in by_net.items():
        if not nname:
            continue
        uniq_nodes = sorted(set(nlist))
        if len(uniq_nodes) < 2:
            continue
        is_p, is_g = sch.classify_net(nname)
        rel = 2 if is_g else (1 if is_p else 0)
        if rel == 2 and len(uniq_nodes) > 20:
            if 0 in uniq_nodes:
                for u in uniq_nodes:
                    _add_bi(rel, 0, u)
            continue
        for a_i in range(len(uniq_nodes)):
            for b_i in range(a_i + 1, len(uniq_nodes)):
                _add_bi(rel, uniq_nodes[a_i], uniq_nodes[b_i])

    by_pin_target = defaultdict(list)
    for i, pm in enumerate(fx["parts"]):
        by_pin_target[(pm["owner_pin_num"], pm["target_net"])].append(1 + i)
    for grp in by_pin_target.values():
        if len(grp) >= 2:
            for k1 in range(len(grp)):
                for k2 in range(k1 + 1, len(grp)):
                    _add_bi(5, grp[k1], grp[k2])

    for i in range(n_p):
        for j in range(i + 1, n_p):
            if math.hypot(pin_xy[1 + i, 0] - pin_xy[1 + j, 0], pin_xy[1 + i, 1] - pin_xy[1 + j, 1]) <= 0.18:
                _add_bi(3, 1 + i, 1 + j)
        for j in range(n_exit):
            if math.hypot(pin_xy[1 + i, 0] - pin_xy[1 + n_p + j, 0], pin_xy[1 + i, 1] - pin_xy[1 + n_p + j, 1]) <= 0.18:
                _add_bi(3, 1 + i, 1 + n_p + j)

    pair_idx_list = [(ref_to_idx[a], ref_to_idx[b]) for a, b in fx["pairs"] if a in ref_to_idx and b in ref_to_idx]
    for a, b in pair_idx_list:
        _add_bi(4, 1 + a, 1 + b)
    chain_idx_list = [[ref_to_idx[r] for r in ch if r in ref_to_idx] for ch in fx["chains"]]
    chain_idx_list = [ch for ch in chain_idx_list if len(ch) >= 2]
    for ch in chain_idx_list:
        for k1 in range(len(ch)):
            for k2 in range(k1 + 1, len(ch)):
                _add_bi(5, 1 + ch[k1], 1 + ch[k2])

    edges_u8 = np.array(sorted(edge_set), dtype=np.uint8) if edge_set else np.zeros((0, 3), dtype=np.uint8)
    chain_next_idx = np.full(n_p, -1, dtype=np.int16)
    chain_step_norm = np.full(n_p, -1.0, dtype=np.float32)
    for ch in chain_idx_list:
        clen = max(1, len(ch) - 1)
        for k in range(len(ch)):
            chain_step_norm[ch[k]] = float(k) / float(clen)
            if k < len(ch) - 1:
                chain_next_idx[ch[k]] = ch[k + 1]

    ic_pts_by_net: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for ap in fx["anchor_pads"]:
        nn = ap.get("net_name", "")
        if nn:
            ic_pts_by_net[nn].append((nm_to_mm(ap["lx_nm"]), nm_to_mm(ap["ly_nm"])))

    pin_grp_buckets: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for i, pm in enumerate(fx["parts"]):
        pin_grp_buckets[(pm["owner_pin_num"], pm["target_net"])].append(i)
    pin_grp_idx = np.zeros(n_p, dtype=np.float32)
    pin_grp_cnt = np.zeros(n_p, dtype=np.float32)
    for grp in pin_grp_buckets.values():
        grp_sorted = sorted(grp, key=lambda idx: (-fx["parts"][idx]["priority"], fx["parts"][idx]["body_len_nm"], fx["parts"][idx]["ref"]))
        cnt = len(grp_sorted)
        for r_k, idx in enumerate(grp_sorted):
            pin_grp_idx[idx] = float(r_k) / float(max(1, cnt - 1)) if cnt > 1 else 0.0
            pin_grp_cnt[idx] = math.log1p(cnt) / 2.5

    flow_extra = np.zeros((n_tot, FLOW_EXTRA_DIM), dtype=np.float32)
    for i, pm in enumerate(fx["parts"]):
        ni_node = 1 + i
        flow_extra[ni_node, 0] = pin_grp_idx[i]
        flow_extra[ni_node, 1] = pin_grp_cnt[i]
        flow_extra[ni_node, 2] = chain_step_norm[i]
        other_pts = ic_pts_by_net.get(pm["other_net"], [])
        if other_pts:
            px_m, py_m = nm_to_mm(pm["target_pin_x_nm"]), nm_to_mm(pm["target_pin_y_nm"])
            ox, oy = min(other_pts, key=lambda pt: math.hypot(pt[0] - px_m, pt[1] - py_m))
            flow_extra[ni_node, 3] = 1.0
            flow_extra[ni_node, 4] = max(-2.0, min(2.0, (ox - px_m) * 0.1))
            flow_extra[ni_node, 5] = max(-2.0, min(2.0, (oy - py_m) * 0.1))

    # Simple synthetic GNN prior fallback from role_gt if no cached subgraph (never used as GT in test!)
    gnn_priors = np.zeros((n_p, GNN_PRIOR_DIM), dtype=np.float16)

    return {
        "board_id": fx["board_id"],
        "repo": fx["repo"],
        "ic_ref": fx["ic_ref"],
        "family": fx["family"],
        "n_mov": n_p,
        "n_exit": n_exit,
        "n_obs": n_obs,
        "n_total": n_tot,
        "anchor_hw": anchor_hw,
        "node_feats_32": node_feats_32,
        "node_type": node_type,
        "intrinsic_lw": intrinsic_lw,
        "pad_span": pad_span,
        "pin_xy": pin_xy,
        "pin_normal": pin_normal,
        "fixed_pose": fixed_pose,
        "topo_feats": topo_feats,
        "flow_extra": flow_extra,
        "gnn_priors": gnn_priors,
        "edges_u8": edges_u8,
        "y_gt": y_gt,
        "z_gt": z_gt,
        "anchor_layer": int(fx["anchor_layer"]),
        "pad_match_mode": pad_match_mode_arr,
        "polarity_valid": polarity_valid_arr,
        "aux_pin_dot": aux_pin_dot,
        "role_gt": role_gt,
        "pairs": pair_idx_list,
        "chains": chain_idx_list,
        "chain_next_idx": chain_next_idx,
        "mov_refs": mov_refs,
        "gps_cache": None,
    }
