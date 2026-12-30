"""Stage A (CPU-Only): 100-Board Real-World Rust `eda-core` End-to-End Benchmark Harness.

Selects 100 diverse unseen IC subcircuits strictly from `v2_test` stratified across all 7
hardware families, converts each into canonical IC-intrinsic nm coordinates, benchmarks:
  1. Human Engineer Ground Truth -> Rust `ROUTE3D`
  2. Current Rust Heuristic (`RELAXED`) -> Rust `ROUTE3D`
(And exposes `evaluate_placement_on_fixture` + `evaluate_suite` for Stage D Flow+Critic!)

Writes:
- data/bench_100_fixtures.pkl
- artifacts/bench_100_baseline.json
- reports/bench_100_baseline.md
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import pickle
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .common import (
    ARTIFACTS_DIR,
    DATA_DIR,
    FAMILIES_7,
    GNN_LAB_ROOT,
    REPORTS_DIR,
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
    read_json_retry,
    rotated_rect_half_extents,
    update_status,
)
from .rust_bridge import BoundsNm, EdaCoreWorker, move_bounds_nm, move_point_nm
from .topology import detect_topology_pairs_and_chains


def _classify_package(ic: Any) -> str:
    txt = f"{ic.footprint} {ic.value}".upper()
    if "QFN" in txt or "DFN" in txt or "VQFN" in txt or "WQFN" in txt:
        return "QFN/DFN"
    if "LQFP" in txt or "TQFP" in txt or "QFP" in txt:
        return "LQFP/QFP"
    if "TSSOP" in txt or "MSOP" in txt or "SSOP" in txt:
        return "TSSOP/SSOP"
    if "SOIC" in txt or "SOP" in txt:
        return "SOIC/SOP"
    if "SOT" in txt or "SC70" in txt or "SC-70" in txt:
        return "SOT"
    if "BGA" in txt or "LGA" in txt:
        return "BGA/LGA"
    return "Other"


def _proper_cross(ax: int, ay: int, bx: int, by: int, cx: int, cy: int, dx: int, dy: int) -> bool:
    """Exact integer cross check matching relaxed.rs `proper_cross`."""
    def orient(px: int, py: int, qx: int, qy: int, rx: int, ry: int) -> int:
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    if max(ax, bx) < min(cx, dx) or max(cx, dx) < min(ax, bx):
        return False
    if max(ay, by) < min(cy, dy) or max(cy, dy) < min(ay, by):
        return False
    o1 = orient(ax, ay, bx, by, cx, cy)
    o2 = orient(ax, ay, bx, by, dx, dy)
    o3 = orient(cx, cy, dx, dy, ax, ay)
    o4 = orient(cx, cy, dx, dy, bx, by)
    return ((o1 > 0 and o2 < 0) or (o1 < 0 and o2 > 0)) and (
        (o3 > 0 and o4 < 0) or (o3 < 0 and o4 > 0)
    )


def _snap_dir_cardinal(cos_r: float, sin_r: float) -> Tuple[float, float]:
    """Snap unit direction vector to nearest cardinal axis {(1,0),(0,1),(-1,0),(0,-1)}."""
    if abs(cos_r) >= abs(sin_r):
        return (1.0 if cos_r >= 0.0 else -1.0, 0.0)
    return (0.0, 1.0 if sin_r >= 0.0 else -1.0)


def _canonical_side(nx: float, ny: float) -> str:
    if nx < -0.5:
        return "left"
    if nx > 0.5:
        return "right"
    if ny < -0.5:
        return "bottom"
    return "top"


def extract_canonical_fixture(
    board: Any,
    rec: Dict[str, Any],
    ic: Any,
    gt_map: Dict[str, Any],
    comp_by_ref: Dict[str, Any],
    ic_pins_cache: Dict[str, Any],
    passive_cats: set,
    filter_gt_colliding_obs: bool = False,
) -> Optional[Dict[str, Any]]:
    """Convert one KiCad IC subcircuit into an exact IC-canonical nm fixture dict."""
    gf = load_gnn_lab_module("graph_features")

    owned_pairs: List[Tuple[Any, Any]] = []
    for ref, gt in gt_map.items():
        c = comp_by_ref.get(ref)
        if c is None or c.category not in passive_cats or c.pin_count != 2 or len(c.pads) < 2:
            continue
        if gt.owner_ic_ref == ic.ref and gt.owner_pin_num is not None and gt.pin_dist_mm <= 15.0:
            owned_pairs.append((c, gt))

    if not (4 <= len(owned_pairs) <= 24):
        return None
    owned_pairs.sort(key=lambda x: x[0].ref)

    # Check GT non-overlap in global coords
    ic_env = comp_pad_envelope_up_mm(ic)
    part_envs = [(c.layer, comp_pad_envelope_up_mm(c)) for c, _ in owned_pairs]
    for lay, box in part_envs:
        if lay == ic.layer and aabb_overlap_mm(box, ic_env) > 0.05:
            return None
    for i in range(len(part_envs)):
        for j in range(i + 1, len(part_envs)):
            if part_envs[i][0] == part_envs[j][0] and aabb_overlap_mm(part_envs[i][1], part_envs[j][1]) > 0.05:
                return None

    fam_passives = [{"role": gt.role, "category": c.category} for c, gt in owned_pairs]
    family = classify_ic_family(ic, fam_passives, rec.get("domain_tags"))
    if family is None:
        return None

    # Anchor IC center in Y-up global coords (canonical origin)
    ic_x_up, ic_y_up = kicad_pt_to_up(ic.x, ic.y)
    ic_rot = float(ic.rot_deg)
    anchor_layer = 1 if ic.layer == "F" else 2

    # Compute IC pads in canonical Y-up IC frame
    anchor_pads: List[Dict[str, Any]] = []
    ic_pin_centers: Dict[str, List[Tuple[float, float, int, str]]] = defaultdict(list)
    ax0, ay0, ax1, ay1 = 1e9, 1e9, -1e9, -1e9
    for pd in ic.pads:
        gx, gy = kicad_pt_to_up(pd.abs_x, pd.abs_y)
        lx, ly = global_up_to_ic_local(gx, gy, ic_x_up, ic_y_up, ic_rot)
        rel_pad_rot = (0.0)  # pad is now unrotated in IC canonical frame
        hx, hy = rotated_rect_half_extents(max(0.05, float(pd.size_x)), max(0.05, float(pd.size_y)), rel_pad_rot)
        x0, y0, x1, y1 = lx - hx, ly - hy, lx + hx, ly + hy
        ax0, ay0, ax1, ay1 = min(ax0, x0), min(ay0, y0), max(ax1, x1), max(ay1, y1)
        anchor_pads.append(
            {
                "pad_num": str(pd.pad_num),
                "net_id": int(pd.net_id),
                "net_name": pd.net_name or f"NET_{pd.net_id}",
                "layer": anchor_layer,
                "lx_nm": mm_to_nm(lx),
                "ly_nm": mm_to_nm(ly),
                "bounds_nm": BoundsNm(mm_to_nm(x0), mm_to_nm(y0), mm_to_nm(x1), mm_to_nm(y1)),
            }
        )
        ic_pin_centers[str(pd.pad_num)].append((lx, ly, int(pd.net_id), pd.net_name or ""))

    if not anchor_pads:
        return None
    anchor_bounds_nm = BoundsNm(mm_to_nm(ax0), mm_to_nm(ay0), mm_to_nm(ax1), mm_to_nm(ay1))

    # Build intrinsic pin map (for topology & outward normal)
    ipins = ic_pins_cache.get(ic.ref)
    if ipins is None:
        ipins = gf.compute_ic_intrinsic_pins(ic, board.nets)
        ic_pins_cache[ic.ref] = ipins

    # Extract movable parts in IC-canonical frame
    owned_refs = {c.ref for c, _ in owned_pairs}
    topo_entries: List[Dict[str, Any]] = []
    parts_meta: List[Dict[str, Any]] = []
    attached_pin_keys: set = set()

    for c, gt in owned_pairs:
        # Resolve distinct two pads of 2-pin passive with explicit confidence mask
        p_t = [pd for pd in c.pads if pd.net_id == gt.owner_net_id and gt.owner_net_id > 0]
        if len(p_t) == 1:
            pad_match_mode = 2
            polarity_valid = 1.0
            target_pad = p_t[0]
        elif len(p_t) > 1:
            pad_match_mode = 1
            polarity_valid = 0.0
            target_pad = sorted(p_t, key=lambda pd: str(pd.pad_num))[0]
        else:
            pad_match_mode = 0
            polarity_valid = 0.0
            target_pad = sorted(c.pads, key=lambda pd: str(pd.pad_num))[0]
        other_cands = [pd for pd in c.pads if pd is not target_pad and pd.pad_num != target_pad.pad_num]
        if not other_cands:
            other_cands = [pd for pd in c.pads if pd is not target_pad]
        if not other_cands:
            return None
        other_pad = sorted(other_cands, key=lambda pd: str(pd.pad_num))[0]

        # Canonical positions of target_pad and other_pad
        tpx_u, tpy_u = kicad_pt_to_up(target_pad.abs_x, target_pad.abs_y)
        opx_u, opy_u = kicad_pt_to_up(other_pad.abs_x, other_pad.abs_y)
        tpx_c, tpy_c = global_up_to_ic_local(tpx_u, tpy_u, ic_x_up, ic_y_up, ic_rot)
        opx_c, opy_c = global_up_to_ic_local(opx_u, opy_u, ic_x_up, ic_y_up, ic_rot)

        ux = tpx_c - opx_c
        uy = tpy_c - opy_c
        world_pad_span_mm = math.hypot(ux, uy)
        if world_pad_span_mm < 0.05:
            return None
        gt_cos = ux / world_pad_span_mm
        gt_sin = uy / world_pad_span_mm
        # Footprint-intrinsic pad span & body dimensions (zero GT pose drift)
        loc_ux = float(target_pad.local_x - other_pad.local_x)
        loc_uy = float(other_pad.local_y - target_pad.local_y)  # Y-up
        loc_span_mm = math.hypot(loc_ux, loc_uy)
        pad_span_mm = loc_span_mm if loc_span_mm >= 0.05 else world_pad_span_mm
        # Pad sizes along pad-axis vs perp-axis
        if abs(loc_ux) >= abs(loc_uy):
            pad_along_t, pad_perp_t = float(target_pad.size_x), float(target_pad.size_y)
            pad_along_o, pad_perp_o = float(other_pad.size_x), float(other_pad.size_y)
        else:
            pad_along_t, pad_perp_t = float(target_pad.size_y), float(target_pad.size_x)
            pad_along_o, pad_perp_o = float(other_pad.size_y), float(other_pad.size_x)

        body_len_mm = max(float(c.length_mm), pad_span_mm + 0.5 * (pad_along_t + pad_along_o))
        body_wid_mm = max(float(c.width_mm), max(pad_perp_t, pad_perp_o))

        gt_cx_mm = 0.5 * (tpx_c + opx_c)
        gt_cy_mm = 0.5 * (tpy_c + opy_c)

        # Target IC pin in canonical frame (strictly inference-visible, zero GT peek!)
        pin_cands = ic_pin_centers.get(str(gt.owner_pin_num), [])
        if not pin_cands:
            return None
        net_pins = [pt for pt in pin_cands if pt[2] == gt.owner_net_id]
        pin_pool = net_pins if net_pins else pin_cands
        pin_lx, pin_ly, _, _ = min(pin_pool, key=lambda pt: (round(pt[0], 4), round(pt[1], 4), pt[2]))
        out_nx, out_ny = get_ic_pin_outward_normal_canonical(pin_lx, pin_ly, ax0, ay0, ax1, ay1)
        attached_pin_keys.add(str(gt.owner_pin_num))

        clay = anchor_layer if c.layer == ic.layer else (2 if anchor_layer == 1 else 1)
        # Reconstruct clean canonical GT bounds from gt_cx/cy & body dims & gt_cos/sin
        hx_gt, hy_gt = rotated_rect_half_extents(body_len_mm, body_wid_mm, math.degrees(math.atan2(gt_sin, gt_cos)))
        gt_bounds_nm = BoundsNm(
            mm_to_nm(gt_cx_mm - hx_gt),
            mm_to_nm(gt_cy_mm - hy_gt),
            mm_to_nm(gt_cx_mm + hx_gt),
            mm_to_nm(gt_cy_mm + hy_gt),
        )
        t_net_name = target_pad.net_name or board.nets.get(gt.owner_net_id).name if gt.owner_net_id in board.nets else f"NET_{gt.owner_net_id}"
        o_net_name = other_pad.net_name or (board.nets[other_pad.net_id].name if other_pad.net_id in board.nets else f"NET_{other_pad.net_id}")

        topo_entries.append(
            {
                "comp": c,
                "owner_pin_num": str(gt.owner_pin_num),
                "target_net_id": int(target_pad.net_id if target_pad.net_id > 0 else gt.owner_net_id),
                "other_net_id": int(other_pad.net_id),
            }
        )
        parts_meta.append(
            {
                "ref": c.ref,
                "category": c.category,
                "value": c.value,
                "role_gt": gt.role,
                "owner_pin_num": str(gt.owner_pin_num),
                "target_net_id": int(gt.owner_net_id),
                "target_net": t_net_name,
                "other_net_id": int(other_pad.net_id),
                "other_net": o_net_name,
                "target_pin_x_nm": mm_to_nm(pin_lx),
                "target_pin_y_nm": mm_to_nm(pin_ly),
                "outward_nx": float(out_nx),
                "outward_ny": float(out_ny),
                "body_len_nm": mm_to_nm(body_len_mm),
                "body_wid_nm": mm_to_nm(body_wid_mm),
                "pad_span_nm": mm_to_nm(pad_span_mm),
                "pad_along_nm": mm_to_nm(0.5 * (pad_along_t + pad_along_o)),
                "pad_perp_nm": mm_to_nm(max(pad_perp_t, pad_perp_o)),
                "gt_cx_nm": mm_to_nm(gt_cx_mm),
                "gt_cy_nm": mm_to_nm(gt_cy_mm),
                "gt_cos": float(gt_cos),
                "gt_sin": float(gt_sin),
                "gt_layer": clay,
                "gt_bounds_nm": gt_bounds_nm,
                "is_cap": c.category == "C",
                "cap_f": c.cap_f,
                "res_ohm": c.res_ohm,
                "pin_dist_gt_mm": float(gt.pin_dist_mm),
                "pad_match_mode": pad_match_mode,
                "polarity_valid": polarity_valid,
            }
        )

    # Pure-topology symmetric pairs & RC/LC chains (ZERO coordinate leakage!)
    pairs, chains = detect_topology_pairs_and_chains(board, ic, topo_entries, ipins)
    feed_refs = {ch[-1] for ch in chains if len(ch) >= 2 and comp_by_ref[ch[-1]].category in ("R", "FB", "L")}
    hf_chain_refs = {ch[0] for ch in chains if len(ch) >= 2 and comp_by_ref[ch[0]].category == "C"}

    for pm in parts_meta:
        r = pm["ref"]
        if r in hf_chain_refs:
            pm["priority"] = 30
        elif r in feed_refs:
            pm["priority"] = -25
        elif pm["role_gt"] in ("xtal_load_cap", "diff_bridge_cap"):
            pm["priority"] = 28
        elif pm["is_cap"] and pm["body_len_nm"] <= 1_800_000:
            pm["priority"] = 24
        elif pm["is_cap"] and pm["body_len_nm"] >= 2_200_000:
            pm["priority"] = -10
        elif pm["category"] == "R":
            pm["priority"] = 10
        else:
            pm["priority"] = 5

    # Fixed nearby context obstacles (components not in {anchor, movables} within 18mm)
    fixed_obstacles: List[Dict[str, Any]] = []
    for c in board.components:
        if c.dnp or c.ref == ic.ref or c.ref in owned_refs:
            continue
        cx_u, cy_u = comp_center_of_envelope_up(c)
        lx, ly = global_up_to_ic_local(cx_u, cy_u, ic_x_up, ic_y_up, ic_rot)
        if abs(lx) > 18.0 or abs(ly) > 18.0:
            continue
        x0, y0, x1, y1 = comp_pad_envelope_up_mm(c)
        # Transform 4 corners into IC-canonical frame for conservative AABB
        corners = [
            global_up_to_ic_local(px, py, ic_x_up, ic_y_up, ic_rot)
            for px in (x0, x1)
            for py in (y0, y1)
        ]
        b_nm = BoundsNm(
            mm_to_nm(min(p[0] for p in corners)),
            mm_to_nm(min(p[1] for p in corners)),
            mm_to_nm(max(p[0] for p in corners)),
            mm_to_nm(max(p[1] for p in corners)),
        )
        clay = anchor_layer if c.layer == ic.layer else (2 if anchor_layer == 1 else 1)
        if filter_gt_colliding_obs:
            if any(pm["gt_layer"] == clay and not b_nm.clear_of(pm["gt_bounds_nm"], 0) for pm in parts_meta):
                continue
        fixed_obstacles.append({"ref": c.ref, "layer": clay, "bounds": b_nm})

    # Unconnected signal/clock exit corridors on anchor IC
    exit_pins: List[Dict[str, Any]] = []
    seen_exit = set()
    for ap in anchor_pads:
        pnum = ap["pad_num"]
        if pnum in attached_pin_keys or pnum in seen_exit:
            continue
        nid = ap["net_id"]
        ni = board.nets.get(nid)
        if ni is None or ni.is_gnd or ni.is_power:
            continue
        seen_exit.add(pnum)
        lx = nm_to_mm(ap["lx_nm"])
        ly = nm_to_mm(ap["ly_nm"])
        nx, ny = get_ic_pin_outward_normal_canonical(lx, ly, ax0, ay0, ax1, ay1)
        exit_pins.append(
            {
                "pad_num": pnum,
                "x_nm": ap["lx_nm"],
                "y_nm": ap["ly_nm"],
                "nx": nx,
                "ny": ny,
                "side": _canonical_side(nx, ny),
            }
        )
    exit_pins = exit_pins[:16]

    # Usable region in IC-canonical frame (+/- 22 mm around anchor)
    usable_nm = BoundsNm(
        anchor_bounds_nm.min_x_nm - 22_000_000,
        anchor_bounds_nm.min_y_nm - 22_000_000,
        anchor_bounds_nm.max_x_nm + 22_000_000,
        anchor_bounds_nm.max_y_nm + 22_000_000,
    )

    return {
        "fixture_id": f"{rec['board_id']}__{ic.ref}",
        "board_id": rec["board_id"],
        "repo": rec["repo"],
        "license": rec.get("license_spdx", ""),
        "family": family,
        "ic_ref": ic.ref,
        "ic_value": ic.value,
        "ic_footprint": ic.footprint,
        "ic_pin_count": int(ic.pin_count),
        "pkg_type": _classify_package(ic),
        "anchor_layer": anchor_layer,
        "anchor_bounds_nm": anchor_bounds_nm,
        "anchor_pads": anchor_pads,
        "usable_nm": usable_nm,
        "fixed_obstacles": fixed_obstacles,
        "exit_pins": exit_pins,
        "parts": parts_meta,
        "pairs": pairs,
        "chains": chains,
    }


def _scan_board_worker(args_tuple: Tuple[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    lab_root_str, rec = args_tuple
    p = Path(lab_root_str) / rec["local_file"]
    if not p.exists():
        return []
    kp = load_gnn_lab_module("kicad_parser_v2")
    al = load_gnn_lab_module("auto_labeler_v2")
    gf = load_gnn_lab_module("graph_features")
    try:
        board = kp.parse_kicad_pcb_v2(p, board_id=rec["board_id"])
    except Exception:
        return []
    gt_map = al.auto_label_board_v2(board)
    comp_by_ref = {c.ref: c for c in board.components if not c.dnp}
    ics = [c for c in board.components if c.category == "IC" and c.pin_count >= 4 and not c.dnp]
    ic_pins_cache: Dict[str, Any] = {}
    out: List[Dict[str, Any]] = []
    for ic in ics:
        fx = extract_canonical_fixture(board, rec, ic, gt_map, comp_by_ref, ic_pins_cache, gf.PASSIVE_CATS)
        if fx is not None:
            out.append(fx)
    return out


def select_stratified_100(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deterministically select 100 diverse unseen subcircuits across all 7 families."""
    by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for fx in candidates:
        by_fam[fx["family"]].append(fx)

    # Sort each family to prioritize rich QFN/LQFP/TSSOP packages, chains/pairs, and mid-size subcircuits
    for fam, items in by_fam.items():
        items.sort(
            key=lambda fx: (
                0 if fx["pkg_type"] in ("QFN/DFN", "LQFP/QFP", "TSSOP/SSOP") else 1,
                -(len(fx["chains"]) * 3 + len(fx["pairs"]) * 2),
                abs(len(fx["parts"]) - 10),
                fx["fixture_id"],
            )
        )

    # Target quotas (sum = 100 across 7 families)
    base_quota = {fam: 14 for fam in FAMILIES_7}
    base_quota["mcu_xtal_decoupling"] = 15
    base_quota["opamp_adc_frontend"] = 15

    picked: List[Dict[str, Any]] = []
    picked_ids = set()
    repo_cnt: Counter[str] = Counter()

    for max_repo in (1, 2, 4):
        for fam in FAMILIES_7:
            cur_fam_cnt = sum(1 for p in picked if p["family"] == fam)
            need = base_quota[fam] - cur_fam_cnt
            if need <= 0:
                continue
            for fx in by_fam[fam]:
                if fx["fixture_id"] in picked_ids:
                    continue
                rkey = fx["repo"].lower()
                if repo_cnt[rkey] >= max_repo:
                    continue
                picked.append(fx)
                picked_ids.add(fx["fixture_id"])
                repo_cnt[rkey] += 1
                need -= 1
                if need <= 0:
                    break

    # Top up if any family had <14 available
    if len(picked) < 100:
        leftovers = [fx for fx in candidates if fx["fixture_id"] not in picked_ids]
        leftovers.sort(key=lambda fx: (repo_cnt[fx["repo"].lower()], abs(len(fx["parts"]) - 10), fx["fixture_id"]))
        for fx in leftovers:
            picked.append(fx)
            picked_ids.add(fx["fixture_id"])
            repo_cnt[fx["repo"].lower()] += 1
            if len(picked) >= 100:
                break

    return picked[:100]


def poses_from_gt(fx: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {
            "cx_nm": pm["gt_cx_nm"],
            "cy_nm": pm["gt_cy_nm"],
            "cos_rot": pm["gt_cos"],
            "sin_rot": pm["gt_sin"],
            "layer": pm["gt_layer"],
        }
        for pm in fx["parts"]
    ]


def run_relaxed_on_fixture(worker: EdaCoreWorker, fx: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Run Rust `eda-core-cli.exe RELAXED` from staging poses and return placed poses."""
    anchor_layer = fx["anchor_layer"]
    parts_req: List[Dict[str, Any]] = []
    part_staging: Dict[str, Tuple[int, int, BoundsNm, Tuple[int, int], Tuple[int, int], float]] = {}

    for idx, pm in enumerate(fx["parts"]):
        cx_s = 32_000_000 + idx * 4_500_000
        cy_s = 0
        hl = max(200_000, pm["body_len_nm"] // 2)
        hw = max(150_000, pm["body_wid_nm"] // 2)
        hs = max(100_000, pm["pad_span_nm"] // 2)
        b_s = BoundsNm(cx_s - hl, cy_s - hw, cx_s + hl, cy_s + hw)
        pin_s = (cx_s - hs, cy_s)   # turn=0 -> target_pad on -X side (angle pi)
        other_s = (cx_s + hs, cy_s)
        parts_req.append(
            {
                "id": pm["ref"],
                "net": pm["target_net"],
                "bounds": b_s,
                "cx_nm": cx_s,
                "cy_nm": cy_s,
                "pin": pin_s,
                "other_pin": other_s,
                "target": (pm["target_pin_x_nm"], pm["target_pin_y_nm"]),
                "can_turn": True,
                "can_turn_180": True,
                "is_cap": pm["is_cap"],
                "priority": pm["priority"],
            }
        )
        part_staging[pm["ref"]] = (cx_s, cy_s, b_s, pin_s, other_s, 0.0)

    obs_same = [o["bounds"] for o in fx["fixed_obstacles"] if o["layer"] == anchor_layer or o["layer"] == 0]
    exit_req = [{"x_nm": e["x_nm"], "y_nm": e["y_nm"], "side": e["side"]} for e in fx["exit_pins"]]

    res = worker.solve_relaxed(
        {
            "usable": fx["usable_nm"],
            "anchor": fx["anchor_bounds_nm"],
            "obstacles": obs_same,
            "exit_pins": exit_req,
            "parts": parts_req,
            "pairs": fx["pairs"],
            "chains": fx["chains"],
            "gap_nm": 300_000,
            "comfort_gap_nm": 500_000,
            "corridor_buffer_nm": 500_000,
            "grid_nm": 50_800,
            "max_reach_nm": 14_000_000,
            "iterations": min(3200, max(1200, len(parts_req) * 140)),
        }
    )

    out_poses: List[Dict[str, Any]] = []
    for idx, pm in enumerate(fx["parts"]):
        ref = pm["ref"]
        cx_s, cy_s, _, pin_s, other_s, _ = part_staging[ref]
        dx_nm, dy_nm, turn = res["moves"].get(ref, (0, 0, 0))
        ncx, ncy = move_point_nm(cx_s, cy_s, cx_s, cy_s, dx_nm, dy_nm, turn)
        tp_x, tp_y = move_point_nm(pin_s[0], pin_s[1], cx_s, cy_s, dx_nm, dy_nm, turn)
        op_x, op_y = move_point_nm(other_s[0], other_s[1], cx_s, cy_s, dx_nm, dy_nm, turn)
        ux, uy = float(tp_x - op_x), float(tp_y - op_y)
        norm = max(1.0, math.hypot(ux, uy))
        out_poses.append(
            {
                "cx_nm": ncx,
                "cy_nm": ncy,
                "cos_rot": ux / norm,
                "sin_rot": uy / norm,
                "layer": anchor_layer,
            }
        )
    return out_poses


def materialize_part_geometry(pm: Dict[str, Any], pose: Dict[str, Any]) -> Dict[str, Any]:
    """Compute exact 2D bounding box and both pads in canonical nm from pose dict."""
    cx = int(pose["cx_nm"])
    cy = int(pose["cy_nm"])
    c_raw = float(pose["cos_rot"])
    s_raw = float(pose["sin_rot"])
    norm = max(1e-6, math.hypot(c_raw, s_raw))
    cos_r, sin_r = c_raw / norm, s_raw / norm

    len_mm = nm_to_mm(pm["body_len_nm"])
    wid_mm = nm_to_mm(pm["body_wid_nm"])
    deg = math.degrees(math.atan2(sin_r, cos_r))
    hx_b, hy_b = rotated_rect_half_extents(len_mm, wid_mm, deg)
    body_bounds = BoundsNm(
        cx - mm_to_nm(hx_b),
        cy - mm_to_nm(hy_b),
        cx + mm_to_nm(hx_b),
        cy + mm_to_nm(hy_b),
    )

    hs = 0.5 * nm_to_mm(pm["pad_span_nm"])
    t_cx = cx + mm_to_nm(hs * cos_r)
    t_cy = cy + mm_to_nm(hs * sin_r)
    o_cx = cx - mm_to_nm(hs * cos_r)
    o_cy = cy - mm_to_nm(hs * sin_r)

    pa_mm = nm_to_mm(pm["pad_along_nm"])
    pp_mm = nm_to_mm(pm["pad_perp_nm"])
    hx_p, hy_p = rotated_rect_half_extents(pa_mm, pp_mm, deg)
    hx_p_nm, hy_p_nm = mm_to_nm(hx_p), mm_to_nm(hy_p)

    t_bounds = BoundsNm(t_cx - hx_p_nm, t_cy - hy_p_nm, t_cx + hx_p_nm, t_cy + hy_p_nm)
    o_bounds = BoundsNm(o_cx - hx_p_nm, o_cy - hy_p_nm, o_cx + hx_p_nm, o_cy + hy_p_nm)

    # Under-body gap between pads
    x0 = min(t_bounds.max_x_nm, o_bounds.max_x_nm)
    x1 = max(t_bounds.min_x_nm, o_bounds.min_x_nm)
    y0 = min(t_bounds.max_y_nm, o_bounds.max_y_nm)
    y1 = max(t_bounds.min_y_nm, o_bounds.min_y_nm)
    body_gap: Optional[BoundsNm] = None
    if x0 < x1 and y1 < y0:
        body_gap = BoundsNm(x0, y1, x1, y0)
    elif y0 < y1 and x1 < x0:
        body_gap = BoundsNm(x1, y0, x0, y1)

    return {
        "layer": int(pose["layer"]),
        "cx_nm": cx,
        "cy_nm": cy,
        "bounds": body_bounds,
        "t_cx_nm": t_cx,
        "t_cy_nm": t_cy,
        "t_bounds": t_bounds,
        "o_cx_nm": o_cx,
        "o_cy_nm": o_cy,
        "o_bounds": o_bounds,
        "body_gap": body_gap,
    }


def build_strict_eval_spec(fx: Dict[str, Any]) -> Dict[str, Any]:
    """Freeze anti-cheat strict evaluation contract BEFORE any candidate generation or scoring.

    Freezes:
    - Real board usable box & fixed routing window (candidates cannot pull far to inflate 8mm window!)
    - Fixed obstacles list
    - Expected unique part refs and allowed layers
    - Deterministic electrical daisy-chain connection requirements + frozen anchor pad IDs
      (never re-sorted by candidate distance and never re-selecting anchor pads dynamically!)
    - Reference wirelength scale L0 for paper6 §4.3 reward normalization
    """
    usable_nm: BoundsNm = fx["usable_nm"]
    anchor_box: BoundsNm = fx["anchor_bounds_nm"]
    # Frozen window = union of usable_nm and anchor_box (strictly invariant to candidate poses!)
    window_nm = BoundsNm(
        min(usable_nm.min_x_nm, anchor_box.min_x_nm),
        min(usable_nm.min_y_nm, anchor_box.min_y_nm),
        max(usable_nm.max_x_nm, anchor_box.max_x_nm),
        max(usable_nm.max_y_nm, anchor_box.max_y_nm),
    )

    parts = fx["parts"]
    expected_refs = tuple(pm["ref"] for pm in parts)
    has_dup_refs = len(set(expected_refs)) != len(expected_refs)

    # Index anchor pads with stable IDs
    ap_by_num: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for idx_ap, ap in enumerate(fx["anchor_pads"]):
        ap_by_num[str(ap["pad_num"])].append((idx_ap, ap))

    # Build chain rank map from electrical topology (purely intrinsic, zero coordinates!)
    chain_rank_by_ref: Dict[str, int] = {}
    feed_set = set()
    for ch in fx.get("chains", []):
        if len(ch) >= 2:
            feed_set.add(ch[-1])
            for pos, ref in enumerate(ch):
                if ref not in chain_rank_by_ref or pos < chain_rank_by_ref[ref]:
                    chain_rank_by_ref[ref] = pos

    groups: Dict[Tuple[str, str], List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for idx_p, pm in enumerate(parts):
        groups[(str(pm["owner_pin_num"]), str(pm["target_net"]))].append((idx_p, pm))

    connections_spec: List[Dict[str, Any]] = []
    missing_anchor_pins: List[str] = []

    for (pnum, net_name) in sorted(groups.keys()):
        bucket = groups[(pnum, net_name)]
        has_feed = any(pm["ref"] in feed_set for _, pm in bucket)
        # Strictly topology/intrinsic ordering (NEVER depends on candidate runtime coordinates!)
        bucket.sort(
            key=lambda item: (
                1 if (has_feed and item[1]["ref"] in feed_set) else 0,
                chain_rank_by_ref.get(item[1]["ref"], 999),
                -int(item[1].get("priority", 0)),
                int(item[1]["body_len_nm"]),
                str(item[1]["ref"]),
            )
        )
        ap_cands = ap_by_num.get(pnum, [])
        if not ap_cands:
            missing_anchor_pins.append(pnum)
            continue
        # Deterministic frozen reference anchor pad ID (match net_name first, then coordinate tie-break)
        net_matched = [pair for pair in ap_cands if pair[1].get("net_name") == net_name]
        pool = net_matched if net_matched else ap_cands
        ap_idx, ap0 = min(pool, key=lambda pair: (pair[1]["lx_nm"], pair[1]["ly_nm"], pair[0]))

        prev_kind = "anchor"
        prev_ap_idx: Optional[int] = ap_idx
        prev_part_idx: Optional[int] = None
        prev_id = f"A.{pnum}_{ap_idx}"

        for step_idx, (idx_p, pm) in enumerate(bucket):
            connections_spec.append(
                {
                    "conn_id": f"{prev_id}->{pm['ref']}",
                    "net": net_name,
                    "from_kind": prev_kind,
                    "from_ap_idx": prev_ap_idx,
                    "from_part_idx": prev_part_idx,
                    "to_part_idx": idx_p,
                    "to_ref": pm["ref"],
                    "priority": 25 if (step_idx == 0 and pm["is_cap"]) else (18 if pm["is_cap"] else 10),
                }
            )
            prev_kind = "part"
            prev_ap_idx = None
            prev_part_idx = idx_p
            prev_id = pm["ref"]

    frozen_obstacles = [
        {"layer": int(o["layer"]), "net": "", "bounds": o["bounds"]}
        for o in fx.get("fixed_obstacles", [])
    ]
    # Fixed reference wirelength L0 (mm) for dimensionless p_l = l / (L0 + l)
    ref_wirelength_mm = max(5.0, float(len(connections_spec)) * 3.5)

    # Deterministic spec hash (excluding GT poses)
    h = hashlib.sha256()
    h.update(f"{fx['fixture_id']}|{window_nm}|{usable_nm}|{expected_refs}|{len(frozen_obstacles)}".encode("utf-8"))
    for cs in connections_spec:
        h.update(
            f"|{cs['conn_id']}:{cs['net']}:{cs['from_kind']}:{cs['from_ap_idx']}:{cs['from_part_idx']}->{cs['to_part_idx']}:{cs['priority']}".encode(
                "utf-8"
            )
        )
    spec_hash = h.hexdigest()

    return {
        "fixture_id": fx["fixture_id"],
        "usable_nm": usable_nm,
        "window_nm": window_nm,
        "expected_refs": expected_refs,
        "has_dup_refs": has_dup_refs,
        "missing_anchor_pins": missing_anchor_pins,
        "connections_spec": connections_spec,
        "frozen_obstacles": frozen_obstacles,
        "ref_wirelength_mm": ref_wirelength_mm,
        "spec_hash": spec_hash,
    }


def compute_strict_physical_reward(
    resolved_conns: int,
    total_conns: int,
    num_vias: int,
    wirelength_mm: float,
    ref_wirelength_mm: float,
    proj_disp_mm: float = 0.0,
    hard_feasible: bool = True,
) -> float:
    """Exact paper6 §4.3 physical truth reward:
        R = (c - 0.35*p_v - 0.10*p_l - 0.05*p_d) / n   if hard_feasible and n > 0 else -1.0
    """
    if not hard_feasible or total_conns <= 0:
        return -1.0
    p_v = float(num_vias) / (1.0 + float(max(0, num_vias)))
    l0 = max(1e-3, float(ref_wirelength_mm))
    wl = max(0.0, float(wirelength_mm))
    p_l = wl / (l0 + wl)
    p_d = min(1.0, max(0.0, float(proj_disp_mm) / 2.0))
    return float(resolved_conns - 0.35 * p_v - 0.10 * p_l - 0.05 * p_d) / float(total_conns)


def evaluate_placement_on_fixture(
    worker: EdaCoreWorker,
    fx: Dict[str, Any],
    poses: List[Dict[str, Any]],
    track_width_nm: int = 150_000,
    clearance_nm: int = 150_000,
    mode: str = "legacy",
    strict_spec: Optional[Dict[str, Any]] = None,
    proj_disp_mm: float = 0.0,
    legalize_ok: bool = True,
) -> Dict[str, Any]:
    """Run full physical + Rust `ROUTE3D` evaluation on a single fixture placement.

    - `mode="legacy"`: preserves exact historical bench_100 contract (1141 connections).
    - `mode="strict"`: enforces frozen anti-cheat window/usable/obstacles/connections/anchor-pad-IDs,
      forbids zero-connection=100%, penalizes out-of-usable/missing-parts/illegal-layers/collisions.
    """
    if mode not in ("legacy", "strict"):
        raise ValueError(f"Unknown evaluation mode={mode!r}; expected 'legacy' or 'strict'")

    anchor_layer = fx["anchor_layer"]
    anchor_box: BoundsNm = fx["anchor_bounds_nm"]
    n_parts = len(fx["parts"])
    spec = (strict_spec if strict_spec is not None else build_strict_eval_spec(fx)) if mode == "strict" else None

    # Strict input/part integrity checks before geometry materialization
    hard_fail_reasons: List[str] = []
    if mode == "strict":
        assert spec is not None
        if not legalize_ok:
            hard_fail_reasons.append("legalize_failed")
        if spec["has_dup_refs"]:
            hard_fail_reasons.append("duplicate_refs")
        if len(poses) != n_parts:
            hard_fail_reasons.append(f"part_count_mismatch:{len(poses)}!={n_parts}")
        if len(spec["connections_spec"]) == 0:
            hard_fail_reasons.append("zero_connections")
        for idx_p, pose in enumerate(poses):
            if int(pose.get("layer", 0)) not in (1, 2):
                hard_fail_reasons.append(f"illegal_layer:{idx_p}")
                break
            if not (
                math.isfinite(float(pose.get("cx_nm", float("nan"))))
                and math.isfinite(float(pose.get("cy_nm", float("nan"))))
                and math.isfinite(float(pose.get("cos_rot", float("nan"))))
                and math.isfinite(float(pose.get("sin_rot", float("nan"))))
            ):
                hard_fail_reasons.append(f"non_finite_pose:{idx_p}")
                break

    if mode == "strict" and len(poses) != n_parts:
        assert spec is not None
        tot_c = len(spec["connections_spec"])
        return {
            "fixture_id": fx["fixture_id"],
            "board_id": fx.get("board_id", fx["fixture_id"]),
            "family": fx["family"],
            "eval_mode": "strict",
            "spec_hash": spec["spec_hash"],
            "num_parts": n_parts,
            "overlaps": n_parts,
            "collisions_300um": n_parts,
            "out_of_usable": n_parts,
            "zero_overlap": False,
            "zero_collision_300um": False,
            "strict_feasible_0um": False,
            "strict_feasible_300um": False,
            "hard_fail_reasons": hard_fail_reasons,
            "crossings": 0,
            "polarity_ok": 0,
            "polarity_total": n_parts,
            "chain_ok": 0,
            "chain_total": len([ch for ch in fx.get("chains", []) if len(ch) >= 2]),
            "mean_pad_dist_mm": 0.0,
            "mean_pad_dist_err_mm": 0.0,
            "median_centroid_err_mm": 0.0,
            "mean_centroid_err_mm": 0.0,
            "total_conns": tot_c,
            "resolved_conns": 0,
            "resolved_ratio": 0.0,
            "num_vias": 0,
            "wirelength_mm": 0.0,
            "reward_strict": -1.0,
            "reward_strict_0um": -1.0,
            "proj_disp_mm": float(proj_disp_mm),
            "route3d_ms": 0.0,
        }

    geom = [materialize_part_geometry(pm, pose) for pm, pose in zip(fx["parts"], poses)]

    # 1. Collisions (gap=0 overlap, gap=300um) + out-of-usable check
    overlaps = 0
    col_300 = 0
    out_of_usable = 0
    usable_box: BoundsNm = spec["usable_nm"] if spec is not None else fx["usable_nm"]
    for i, gi in enumerate(geom):
        bi = gi["bounds"]
        if not usable_box.contains(bi):
            out_of_usable += 1
        if gi["layer"] == anchor_layer:
            if not bi.clear_of(anchor_box, 0):
                overlaps += 1
            if not bi.clear_of(anchor_box, 300_000):
                col_300 += 1
        for obs in fx["fixed_obstacles"]:
            if obs["layer"] == 0 or obs["layer"] == gi["layer"]:
                if not bi.clear_of(obs["bounds"], 0):
                    overlaps += 1
                if not bi.clear_of(obs["bounds"], 300_000):
                    col_300 += 1
        for j in range(i + 1, len(geom)):
            gj = geom[j]
            if gi["layer"] == gj["layer"]:
                if not bi.clear_of(gj["bounds"], 0):
                    overlaps += 1
                if not bi.clear_of(gj["bounds"], 300_000):
                    col_300 += 1

    # 2. Flyline crossings, pad polarity, RC chain ordering, GT centroid error
    crossings = 0
    for i in range(n_parts):
        pm_i, gi = fx["parts"][i], geom[i]
        for j in range(i + 1, n_parts):
            pm_j, gj = fx["parts"][j], geom[j]
            if pm_i["target_net_id"] != pm_j["target_net_id"]:
                if _proper_cross(
                    gi["t_cx_nm"], gi["t_cy_nm"], pm_i["target_pin_x_nm"], pm_i["target_pin_y_nm"],
                    gj["t_cx_nm"], gj["t_cy_nm"], pm_j["target_pin_x_nm"], pm_j["target_pin_y_nm"],
                ):
                    crossings += 1

    polarity_ok = 0
    polarity_total = 0
    pad_dists_mm: List[float] = []
    pad_dist_errs_mm: List[float] = []
    centroid_errs_mm: List[float] = []
    dist_by_ref: Dict[str, float] = {}

    for pm, gi in zip(fx["parts"], geom):
        d_t = math.hypot(gi["t_cx_nm"] - pm["target_pin_x_nm"], gi["t_cy_nm"] - pm["target_pin_y_nm"]) / 1e6
        d_o = math.hypot(gi["o_cx_nm"] - pm["target_pin_x_nm"], gi["o_cy_nm"] - pm["target_pin_y_nm"]) / 1e6
        if mode == "legacy" or float(pm.get("polarity_valid", 1.0)) > 0.5:
            polarity_total += 1
            if d_t <= d_o + 0.05:
                polarity_ok += 1
        pad_dists_mm.append(d_t)
        dist_by_ref[pm["ref"]] = d_t
        pad_dist_errs_mm.append(abs(d_t - pm["pin_dist_gt_mm"]))
        centroid_errs_mm.append(math.hypot(gi["cx_nm"] - pm["gt_cx_nm"], gi["cy_nm"] - pm["gt_cy_nm"]) / 1e6)

    chain_ok = 0
    chain_total = 0
    for ch in fx["chains"]:
        if len(ch) < 2:
            continue
        chain_total += 1
        ds = [dist_by_ref[r] for r in ch if r in dist_by_ref]
        if len(ds) >= 2 and all(ds[k] <= ds[k + 1] + 0.10 for k in range(len(ds) - 1)):
            chain_ok += 1

    # 3. Build ROUTE3D request (legacy vs frozen strict)
    pads_3d: List[Dict[str, Any]] = []
    ap_by_num: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx_ap, ap in enumerate(fx["anchor_pads"]):
        ap_by_num[ap["pad_num"]].append(ap)
        pads_3d.append(
            {
                "id": f"A.{ap['pad_num']}_{idx_ap}",
                "net": ap["net_name"],
                "layer": ap["layer"],
                "cx_nm": ap["lx_nm"],
                "cy_nm": ap["ly_nm"],
                "bounds": ap["bounds_nm"],
            }
        )

    for pm, gi in zip(fx["parts"], geom):
        pads_3d.append(
            {
                "id": f"{pm['ref']}.T",
                "net": pm["target_net"],
                "layer": gi["layer"],
                "cx_nm": gi["t_cx_nm"],
                "cy_nm": gi["t_cy_nm"],
                "bounds": gi["t_bounds"],
                **({"body_gap": gi["body_gap"]} if gi["body_gap"] is not None else {}),
            }
        )
        pads_3d.append(
            {
                "id": f"{pm['ref']}.O",
                "net": pm["other_net"],
                "layer": gi["layer"],
                "cx_nm": gi["o_cx_nm"],
                "cy_nm": gi["o_cy_nm"],
                "bounds": gi["o_bounds"],
            }
        )

    connections: List[Dict[str, Any]] = []
    if mode == "legacy":
        groups: Dict[Tuple[str, str], List[Tuple[Dict[str, Any], Dict[str, Any], float]]] = defaultdict(list)
        for pm, gi in zip(fx["parts"], geom):
            d = math.hypot(gi["t_cx_nm"] - pm["target_pin_x_nm"], gi["t_cy_nm"] - pm["target_pin_y_nm"])
            groups[(pm["owner_pin_num"], pm["target_net"])].append((pm, gi, d))

        feed_set = {ch[-1] for ch in fx["chains"] if len(ch) >= 2}
        for (pnum, net_name), bucket in groups.items():
            has_feed = any(pm["ref"] in feed_set for pm, _, _ in bucket)
            bucket.sort(key=lambda t: (1 if (has_feed and t[0]["ref"] in feed_set) else 0, t[2], t[0]["body_len_nm"], t[0]["ref"]))
            ap_cands = ap_by_num.get(pnum, [])
            if not ap_cands:
                continue
            first_pm, first_gi, _ = bucket[0]
            ap0 = min(ap_cands, key=lambda a: math.hypot(a["lx_nm"] - first_gi["t_cx_nm"], a["ly_nm"] - first_gi["t_cy_nm"]))
            prev_id = f"A.{pnum}"
            prev_layer = ap0["layer"]
            prev_x, prev_y = ap0["lx_nm"], ap0["ly_nm"]
            prev_b = ap0["bounds_nm"]
            for step_idx, (pm, gi, _) in enumerate(bucket):
                connections.append(
                    {
                        "id": f"{prev_id}->{pm['ref']}",
                        "net": net_name,
                        "from_layer": prev_layer,
                        "to_layer": gi["layer"],
                        "fx_nm": prev_x,
                        "fy_nm": prev_y,
                        "tx_nm": gi["t_cx_nm"],
                        "ty_nm": gi["t_cy_nm"],
                        "from_bounds": prev_b,
                        "to_bounds": gi["t_bounds"],
                        "priority": 25 if (step_idx == 0 and pm["is_cap"]) else (18 if pm["is_cap"] else 10),
                    }
                )
                prev_id = pm["ref"]
                prev_layer = gi["layer"]
                prev_x, prev_y = gi["t_cx_nm"], gi["t_cy_nm"]
                prev_b = gi["t_bounds"]

        all_boxes = [anchor_box] + [g["bounds"] for g in geom]
        margin = 8_000_000
        win = BoundsNm(
            min(b.min_x_nm for b in all_boxes) - margin,
            min(b.min_y_nm for b in all_boxes) - margin,
            max(b.max_x_nm for b in all_boxes) + margin,
            max(b.max_y_nm for b in all_boxes) + margin,
        )
        route_usable = win
        obs_3d = [{"layer": o["layer"], "net": "", "bounds": o["bounds"]} for o in fx["fixed_obstacles"]]
    else:
        assert spec is not None
        for cs in spec["connections_spec"]:
            if cs["from_kind"] == "anchor":
                ap = fx["anchor_pads"][cs["from_ap_idx"]]
                from_layer = int(ap["layer"])
                fx_nm, fy_nm = int(ap["lx_nm"]), int(ap["ly_nm"])
                from_bounds = ap["bounds_nm"]
            else:
                g_from = geom[cs["from_part_idx"]]
                from_layer = int(g_from["layer"])
                fx_nm, fy_nm = int(g_from["t_cx_nm"]), int(g_from["t_cy_nm"])
                from_bounds = g_from["t_bounds"]
            g_to = geom[cs["to_part_idx"]]
            connections.append(
                {
                    "id": cs["conn_id"],
                    "net": cs["net"],
                    "from_layer": from_layer,
                    "to_layer": int(g_to["layer"]),
                    "fx_nm": fx_nm,
                    "fy_nm": fy_nm,
                    "tx_nm": int(g_to["t_cx_nm"]),
                    "ty_nm": int(g_to["t_cy_nm"]),
                    "from_bounds": from_bounds,
                    "to_bounds": g_to["t_bounds"],
                    "priority": int(cs["priority"]),
                }
            )
        win = spec["window_nm"]
        route_usable = spec["usable_nm"]
        obs_3d = spec["frozen_obstacles"]

    if mode == "strict" and (len(connections) == 0 or bool(hard_fail_reasons)):
        r3d = {
            "total_connections": len(connections),
            "resolved_connections": 0,
            "resolved_ratio": 0.0,
            "num_vias": 0,
            "wirelength_mm": 0.0,
            "duration_ms": 0.0,
        }
    else:
        r3d = worker.route_3d(
            {
                "grid_nm": 50_800,
                "track_width_nm": int(track_width_nm),
                "clearance_nm": int(clearance_nm),
                "via_hole_nm": 250_000,
                "via_diameter_nm": 450_000,
                "allow_vias": True,
                "layers": [1, 2],
                "window": win,
                "usable": route_usable,
                "obstacles": obs_3d,
                "pads": pads_3d,
                "connections": connections,
            }
        )
        if mode == "strict" and r3d["total_connections"] == 0:
            r3d["resolved_ratio"] = 0.0

    if mode == "strict":
        if out_of_usable > 0:
            hard_fail_reasons.append(f"out_of_usable:{out_of_usable}")
        if overlaps > 0:
            hard_fail_reasons.append(f"overlaps:{overlaps}")
    strict_feasible_0um = (
        (not hard_fail_reasons)
        and (r3d["total_connections"] > 0)
        and (out_of_usable == 0)
        and (overlaps == 0)
    )
    strict_feasible_300um = strict_feasible_0um and (col_300 == 0)
    ref_wl = spec["ref_wirelength_mm"] if spec is not None else max(5.0, float(r3d["total_connections"]) * 3.5)
    reward_strict = compute_strict_physical_reward(
        resolved_conns=r3d["resolved_connections"],
        total_conns=r3d["total_connections"],
        num_vias=r3d["num_vias"],
        wirelength_mm=r3d["wirelength_mm"],
        ref_wirelength_mm=ref_wl,
        proj_disp_mm=proj_disp_mm,
        hard_feasible=strict_feasible_300um,
    )
    reward_strict_0um = compute_strict_physical_reward(
        resolved_conns=r3d["resolved_connections"],
        total_conns=r3d["total_connections"],
        num_vias=r3d["num_vias"],
        wirelength_mm=r3d["wirelength_mm"],
        ref_wirelength_mm=ref_wl,
        proj_disp_mm=proj_disp_mm,
        hard_feasible=strict_feasible_0um,
    )

    return {
        "fixture_id": fx["fixture_id"],
        "board_id": fx.get("board_id", fx["fixture_id"]),
        "family": fx["family"],
        "eval_mode": mode,
        **({"spec_hash": spec["spec_hash"]} if spec is not None else {}),
        "num_parts": n_parts,
        "overlaps": overlaps,
        "collisions_300um": col_300,
        "out_of_usable": out_of_usable,
        "zero_overlap": overlaps == 0,
        "zero_collision_300um": col_300 == 0,
        "strict_feasible_0um": strict_feasible_0um,
        "strict_feasible_300um": strict_feasible_300um,
        "hard_fail_reasons": hard_fail_reasons,
        "crossings": crossings,
        "polarity_ok": polarity_ok,
        "polarity_total": polarity_total,
        "chain_ok": chain_ok,
        "chain_total": chain_total,
        "mean_pad_dist_mm": float(np.mean(pad_dists_mm)) if pad_dists_mm else 0.0,
        "mean_pad_dist_err_mm": float(np.mean(pad_dist_errs_mm)) if pad_dist_errs_mm else 0.0,
        "median_centroid_err_mm": float(np.median(centroid_errs_mm)) if centroid_errs_mm else 0.0,
        "mean_centroid_err_mm": float(np.mean(centroid_errs_mm)) if centroid_errs_mm else 0.0,
        "total_conns": r3d["total_connections"],
        "resolved_conns": r3d["resolved_connections"],
        "resolved_ratio": r3d["resolved_ratio"],
        "num_vias": r3d["num_vias"],
        "wirelength_mm": r3d["wirelength_mm"],
        "reward_strict": reward_strict,
        "reward_strict_0um": reward_strict_0um,
        "proj_disp_mm": float(proj_disp_mm),
        "route3d_ms": r3d["duration_ms"],
    }


def paired_board_bootstrap_ci(
    rows_a: Sequence[Dict[str, Any]],
    rows_b: Sequence[Dict[str, Any]],
    metric: str = "copper_micro",
    n_boot: int = 2000,
    seed: int = 202612,
) -> Dict[str, Any]:
    """Paired bootstrap 95% CI clustered by source `board_id` for delta = metric(A) - metric(B)."""
    assert len(rows_a) == len(rows_b) and len(rows_a) > 0
    by_board: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(rows_a):
        bid = str(r.get("board_id", r["fixture_id"].split("__")[0]))
        by_board[bid].append(idx)
    clusters = [by_board[k] for k in sorted(by_board.keys())]
    n_c = len(clusters)

    def _eval_idx(idxs: List[int]) -> float:
        ra = [rows_a[i] for i in idxs]
        rb = [rows_b[i] for i in idxs]
        if metric == "copper_micro":
            va = sum(x["resolved_conns"] for x in ra) / max(1, sum(x["total_conns"] for x in ra))
            vb = sum(x["resolved_conns"] for x in rb) / max(1, sum(x["total_conns"] for x in rb))
            return va - vb
        if metric == "zero_collision_300um":
            return float(np.mean([1.0 if x["zero_collision_300um"] else 0.0 for x in ra])) - float(
                np.mean([1.0 if x["zero_collision_300um"] else 0.0 for x in rb])
            )
        if metric == "reward_strict":
            return float(np.mean([x.get("reward_strict", 0.0) for x in ra])) - float(
                np.mean([x.get("reward_strict", 0.0) for x in rb])
            )
        if metric == "mean_vias":
            return float(np.mean([x["num_vias"] for x in ra])) - float(np.mean([x["num_vias"] for x in rb]))
        if metric == "mean_wirelength_mm":
            return float(np.mean([x["wirelength_mm"] for x in ra])) - float(np.mean([x["wirelength_mm"] for x in rb]))
        raise ValueError(f"Unsupported bootstrap metric: {metric}")

    point = _eval_idx(list(range(len(rows_a))))
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled_c = rng.integers(0, n_c, size=n_c)
        idxs: List[int] = []
        for ci in sampled_c:
            idxs.extend(clusters[int(ci)])
        deltas[b] = _eval_idx(idxs)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "metric": metric,
        "num_boards": n_c,
        "point_delta": round(float(point), 5),
        "ci95_low": round(float(lo), 5),
        "ci95_high": round(float(hi), 5),
        "strictly_positive": bool(lo > 0.0),
    }


def aggregate_suite_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(rows))
    tot_c = sum(r["total_conns"] for r in rows)
    res_c = sum(r["resolved_conns"] for r in rows)
    tot_pol = sum(r["polarity_total"] for r in rows)
    ok_pol = sum(r["polarity_ok"] for r in rows)
    tot_ch = sum(r["chain_total"] for r in rows)
    ok_ch = sum(r["chain_ok"] for r in rows)
    return {
        "num_subcircuits": len(rows),
        "zero_overlap_rate": round(sum(1 for r in rows if r["zero_overlap"]) / n, 4),
        "zero_collision_300um_rate": round(sum(1 for r in rows if r["zero_collision_300um"]) / n, 4),
        "out_of_usable_rate": round(sum(1 for r in rows if r.get("out_of_usable", 0) > 0) / n, 4),
        "strict_feasible_0um_rate": round(sum(1 for r in rows if r.get("strict_feasible_0um", r["zero_overlap"])) / n, 4),
        "strict_feasible_300um_rate": round(sum(1 for r in rows if r.get("strict_feasible_300um", r["zero_collision_300um"])) / n, 4),
        "copper_resolved_ratio_micro": round(res_c / max(1, tot_c), 4),
        "copper_resolved_ratio_macro": round(float(np.mean([r["resolved_ratio"] for r in rows])), 4),
        "full_100pct_routed_rate": round(sum(1 for r in rows if r["total_conns"] > 0 and r["resolved_conns"] == r["total_conns"]) / n, 4),
        "total_conns": int(tot_c),
        "resolved_conns": int(res_c),
        "mean_vias": round(float(np.mean([r["num_vias"] for r in rows])), 3),
        "mean_wirelength_mm": round(float(np.mean([r["wirelength_mm"] for r in rows])), 3),
        "mean_reward_strict": round(float(np.mean([r.get("reward_strict", 0.0) for r in rows])), 4),
        "mean_reward_strict_0um": round(float(np.mean([r.get("reward_strict_0um", 0.0) for r in rows])), 4),
        "mean_crossings": round(float(np.mean([r["crossings"] for r in rows])), 3),
        "hf_before_bulk_chain_rate": round(ok_ch / max(1, tot_ch), 4) if tot_ch > 0 else 1.0,
        "chain_total": int(tot_ch),
        "pad_polarity_ok_rate": round(ok_pol / max(1, tot_pol), 4) if tot_pol > 0 else 1.0,
        "mean_pad_dist_mm": round(float(np.mean([r["mean_pad_dist_mm"] for r in rows])), 3),
        "mean_pad_dist_err_vs_human_mm": round(float(np.mean([r["mean_pad_dist_err_mm"] for r in rows])), 3),
        "median_centroid_err_vs_human_mm": round(float(np.median([r["median_centroid_err_mm"] for r in rows])), 3),
        "mean_centroid_err_vs_human_mm": round(float(np.mean([r["mean_centroid_err_mm"] for r in rows])), 3),
    }


def write_baseline_report(fixtures: List[Dict[str, Any]], human_sum: Dict[str, Any], relaxed_sum: Dict[str, Any], human_rows: List[Dict[str, Any]], relaxed_rows: List[Dict[str, Any]]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fam_cnt = Counter(fx["family"] for fx in fixtures)
    pkg_cnt = Counter(fx["pkg_type"] for fx in fixtures)
    uniq_repos = len({fx["repo"].lower() for fx in fixtures})
    lines: List[str] = [
        "# Stage A: 100-Board Real-World Rust `eda-core` Placement & 3D Copper Baseline (`bench_100`)",
        "",
        f"> 盲测集严格选自 `v2_test` 未见开源仓库（**{len(fixtures)}** 个 IC 局部子电路，覆盖 **{uniq_repos}** 个独立 repo，全 7 大家族分层抽样，真机运行 `eda-core-cli.exe` `RELAXED` + `ROUTE3D`）。",
        "",
        "## 1. 样本分布总览",
        f"- **7 大家族分布**：`{dict(fam_cnt)}`",
        f"- **IC 封装分布**：`{dict(pkg_cnt)}`",
        f"- **可动无源件总数**：`{sum(len(fx['parts']) for fx in fixtures)}`（均值 `{np.mean([len(fx['parts']) for fx in fixtures]):.1f}` 个/子电路，范围 `{min(len(fx['parts']) for fx in fixtures)}..{max(len(fx['parts']) for fx in fixtures)}`）",
        f"- **纯拓扑检测**：`{sum(len(fx['chains']) for fx in fixtures)}` 条 RC/LC 供电链，`{sum(len(fx['pairs']) for fx in fixtures)}` 组对称/差分对",
        "",
        "## 2. Human Ground Truth vs Current Rust `RELAXED`（`eda-core-cli.exe ROUTE3D` 实测）",
        "",
        "| 物理指标 | Human Engineer GT | Current Rust `RELAXED` | 差距 (`RELAXED - Human`) |",
        "| --- | ---: | ---: | ---: |",
        f"| Zero-Overlap Rate (`gap=0`) | **{100*human_sum['zero_overlap_rate']:.1f}%** | **{100*relaxed_sum['zero_overlap_rate']:.1f}%** | {100*(relaxed_sum['zero_overlap_rate']-human_sum['zero_overlap_rate']):+.1f}% |",
        f"| Zero-Collision Rate (`gap>=0.30mm`) | {100*human_sum['zero_collision_300um_rate']:.1f}% | **{100*relaxed_sum['zero_collision_300um_rate']:.1f}%** | {100*(relaxed_sum['zero_collision_300um_rate']-human_sum['zero_collision_300um_rate']):+.1f}% |",
        f"| 3D Copper Resolved Ratio (Micro) | **{100*human_sum['copper_resolved_ratio_micro']:.2f}%** ({human_sum['resolved_conns']}/{human_sum['total_conns']}) | **{100*relaxed_sum['copper_resolved_ratio_micro']:.2f}%** ({relaxed_sum['resolved_conns']}/{relaxed_sum['total_conns']}) | {100*(relaxed_sum['copper_resolved_ratio_micro']-human_sum['copper_resolved_ratio_micro']):+.2f}% |",
        f"| Full 100% Routed Subcircuits | {100*human_sum['full_100pct_routed_rate']:.1f}% | {100*relaxed_sum['full_100pct_routed_rate']:.1f}% | {100*(relaxed_sum['full_100pct_routed_rate']-human_sum['full_100pct_routed_rate']):+.1f}% |",
        f"| Mean Vias / Subcircuit | {human_sum['mean_vias']:.2f} | {relaxed_sum['mean_vias']:.2f} | {relaxed_sum['mean_vias']-human_sum['mean_vias']:+.2f} |",
        f"| Mean 3D Wirelength (mm) | {human_sum['mean_wirelength_mm']:.2f} | {relaxed_sum['mean_wirelength_mm']:.2f} | {relaxed_sum['mean_wirelength_mm']-human_sum['mean_wirelength_mm']:+.2f} |",
        f"| Mean Flyline Crossings | {human_sum['mean_crossings']:.3f} | {relaxed_sum['mean_crossings']:.3f} | {relaxed_sum['mean_crossings']-human_sum['mean_crossings']:+.3f} |",
        f"| `HF -> Bulk -> Feed` Chain Order Rate (n={human_sum['chain_total']}) | {100*human_sum['hf_before_bulk_chain_rate']:.1f}% | {100*relaxed_sum['hf_before_bulk_chain_rate']:.1f}% | {100*(relaxed_sum['hf_before_bulk_chain_rate']-human_sum['hf_before_bulk_chain_rate']):+.1f}% |",
        f"| Pad Polarity Facing-IC Rate | {100*human_sum['pad_polarity_ok_rate']:.1f}% | {100*relaxed_sum['pad_polarity_ok_rate']:.1f}% | {100*(relaxed_sum['pad_polarity_ok_rate']-human_sum['pad_polarity_ok_rate']):+.1f}% |",
        f"| Median Centroid Error vs Human (mm) | 0.000 | **{relaxed_sum['median_centroid_err_vs_human_mm']:.3f}** | - |",
        f"| Mean Pad Distance Error vs Human (mm) | 0.000 | {relaxed_sum['mean_pad_dist_err_vs_human_mm']:.3f} | - |",
        "",
        "## 3. 分家族 3D 铜线连通率与人类误差 (`bench_100`)",
        "",
        "| 家族 (`family`) | 样本数 | Human Copper% | `RELAXED` Copper% | `RELAXED` Vias | `RELAXED` Median Err (mm) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fam in FAMILIES_7:
        hr = [r for r in human_rows if r["family"] == fam]
        rr = [r for r in relaxed_rows if r["family"] == fam]
        if not hr:
            continue
        hs = aggregate_suite_metrics(hr)
        rs = aggregate_suite_metrics(rr)
        lines.append(
            f"| `{fam}` | {len(hr)} | {100*hs['copper_resolved_ratio_micro']:.1f}% | "
            f"{100*rs['copper_resolved_ratio_micro']:.1f}% | {rs['mean_vias']:.2f} | {rs['median_centroid_err_vs_human_mm']:.3f} |"
        )
    lines.append("")
    (REPORTS_DIR / "bench_100_baseline.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage A: 100-Board Rust eda-core Baseline Benchmark")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    update_status("StageA_bench_100_running", bench_100_done=False)
    t0 = time.perf_counter()
    mf = read_json_retry(GNN_LAB_ROOT / "data" / "manifest_v2.json")
    sp = read_json_retry(GNN_LAB_ROOT / "data" / "splits_v2.json")
    test_ids = set(sp["board_splits"]["test"])
    test_recs = [b for b in mf["boards"] if b["board_id"] in test_ids]
    print(f"[Stage A] Scanning {len(test_recs)} v2_test boards across {args.workers} CPU workers...", flush=True)

    candidates: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_scan_board_worker, [(str(GNN_LAB_ROOT), r) for r in test_recs], chunksize=16):
            candidates.extend(res)

    fixtures = select_stratified_100(candidates)
    print(f"[Stage A] Selected {len(fixtures)} stratified fixtures from {len(candidates)} clean v2_test candidates ({time.perf_counter()-t0:.1f}s)", flush=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with (DATA_DIR / "bench_100_fixtures.pkl").open("wb") as f:
        pickle.dump(fixtures, f, protocol=pickle.HIGHEST_PROTOCOL)

    human_rows: List[Dict[str, Any]] = []
    relaxed_rows: List[Dict[str, Any]] = []
    with EdaCoreWorker() as worker:
        assert worker.ping()
        for idx, fx in enumerate(fixtures):
            h_poses = poses_from_gt(fx)
            h_res = evaluate_placement_on_fixture(worker, fx, h_poses)
            human_rows.append(h_res)

            r_poses = run_relaxed_on_fixture(worker, fx)
            r_res = evaluate_placement_on_fixture(worker, fx, r_poses)
            relaxed_rows.append(r_res)

            if (idx + 1) % 20 == 0 or idx + 1 == len(fixtures):
                print(
                    f"  [bench_100 {idx+1:3d}/{len(fixtures)}] "
                    f"Human Cu={100*np.mean([r['resolved_ratio'] for r in human_rows]):.1f}% | "
                    f"RELAXED Cu={100*np.mean([r['resolved_ratio'] for r in relaxed_rows]):.1f}% "
                    f"Col300={100*np.mean([1 if r['zero_collision_300um'] else 0 for r in relaxed_rows]):.1f}%",
                    flush=True,
                )

    human_sum = aggregate_suite_metrics(human_rows)
    relaxed_sum = aggregate_suite_metrics(relaxed_rows)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = {
        "num_fixtures": len(fixtures),
        "human_gt": human_sum,
        "rust_relaxed": relaxed_sum,
        "human_rows": human_rows,
        "relaxed_rows": relaxed_rows,
    }
    (ARTIFACTS_DIR / "bench_100_baseline.json").write_text(
        json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_baseline_report(fixtures, human_sum, relaxed_sum, human_rows, relaxed_rows)
    update_status(
        "StageA_bench_100_done",
        bench_100_done=True,
        extra={"bench_100_baseline": {"human_gt": human_sum, "rust_relaxed": relaxed_sum}},
    )
    print(f"[Stage A DONE in {time.perf_counter()-t0:.1f}s] Report -> {REPORTS_DIR / 'bench_100_baseline.md'}", flush=True)


if __name__ == "__main__":
    main()
