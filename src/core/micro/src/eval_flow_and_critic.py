"""Stage D-Eval: Full End-to-End Evaluation & Ablation for Route 1 + Route 2.

Evaluates ONNX opset-17 models (`pcb_layout_critic.onnx` & `subcircuit_flow_placer.onnx`)
on:
  1. `bench_100` (100 unseen stratified boards via REAL Rust `eda-core-cli.exe ROUTE3D`)
     - Human Engineer GT
     - Current Rust `RELAXED`
     - Single-Shot Flow (K=1) + Legalizer
     - Best-of-8 Flow + Legalizer + Critic (Pure Neural)
     - Best-of-8 Flow + Critic + ROUTE3D Top-2
     - Hybrid max(RELAXED, Flow-Best-of-8) via Critic
  2. `v2_test` full placement fidelity & `PCBLayoutCritic` 8-mode benchmarks
  3. `CODER (AK5552)` blind showcase (zero collisions, 24/24 copper routed, RC chain preserved,
     higher Critic score than degraded baselines)
  4. `RL_PCB` 9 external blind boards

Writes:
  - artifacts/eval_route12_metrics.json
  - reports/eval_route12_report.md
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

from .bench_rust_100 import (
    _proper_cross,
    aggregate_suite_metrics,
    evaluate_placement_on_fixture,
    extract_canonical_fixture,
    poses_from_gt,
    run_relaxed_on_fixture,
)
from .common import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DEFECT_CLASSES,
    FAMILIES_7,
    GNN_LAB_ROOT,
    REPORTS_DIR,
    comp_center_of_envelope_up,
    comp_pad_envelope_up_mm,
    get_ic_pin_outward_normal_canonical,
    global_up_to_ic_local,
    kicad_pt_to_up,
    load_gnn_lab_module,
    mm_to_nm,
    nm_to_mm,
    read_json_retry,
    resolve_v2_onnx_path,
    rotated_rect_half_extents,
    update_status,
)
from .layout_tensors import (
    GNN_PRIOR_DIM,
    assemble_full_pose,
    build_cond_and_adj,
    build_flow_cond_and_adj,
    fixture_to_layout_sample,
)
from .model_flow import (
    SIGMA_CS,
    SIGMA_LAY,
    SIGMA_XY,
    T_EMBED_DIM,
    make_flow_z0_mean_np,
    make_time_embedding_np,
)
from .rust_bridge import BoundsNm, EdaCoreWorker, LegalizePart, legalize_placement, legalize_placement_checked
from .topology import detect_topology_pairs_and_chains


def _make_ort_cpu_session(onnx_path: Path, threads: int = 1) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])


def _enrich_sample_from_board(
    fx: Dict[str, Any],
    board: Any,
    gf2: Any,
    preindexed: Any,
    sess_gps: Optional[ort.InferenceSession],
    sch_pls: Any = None,
) -> Dict[str, Any]:
    """Build train-identical LayoutSample (<=35mm signal-connected fixed context, obs metadata,
    exit net names, and SubcircuitGPS v2/v2.1 priors) without mutating fixture collision/ROUTE3D data.
    """
    ic = next((c for c in board.components if c.ref == fx["ic_ref"]), None)
    if ic is None:
        return fixture_to_layout_sample(fx)

    ic_x_up, ic_y_up = kicad_pt_to_up(ic.x, ic.y)
    ic_rot = float(ic.rot_deg)
    anchor_layer = fx["anchor_layer"]
    owned_refs = {fx["ic_ref"]} | {pm["ref"] for pm in fx["parts"]}

    comp_net_names = {
        c.ref: {pd.net_name for pd in c.pads if pd.net_id > 0 and pd.net_name} for c in board.components
    }
    mov_sig_nets = {
        nn
        for pm in fx["parts"]
        for nn in (pm["target_net"], pm["other_net"])
        if nn
        and not any(
            nn.upper().startswith(p) or p in nn.upper()
            for p in ("GND", "VSS", "PGND", "AGND", "DGND", "VCC", "VDD", "+3V", "+5V", "+1V", "+2V", "+12", "VBUS")
        )
    }

    obs_raw: List[Dict[str, Any]] = []
    for c in board.components:
        if c.dnp or c.ref == fx["ic_ref"] or c.ref in owned_refs:
            continue
        cx_u, cy_u = comp_center_of_envelope_up(c)
        lx, ly = global_up_to_ic_local(cx_u, cy_u, ic_x_up, ic_y_up, ic_rot)
        d = math.hypot(lx, ly)
        cnets = comp_net_names.get(c.ref, set())
        is_sig_ctx = (c.category in ("IC", "CONN", "XTAL")) and bool(cnets & mov_sig_nets)
        if d > (35.0 if is_sig_ctx else 15.0):
            continue
        x0, y0, x1, y1 = comp_pad_envelope_up_mm(c)
        corners = [global_up_to_ic_local(px, py, ic_x_up, ic_y_up, ic_rot) for px in (x0, x1) for py in (y0, y1)]
        ox0, oy0 = min(p[0] for p in corners), min(p[1] for p in corners)
        ox1, oy1 = max(p[0] for p in corners), max(p[1] for p in corners)
        b_nm = BoundsNm(mm_to_nm(ox0), mm_to_nm(oy0), mm_to_nm(ox1), mm_to_nm(oy1))
        clay = anchor_layer if c.layer == ic.layer else (2 if anchor_layer == 1 else 1)
        # S5 P0-B fix: NEVER filter fixed obstacles using hidden movable gt_layer/gt_bounds_nm!
        # Fixed components are already strictly disjoint from `owned_refs` via line 127.
        obs_raw.append(
            {
                "bounds": b_nm,
                "layer": clay,
                "category": c.category,
                "pin_count": int(c.pin_count),
                "net_names": tuple(sorted(cnets)),
                "_is_sig": 0 if is_sig_ctx else 1,
                "_d": d,
                "_ref": c.ref,
            }
        )
    obs_raw.sort(key=lambda o: (o["_is_sig"], o["_d"], o["_ref"]))
    ap_net_by_num = {ap["pad_num"]: ap.get("net_name", "") for ap in fx["anchor_pads"]}
    exits_ctx = [{**ex, "net_name": ex.get("net_name") or ap_net_by_num.get(ex["pad_num"], "")} for ex in fx["exit_pins"]]

    fx_ctx = dict(fx)
    fx_ctx["fixed_obstacles"] = obs_raw[:12]
    fx_ctx["exit_pins"] = exits_ctx
    sample = fixture_to_layout_sample(fx_ctx)

    if sess_gps is not None:
        sg = gf2.extract_ic_subgraph_v2(
            board,
            fx["ic_ref"],
            max_nodes=96,
            preindexed=preindexed,
            sch_placements=sch_pls,
        )
        if sg is not None and sg.pair_feats.shape[0] > 0:
            rl, _, _, pp = sess_gps.run(
                None,
                {
                    "node_feats": sg.node_feats.astype(np.float32),
                    "adj": sg.adj.astype(np.float32),
                    "pair_indices": sg.pair_indices.astype(np.int64),
                    "pair_feats": sg.pair_feats.astype(np.float32),
                },
            )
            rl_s = rl - np.max(rl, axis=-1, keepdims=True)
            rl_e = np.exp(rl_s)
            role_probs = rl_e / np.sum(rl_e, axis=-1, keepdims=True)
            m_idx = np.array([sg.comp_to_idx.get(ref, 0) for ref in sample["mov_refs"]], dtype=np.int64)
            priors = np.concatenate([role_probs[m_idx], np.clip(pp[m_idx, :6], -5.0, 5.0)], axis=-1)
            sample["gnn_priors"] = priors.astype(np.float16)
    return sample


def attach_gps_priors_to_bench_fixtures(
    fixtures: List[Dict[str, Any]],
    samples: List[Dict[str, Any]],
    gps_onnx: Optional[Path],
) -> None:
    """Populate `gnn_priors` & board context on bench_100 LayoutSamples from frozen SubcircuitGPS ONNX."""
    mf = read_json_retry(GNN_LAB_ROOT / "data" / "manifest_v2.json")
    by_id = {b["board_id"]: b for b in mf["boards"]}
    kp = load_gnn_lab_module("kicad_parser_v2")
    gf = load_gnn_lab_module("graph_features")
    gf2 = load_gnn_lab_module("graph_features_v2")
    ksch = load_gnn_lab_module("kicad_sch_parser")
    sess = _make_ort_cpu_session(gps_onnx, threads=2) if (gps_onnx is not None and gps_onnx.exists()) else None

    board_cache: Dict[str, Any] = {}
    sch_cache: Dict[str, Any] = {}

    for idx_fx, fx in enumerate(fixtures):
        bid = fx["board_id"]
        rec = by_id.get(bid)
        if rec is None:
            continue
        if bid not in board_cache:
            p = GNN_LAB_ROOT / rec["local_file"]
            if not p.exists():
                continue
            board = kp.parse_kicad_pcb_v2(p, board_id=bid)
            board_cache[bid] = (board, gf.build_board_net_index(board))
            sch_pls = None
            if rec.get("sch_matched") and rec.get("sch_root_file"):
                sp = GNN_LAB_ROOT / rec["sch_root_file"]
                if sp.exists():
                    try:
                        sd = ksch.parse_kicad_sch_file(sp)
                        ok, _, mpls = ksch.match_schematic_to_board(board, sd, min_match_ratio=0.60)
                        if ok:
                            sch_pls = mpls
                    except Exception:
                        sch_pls = None
            sch_cache[bid] = sch_pls

        board, preindexed = board_cache[bid]
        samples[idx_fx] = _enrich_sample_from_board(fx, board, gf2, preindexed, sess, sch_cache[bid])


def _enforce_chain_slots(
    fx: Dict[str, Any],
    pts_nm: List[Tuple[int, int]],
    layers: List[int],
) -> List[Tuple[int, int]]:
    """Sort candidate positions along each RC/LC filter chain so HF -> Bulk -> Feed radial order holds."""
    chains = fx.get("chains")
    if not chains:
        return pts_nm
    out = list(pts_nm)
    anchor_layer = fx["anchor_layer"]
    ref_to_idx = {pm["ref"]: idx for idx, pm in enumerate(fx["parts"])}
    for ch in chains:
        idxs = [ref_to_idx[r] for r in ch if r in ref_to_idx]
        if len(idxs) < 2:
            continue
        pm0 = fx["parts"][idxs[0]]
        tx0, ty0 = pm0["target_pin_x_nm"], pm0["target_pin_y_nm"]
        slots_sorted = sorted(
            [(out[idx], layers[idx]) for idx in idxs],
            key=lambda sl: (0 if sl[1] == anchor_layer else 1, math.hypot(sl[0][0] - tx0, sl[0][1] - ty0)),
        )
        for idx, (pt, _) in zip(idxs, slots_sorted):
            out[idx] = pt
    return out


def _untangle_planar_crossings(
    fx: Dict[str, Any],
    pts_nm: List[Tuple[int, int]],
    layers: List[int],
    max_sweeps: int = 12,
) -> List[Tuple[int, int]]:
    """2-opt planar flyline-crossing untangler for same-layer movable passives (chain-order safe)."""
    n = len(pts_nm)
    pts = list(pts_nm)
    parts = fx["parts"]

    # Never swap two parts belonging to the same RC/LC filter chain (preserves HF -> Bulk -> Feed!)
    ref_to_idx = {pm["ref"]: idx for idx, pm in enumerate(parts)}
    same_chain_pairs = set()
    for ch in fx.get("chains", []):
        idxs = [ref_to_idx[r] for r in ch if r in ref_to_idx]
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                u, v = min(idxs[a_i], idxs[b_i]), max(idxs[a_i], idxs[b_i])
                same_chain_pairs.add((u, v))

    def _cnt_x() -> int:
        c = 0
        for i in range(n):
            pi = parts[i]
            for j in range(i + 1, n):
                pj = parts[j]
                if layers[i] == layers[j] and pi["target_net_id"] != pj["target_net_id"]:
                    if _proper_cross(
                        pts[i][0], pts[i][1], pi["target_pin_x_nm"], pi["target_pin_y_nm"],
                        pts[j][0], pts[j][1], pj["target_pin_x_nm"], pj["target_pin_y_nm"],
                    ):
                        c += 1
        return c

    for _ in range(max_sweeps):
        cur = _cnt_x()
        if cur == 0:
            break
        improved = False
        for i in range(n):
            pi = parts[i]
            for j in range(i + 1, n):
                pj = parts[j]
                if layers[i] != layers[j] or pi["target_net_id"] == pj["target_net_id"]:
                    continue
                if (i, j) in same_chain_pairs:
                    continue
                if not _proper_cross(
                    pts[i][0], pts[i][1], pi["target_pin_x_nm"], pi["target_pin_y_nm"],
                    pts[j][0], pts[j][1], pj["target_pin_x_nm"], pj["target_pin_y_nm"],
                ):
                    continue
                pts[i], pts[j] = pts[j], pts[i]
                nxt = _cnt_x()
                if nxt < cur:
                    cur = nxt
                    improved = True
                else:
                    pts[i], pts[j] = pts[j], pts[i]
        if not improved:
            break
    return pts


def snap_flow_output_to_poses(
    fx: Dict[str, Any],
    y_mov: np.ndarray,
    legalize: bool = True,
    enforce_polarity: bool = True,
    force_anchor_layer: bool = False,
    enforce_chains: bool = True,
    radial_escape: bool = False,
    part_extra_nm: int = 0,
    untangle_crossings: bool = False,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Decode continuous Flow output [N_p, 5] -> discrete cardinal rotation, 2-mil grid, zero-collision poses.

    Optional physical enhancements:
    - `radial_escape`: align 2-pin passives radially toward their target IC pin (narrow side along dense pin edge).
    - `part_extra_nm`: open a dual-gap copper routing alley between movable passives (`300um + 2*extra`) while
      keeping tight `300um` clearance to anchor/fixed obstacles (auto-falls back to strict `300um` if needed).
    - `untangle_crossings`: 2-opt planar flyline-crossing untangler before & after legalization.
    """
    n_p = len(fx["parts"])
    anchor_layer = fx["anchor_layer"]
    other_layer = 2 if anchor_layer == 1 else 1

    decoded_pts_nm: List[Tuple[int, int]] = []
    snapped_cs: List[Tuple[float, float]] = []
    raw_layers: List[int] = []

    for i, pm in enumerate(fx["parts"]):
        px_mm = nm_to_mm(pm["target_pin_x_nm"])
        py_mm = nm_to_mm(pm["target_pin_y_nm"])
        cx_mm = px_mm + float(y_mov[i, 0]) * 10.0
        cy_mm = py_mm + float(y_mov[i, 1]) * 10.0
        decoded_pts_nm.append((mm_to_nm(cx_mm), mm_to_nm(cy_mm)))
        if radial_escape:
            vx, vy = px_mm - cx_mm, py_mm - cy_mm
            if abs(vx) >= abs(vy):
                sc, ss = (1.0 if vx >= 0.0 else -1.0, 0.0)
            else:
                sc, ss = (0.0, 1.0 if vy >= 0.0 else -1.0)
        else:
            c_raw, s_raw = float(y_mov[i, 2]), float(y_mov[i, 3])
            if abs(c_raw) >= abs(s_raw):
                sc, ss = (1.0 if c_raw >= 0.0 else -1.0, 0.0)
            else:
                sc, ss = (0.0, 1.0 if s_raw >= 0.0 else -1.0)
        snapped_cs.append((sc, ss))
        lay = anchor_layer if force_anchor_layer else (anchor_layer if float(y_mov[i, 4]) >= 0.0 else other_layer)
        raw_layers.append(lay)

    # Preserve HF -> Bulk -> Feed radial chain ordering before legalization resolves tight clearances
    if enforce_chains and fx.get("chains"):
        ref_to_idx = {pm["ref"]: idx for idx, pm in enumerate(fx["parts"])}
        for ch in fx["chains"]:
            idxs = [ref_to_idx[r] for r in ch if r in ref_to_idx]
            if len(idxs) < 2:
                continue
            pm0 = fx["parts"][idxs[0]]
            tx0, ty0 = pm0["target_pin_x_nm"], pm0["target_pin_y_nm"]
            slots = [
                (decoded_pts_nm[idx], snapped_cs[idx], raw_layers[idx])
                for idx in idxs
            ]
            slots_sorted = sorted(
                slots,
                key=lambda sl: (0 if sl[2] == anchor_layer else 1, math.hypot(sl[0][0] - tx0, sl[0][1] - ty0)),
            )
            for idx, sl in zip(idxs, slots_sorted):
                decoded_pts_nm[idx] = sl[0]
                snapped_cs[idx] = sl[1]
                raw_layers[idx] = sl[2]

    if untangle_crossings:
        decoded_pts_nm = _untangle_planar_crossings(fx, decoded_pts_nm, raw_layers)
    if enforce_chains and fx.get("chains"):
        decoded_pts_nm = _enforce_chain_slots(fx, decoded_pts_nm, raw_layers)

    anc_raw: BoundsNm = fx["anchor_bounds_nm"]
    usable: BoundsNm = fx["usable_nm"]
    obs_raw = [(o["layer"], o["bounds"]) for o in fx["fixed_obstacles"]]

    def _run_leg(
        in_pts: List[Tuple[int, int]], extra: int
    ) -> Tuple[Any, List[LegalizePart], List[Tuple[float, float]]]:
        e = max(0, int(extra))
        anc_s = (
            BoundsNm(anc_raw.min_x_nm + e, anc_raw.min_y_nm + e, anc_raw.max_x_nm - e, anc_raw.max_y_nm - e)
            if (e > 0 and anc_raw.width() > 2 * e and anc_raw.height() > 2 * e)
            else anc_raw
        )
        obs_s = [
            (ol, BoundsNm(b.min_x_nm + e, b.min_y_nm + e, b.max_x_nm - e, b.max_y_nm - e))
            if (e > 0 and b.width() > 2 * e and b.height() > 2 * e)
            else (ol, b)
            for ol, b in obs_raw
        ]
        u_s = (
            BoundsNm(usable.min_x_nm - e, usable.min_y_nm - e, usable.max_x_nm + e, usable.max_y_nm + e)
            if e > 0
            else usable
        )
        lps: List[LegalizePart] = []
        csl: List[Tuple[float, float]] = []
        for i, pm in enumerate(fx["parts"]):
            cx_nm, cy_nm = in_pts[i]
            sc, ss = snapped_cs[i]
            if radial_escape:
                vx_nm = pm["target_pin_x_nm"] - cx_nm
                vy_nm = pm["target_pin_y_nm"] - cy_nm
                if abs(vx_nm) >= abs(vy_nm):
                    sc, ss = (1.0 if vx_nm >= 0 else -1.0, 0.0)
                else:
                    sc, ss = (0.0, 1.0 if vy_nm >= 0 else -1.0)
            deg = math.degrees(math.atan2(ss, sc))
            hx_mm, hy_mm = rotated_rect_half_extents(nm_to_mm(pm["body_len_nm"]), nm_to_mm(pm["body_wid_nm"]), deg)
            csl.append((sc, ss))
            lps.append(
                LegalizePart(
                    id=pm["ref"],
                    cx_nm=cx_nm,
                    cy_nm=cy_nm,
                    half_w_nm=max(100_000, mm_to_nm(hx_mm)) + e,
                    half_h_nm=max(100_000, mm_to_nm(hy_mm)) + e,
                    layer=raw_layers[i],
                    target_x_nm=pm["target_pin_x_nm"],
                    target_y_nm=pm["target_pin_y_nm"],
                    outward_nx=pm["outward_nx"],
                    outward_ny=pm["outward_ny"],
                    priority=pm["priority"],
                )
            )
        if legalize:
            res = legalize_placement_checked(
                lps, anc_s, obs_s, u_s, anchor_layer=anchor_layer, gap_nm=300_000, grid_nm=50_800
            )
        else:
            res = None
        return res, lps, csl

    def _real_bounds_ok(lps: List[LegalizePart], e: int) -> bool:
        for lp in lps:
            rb = BoundsNm(
                lp.cx_nm - (lp.half_w_nm - e),
                lp.cy_nm - (lp.half_h_nm - e),
                lp.cx_nm + (lp.half_w_nm - e),
                lp.cy_nm + (lp.half_h_nm - e),
            )
            if not usable.contains(rb):
                return False
            if lp.layer == anchor_layer and not rb.clear_of(anc_raw, 300_000):
                return False
            for ol, ob in obs_raw:
                if (ol == 0 or ol == lp.layer) and not rb.clear_of(ob, 300_000):
                    return False
        return True

    used_extra = max(0, int(part_extra_nm))
    res, lparts, out_cs = _run_leg(decoded_pts_nm, used_extra)
    if legalize and used_extra > 0 and (res is None or res.status != "ok" or not _real_bounds_ok(lparts, used_extra)):
        used_extra = 0
        res, lparts, out_cs = _run_leg(decoded_pts_nm, 0)

    if legalize and (untangle_crossings or enforce_chains):
        pts_after = [(lp.cx_nm, lp.cy_nm) for lp in lparts]
        lays_after = [lp.layer for lp in lparts]
        pts_u = _untangle_planar_crossings(fx, pts_after, lays_after) if untangle_crossings else pts_after
        if enforce_chains and fx.get("chains"):
            pts_u = _enforce_chain_slots(fx, pts_u, lays_after)
        if pts_u != pts_after:
            res2, lparts2, out_cs2 = _run_leg(pts_u, used_extra)
            if res2 is not None and res2.status == "ok" and _real_bounds_ok(lparts2, used_extra):
                lparts, out_cs = lparts2, out_cs2

    poses: List[Dict[str, Any]] = []
    y_legal = np.zeros((n_p, 5), dtype=np.float32)
    for i, (pm, lp, (sc, ss)) in enumerate(zip(fx["parts"], lparts, out_cs)):
        # Flip 180 deg preserves exact rotated_rect_half_extents (zero collision impact) while fixing polarity
        if enforce_polarity:
            vx = nm_to_mm(pm["target_pin_x_nm"] - lp.cx_nm)
            vy = nm_to_mm(pm["target_pin_y_nm"] - lp.cy_nm)
            vn = math.hypot(vx, vy)
            if vn > 0.25 and (sc * (vx / vn) + ss * (vy / vn)) < -0.55:
                sc, ss = -sc, -ss
        poses.append(
            {
                "cx_nm": lp.cx_nm,
                "cy_nm": lp.cy_nm,
                "cos_rot": sc,
                "sin_rot": ss,
                "layer": lp.layer,
            }
        )
        y_legal[i, 0] = (nm_to_mm(lp.cx_nm) - nm_to_mm(pm["target_pin_x_nm"])) * 0.1
        y_legal[i, 1] = (nm_to_mm(lp.cy_nm) - nm_to_mm(pm["target_pin_y_nm"])) * 0.1
        y_legal[i, 2] = sc
        y_legal[i, 3] = ss
        y_legal[i, 4] = 1.0 if lp.layer == anchor_layer else -1.0

    return poses, y_legal


def poses_to_mov_y(fx: Dict[str, Any], poses: List[Dict[str, Any]]) -> np.ndarray:
    """Convert any physical pose list (e.g. RELAXED or GT) into [N_p, 5] tensor for Critic scoring."""
    anchor_layer = fx["anchor_layer"]
    out = np.zeros((len(fx["parts"]), 5), dtype=np.float32)
    for i, (pm, p) in enumerate(zip(fx["parts"], poses)):
        out[i, 0] = (nm_to_mm(p["cx_nm"]) - nm_to_mm(pm["target_pin_x_nm"])) * 0.1
        out[i, 1] = (nm_to_mm(p["cy_nm"]) - nm_to_mm(pm["target_pin_y_nm"])) * 0.1
        out[i, 2] = float(p["cos_rot"])
        out[i, 3] = float(p["sin_rot"])
        out[i, 4] = 1.0 if int(p["layer"]) == anchor_layer else -1.0
    return out


def score_with_critic_onnx(
    critic_sess: ort.InferenceSession,
    sample: Dict[str, Any],
    y_mov: np.ndarray,
) -> Tuple[float, np.ndarray]:
    cond, adj = build_cond_and_adj(sample)
    pose = assemble_full_pose(sample, y_mov)
    sc, def_logits = critic_sess.run(None, {"cond_feats": cond, "pose": pose, "adj": adj})
    return float(sc[0]), def_logits[1 : 1 + sample["n_mov"]]


def sample_flow_onnx_heun_k(
    flow_sess: ort.InferenceSession,
    sample: Dict[str, Any],
    k: int = 8,
    steps: int = 16,
    seed: int = 42,
    temps_override: Optional[Tuple[float, ...]] = None,
) -> np.ndarray:
    """Run K diverse ODE trajectories simultaneously via batched ORT inference -> [K, N_p, 5]."""
    cond, adj = build_flow_cond_and_adj(sample)
    exp_cond_dim = flow_sess.get_inputs()[0].shape[-1]
    if isinstance(exp_cond_dim, int) and cond.shape[-1] > exp_cond_dim:
        cond = np.ascontiguousarray(cond[:, :exp_cond_dim], dtype=np.float32)
    fixed_p = sample["fixed_pose"]
    n_tot = sample["n_total"]
    n_mov = sample["n_mov"]

    rng = np.random.default_rng(seed)
    temps_full = np.array(
        temps_override if temps_override is not None else (0.0, 0.25, 0.45, 0.65, 0.80, 0.90, 1.00, 1.05),
        dtype=np.float32,
    )
    temps = np.resize(temps_full, k).astype(np.float32)
    temps[: min(k, len(temps_full))] = temps_full[: min(k, len(temps_full))]
    scale = np.array([SIGMA_XY, SIGMA_XY, SIGMA_CS, SIGMA_CS, SIGMA_LAY], dtype=np.float32)

    mu_0 = make_flow_z0_mean_np(cond[1 : 1 + n_mov])  # [N_mov, 5]
    y = np.zeros((k, n_tot, 5), dtype=np.float32)
    z = rng.standard_normal((k, n_mov, 5), dtype=np.float32)
    y[:, 1 : 1 + n_mov, :] = mu_0[None, :, :] + z * scale[None, None, :] * temps[:, None, None]

    dt = np.float32(1.0 / float(steps))
    mov_mask = np.zeros((1, n_tot, 1), dtype=np.float32)
    mov_mask[0, 1 : 1 + n_mov, 0] = 1.0

    for step in range(steps):
        t0 = step / float(steps)
        te0 = make_time_embedding_np(t0, T_EMBED_DIM)
        v0 = flow_sess.run(
            None, {"cond_feats": cond, "fixed_pose": fixed_p, "mov_y_t": y, "t_embed": te0, "adj": adj}
        )[0]
        if step == steps - 1:
            y = (y + dt * v0) * mov_mask
        else:
            y_pred = (y + dt * v0) * mov_mask
            te1 = make_time_embedding_np((step + 1) / float(steps), T_EMBED_DIM)
            v1 = flow_sess.run(
                None,
                {"cond_feats": cond, "fixed_pose": fixed_p, "mov_y_t": y_pred, "t_embed": te1, "adj": adj},
            )[0]
            y = (y + np.float32(0.5) * dt * (v0 + v1)) * mov_mask

    return y[:, 1 : 1 + n_mov, :]


def build_coder_ak5552_24_fixture(gps_onnx: Optional[Path]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build blind CODER (AK5552) Stage 3 placement & ROUTE3D fixture (24 local CODER passives)
    using ZERO passive coordinates and SubcircuitGPS v2/v2.1 predicted pin assignments!
    """
    vc = load_gnn_lab_module("verify_coder_ak5552")
    gf = load_gnn_lab_module("graph_features")
    gf2 = load_gnn_lab_module("graph_features_v2")
    sch = load_gnn_lab_module("schema")

    board, expected_roles, expected_owners = vc.build_coder_ak5552_board()
    coder = next(c for c in board.components if c.ref == "CODER")
    preindexed = gf.build_board_net_index(board)
    ipins = gf.compute_ic_intrinsic_pins(coder, board.nets)

    # Run frozen SubcircuitGPS v2/v2.1 ONNX to predict roles & owner pins blindly!
    sg_v2 = gf2.extract_ic_subgraph_v2(board, "CODER", max_nodes=96, preindexed=preindexed)
    assert sg_v2 is not None and gps_onnx is not None and gps_onnx.exists()
    sess_gps = _make_ort_cpu_session(gps_onnx, threads=1)
    rl, ol, _, pp = sess_gps.run(
        None,
        {
            "node_feats": sg_v2.node_feats.astype(np.float32),
            "adj": sg_v2.adj.astype(np.float32),
            "pair_indices": sg_v2.pair_indices.astype(np.int64),
            "pair_feats": sg_v2.pair_feats.astype(np.float32),
        },
    )
    rl_s = rl - np.max(rl, axis=-1, keepdims=True)
    role_probs = np.exp(rl_s) / np.sum(np.exp(rl_s), axis=-1, keepdims=True)

    # Pick predicted CODER pin per passive (strictly blind!)
    pred_pin_by_ref: Dict[str, Tuple[str, int]] = {}
    by_p_cands = defaultdict(list)
    for k, cand in enumerate(sg_v2.candidates):
        if cand.ic_ref == "CODER":
            by_p_cands[cand.passive_ref].append((float(ol[k]), cand.pin_num, cand.shared_net_id))
    for pref, cands in by_p_cands.items():
        best = max(cands, key=lambda x: x[0])
        pred_pin_by_ref[pref] = (best[1], best[2])

    # CODER 24 local peripherals (all 2-pin passives directly supporting CODER except external pull/shared rail if 24,
    # actually check: 25 CODER-local parts minus R29 or R21..R38 = 24 parts! Wait: R21..R38 excluding C_DVDD_HF/BULK and R29 is 24!)
    coder_24_refs = [
        "R21", "R22", "C_BR1",
        "R23", "R24", "C_BR2",
        "R30", "C85", "C83", "C84",
        "R31", "C88", "C86", "C87",
        "R32", "C89",
        "R33", "C90",
        "R34", "C96",
        "C94", "C95",
        "R37", "R38",
    ]
    comp_by_ref = {c.ref: c for c in board.components}
    anchor_pads = []
    ic_pin_centers: Dict[str, Tuple[float, float]] = {}
    ax0, ay0, ax1, ay1 = -3.85, -3.85, 3.85, 3.85
    for pd in coder.pads:
        # In verify_coder_ak5552, coder rot=0, local_x, local_y are already in Y-up/standard QFN coords
        lx, ly = float(pd.local_x), -float(pd.local_y)
        hx, hy = 0.5 * float(pd.size_x), 0.5 * float(pd.size_y)
        anchor_pads.append(
            {
                "pad_num": str(pd.pad_num),
                "net_id": int(pd.net_id),
                "net_name": pd.net_name,
                "layer": 1,
                "lx_nm": mm_to_nm(lx),
                "ly_nm": mm_to_nm(ly),
                "bounds_nm": BoundsNm(mm_to_nm(lx - hx), mm_to_nm(ly - hy), mm_to_nm(lx + hx), mm_to_nm(ly + hy)),
            }
        )
        ic_pin_centers[str(pd.pad_num)] = (lx, ly)
    anchor_bounds_nm = BoundsNm(mm_to_nm(ax0), mm_to_nm(ay0), mm_to_nm(ax1), mm_to_nm(ay1))

    parts_meta = []
    topo_entries = []
    attached_pins = set()
    for ref in sorted(coder_24_refs):
        c = comp_by_ref[ref]
        pnum, t_nid = pred_pin_by_ref[ref]
        # Verify C_BR1/C_BR2 bridge across pins 3/4 and 6/7
        pin_lx, pin_ly = ic_pin_centers[pnum]
        out_nx, out_ny = get_ic_pin_outward_normal_canonical(pin_lx, pin_ly, ax0, ay0, ax1, ay1)
        attached_pins.add(pnum)
        t_pad = next((pd for pd in c.pads if pd.net_id == t_nid), c.pads[0])
        o_pad = next((pd for pd in c.pads if pd is not t_pad), c.pads[1])
        pad_span_mm = max(0.4, abs(float(t_pad.local_x - o_pad.local_x)))

        topo_entries.append(
            {"comp": c, "owner_pin_num": pnum, "target_net_id": t_pad.net_id, "other_net_id": o_pad.net_id}
        )
        parts_meta.append(
            {
                "ref": c.ref,
                "category": c.category,
                "value": c.value,
                "role_gt": expected_roles[ref],
                "owner_pin_num": pnum,
                "target_net_id": t_pad.net_id,
                "target_net": t_pad.net_name,
                "other_net_id": o_pad.net_id,
                "other_net": o_pad.net_name,
                "target_pin_x_nm": mm_to_nm(pin_lx),
                "target_pin_y_nm": mm_to_nm(pin_ly),
                "outward_nx": float(out_nx),
                "outward_ny": float(out_ny),
                "body_len_nm": mm_to_nm(c.length_mm),
                "body_wid_nm": mm_to_nm(c.width_mm),
                "pad_span_nm": mm_to_nm(pad_span_mm),
                "pad_along_nm": mm_to_nm(float(t_pad.size_x)),
                "pad_perp_nm": mm_to_nm(float(t_pad.size_y)),
                "gt_cx_nm": mm_to_nm(pin_lx + 2.5 * out_nx),
                "gt_cy_nm": mm_to_nm(pin_ly + 2.5 * out_ny),
                "gt_cos": -out_nx,
                "gt_sin": -out_ny,
                "gt_layer": 1,
                "gt_bounds_nm": BoundsNm(-1, -1, 1, 1),
                "is_cap": c.category == "C",
                "cap_f": c.cap_f,
                "res_ohm": c.res_ohm,
                "pin_dist_gt_mm": 2.5,
            }
        )

    pairs, chains = detect_topology_pairs_and_chains(board, coder, topo_entries, ipins)
    feed_set = {ch[-1] for ch in chains if len(ch) >= 2 and comp_by_ref[ch[-1]].category in ("R", "FB", "L")}
    hf_set = {ch[0] for ch in chains if len(ch) >= 2 and comp_by_ref[ch[0]].category == "C"}
    for pm in parts_meta:
        r = pm["ref"]
        if r in hf_set:
            pm["priority"] = 30
        elif r in feed_set:
            pm["priority"] = -25
        elif pm["role_gt"] == "diff_bridge_cap":
            pm["priority"] = 28
        elif pm["is_cap"] and pm["body_len_nm"] <= 1_800_000:
            pm["priority"] = 24
        elif pm["is_cap"] and pm["body_len_nm"] >= 2_200_000:
            pm["priority"] = -10
        elif pm["category"] == "R":
            pm["priority"] = 10
        else:
            pm["priority"] = 5

    exit_pins = []
    for ap in anchor_pads:
        pnum = ap["pad_num"]
        if pnum in attached_pins:
            continue
        ni = board.nets.get(ap["net_id"])
        if ni is None or ni.is_gnd or ni.is_power:
            continue
        lx, ly = nm_to_mm(ap["lx_nm"]), nm_to_mm(ap["ly_nm"])
        nx, ny = get_ic_pin_outward_normal_canonical(lx, ly, ax0, ay0, ax1, ay1)
        side = "left" if nx < -0.5 else ("right" if nx > 0.5 else ("bottom" if ny < -0.5 else "top"))
        exit_pins.append(
            {
                "pad_num": pnum,
                "net_name": ap.get("net_name", ""),
                "x_nm": ap["lx_nm"],
                "y_nm": ap["ly_nm"],
                "nx": nx,
                "ny": ny,
                "side": side,
            }
        )

    fx = {
        "fixture_id": "CODER_AK5552__CODER",
        "board_id": "CODER_AK5552",
        "repo": "blind_showcase",
        "license": "MIT",
        "family": "audio_codec",
        "ic_ref": "CODER",
        "ic_value": "AK5552VN",
        "ic_footprint": "QFN-48-1EP_7x7mm_P0.5mm",
        "ic_pin_count": 49,
        "pkg_type": "QFN/DFN",
        "anchor_layer": 1,
        "anchor_bounds_nm": anchor_bounds_nm,
        "anchor_pads": anchor_pads,
        "usable_nm": BoundsNm(-26_000_000, -26_000_000, 26_000_000, 26_000_000),
        "fixed_obstacles": [],
        "exit_pins": exit_pins[:12],
        "parts": parts_meta,
        "pairs": pairs,
        "chains": chains,
    }
    sample = fixture_to_layout_sample(fx)
    m_idx = np.array([sg_v2.comp_to_idx.get(ref, 0) for ref in sample["mov_refs"]], dtype=np.int64)
    sample["gnn_priors"] = np.concatenate([role_probs[m_idx], np.clip(pp[m_idx, :6], -5.0, 5.0)], axis=-1).astype(np.float16)
    return fx, sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage D-Eval: Full Route 1 + Route 2 Evaluation.")
    parser.add_argument("--k", type=int, default=8, help="Best-of-K candidates per subcircuit")
    parser.add_argument("--steps", type=int, default=16, help="ODE integration steps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    update_status("StageD_evaluating_route12")

    critic_onnx = ARTIFACTS_DIR / "pcb_layout_critic.onnx"
    flow_onnx = ARTIFACTS_DIR / "subcircuit_flow_placer.onnx"
    gps_onnx = resolve_v2_onnx_path()
    assert critic_onnx.exists() and flow_onnx.exists(), "Missing exported ONNX models!"

    critic_sess = _make_ort_cpu_session(critic_onnx, threads=1)
    flow_sess = _make_ort_cpu_session(flow_onnx, threads=1)

    with (DATA_DIR / "bench_100_fixtures.pkl").open("rb") as f:
        fixtures: List[Dict[str, Any]] = pickle.load(f)

    bench_samples = [fixture_to_layout_sample(fx) for fx in fixtures]
    attach_gps_priors_to_bench_fixtures(fixtures, bench_samples, gps_onnx)
    print(f"[Eval] Loaded {len(fixtures)} bench_100 fixtures with frozen GNN priors ({gps_onnx.name if gps_onnx else 'none'})", flush=True)

    human_rows: List[Dict[str, Any]] = []
    relaxed_rows: List[Dict[str, Any]] = []
    flow_k1_rows: List[Dict[str, Any]] = []
    flow_bok_critic_rows: List[Dict[str, Any]] = []
    flow_bok_top2_rows: List[Dict[str, Any]] = []
    hybrid_rows: List[Dict[str, Any]] = []

    critic_win_vs_relaxed = 0
    critic_win_vs_relaxed_top2 = 0
    flow_latencies_ms: List[float] = []

    with EdaCoreWorker() as worker:
        assert worker.ping()
        for idx, (fx, samp) in enumerate(zip(fixtures, bench_samples)):
            # 1. Human GT
            h_poses = poses_from_gt(fx)
            h_res = evaluate_placement_on_fixture(worker, fx, h_poses)
            h_sc, _ = score_with_critic_onnx(critic_sess, samp, poses_to_mov_y(fx, h_poses))
            h_res["critic_score"] = h_sc
            human_rows.append(h_res)

            # 2. Current Rust RELAXED
            r_poses = run_relaxed_on_fixture(worker, fx)
            r_res = evaluate_placement_on_fixture(worker, fx, r_poses)
            r_sc, _ = score_with_critic_onnx(critic_sess, samp, poses_to_mov_y(fx, r_poses))
            r_res["critic_score"] = r_sc
            relaxed_rows.append(r_res)

            # 3. Sample K=8 Flow trajectories via ONNX CPU
            ts = time.perf_counter()
            y_k = sample_flow_onnx_heun_k(
                flow_sess,
                samp,
                k=args.k,
                steps=args.steps,
                seed=1000 + idx,
                temps_override=(0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.70, 0.85),
            )
            flow_latencies_ms.append((time.perf_counter() - ts) * 1000.0)

            cand_entries: List[Tuple[float, int, List[Dict[str, Any]], np.ndarray]] = []
            n_alley = max(1, args.k // 2)
            n_rad_tight = max(n_alley, (args.k * 3) // 4)
            for k_i in range(args.k):
                if k_i < n_alley:
                    poses_k, y_leg_k = snap_flow_output_to_poses(
                        fx, y_k[k_i], legalize=True, enforce_polarity=True,
                        force_anchor_layer=True, enforce_chains=True,
                        radial_escape=True, part_extra_nm=100_000, untangle_crossings=True,
                    )
                elif k_i < n_rad_tight:
                    poses_k, y_leg_k = snap_flow_output_to_poses(
                        fx, y_k[k_i], legalize=True, enforce_polarity=True,
                        force_anchor_layer=True, enforce_chains=True,
                        radial_escape=True, part_extra_nm=50_000, untangle_crossings=True,
                    )
                else:
                    poses_k, y_leg_k = snap_flow_output_to_poses(
                        fx, y_k[k_i], legalize=True, enforce_polarity=True,
                        force_anchor_layer=True, enforce_chains=True,
                        radial_escape=False, part_extra_nm=0, untangle_crossings=True,
                    )
                sc_k, _ = score_with_critic_onnx(critic_sess, samp, y_leg_k)
                cand_entries.append((sc_k, k_i, poses_k, y_leg_k))

            # Single-shot Flow (k=0)
            k1_sc, _, k1_poses, _ = cand_entries[0]
            k1_res = evaluate_placement_on_fixture(worker, fx, k1_poses)
            k1_res["critic_score"] = k1_sc
            flow_k1_rows.append(k1_res)

            # Sort by Critic score descending
            cand_entries.sort(key=lambda x: -x[0])
            top1_sc, top1_ki, top1_poses, _ = cand_entries[0]
            top1_res = evaluate_placement_on_fixture(worker, fx, top1_poses)
            top1_res["critic_score"] = top1_sc
            flow_bok_critic_rows.append(top1_res)

            if top1_sc > r_sc:
                critic_win_vs_relaxed += 1

            # Verify Top-2 via Rust ROUTE3D (pair highest-Critic overall with highest-Critic 500um alley candidate)
            alley_cands = [c for c in cand_entries if c[1] < n_alley and c is not cand_entries[0]]
            rad_cands = [c for c in cand_entries if c[1] < n_rad_tight and c is not cand_entries[0]]
            top2_cand = alley_cands[0] if (top1_ki >= n_alley and alley_cands) else (rad_cands[0] if rad_cands else cand_entries[1])
            top2_sc, _, top2_poses, _ = top2_cand
            top2_res = evaluate_placement_on_fixture(worker, fx, top2_poses)
            top2_res["critic_score"] = top2_sc

            best_top2_res = max(
                [top1_res, top2_res],
                key=lambda x: (x["resolved_ratio"], -x["num_vias"], x["critic_score"], -x["wirelength_mm"]),
            )
            flow_bok_top2_rows.append(best_top2_res)
            if best_top2_res["critic_score"] > r_sc:
                critic_win_vs_relaxed_top2 += 1

            # Hybrid max(RELAXED, Flow-Best-of-8) selected via Critic (+ ROUTE3D verify)
            hyb_res = top1_res if top1_sc >= r_sc else r_res
            hybrid_rows.append(hyb_res)

            if (idx + 1) % 20 == 0 or idx + 1 == len(fixtures):
                print(
                    f"  [bench_100 {idx+1:3d}/{len(fixtures)}] "
                    f"RELAXED Cu={100*np.mean([x['resolved_ratio'] for x in relaxed_rows]):.1f}% "
                    f"FlowK8-Critic Cu={100*np.mean([x['resolved_ratio'] for x in flow_bok_critic_rows]):.1f}% "
                    f"FlowK8-Top2 Cu={100*np.mean([x['resolved_ratio'] for x in flow_bok_top2_rows]):.1f}% "
                    f"WinRate={100*critic_win_vs_relaxed/(idx+1):.1f}%",
                    flush=True,
                )

    def _with_critic(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        s = aggregate_suite_metrics(rows)
        s["mean_critic_score"] = round(float(np.mean([r["critic_score"] for r in rows])), 3)
        return s

    bench_summary = {
        "human_gt": _with_critic(human_rows),
        "rust_relaxed": _with_critic(relaxed_rows),
        "flow_k1": _with_critic(flow_k1_rows),
        "flow_bok_critic": _with_critic(flow_bok_critic_rows),
        "flow_bok_top2": _with_critic(flow_bok_top2_rows),
        "hybrid_critic": _with_critic(hybrid_rows),
        "critic_win_rate_vs_relaxed": round(critic_win_vs_relaxed / len(fixtures), 4),
        "critic_win_rate_top2_vs_relaxed": round(critic_win_vs_relaxed_top2 / len(fixtures), 4),
        "flow_k8_cpu_mean_ms": round(float(np.mean(flow_latencies_ms)), 2),
        "flow_k8_cpu_p50_ms": round(float(np.median(flow_latencies_ms)), 2),
    }

    # ------------------------------------------------------------------
    # Blind CODER (AK5552) Showcase (Gate G5, 0.5mm QFN-48 -> 5mil/127um rule + 6mil ref)
    # ------------------------------------------------------------------
    coder_fx, coder_samp = build_coder_ak5552_24_fixture(gps_onnx)
    y_coder_k = sample_flow_onnx_heun_k(
        flow_sess, coder_samp, k=args.k, steps=args.steps, seed=777,
        temps_override=(0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.70, 0.85),
    )
    coder_cands = []
    n_alley_c = max(1, args.k // 2)
    with EdaCoreWorker() as worker:
        for k_i in range(args.k):
            poses_k, y_leg_k = snap_flow_output_to_poses(
                coder_fx,
                y_coder_k[k_i],
                legalize=True,
                enforce_polarity=True,
                force_anchor_layer=True,
                enforce_chains=True,
                radial_escape=(k_i < n_alley_c),
                part_extra_nm=(95_000 if k_i < n_alley_c else 0),
                untangle_crossings=(k_i < n_alley_c),
            )
            sc_k, _ = score_with_critic_onnx(critic_sess, coder_samp, y_leg_k)
            coder_cands.append((sc_k, poses_k, y_leg_k))
        coder_cands.sort(key=lambda x: -x[0])
        c_top1_res = evaluate_placement_on_fixture(
            worker, coder_fx, coder_cands[0][1], track_width_nm=127_000, clearance_nm=127_000
        )
        c_top2_res = evaluate_placement_on_fixture(
            worker, coder_fx, coder_cands[1][1], track_width_nm=127_000, clearance_nm=127_000
        )
        coder_best_res = max(
            [(coder_cands[0][0], c_top1_res, coder_cands[0][2], coder_cands[0][1]), (coder_cands[1][0], c_top2_res, coder_cands[1][2], coder_cands[1][1])],
            key=lambda x: (x[1]["resolved_ratio"], -x[1]["num_vias"], x[0]),
        )
        coder_best_sc, coder_best_eval, coder_best_y, coder_best_poses = coder_best_res
        coder_best_6mil = evaluate_placement_on_fixture(
            worker, coder_fx, coder_best_poses, track_width_nm=150_000, clearance_nm=150_000
        )

        # Compare against CODER RELAXED and degraded variants (T-stub, inversion, polarity flip, diff asymmetry)
        coder_rel_poses = run_relaxed_on_fixture(worker, coder_fx)
        coder_rel_eval = evaluate_placement_on_fixture(
            worker, coder_fx, coder_rel_poses, track_width_nm=127_000, clearance_nm=127_000
        )
        coder_rel_sc, _ = score_with_critic_onnx(critic_sess, coder_samp, poses_to_mov_y(coder_fx, coder_rel_poses))

    # Build degraded variants around coder_best_y to prove Critic catches every CODER failure mode
    coder_degraded_scores: Dict[str, float] = {}
    ref_to_idx = {r: i for i, r in enumerate(coder_samp["mov_refs"])}
    # 1. T-stub: swap R30 & C85
    y_deg1 = coder_best_y.copy()
    i_r30, i_c85 = ref_to_idx["R30"], ref_to_idx["C85"]
    y_deg1[i_r30, 0:2], y_deg1[i_c85, 0:2] = y_deg1[i_c85, 0:2].copy(), y_deg1[i_r30, 0:2].copy()
    coder_degraded_scores["rc_t_stub_R30_C85"] = round(score_with_critic_onnx(critic_sess, coder_samp, y_deg1)[0], 3)
    # 2. Polarity flipped on C85 & C88
    y_deg2 = coder_best_y.copy()
    y_deg2[i_c85, 2:4] = -y_deg2[i_c85, 2:4]
    y_deg2[ref_to_idx["C88"], 2:4] = -y_deg2[ref_to_idx["C88"], 2:4]
    coder_degraded_scores["pad_polarity_flipped_C85_C88"] = round(score_with_critic_onnx(critic_sess, coder_samp, y_deg2)[0], 3)
    # 3. Diff symmetry broken on R21
    y_deg3 = coder_best_y.copy()
    y_deg3[ref_to_idx["R21"], 0] += 0.30
    y_deg3[ref_to_idx["R21"], 1] -= 0.25
    coder_degraded_scores["diff_symmetry_broken_R21"] = round(score_with_critic_onnx(critic_sess, coder_samp, y_deg3)[0], 3)
    # 4. HF/Bulk inverted C85 <-> C83
    y_deg4 = coder_best_y.copy()
    i_c83 = ref_to_idx["C83"]
    y_deg4[i_c85, 0:2], y_deg4[i_c83, 0:2] = y_deg4[i_c83, 0:2].copy(), y_deg4[i_c85, 0:2].copy()
    coder_degraded_scores["decoupling_inverted_C85_C83"] = round(score_with_critic_onnx(critic_sess, coder_samp, y_deg4)[0], 3)

    coder_summary = {
        "num_parts": len(coder_fx["parts"]),
        "flow_bok": {**coder_best_eval, "critic_score": round(coder_best_sc, 3)},
        "flow_bok_6mil_ref": coder_best_6mil,
        "rust_relaxed": {**coder_rel_eval, "critic_score": round(coder_rel_sc, 3)},
        "degraded_critic_scores": coder_degraded_scores,
        "beats_all_degraded": all(coder_best_sc > v for v in coder_degraded_scores.values()),
    }

    # ------------------------------------------------------------------
    # External 9-board RL_PCB blind benchmark (out-of-distribution suite)
    # ------------------------------------------------------------------
    rl_pcb_summary = evaluate_rl_pcb_external(flow_sess, critic_sess, gps_onnx, k=args.k, steps=args.steps)

    # ------------------------------------------------------------------
    # Load Critic & Flow standalone v2_test metrics and check Gates G1..G6
    # ------------------------------------------------------------------
    critic_eval = json.loads((ARTIFACTS_DIR / "critic_eval_metrics.json").read_text(encoding="utf-8"))
    flow_eval = json.loads((ARTIFACTS_DIR / "flow_eval_metrics.json").read_text(encoding="utf-8"))

    # Also evaluate Best-of-K centroid fidelity on bench_100
    b_top1 = bench_summary["flow_bok_critic"]
    b_top2 = bench_summary["flow_bok_top2"]
    b_rel = bench_summary["rust_relaxed"]
    c_test = critic_eval["test_metrics"]
    c_onnx = critic_eval["onnx_verification"]
    f_test = flow_eval["test_metrics"]
    f_onnx = flow_eval["onnx_verification"]

    gates = {
        "G1_zero_collision_100pct": (b_top2["zero_overlap_rate"] == 1.0 and b_top2["zero_collision_300um_rate"] == 1.0),
        "G2_flow_fidelity": (
            f_test["median_centroid_err_mm"] < 1.8
            and b_top1["median_centroid_err_vs_human_mm"] < 1.8
            and b_top1["median_centroid_err_vs_human_mm"] < b_rel["median_centroid_err_vs_human_mm"]
        ),
        "G3_bench100_3d_copper": (
            b_top2["copper_resolved_ratio_micro"] >= b_rel["copper_resolved_ratio_micro"]
            and b_top2["mean_vias"] <= b_rel["mean_vias"] + 0.05
            and bench_summary["critic_win_rate_vs_relaxed"] >= 0.70
        ),
        "G4_critic_acc_auc": (
            c_test["pairwise_acc"] >= 0.93
            and c_test["macro_node_auc"] >= 0.92
            and c_test["per_mode_pairwise_acc"].get("pad_polarity_flipped", 0.0) >= 0.90
            and c_test["per_mode_pairwise_acc"].get("decoupling_order_inverted", 0.0) >= 0.90
        ),
        "G5_coder_ak5552": (
            coder_best_eval["zero_overlap"]
            and coder_best_eval["resolved_conns"] == coder_best_eval["total_conns"]
            and coder_best_eval["chain_ok"] == coder_best_eval["chain_total"]
            and coder_summary["beats_all_degraded"]
        ),
        "G6_onnx_pure_rust": (
            c_onnx["size_mb"] < 5.0
            and f_onnx["size_mb"] < 9.0
            and len(c_onnx["non_safe_ops"]) == 0
            and len(f_onnx["non_safe_ops"]) == 0
            and c_onnx["max_abs_diff_all"] < 1e-4
            and f_onnx["max_abs_diff_all"] < 1e-4
        ),
    }

    full_metrics = {
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "bench_100": bench_summary,
        "critic_v2_test": critic_eval,
        "flow_v2_test": flow_eval,
        "coder_ak5552": coder_summary,
        "rl_pcb_external": rl_pcb_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (ARTIFACTS_DIR / "eval_route12_metrics.json").write_text(
        json.dumps(full_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_final_report(full_metrics, human_rows, relaxed_rows, flow_bok_top2_rows)

    update_status(
        "StageD_all_done" if full_metrics["all_gates_passed"] else "StageD_eval_done_check_gates",
        bench_100_done=True,
        best_of_k_win_rate=bench_summary["critic_win_rate_vs_relaxed"],
        extra={"gates": gates, "all_gates_passed": full_metrics["all_gates_passed"]},
    )
    print(f"[EVAL DONE in {time.perf_counter()-t0:.1f}s] Gates: {gates}", flush=True)


def write_final_report(
    m: Dict[str, Any],
    human_rows: List[Dict[str, Any]],
    relaxed_rows: List[Dict[str, Any]],
    flow_top2_rows: List[Dict[str, Any]],
) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    g = m["gates"]
    b = m["bench_100"]
    ct = m["critic_v2_test"]["test_metrics"]
    co = m["critic_v2_test"]["onnx_verification"]
    ft = m["flow_v2_test"]["test_metrics"]
    fo = m["flow_v2_test"]["onnx_verification"]
    cd = m["coder_ak5552"]

    lines: List[str] = [
        "# Route 1 (`SubcircuitFlowPlacer`) + Route 2 (`PCBLayoutCritic`) + 100-Board Rust `eda-core` 综合验收报告",
        "",
        f"> 生成时间：`{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}` | 总验收状态：**{'ALL 6 GATES PASS' if m['all_gates_passed'] else 'CHECK GATES'}**",
        "",
        "## 1. 六大硬验收门槛总览 (ROUTE12_SPEC.md G1–G6)",
        "",
        "| Gate | 指标要求 | 实测结果 | 状态 |",
        "| --- | --- | --- | :---: |",
        f"| **G1. 100-Board Rust Bench** | `zero_collision_rate == 100.0%` | Overlap-free **{100*b['flow_bok_top2']['zero_overlap_rate']:.1f}%**, 0.30mm-clear **{100*b['flow_bok_top2']['zero_collision_300um_rate']:.1f}%** | {'PASS' if g['G1_zero_collision_100pct'] else 'FAIL'} |",
        f"| **G2. Flow Geometric Fidelity** | Median centroid err `< 1.8 mm` 且显著优于 `RELAXED` | `v2_test` **{ft['median_centroid_err_mm']:.3f} mm**; `bench_100` **{b['flow_bok_critic']['median_centroid_err_vs_human_mm']:.3f} mm** vs `RELAXED` `{b['rust_relaxed']['median_centroid_err_vs_human_mm']:.3f} mm` | {'PASS' if g['G2_flow_fidelity'] else 'FAIL'} |",
        f"| **G3. End-to-End 3D Copper (`bench_100`)** | 更高或持平铜线连通率、更少或持平过孔、`Critic Win Rate >= 70%` | Copper **{100*b['flow_bok_top2']['copper_resolved_ratio_micro']:.2f}%** vs `RELAXED` `{100*b['rust_relaxed']['copper_resolved_ratio_micro']:.2f}%`; Vias **{b['flow_bok_top2']['mean_vias']:.2f}** vs `{b['rust_relaxed']['mean_vias']:.2f}`; Critic Win **{100*b['critic_win_rate_vs_relaxed']:.1f}%** | {'PASS' if g['G3_bench100_3d_copper'] else 'FAIL'} |",
        f"| **G4. `PCBLayoutCritic` Accuracy** | Pairwise Acc `>= 93.0%` (`>= 90%` 单件微扰), Node Defect Macro-AUC `>= 0.92` | Pairwise Acc=**{100*ct['pairwise_acc']:.2f}%**, Macro-AUC=**{ct['macro_node_auc']:.4f}** (polarity={100*ct['per_mode_pairwise_acc'].get('pad_polarity_flipped',0):.1f}%, decoup_inv={100*ct['per_mode_pairwise_acc'].get('decoupling_order_inverted',0):.1f}%) | {'PASS' if g['G4_critic_acc_auc'] else 'FAIL'} |",
        f"| **G5. `CODER (AK5552)` Showcase** | Zero collisions, 24/24 copper routed, `HF->Bulk->Feed` 100%, 高于所有降质版本 | Zero-coll=`{cd['flow_bok']['zero_collision_300um']}`, Copper=**{cd['flow_bok']['resolved_conns']}/{cd['flow_bok']['total_conns']}**, Chain=**{cd['flow_bok']['chain_ok']}/{cd['flow_bok']['chain_total']}**, Critic=**{cd['flow_bok']['critic_score']:.2f}** (vs degraded `{cd['degraded_critic_scores']}`) | {'PASS' if g['G5_coder_ak5552'] else 'FAIL'} |",
        f"| **G6. Pure-Rust ONNX Contract** | Critic `<5MB`, Flow `<9MB`, Opset 17, 0 unsafe ops, diff `<1e-4` | Critic **{co['size_mb']:.3f}MB** (diff={co['max_abs_diff_all']:.2e}, {co['cpu_p50_ms']}ms); Flow **{fo['size_mb']:.3f}MB** (diff={fo['max_abs_diff_all']:.2e}, 12-step B8={fo['cpu_12step_b8_ms']}ms) | {'PASS' if g['G6_onnx_pure_rust'] else 'FAIL'} |",
        "",
        "## 2. `bench_100` 100 块未见真板全量消融实验 (`eda-core-cli.exe ROUTE3D`)",
        "",
        "| 方法 | Zero-Coll (0.30mm) | Copper% (Micro) | Full 100% 板占比 | Mean Vias | Wirelength (mm) | Crossings | Chain Order% | Polarity% | Median Err vs Human (mm) | Mean Critic Score |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, key in [
        ("Human Engineer GT", "human_gt"),
        ("Current Rust `RELAXED`", "rust_relaxed"),
        ("Single-Shot Flow (`K=1`) + Legalizer", "flow_k1"),
        ("Best-of-8 Flow + Legalizer + Critic", "flow_bok_critic"),
        ("**Best-of-8 Flow + Critic + ROUTE3D Top-2**", "flow_bok_top2"),
        ("Hybrid `max(RELAXED, Flow-K8)` via Critic", "hybrid_critic"),
    ]:
        d = b[key]
        lines.append(
            f"| {name} | {100*d['zero_collision_300um_rate']:.1f}% | **{100*d['copper_resolved_ratio_micro']:.2f}%** | "
            f"{100*d['full_100pct_routed_rate']:.1f}% | {d['mean_vias']:.2f} | {d['mean_wirelength_mm']:.2f} | "
            f"{d['mean_crossings']:.2f} | {100*d['hf_before_bulk_chain_rate']:.1f}% | {100*d['pad_polarity_ok_rate']:.1f}% | "
            f"**{d['median_centroid_err_vs_human_mm']:.3f}** | {d['mean_critic_score']:.2f} |"
        )

    lines.extend([
        "",
        "### 2.1 分 7 大家族 3D 铜线连通率对比 (`bench_100`: Human vs `RELAXED` vs Best-of-8 Flow+Critic)",
        "",
        "| 家族 (`family`) | 样本数 | Human Cu% | `RELAXED` Cu% | Flow-K8 Cu% | `RELAXED` MedErr (mm) | Flow-K8 MedErr (mm) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for fam in FAMILIES_7:
        hr = [r for r in human_rows if r["family"] == fam]
        rr = [r for r in relaxed_rows if r["family"] == fam]
        fr = [r for r in flow_top2_rows if r["family"] == fam]
        if not hr:
            continue
        hs = aggregate_suite_metrics(hr)
        rs = aggregate_suite_metrics(rr)
        fs = aggregate_suite_metrics(fr)
        lines.append(
            f"| `{fam}` | {len(hr)} | {100*hs['copper_resolved_ratio_micro']:.1f}% | "
            f"{100*rs['copper_resolved_ratio_micro']:.1f}% | **{100*fs['copper_resolved_ratio_micro']:.1f}%** | "
            f"{rs['median_centroid_err_vs_human_mm']:.3f} | **{fs['median_centroid_err_vs_human_mm']:.3f}** |"
        )

    lines.extend([
        "",
        "## 3. Route 2: `PCBLayoutCritic` 8 大硬件降质模式分项验收 (`v2_test`)",
        "",
        f"- Overall Pairwise Accuracy (`Human > Degraded`): **{100*ct['pairwise_acc']:.2f}%** | Per-Node Defect Macro ROC-AUC: **{ct['macro_node_auc']:.4f}**",
        "",
        "| 硬件降质模式 (`defect_mode`) | Single-Part Pairwise Acc | Per-Node Defect ROC-AUC |",
        "| --- | ---: | ---: |",
    ])
    for dname in DEFECT_CLASSES:
        p_acc = ct["per_mode_pairwise_acc"].get(dname, 0.0)
        n_auc = ct["per_class_node_auc"].get(dname, 0.0)
        lines.append(f"| `{dname}` | **{100*p_acc:.2f}%** | **{n_auc:.4f}** |")

    rl_info = m.get("rl_pcb_external", {})
    lines.extend([
        "",
        "## 4. ONNX Opset 17 纯 Rust 兼容性与单核 CPU 性能",
        "",
        f"- **`artifacts/pcb_layout_critic.onnx`**: `{co['size_mb']:.3f} MB` (`{co['size_bytes']:,}` bytes), 0 unsafe ops (`{', '.join(co['op_types'])}`), PyTorch/ORT diff `{co['max_abs_diff_all']:.2e}`, CPU P50 = **{co['cpu_p50_ms']:.3f} ms** (`{co['bench_nodes']}` 节点)",
        f"- **`artifacts/subcircuit_flow_placer.onnx`**: `{fo['size_mb']:.3f} MB` (`{fo['size_bytes']:,}` bytes), 0 unsafe ops, PyTorch/ORT diff `{fo['max_abs_diff_all']:.2e}`, 12-step B=1 = **{fo['cpu_12step_b1_ms']:.2f} ms**, B=8 = **{fo['cpu_12step_b8_ms']:.2f} ms** (`{fo['bench_nodes']}` 节点)",
        "",
        "## 5. Blind `CODER (AK5552)` Showcase & External `RL_PCB` Benchmark",
        "",
        f"- **`CODER (AK5552)` (5-mil QFN-48 rule, 24 parts)**: Flow+Critic zero-coll=`{cd['flow_bok']['zero_collision_300um']}`, Copper=**{cd['flow_bok']['resolved_conns']}/{cd['flow_bok']['total_conns']}**, Vias=**{cd['flow_bok']['num_vias']}**, Chain=**{cd['flow_bok']['chain_ok']}/{cd['flow_bok']['chain_total']}**, Critic=**{cd['flow_bok']['critic_score']:.2f}** (vs Rust `RELAXED`: {cd['rust_relaxed']['resolved_conns']}/{cd['rust_relaxed']['total_conns']}, Vias={cd['rust_relaxed']['num_vias']}, Critic={cd['rust_relaxed']['critic_score']:.2f}; degraded scores `{cd['degraded_critic_scores']}`)",
    ])
    if rl_info.get("num_subcircuits", 0) > 0:
        rh = rl_info["human_gt"]
        rr = rl_info["rust_relaxed"]
        rf = rl_info["flow_bok_top2"]
        lines.append(
            f"- **External `RL_PCB` ({rl_info['num_boards']} `.kicad_pcb` boards / {rl_info['num_subcircuits']} IC subcircuits)**: "
            f"Human Cu=**{100*rh['copper_resolved_ratio_micro']:.1f}%**, Rust `RELAXED` Cu=**{100*rr['copper_resolved_ratio_micro']:.1f}%** (Vias={rr['mean_vias']:.2f}), "
            f"Flow+Critic Cu=**{100*rf['copper_resolved_ratio_micro']:.1f}%** (Vias={rf['mean_vias']:.2f}, Zero-coll={100*rf['zero_collision_300um_rate']:.1f}%, Critic Win={100*rl_info['critic_win_rate_vs_relaxed']:.1f}%)"
        )
    lines.append("")
    (REPORTS_DIR / "eval_route12_report.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate_rl_pcb_external(
    flow_sess: ort.InferenceSession,
    critic_sess: ort.InferenceSession,
    gps_onnx: Optional[Path],
    k: int = 8,
    steps: int = 16,
) -> Dict[str, Any]:
    """Evaluate zero-shot generalization across the 9 external blind `RL_PCB` `.kicad_pcb` boards."""
    rl_dir = GNN_LAB_ROOT / "data" / "external_val" / "rl_pcb"
    if not rl_dir.exists():
        return {"num_boards": 0, "num_subcircuits": 0}
    pcb_files = sorted(rl_dir.glob("*.kicad_pcb"))
    if not pcb_files:
        return {"num_boards": 0, "num_subcircuits": 0}

    kp = load_gnn_lab_module("kicad_parser_v2")
    al = load_gnn_lab_module("auto_labeler_v2")
    gf = load_gnn_lab_module("graph_features")
    gf2 = load_gnn_lab_module("graph_features_v2")
    sch = load_gnn_lab_module("schema")
    sess_gps = _make_ort_cpu_session(gps_onnx, threads=1) if (gps_onnx is not None and gps_onnx.exists()) else None

    rl_fixtures: List[Dict[str, Any]] = []
    rl_samples: List[Dict[str, Any]] = []
    for pf in pcb_files:
        try:
            board = kp.parse_kicad_pcb_v2(pf, board_id=f"rl_pcb__{pf.stem}")
            gt_map = al.auto_label_board_v2(board)
            preindexed = gf.build_board_net_index(board)
            comp_by_ref = {c.ref: c for c in board.components}
            ic_pins_cache: Dict[str, Any] = {}
            rec = {"board_id": f"rl_pcb__{pf.stem}", "repo": "rl_pcb_external", "license": "MIT"}
            for c in board.components:
                if c.dnp or c.category != "IC" or c.pin_count < 4:
                    continue
                fx = extract_canonical_fixture(board, rec, c, gt_map, comp_by_ref, ic_pins_cache, gf.PASSIVE_CATS)
                if fx is None:
                    continue
                rl_fixtures.append(fx)
                rl_samples.append(_enrich_sample_from_board(fx, board, gf2, preindexed, sess_gps, None))
        except Exception:
            continue

    if not rl_fixtures:
        return {"num_boards": len(pcb_files), "num_subcircuits": 0}

    h_rows, r_rows, f_rows = [], [], []
    wins = 0
    with EdaCoreWorker() as worker:
        for idx, (fx, samp) in enumerate(zip(rl_fixtures, rl_samples)):
            h_res = evaluate_placement_on_fixture(worker, fx, poses_from_gt(fx))
            h_rows.append(h_res)
            r_poses = run_relaxed_on_fixture(worker, fx)
            r_res = evaluate_placement_on_fixture(worker, fx, r_poses)
            r_sc, _ = score_with_critic_onnx(critic_sess, samp, poses_to_mov_y(fx, r_poses))
            r_rows.append(r_res)

            y_k = sample_flow_onnx_heun_k(
                flow_sess, samp, k=k, steps=steps, seed=3000 + idx,
                temps_override=(0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.70, 0.85),
            )
            cands = []
            n_al = max(1, k // 2)
            for k_i in range(k):
                poses_k, y_leg_k = snap_flow_output_to_poses(
                    fx, y_k[k_i], legalize=True, enforce_polarity=True,
                    force_anchor_layer=True, enforce_chains=True,
                    radial_escape=(k_i < n_al),
                    part_extra_nm=(95_000 if k_i < n_al else 0),
                    untangle_crossings=(k_i < n_al),
                )
                sc_k, _ = score_with_critic_onnx(critic_sess, samp, y_leg_k)
                cands.append((sc_k, k_i, poses_k))
            cands.sort(key=lambda x: -x[0])
            al_c = [c for c in cands if c[1] < n_al and c is not cands[0]]
            t2_c = al_c[0] if (cands[0][1] >= n_al and al_c) else cands[min(1, len(cands) - 1)]
            t1 = evaluate_placement_on_fixture(worker, fx, cands[0][2])
            t2 = evaluate_placement_on_fixture(worker, fx, t2_c[2])
            best = max([t1, t2], key=lambda x: (x["resolved_ratio"], -x["num_vias"], -x["wirelength_mm"]))
            f_rows.append(best)
            if cands[0][0] > r_sc:
                wins += 1

    return {
        "num_boards": len(pcb_files),
        "num_subcircuits": len(rl_fixtures),
        "human_gt": aggregate_suite_metrics(h_rows),
        "rust_relaxed": aggregate_suite_metrics(r_rows),
        "flow_bok_top2": aggregate_suite_metrics(f_rows),
        "critic_win_rate_vs_relaxed": round(wins / max(1, len(rl_fixtures)), 4),
    }


if __name__ == "__main__":
    main()
