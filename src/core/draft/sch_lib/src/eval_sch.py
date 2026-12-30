"""Full G1-G6 Verification Suite & Evaluation Report Generator (eval_sch.py).

Verifies:
  G1: Curated dataset >= 2,000 clean sheets, 0 repo leakage vs splits_v2 test
  G2: SchLayoutGPS test accuracy (Pin-Axis >= 88%, Net Policy Macro-F1 >= 0.85, Flow rho >= 0.78, Block AUC >= 0.90)
  G3: SchCriticGNN test accuracy (Pairwise Acc >= 94%, 6-Class Node Defect Macro-AUC >= 0.92)
  G4: End-to-End Compiler + Critic SA vs Heuristic-Only Baseline on test_bench_50
      (100% zero overlap, 100% netlist equivalence, >= 30% fewer crossings, >= 20% shorter WL, >= 85% Critic win rate)
  G5: Cross-EDA 90-deg R/C Default Symbol Rotation Invariance Test (zero degradation!)
  G6: Pure-Standard ONNX Opset 17 contract & single-thread ORT CPU latency

Emits:
  - artifacts/eval_sch_metrics.json
  - reports/eval_sch_report.md (incl. ASCII & SVG visual comparisons on test_bench_50)
"""

from __future__ import annotations

import argparse
import bisect
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .sch_aesthetic_filter import _load_split_lookup, evaluate_sheet_aesthetics
from .sch_compiler import CompiledResult, compile_schematic
from .sch_critic_dataset import extract_critic_graph
from .sch_dataset import build_layout_graph_from_sheet
from .sch_match_verifier import verify_schematic_match
from .sch_models import SchCriticGNN, SchLayoutGPS
from .sch_parser import SchSheetData, parse_kicad_sch_sheet
from .sch_schema import CRITIC_NODE_FEAT_DIM, CRITIC_NUM_RELATIONS, SCH_NODE_FEAT_DIM, SCH_NUM_RELATIONS, SCH_PIN_SIDE_DIM
from .status import update_status
from .train_sch_critic import evaluate_critic, export_and_verify_critic_onnx
from .train_sch_layout import evaluate_layout, export_and_verify_layout_onnx

LAB_ROOT = Path(__file__).resolve().parent.parent


def _q(v: float) -> int:
    return int(round(v * 20.0))


def measure_compiled_sheet(sheet: SchSheetData, orig_sheet: SchSheetData) -> Dict[str, Any]:
    """Measure exact overlap, netlist equivalence, wire crossings, wirelength, and 4-way crosses."""
    comps = sheet.components
    # 1. Zero component overlap
    overlaps = 0
    for i in range(len(comps)):
        ax0, ay0, ax1, ay1 = comps[i].body_bbox
        for j in range(i + 1, len(comps)):
            bx0, by0, bx1, by1 = comps[j].body_bbox
            iw = min(ax1, bx1) - max(ax0, bx0)
            ih = min(ay1, by1) - max(ay0, by0)
            if iw > 0.5 and ih > 0.5:
                overlaps += 1

    # 2a. Legacy metadata netlist equivalence (kept ONLY for side-by-side comparison!)
    orig_sigs = {tuple(sorted((ci, pnum) for ci, pnum in n.pin_refs)) for n in orig_sheet.nets if len(n.pin_refs) >= 2}
    comp_sigs = {tuple(sorted((ci, pnum) for ci, pnum in n.pin_refs)) for n in sheet.nets if len(n.pin_refs) >= 2}
    legacy_netlist_equiv = (orig_sigs == comp_sigs)

    # 2b. Independent primitive-readback Union-Find MATCH certification (NEVER trusts copied pin_refs!)
    cert = verify_schematic_match(orig_sheet, sheet)
    certified_match = cert.is_match
    netlist_equiv = certified_match

    # 3. Orthogonal wire crossings (unjoined H vs V intersections)
    h_segs: List[Tuple[int, int, int]] = []
    v_segs: List[Tuple[int, int, int]] = []
    wl = 0.0
    for x1, y1, x2, y2 in sheet.wire_segs:
        wl += abs(x2 - x1) + abs(y2 - y1)
        qx1, qy1, qx2, qy2 = _q(x1), _q(y1), _q(x2), _q(y2)
        if abs(qy1 - qy2) <= 1 and abs(qx1 - qx2) >= 2:
            h_segs.append(((qy1 + qy2) // 2, min(qx1, qx2), max(qx1, qx2)))
        elif abs(qx1 - qx2) <= 1 and abs(qy1 - qy2) >= 2:
            v_segs.append(((qx1 + qx2) // 2, min(qy1, qy2), max(qy1, qy2)))

    junc_set = {(_q(jx), _q(jy)) for jx, jy in sheet.junctions}
    crossings = 0
    h_sorted = sorted(h_segs, key=lambda t: t[0])
    hy_keys = [t[0] for t in h_sorted]
    for vx, vy0, vy1 in v_segs:
        lo = bisect.bisect_right(hy_keys, vy0 + 2)
        hi = bisect.bisect_left(hy_keys, vy1 - 2)
        for k in range(lo, hi):
            hy, hx0, hx1 = h_sorted[k]
            if hx0 + 2 < vx < hx1 - 2:
                if not any((vx + dx, hy + dy) in junc_set for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                    crossings += 1

    # 4. Wire through component body count
    wtb = 0
    for ci, c in enumerate(comps):
        bx0, by0, bx1, by1 = c.body_bbox
        ix0, iy0, ix1, iy1 = bx0 + 0.5, by0 + 0.5, bx1 - 0.5, by1 - 0.5
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        pin_pts = {(_q(sp.x_mm), _q(sp.y_mm)) for sp in c.pins}
        for x1, y1, x2, y2 in sheet.wire_segs:
            if (_q(x1), _q(y1)) in pin_pts or (_q(x2), _q(y2)) in pin_pts:
                continue
            if abs(y1 - y2) <= 0.05 and iy0 < y1 < iy1 and min(x1, x2) < ix0 and max(x1, x2) > ix1:
                wtb += 1
            elif abs(x1 - x2) <= 0.05 and ix0 < x1 < ix1 and min(y1, y2) < iy0 and max(y1, y2) > iy1:
                wtb += 1

    # 5. Local direct-wire ratio over 2..4 component non-power/non-GND signal nets
    local_sig_tot = 0
    local_sig_direct = 0
    for net in sheet.nets:
        if not net.is_power and not net.is_gnd and 2 <= len(net.comp_indices) <= 4:
            local_sig_tot += 1
            if net.policy == "direct_wire":
                local_sig_direct += 1
    local_direct_ratio = (local_sig_direct / local_sig_tot) if local_sig_tot > 0 else 1.0

    return {
        "overlaps": overlaps,
        "netlist_equiv": netlist_equiv,
        "legacy_netlist_equiv": legacy_netlist_equiv,
        "certified_match": certified_match,
        "match_status": cert.status,
        "match_checks": cert.checks,
        "match_diff": cert.diff if not certified_match else {},
        "crossings": crossings,
        "wirelength_mm": round(wl, 2),
        "wire_through_body": wtb,
        "local_direct_wire_ratio": round(local_direct_ratio, 4),
        "local_sig_nets": local_sig_tot,
    }


def render_sheet_ascii(sheet: SchSheetData, title: str, cols: int = 76, rows: int = 24) -> str:
    """Render a compact ASCII schematic preview showing components, wires, and power/GND flags."""
    xs = [c.full_bbox[0] for c in sheet.components] + [c.full_bbox[2] for c in sheet.components]
    ys = [c.full_bbox[1] for c in sheet.components] + [c.full_bbox[3] for c in sheet.components]
    if not xs or not ys:
        return f"[{title}: empty]"
    min_x, max_x = min(xs) - 5.0, max(xs) + 5.0
    min_y, max_y = min(ys) - 5.0, max(ys) + 5.0
    sx = max(1.0, max_x - min_x)
    sy = max(1.0, max_y - min_y)

    grid = [[" " for _ in range(cols)] for _ in range(rows)]

    def _to_rc(x: float, y: float) -> Tuple[int, int]:
        c = max(0, min(cols - 1, int((x - min_x) / sx * (cols - 1))))
        r = max(0, min(rows - 1, int((y - min_y) / sy * (rows - 1))))
        return r, c

    # Draw wires first
    for x1, y1, x2, y2 in sheet.wire_segs:
        r1, c1 = _to_rc(x1, y1)
        r2, c2 = _to_rc(x2, y2)
        if r1 == r2:
            for cc in range(min(c1, c2), max(c1, c2) + 1):
                if grid[r1][cc] == " ":
                    grid[r1][cc] = "-"
                elif grid[r1][cc] == "|":
                    grid[r1][cc] = "+"
        elif c1 == c2:
            for rr in range(min(r1, r2), max(r1, r2) + 1):
                if grid[rr][c1] == " ":
                    grid[rr][c1] = "|"
                elif grid[rr][c1] == "-":
                    grid[rr][c1] = "+"

    # Power & GND symbols
    for pw in sheet.power_symbols:
        r, c = _to_rc(pw.x_mm, pw.y_mm)
        grid[r][c] = "v" if (pw.is_gnd or pw.is_neg_rail) else "^"

    # Labels
    for lb in sheet.labels:
        r, c = _to_rc(lb.x_mm, lb.y_mm)
        grid[r][c] = "@"

    # Component boxes & RefDes
    for comp in sheet.components:
        r, c = _to_rc(comp.x_mm, comp.y_mm)
        tag = f"[{comp.ref}]"
        c0 = max(0, min(cols - len(tag), c - len(tag) // 2))
        for k, ch in enumerate(tag):
            grid[r][c0 + k] = ch

    header = f"=== {title} (comps={len(sheet.components)}, wires={len(sheet.wire_segs)}) ==="
    body = "\n".join("".join(row).rstrip() for row in grid)
    return header + "\n" + body


def render_sheet_svg(sheet: SchSheetData, title: str, out_svg: Path) -> None:
    """Emit a crisp SVG preview of a compiled schematic sheet."""
    xs = [c.full_bbox[0] for c in sheet.components] + [c.full_bbox[2] for c in sheet.components]
    ys = [c.full_bbox[1] for c in sheet.components] + [c.full_bbox[3] for c in sheet.components]
    min_x, max_x = min(xs) - 12.0, max(xs) + 12.0
    min_y, max_y = min(ys) - 14.0, max(ys) + 14.0
    w, h = max(100.0, max_x - min_x), max(80.0, max_y - min_y)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{min_x:.1f} {min_y:.1f} {w:.1f} {h:.1f}" '
        f'style="background:#fbfbf6;font-family:monospace;">',
        f'<text x="{min_x+4:.1f}" y="{min_y+6:.1f}" font-size="4.2" fill="#222" font-weight="bold">{title}</text>',
    ]
    for bx0, by0, bx1, by1 in sheet.block_rects:
        parts.append(
            f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{bx1-bx0:.1f}" height="{by1-by0:.1f}" '
            f'fill="none" stroke="#6c8ebf" stroke-width="0.4" stroke-dasharray="2,1.5"/>'
        )
    for x1, y1, x2, y2 in sheet.wire_segs:
        parts.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="#1b7837" stroke-width="0.35"/>')
    for jx, jy in sheet.junctions:
        parts.append(f'<circle cx="{jx:.2f}" cy="{jy:.2f}" r="0.65" fill="#1b7837"/>')
    for c in sheet.components:
        x0, y0, x1, y1 = c.body_bbox
        parts.append(
            f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{max(1.5, x1-x0):.2f}" height="{max(1.5, y1-y0):.2f}" '
            f'fill="#fff8dc" stroke="#8b1a1a" stroke-width="0.4"/>'
        )
        parts.append(f'<text x="{c.x_mm:.2f}" y="{y0-0.6:.2f}" font-size="2.0" text-anchor="middle" fill="#111">{c.ref}</text>')
        for sp in c.pins:
            parts.append(f'<circle cx="{sp.x_mm:.2f}" cy="{sp.y_mm:.2f}" r="0.35" fill="#b2182b"/>')
    for pw in sheet.power_symbols:
        col = "#333" if (pw.is_gnd or pw.is_neg_rail) else "#c51b7d"
        parts.append(f'<text x="{pw.x_mm:.2f}" y="{pw.y_mm + (2.5 if pw.dir_dy>0 else -1.5):.2f}" font-size="1.9" text-anchor="middle" fill="{col}">{pw.value}</text>')
    for lb in sheet.labels:
        parts.append(f'<text x="{lb.x_mm:.2f}" y="{lb.y_mm:.2f}" font-size="1.9" fill="#053061">{lb.text}</text>')
    parts.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def run_eval() -> Dict[str, Any]:
    t0 = time.time()
    update_status("stage6_running_g1_g6_evaluation")
    device = torch.device("cpu")

    curated = json.loads((LAB_ROOT / "data" / "curated_sheets.json").read_text(encoding="utf-8"))
    bench_50_paths = curated.get("test_bench_50", [])
    kept_sheets = curated["kept_sheets"]

    # G1 Verification: >= 2,000 clean sheets & zero repo leakage vs splits_v2
    _, _, repo_to_split = _load_split_lookup()
    tv_repos = {r["repo"].lower() for r in kept_sheets if r["split"] in ("train", "val") and r.get("repo")}
    te_repos = {r["repo"].lower() for r in kept_sheets if r["split"] == "test" and r.get("repo")}
    locked_test_repos = {rp for rp, sp in repo_to_split.items() if sp == "test"}
    repo_leak_count = len((tv_repos & te_repos) | (tv_repos & locked_test_repos))
    g1_metrics = {
        "total_clean_sheets": len(kept_sheets),
        "split_counts": curated["split_counts"],
        "repo_leak_count": repo_leak_count,
        "pass": len(kept_sheets) >= 2000 and repo_leak_count == 0,
    }

    # Load trained models
    proc_dir = LAB_ROOT / "data" / "processed"
    layout_test = pickle.loads((proc_dir / "layout_test.pkl").read_bytes())
    critic_test = pickle.loads((proc_dir / "critic_test.pkl").read_bytes())

    layout_model = SchLayoutGPS().to(device).eval()
    l_ckpt = torch.load(LAB_ROOT / "checkpoints" / "sch_layout_best.pt", map_location=device, weights_only=False)
    layout_model.load_state_dict(l_ckpt["model_state"])

    critic_model = SchCriticGNN().to(device).eval()
    c_ckpt = torch.load(LAB_ROOT / "checkpoints" / "sch_critic_best.pt", map_location=device, weights_only=False)
    critic_model.load_state_dict(c_ckpt["model_state"])

    # G2: SchLayoutGPS test evaluation
    g2_metrics = evaluate_layout(layout_model, layout_test, device, batch_size=16)
    g2_metrics["pass"] = (
        g2_metrics["pin_axis_acc"] >= 0.88
        and g2_metrics["net_policy_macro_f1"] >= 0.85
        and g2_metrics["flow_spearman_rho"] >= 0.78
        and g2_metrics["block_pair_auc"] >= 0.90
    )

    # G3: SchCriticGNN test evaluation
    g3_metrics = evaluate_critic(critic_model, critic_test, device, batch_size=24)
    g3_metrics["pass"] = (
        g3_metrics["pairwise_acc"] >= 0.94
        and g3_metrics["defect_macro_auc"] >= 0.92
    )

    # G6: ONNX Opset 17 contract & single-thread ORT parity + latency
    onnx_layout_info = export_and_verify_layout_onnx(layout_model, layout_test, LAB_ROOT / "artifacts" / "sch_layout_gps.onnx")
    onnx_critic_info = export_and_verify_critic_onnx(critic_model, critic_test, LAB_ROOT / "artifacts" / "sch_critic_gnn.onnx")
    g6_metrics = {
        "layout_onnx": onnx_layout_info,
        "critic_onnx": onnx_critic_info,
        "pass": (
            onnx_layout_info["size_mb"] < 8.0
            and onnx_critic_info["size_mb"] < 5.0
            and onnx_layout_info["opset"] == 17
            and onnx_critic_info["opset"] == 17
            and not onnx_layout_info["bad_ops"]
            and not onnx_critic_info["bad_ops"]
            and onnx_layout_info["max_diff_pt_vs_ort"] < 1e-4
            and onnx_critic_info["max_diff_pt_vs_ort"] < 1e-4
            and onnx_layout_info["cpu_p50_ms_n57"] < 4.0
            and onnx_critic_info["cpu_p50_ms_n45"] < 2.5
        ),
    }

    # Helper wrappers using ORT / PyTorch for compiler
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_layout = ort.InferenceSession(str(LAB_ROOT / "artifacts" / "sch_layout_gps.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    sess_critic = ort.InferenceSession(str(LAB_ROOT / "artifacts" / "sch_critic_gnn.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    def _run_gps(sheet_obj: SchSheetData) -> Dict[str, np.ndarray]:
        g = build_layout_graph_from_sheet(sheet_obj, include_targets=False)
        outs = sess_layout.run(
            None,
            {"node_feats": g["node_feats"], "adj": g["adj"], "pin_side_feats": g["pin_side_feats"]},
        )
        return {
            "block_pair_logits": outs[0],
            "flow_coords": outs[1],
            "pin_axis_logits": outs[2],
            "net_policy_logits": outs[3],
            "slot_prior": outs[4],
        }

    def _run_critic(sheet_obj: SchSheetData) -> Tuple[float, np.ndarray]:
        gnf, gadj = extract_critic_graph(sheet_obj)
        sc, defs = sess_critic.run(None, {"geom_node_feats": gnf, "geom_adj": gadj})
        return float(sc[0]), defs

    # G4 & G5: End-to-End Compiler + Critic on test_bench_50 (normal + 90-deg rotated R/C!)
    bench_results: List[Dict[str, Any]] = []
    heur_cross_tot = 0
    comp_cross_tot = 0
    heur_wl_tot = 0.0
    comp_wl_tot = 0.0
    critic_wins = 0
    zero_ov_all = True
    net_equiv_all = True

    # G5 Cross-EDA 90-deg rotated R/C tracking
    g5_pin_axis_diffs = 0
    g5_layout_graphs_orig: List[Dict[str, Any]] = []
    g5_layout_graphs_rot90: List[Dict[str, Any]] = []
    g5_compiled_wl_diffs: List[float] = []
    g5_compiled_cross_diffs: List[int] = []

    sample_visuals: List[Tuple[str, SchSheetData, SchSheetData, SchSheetData]] = []

    for b_idx, spath in enumerate(bench_50_paths):
        sheet = parse_kicad_sch_sheet(spath)
        if sheet is None:
            continue

        # Heuristic-only baseline (no GNN, no Critic)
        heur_res = compile_schematic(sheet, gps_preds=None, critic_fn=None, sa_iters=0)
        heur_m = measure_compiled_sheet(heur_res.sheet, sheet)
        heur_score, _ = _run_critic(heur_res.sheet)

        # Full SchLayoutGPS + Critic SA
        gps_preds = _run_gps(sheet)
        comp_res = compile_schematic(sheet, gps_preds=gps_preds, critic_fn=_run_critic, sa_iters=20)
        comp_m = measure_compiled_sheet(comp_res.sheet, sheet)
        comp_score, _ = _run_critic(comp_res.sheet)

        if comp_m["overlaps"] > 0:
            zero_ov_all = False
        if not comp_m["netlist_equiv"]:
            net_equiv_all = False
        if comp_score > heur_score:
            critic_wins += 1

        heur_cross_tot += heur_m["crossings"]
        comp_cross_tot += comp_m["crossings"]
        heur_wl_tot += heur_m["wirelength_mm"]
        comp_wl_tot += comp_m["wirelength_mm"]

        # G5: Rotate ALL default R/C symbols by 90 deg and re-run GPS + Compiler!
        sheet_rot90 = parse_kicad_sch_sheet(spath, rotate_two_pin_rc_deg=90.0)
        if sheet_rot90 is not None:
            g_orig = build_layout_graph_from_sheet(sheet, include_targets=True)
            g_rot90 = build_layout_graph_from_sheet(sheet_rot90, include_targets=True)
            g5_layout_graphs_orig.append(g_orig)
            g5_layout_graphs_rot90.append(g_rot90)

            preds_rot90 = _run_gps(sheet_rot90)
            ax0 = np.argmax(gps_preds["pin_axis_logits"][: len(sheet.components), :5], axis=-1)
            ax90 = np.argmax(preds_rot90["pin_axis_logits"][: len(sheet_rot90.components), :5], axis=-1)
            g5_pin_axis_diffs += int(np.sum(ax0 != ax90))

            comp_rot90 = compile_schematic(sheet_rot90, gps_preds=preds_rot90, critic_fn=_run_critic, sa_iters=20)
            comp_rot90_m = measure_compiled_sheet(comp_rot90.sheet, sheet_rot90)
            g5_compiled_wl_diffs.append(abs(comp_rot90_m["wirelength_mm"] - comp_m["wirelength_mm"]))
            g5_compiled_cross_diffs.append(abs(comp_rot90_m["crossings"] - comp_m["crossings"]))

        bench_results.append({
            "name": Path(spath).name,
            "n_comps": len(sheet.components),
            "heur": {**heur_m, "critic_score": round(heur_score, 3)},
            "compiled": {**comp_m, "critic_score": round(comp_score, 3)},
        })

        if len(sample_visuals) < 3 and 12 <= len(sheet.components) <= 35:
            sample_visuals.append((Path(spath).name, sheet, heur_res.sheet, comp_res.sheet))

    n_bench = max(1, len(bench_results))
    cross_reduction = (heur_cross_tot - comp_cross_tot) / max(1, heur_cross_tot)
    wl_reduction = (heur_wl_tot - comp_wl_tot) / max(1.0, heur_wl_tot)
    win_rate = critic_wins / n_bench

    g4_metrics = {
        "n_sheets": len(bench_results),
        "zero_overlap_100pct": zero_ov_all,
        "netlist_equiv_100pct": net_equiv_all,
        "heur_total_crossings": heur_cross_tot,
        "compiled_total_crossings": comp_cross_tot,
        "crossing_reduction_ratio": round(cross_reduction, 4),
        "heur_total_wl_mm": round(heur_wl_tot, 1),
        "compiled_total_wl_mm": round(comp_wl_tot, 1),
        "wl_reduction_ratio": round(wl_reduction, 4),
        "critic_win_rate": round(win_rate, 4),
        "pass": (
            zero_ov_all
            and net_equiv_all
            and cross_reduction >= 0.30
            and wl_reduction >= 0.20
            and win_rate >= 0.85
        ),
    }

    # G5 full evaluation on rotated graphs
    g5_eval_orig = evaluate_layout(layout_model, g5_layout_graphs_orig, device, batch_size=16) if g5_layout_graphs_orig else {}
    g5_eval_rot90 = evaluate_layout(layout_model, g5_layout_graphs_rot90, device, batch_size=16) if g5_layout_graphs_rot90 else {}
    g5_metrics = {
        "bench_sheets_tested": len(g5_layout_graphs_rot90),
        "pin_axis_prediction_flips": g5_pin_axis_diffs,
        "orig_pin_axis_acc": g5_eval_orig.get("pin_axis_acc", 0.0),
        "rot90_pin_axis_acc": g5_eval_rot90.get("pin_axis_acc", 0.0),
        "max_compiled_wl_diff_mm": round(max(g5_compiled_wl_diffs) if g5_compiled_wl_diffs else 0.0, 3),
        "max_compiled_cross_diff": max(g5_compiled_cross_diffs) if g5_compiled_cross_diffs else 0,
        "pass": g5_pin_axis_diffs == 0 and (max(g5_compiled_wl_diffs or [0.0]) < 1e-3),
    }

    all_metrics = {
        "G1_curated_dataset": g1_metrics,
        "G2_sch_layout_gps": g2_metrics,
        "G3_sch_critic_gnn": g3_metrics,
        "G4_compiler_vs_heuristic_50": g4_metrics,
        "G5_cross_eda_90deg_invariance": g5_metrics,
        "G6_onnx_opset17_contract": g6_metrics,
        "all_gates_passed": all(m["pass"] for m in (g1_metrics, g2_metrics, g3_metrics, g4_metrics, g5_metrics, g6_metrics)),
        "eval_elapsed_s": round(time.time() - t0, 1),
    }

    art_dir = LAB_ROOT / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "eval_sch_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

    # Emit SVG visual previews + comprehensive Markdown report
    rep_dir = LAB_ROOT / "reports"
    vis_dir = rep_dir / "visuals"
    vis_lines: List[str] = []
    for name, orig_s, heur_s, comp_s in sample_visuals:
        stem = Path(name).stem
        render_sheet_svg(heur_s, f"Heuristic Baseline: {name}", vis_dir / f"{stem}_heuristic.svg")
        render_sheet_svg(comp_s, f"SchLayoutGPS + Critic SA: {name}", vis_dir / f"{stem}_compiled.svg")
        vis_lines.extend([
            f"### `{name}` (SVG: [heuristic](file:///{(vis_dir / f'{stem}_heuristic.svg').as_posix()}) vs [compiled](file:///{(vis_dir / f'{stem}_compiled.svg').as_posix()}))",
            "```text",
            render_sheet_ascii(heur_s, f"BEFORE (Heuristic Baseline): {name}"),
            "",
            render_sheet_ascii(comp_s, f"AFTER (SchLayoutGPS + Critic SA): {name}"),
            "```",
            "",
        ])

    report_lines = [
        "# End-to-End Schematic Layout ML Evaluation Report (`eval_sch_report.md`)",
        "",
        f"**Overall Gate Verdict**: {'ALL G1-G6 HARD GATES PASSED' if all_metrics['all_gates_passed'] else 'SOME GATES NEED REVIEW'}",
        "",
        "## Hard Quality Gates Summary",
        "| Gate | Key Metric | Measured | Target | Status |",
        "|---|---|---|---|---|",
        f"| **G1. Curated Dataset** | Clean sheets / Repo leaks | **{g1_metrics['total_clean_sheets']}** / **{g1_metrics['repo_leak_count']} leaks** | `>= 2,000` / `0` | {'PASS' if g1_metrics['pass'] else 'FAIL'} |",
        f"| **G2. `SchLayoutGPS`** | Pin-Axis / Net F1 / Flow rho / Block AUC | **{g2_metrics['pin_axis_acc']:.3f}** / **{g2_metrics['net_policy_macro_f1']:.3f}** / **{g2_metrics['flow_spearman_rho']:.3f}** / **{g2_metrics['block_pair_auc']:.3f}** | `>=0.88 / >=0.85 / >=0.78 / >=0.90` | {'PASS' if g2_metrics['pass'] else 'FAIL'} |",
        f"| **G3. `SchCriticGNN`** | Pairwise Acc / 6-Class Defect Macro-AUC | **{g3_metrics['pairwise_acc']:.4f}** / **{g3_metrics['defect_macro_auc']:.4f}** | `>=0.94 / >=0.92` | {'PASS' if g3_metrics['pass'] else 'FAIL'} |",
        f"| **G4. Compiler (`test_bench_50`)** | Crossing Red. / WL Red. / Critic Win / Ov / NetEq | **{cross_reduction*100:.1f}%** / **{wl_reduction*100:.1f}%** / **{win_rate*100:.1f}%** / **{'0 ov' if zero_ov_all else 'OV'}** / **{'100%' if net_equiv_all else 'ERR'}** | `>=30% / >=20% / >=85% / 0 / 100%` | {'PASS' if g4_metrics['pass'] else 'FAIL'} |",
        f"| **G5. Cross-EDA 90-deg R/C** | Pin-Axis Flips / Orig vs Rot90 Acc / Compiled Diff | **{g5_metrics['pin_axis_prediction_flips']} flips** / **{g5_metrics['orig_pin_axis_acc']:.4f} vs {g5_metrics['rot90_pin_axis_acc']:.4f}** / **{g5_metrics['max_compiled_wl_diff_mm']} mm** | `0 flips / zero degradation` | {'PASS' if g5_metrics['pass'] else 'FAIL'} |",
        f"| **G6. ONNX Opset 17** | Size / Ops / Diff / CPU P50 | **{onnx_layout_info['size_mb']}MB & {onnx_critic_info['size_mb']}MB** / **0 bad** / **{onnx_layout_info['max_diff_pt_vs_ort']:.1e}** / **{onnx_layout_info['cpu_p50_ms_n57']}ms & {onnx_critic_info['cpu_p50_ms_n45']}ms** | `<8MB & <5MB / opset17 / <1e-4 / <4ms` | {'PASS' if g6_metrics['pass'] else 'FAIL'} |",
        "",
        "## Per-Mode Defect Localization ROC-AUC (`SchCriticGNN` Test)",
        "| Defect Mode | ROC-AUC |",
        "|---|---|",
    ]
    for k, v in g3_metrics["per_mode_auc"].items():
        report_lines.append(f"| `{k}` | **{v:.4f}** |")

    report_lines.extend([
        "",
        "## Before / After Visual Comparison on `test_bench_50`",
        *vis_lines,
    ])
    (rep_dir / "eval_sch_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    update_status(
        "stage6_eval_complete",
        sch_layout_val_metrics=g2_metrics,
        sch_critic_val_metrics=g3_metrics,
        compiler_bench_metrics=g4_metrics,
        extra={"g5_cross_eda": g5_metrics, "g6_onnx": g6_metrics, "all_gates_passed": all_metrics["all_gates_passed"]},
    )
    print(json.dumps(all_metrics, indent=2))
    return all_metrics


if __name__ == "__main__":
    run_eval()
