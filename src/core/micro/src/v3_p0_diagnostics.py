"""Stage 1 (Pure CPU): K=8 Full-Routing Diagnostic Decomposition (Legacy + Frozen Strict).

Evaluates the existing baseline Flow + Critic ONNX models across all 100 unseen `bench_100`
fixtures by routing ALL K=8 candidates (+ Human GT + Rust RELAXED) through real Rust
`eda-core-cli.exe ROUTE3D` in BOTH `legacy` and `strict` modes.

Disentangles:
  1. K=8 Generator Oracle Ceiling (all 8 routed) vs Human GT & Rust RELAXED
  2. Critic Top-1 and Critic Top-2 Selection Loss (Oracle - Critic)
  3. Critic Real-Routing Same-Board Pairwise Accuracy, 10-bin ECE, Best-in-Top-2 Recall, Regret
  4. P0 Grid-Exact Legalizer audit (ok / infeasible / budget_exceeded, zero off-grid, zero OOU)

Writes:
  - artifacts/v3/p0_k8_diagnostics.json
  - reports/v3_p0_diagnostics.md
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort

# Note: keep local pure-CPU enforcement inside main() so importing helper functions
# (e.g. snap_flow_output_checked) on Colab GPU does NOT mask CUDA devices.

LAB_ROOT = Path(__file__).resolve().parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from src.bench_rust_100 import (
    aggregate_suite_metrics,
    build_strict_eval_spec,
    evaluate_placement_on_fixture,
    paired_board_bootstrap_ci,
    poses_from_gt,
    run_relaxed_on_fixture,
)
from src.common import (
    ARTIFACTS_DIR,
    DATA_DIR,
    FAMILIES_7,
    REPORTS_DIR,
    mm_to_nm,
    nm_to_mm,
    resolve_v2_onnx_path,
    rotated_rect_half_extents,
)
from src.eval_flow_and_critic import (
    _make_ort_cpu_session,
    attach_gps_priors_to_bench_fixtures,
    poses_to_mov_y,
    sample_flow_onnx_heun_k,
    score_with_critic_onnx,
)
from src.layout_tensors import fixture_to_layout_sample
from src.rust_bridge import EdaCoreWorker, LegalizePart, legalize_placement_checked


def snap_flow_output_checked(
    fx: Dict[str, Any],
    y_mov: np.ndarray,
    legalize: bool = True,
    enforce_polarity: bool = True,
    force_anchor_layer: bool = False,
    enforce_chains: bool = True,
) -> Tuple[List[Dict[str, Any]], np.ndarray, Dict[str, Any]]:
    """Decode continuous Flow output [N_p, 5] -> grid-exact checked poses + projection stats."""
    n_p = len(fx["parts"])
    anchor_layer = fx["anchor_layer"]
    other_layer = 2 if anchor_layer == 1 else 1

    decoded_cxy: List[Tuple[float, float]] = []
    snapped_cs: List[Tuple[float, float]] = []
    raw_layers: List[int] = []

    for i, pm in enumerate(fx["parts"]):
        px_mm = nm_to_mm(pm["target_pin_x_nm"])
        py_mm = nm_to_mm(pm["target_pin_y_nm"])
        cx_mm = px_mm + float(y_mov[i, 0]) * 10.0
        cy_mm = py_mm + float(y_mov[i, 1]) * 10.0
        c_raw, s_raw = float(y_mov[i, 2]), float(y_mov[i, 3])
        if abs(c_raw) >= abs(s_raw):
            sc, ss = (1.0 if c_raw >= 0.0 else -1.0, 0.0)
        else:
            sc, ss = (0.0, 1.0 if s_raw >= 0.0 else -1.0)
        decoded_cxy.append((cx_mm, cy_mm))
        snapped_cs.append((sc, ss))
        lay = anchor_layer if force_anchor_layer else (anchor_layer if float(y_mov[i, 4]) >= 0.0 else other_layer)
        raw_layers.append(lay)

    if enforce_chains and fx.get("chains"):
        ref_to_idx = {pm["ref"]: idx for idx, pm in enumerate(fx["parts"])}
        for ch in fx["chains"]:
            idxs = [ref_to_idx[r] for r in ch if r in ref_to_idx]
            if len(idxs) < 2:
                continue
            pm0 = fx["parts"][idxs[0]]
            tx0 = nm_to_mm(pm0["target_pin_x_nm"])
            ty0 = nm_to_mm(pm0["target_pin_y_nm"])
            slots = [
                (decoded_cxy[idx][0], decoded_cxy[idx][1], snapped_cs[idx], raw_layers[idx])
                for idx in idxs
            ]
            slots_sorted = sorted(
                slots,
                key=lambda sl: (0 if sl[3] == anchor_layer else 1, math.hypot(sl[0] - tx0, sl[1] - ty0)),
            )
            for idx, sl in zip(idxs, slots_sorted):
                decoded_cxy[idx] = (sl[0], sl[1])
                snapped_cs[idx] = sl[2]
                raw_layers[idx] = sl[3]

    pre_cxy_nm: List[Tuple[int, int]] = []
    lparts: List[LegalizePart] = []
    for i, pm in enumerate(fx["parts"]):
        cx_mm, cy_mm = decoded_cxy[i]
        sc, ss = snapped_cs[i]
        deg = math.degrees(math.atan2(ss, sc))
        hx_mm, hy_mm = rotated_rect_half_extents(nm_to_mm(pm["body_len_nm"]), nm_to_mm(pm["body_wid_nm"]), deg)
        cx_nm, cy_nm = mm_to_nm(cx_mm), mm_to_nm(cy_mm)
        pre_cxy_nm.append((cx_nm, cy_nm))
        lparts.append(
            LegalizePart(
                id=pm["ref"],
                cx_nm=cx_nm,
                cy_nm=cy_nm,
                half_w_nm=max(100_000, mm_to_nm(hx_mm)),
                half_h_nm=max(100_000, mm_to_nm(hy_mm)),
                layer=raw_layers[i],
                target_x_nm=pm["target_pin_x_nm"],
                target_y_nm=pm["target_pin_y_nm"],
                outward_nx=pm["outward_nx"],
                outward_ny=pm["outward_ny"],
                priority=pm["priority"],
            )
        )

    leg_info = {"status": "ok", "collisions": 0, "out_of_usable": 0, "off_grid": 0, "proj_disp_mm": 0.0}
    if legalize:
        obs = [(o["layer"], o["bounds"]) for o in fx["fixed_obstacles"]]
        lres = legalize_placement_checked(
            lparts,
            anchor=fx["anchor_bounds_nm"],
            obstacles=obs,
            usable=fx["usable_nm"],
            anchor_layer=anchor_layer,
            gap_nm=300_000,
            grid_nm=50_800,
        )
        leg_info["status"] = lres.status
        leg_info["collisions"] = lres.collisions
        leg_info["out_of_usable"] = lres.out_of_usable
        leg_info["off_grid"] = lres.off_grid

    disps = [
        math.hypot(lp.cx_nm - px, lp.cy_nm - py) / 1e6
        for lp, (px, py) in zip(lparts, pre_cxy_nm)
    ]
    leg_info["proj_disp_mm"] = float(np.mean(disps)) if disps else 0.0

    poses: List[Dict[str, Any]] = []
    y_legal = np.zeros((n_p, 5), dtype=np.float32)
    for i, (pm, lp, (sc, ss)) in enumerate(zip(fx["parts"], lparts, snapped_cs)):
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

    return poses, y_legal, leg_info


def _phys_rank_key(r: Dict[str, Any], strict: bool) -> Tuple[Any, ...]:
    """Deterministic physical outcome rank key matching paper6 §4.3."""
    if strict:
        return (
            1 if r.get("strict_feasible_300um", False) else 0,
            1 if r.get("strict_feasible_0um", False) else 0,
            int(r["resolved_conns"]),
            -int(r["num_vias"]),
            -round(float(r["wirelength_mm"]), 3),
            -round(float(r.get("proj_disp_mm", 0.0)), 3),
        )
    return (
        1 if r["zero_collision_300um"] else 0,
        1 if r["zero_overlap"] else 0,
        int(r["resolved_conns"]),
        -int(r["num_vias"]),
        -round(float(r["wirelength_mm"]), 3),
    )


def _route_fixture_chunk(args_tuple: Tuple[int, List[Tuple[int, Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]]]) -> List[Dict[str, Any]]:
    """Worker process: runs real Rust RELAXED + ROUTE3D (both legacy & strict) on a chunk of fixtures."""
    _, items = args_tuple
    out: List[Dict[str, Any]] = []
    with EdaCoreWorker() as worker:
        assert worker.ping()
        for idx, fx, k_poses_list, k_meta_list in items:
            spec = build_strict_eval_spec(fx)
            h_poses = poses_from_gt(fx)
            r_poses = run_relaxed_on_fixture(worker, fx)

            entry: Dict[str, Any] = {"idx": idx, "fixture_id": fx["fixture_id"], "family": fx["family"]}
            for mode in ("legacy", "strict"):
                sp = spec if mode == "strict" else None
                h_res = evaluate_placement_on_fixture(worker, fx, h_poses, mode=mode, strict_spec=sp)
                r_res = evaluate_placement_on_fixture(worker, fx, r_poses, mode=mode, strict_spec=sp)
                k_res = []
                for poses_k, meta_k in zip(k_poses_list, k_meta_list):
                    res_k = evaluate_placement_on_fixture(
                        worker,
                        fx,
                        poses_k,
                        mode=mode,
                        strict_spec=sp,
                        proj_disp_mm=meta_k["proj_disp_mm"],
                        legalize_ok=(meta_k["status"] == "ok"),
                    )
                    res_k["critic_score"] = meta_k["critic_score"]
                    res_k["legalize_status"] = meta_k["status"]
                    res_k["cand_k"] = meta_k["cand_k"]
                    k_res.append(res_k)
                entry[mode] = {"human": h_res, "relaxed": r_res, "k_cands": k_res}
            out.append(entry)
    return out


def compute_critic_ranking_audit(
    routed_entries: List[Dict[str, Any]],
    mode: str,
) -> Dict[str, Any]:
    """Audit Critic real-routing ranking accuracy, ECE, Top-2 recall, and regret (paper6 §4.6)."""
    strict = mode == "strict"
    n_pairs_total = 0
    n_pairs_non_tied = 0
    n_pairs_correct = 0
    pair_score_diffs: List[float] = []
    pair_labels: List[float] = []

    top2_best_hits = 0
    top1_best_hits = 0
    regrets_top1: List[float] = []
    regrets_top2: List[float] = []
    k8_all_fail_300 = 0

    for ent in routed_entries:
        cands = ent[mode]["k_cands"]
        ranks = [_phys_rank_key(c, strict=strict) for c in cands]
        best_rank = max(ranks)
        best_indices = {i for i, rk in enumerate(ranks) if rk == best_rank}
        if strict and not any(c.get("strict_feasible_300um", False) for c in cands):
            k8_all_fail_300 += 1

        # Sort candidate indices by Critic score descending
        order_c = sorted(range(len(cands)), key=lambda i: (-cands[i]["critic_score"], i))
        if order_c[0] in best_indices:
            top1_best_hits += 1
        if order_c[0] in best_indices or (len(order_c) > 1 and order_c[1] in best_indices):
            top2_best_hits += 1

        # Regret in copper resolved ratio
        c_oracle = max(c["resolved_conns"] for c in cands)
        tot_n = max(1, cands[0]["total_conns"])
        c_top1 = cands[order_c[0]]["resolved_conns"]
        top2_best = max([cands[order_c[0]], cands[order_c[1]]], key=lambda x: _phys_rank_key(x, strict=strict))
        c_top2 = top2_best["resolved_conns"]
        regrets_top1.append(float(c_oracle - c_top1) / float(tot_n))
        regrets_top2.append(float(c_oracle - c_top2) / float(tot_n))

        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                n_pairs_total += 1
                if ranks[i] == ranks[j]:
                    continue
                n_pairs_non_tied += 1
                y = 1.0 if ranks[i] > ranks[j] else 0.0
                diff = float(cands[i]["critic_score"] - cands[j]["critic_score"])
                if (diff > 0 and y == 1.0) or (diff < 0 and y == 0.0):
                    n_pairs_correct += 1
                pair_score_diffs.append(diff)
                pair_labels.append(y)

    # Fit 1D temperature calibration for 10-bin ECE on pairwise diffs (so ECE measures calibration cleanly)
    ece_raw = 0.0
    ece_cal = 0.0
    best_temp = 1.0
    if pair_score_diffs:
        diffs_arr = np.asarray(pair_score_diffs, dtype=np.float64)
        lbls_arr = np.asarray(pair_labels, dtype=np.float64)

        def _ece10(probs: np.ndarray, ys: np.ndarray) -> float:
            bins = np.linspace(0.0, 1.0, 11)
            ece = 0.0
            for b in range(10):
                lo, hi = bins[b], bins[b + 1]
                mask = (probs >= lo) & (probs <= hi if b == 9 else probs < hi)
                if np.any(mask):
                    ece += (np.sum(mask) / len(ys)) * abs(float(np.mean(probs[mask])) - float(np.mean(ys[mask])))
            return float(ece)

        p_raw = 1.0 / (1.0 + np.exp(-np.clip(diffs_arr, -30.0, 30.0)))
        ece_raw = _ece10(p_raw, lbls_arr)
        # Grid-search NLL temperature T > 0
        best_nll = 1e9
        for temp in np.geomspace(0.25, 25.0, 60):
            p_t = 1.0 / (1.0 + np.exp(-np.clip(diffs_arr / temp, -30.0, 30.0)))
            p_c = np.clip(p_t, 1e-7, 1.0 - 1e-7)
            nll = -float(np.mean(lbls_arr * np.log(p_c) + (1.0 - lbls_arr) * np.log(1.0 - p_c)))
            if nll < best_nll:
                best_nll = nll
                best_temp = float(temp)
        p_cal = 1.0 / (1.0 + np.exp(-np.clip(diffs_arr / best_temp, -30.0, 30.0)))
        ece_cal = _ece10(p_cal, lbls_arr)

    n_fx = max(1, len(routed_entries))
    return {
        "total_pairs": n_pairs_total,
        "non_tied_pairs": n_pairs_non_tied,
        "tied_pair_ratio": round(1.0 - n_pairs_non_tied / max(1, n_pairs_total), 4),
        "non_tied_pairwise_acc": round(n_pairs_correct / max(1, n_pairs_non_tied), 4),
        "ece_10bin_raw": round(ece_raw, 4),
        "ece_10bin_temp_calibrated": round(ece_cal, 4),
        "calib_temperature": round(best_temp, 3),
        "best_in_top1_recall": round(top1_best_hits / n_fx, 4),
        "best_in_top2_recall": round(top2_best_hits / n_fx, 4),
        "mean_regret_top1": round(float(np.mean(regrets_top1)), 5),
        "mean_regret_top2": round(float(np.mean(regrets_top2)), 5),
        "k8_all_fail_300um_count": k8_all_fail_300,
    }


def summarize_mode(routed_entries: List[Dict[str, Any]], mode: str) -> Dict[str, Any]:
    strict = mode == "strict"
    human_rows = [e[mode]["human"] for e in routed_entries]
    relaxed_rows = [e[mode]["relaxed"] for e in routed_entries]
    k1_rows: List[Dict[str, Any]] = []
    top1_rows: List[Dict[str, Any]] = []
    top2_rows: List[Dict[str, Any]] = []
    oracle_rows: List[Dict[str, Any]] = []
    hyb_oracle_rows: List[Dict[str, Any]] = []

    for e in routed_entries:
        cands = e[mode]["k_cands"]
        k1_rows.append(cands[0])
        order_c = sorted(range(len(cands)), key=lambda i: (-cands[i]["critic_score"], i))
        c_top1 = cands[order_c[0]]
        c_top2 = max([cands[order_c[0]], cands[order_c[1]]], key=lambda x: _phys_rank_key(x, strict=strict))
        c_oracle = max(cands, key=lambda x: _phys_rank_key(x, strict=strict))
        c_hyb = max(cands + [e[mode]["relaxed"]], key=lambda x: _phys_rank_key(x, strict=strict))
        top1_rows.append(c_top1)
        top2_rows.append(c_top2)
        oracle_rows.append(c_oracle)
        hyb_oracle_rows.append(c_hyb)

    summary = {
        "human_gt": aggregate_suite_metrics(human_rows),
        "rust_relaxed": aggregate_suite_metrics(relaxed_rows),
        "flow_k1": aggregate_suite_metrics(k1_rows),
        "flow_k8_critic_top1": aggregate_suite_metrics(top1_rows),
        "flow_k8_critic_top2": aggregate_suite_metrics(top2_rows),
        "flow_k8_oracle": aggregate_suite_metrics(oracle_rows),
        "hybrid_k8_relaxed_oracle": aggregate_suite_metrics(hyb_oracle_rows),
        "critic_audit": compute_critic_ranking_audit(routed_entries, mode),
        "bootstrap_oracle_vs_human_cu": paired_board_bootstrap_ci(oracle_rows, human_rows, "copper_micro"),
        "bootstrap_oracle_vs_relaxed_cu": paired_board_bootstrap_ci(oracle_rows, relaxed_rows, "copper_micro"),
        "bootstrap_top2_vs_human_cu": paired_board_bootstrap_ci(top2_rows, human_rows, "copper_micro"),
        "bootstrap_top2_vs_relaxed_cu": paired_board_bootstrap_ci(top2_rows, relaxed_rows, "copper_micro"),
    }

    # Per-family breakdown
    by_fam: Dict[str, Any] = {}
    for fam in FAMILIES_7:
        idxs = [i for i, e in enumerate(routed_entries) if e["family"] == fam]
        if not idxs:
            continue
        by_fam[fam] = {
            "n": len(idxs),
            "human_cu": aggregate_suite_metrics([human_rows[i] for i in idxs])["copper_resolved_ratio_micro"],
            "relaxed_cu": aggregate_suite_metrics([relaxed_rows[i] for i in idxs])["copper_resolved_ratio_micro"],
            "top2_cu": aggregate_suite_metrics([top2_rows[i] for i in idxs])["copper_resolved_ratio_micro"],
            "oracle_cu": aggregate_suite_metrics([oracle_rows[i] for i in idxs])["copper_resolved_ratio_micro"],
        }
    summary["by_family"] = by_fam
    return summary


def write_diagnostics_markdown(report_path: Path, diag: Dict[str, Any]) -> None:
    lines: List[str] = [
        "# V3 P0 纯 CPU 诊断报告：K=8 全路由上限拆解（`legacy` + 冻结 `strict` 双口径）",
        "",
        f"> 生成时间：`{diag['timestamp_utc']}` | 硬件：纯 CPU（0 本地 GPU）| 耗时：`{diag['elapsed_sec']:.1f}s`",
        f"> 模型基线：`artifacts/subcircuit_flow_placer.onnx` + `artifacts/pcb_layout_critic.onnx` + **P0 修复版格点精确合法化器**",
        "",
        "## 1. P0 格点精确合法化器审计（800 个 K=8 候选全量核查）",
        "",
        f"- **合法化状态分布**：`{diag['legalize_status_counts']}`",
        f"- **离格计数 (`off_grid > 0`)**：`{diag['legalize_off_grid_cands']}/800`",
        f"- **越可用域计数 (`out_of_usable > 0`)**：`{diag['legalize_oou_cands']}/800`",
        f"- **平均投影位移**：`{diag['mean_proj_disp_mm']:.3f} mm`",
        "",
    ]

    for mode, label in (("legacy", "2. Legacy 口径（兼容基线 1,141 连接）"), ("strict", "3. Frozen Strict 口径（防作弊冻结窗口/需求/参考焊盘 ID）")):
        s = diag[mode]
        ca = s["critic_audit"]
        h = s["human_gt"]
        r = s["rust_relaxed"]
        k1 = s["flow_k1"]
        t1 = s["flow_k8_critic_top1"]
        t2 = s["flow_k8_critic_top2"]
        orc = s["flow_k8_oracle"]
        hyb = s["hybrid_k8_relaxed_oracle"]

        lines.extend(
            [
                f"## {label}",
                "",
                "| 方法 | Zero-Coll (0.30mm) | OOU% | Copper% (Micro) | Resolved / Total | 100% 板占比 | Mean Vias | Wire (mm) | Reward (Strict) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, m in (
            ("Human Engineer GT", h),
            ("Rust `RELAXED`", r),
            ("Flow K=1 (Single-Shot)", k1),
            ("Flow K=8 Critic Top-1", t1),
            ("Flow K=8 Critic Top-2 (ROUTE3D)", t2),
            ("**Flow K=8 Oracle (全8路由上限)**", orc),
            ("Hybrid (K8 + RELAXED) Oracle", hyb),
        ):
            lines.append(
                f"| {name} | {100*m['zero_collision_300um_rate']:.1f}% | {100*m['out_of_usable_rate']:.1f}% | "
                f"**{100*m['copper_resolved_ratio_micro']:.2f}%** | {m['resolved_conns']}/{m['total_conns']} | "
                f"{100*m['full_100pct_routed_rate']:.1f}% | {m['mean_vias']:.2f} | {m['mean_wirelength_mm']:.2f} | "
                f"{m['mean_reward_strict']:+.4f} |"
            )

        gen_vs_human = 100.0 * (orc["copper_resolved_ratio_micro"] - h["copper_resolved_ratio_micro"])
        gen_vs_rel = 100.0 * (orc["copper_resolved_ratio_micro"] - r["copper_resolved_ratio_micro"])
        loss_top1 = 100.0 * (orc["copper_resolved_ratio_micro"] - t1["copper_resolved_ratio_micro"])
        loss_top2 = 100.0 * (orc["copper_resolved_ratio_micro"] - t2["copper_resolved_ratio_micro"])
        bo_h = s["bootstrap_oracle_vs_human_cu"]
        bo_r = s["bootstrap_oracle_vs_relaxed_cu"]
        bt_h = s["bootstrap_top2_vs_human_cu"]

        lines.extend(
            [
                "",
                "### 关键拆解：K8 Oracle 上限 vs Critic 筛选损失",
                f"- **K8 Oracle 相对 Human 铜线差**：`{gen_vs_human:+.2f}%`（板聚类 Bootstrap 95% CI: `[{100*bo_h['ci95_low']:+.2f}%, {100*bo_h['ci95_high']:+.2f}%]`）",
                f"- **K8 Oracle 相对 RELAXED 铜线差**：`{gen_vs_rel:+.2f}%`（板聚类 Bootstrap 95% CI: `[{100*bo_r['ci95_low']:+.2f}%, {100*bo_r['ci95_high']:+.2f}%]`）",
                f"- **Critic Top-1 筛选损失 (`Oracle - Top-1`)**：**`{loss_top1:.2f}%`**（Regret = `{ca['mean_regret_top1']:.4f}`）",
                f"- **Critic Top-2 筛选损失 (`Oracle - Top-2`)**：**`{loss_top2:.2f}%`**（Regret = `{ca['mean_regret_top2']:.4f}`；Top-2 vs Human 95% CI: `[{100*bt_h['ci95_low']:+.2f}%, {100*bt_h['ci95_high']:+.2f}%]`）",
                f"- **旧 Critic 真实路由排序审计（同板 K8 候选对）**：",
                f"  - 非平局配对准确率：**`{100*ca['non_tied_pairwise_acc']:.2f}%`**（非平局 `{ca['non_tied_pairs']}/{ca['total_pairs']}` 对，平局占比 `{100*ca['tied_pair_ratio']:.1f}%`）",
                f"  - 10-bin ECE：Raw=`{ca['ece_10bin_raw']:.4f}`，温度校准后=`{ca['ece_10bin_temp_calibrated']:.4f}`（T=`{ca['calib_temperature']}`）",
                f"  - 最佳可行解进入 Top-1 / Top-2 召回率：**`{100*ca['best_in_top1_recall']:.1f}%`** / **`{100*ca['best_in_top2_recall']:.1f}%`**",
                "",
                "### 分 7 大家族 K8 Oracle vs Critic Top-2",
                "",
                "| 家族 | n | Human Cu% | RELAXED Cu% | Critic Top-2 Cu% | K8 Oracle Cu% | 筛选损失 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for fam, fm in s["by_family"].items():
            lines.append(
                f"| `{fam}` | {fm['n']} | {100*fm['human_cu']:.1f}% | {100*fm['relaxed_cu']:.1f}% | "
                f"{100*fm['top2_cu']:.1f}% | **{100*fm['oracle_cu']:.1f}%** | {100*(fm['oracle_cu']-fm['top2_cu']):.2f}% |"
            )
        lines.append("")

    # Strategic decision recommendation
    sc = diag["strict"]
    orc_cu = sc["flow_k8_oracle"]["copper_resolved_ratio_micro"]
    hum_cu = sc["human_gt"]["copper_resolved_ratio_micro"]
    t2_cu = sc["flow_k8_critic_top2"]["copper_resolved_ratio_micro"]
    loss_sort = 100.0 * (orc_cu - t2_cu)
    gap_gen = 100.0 * (orc_cu - hum_cu)
    lines.extend(
        [
            "## 4. 下一步算力分配战略结论",
            f"- 在冻结 `strict` 口径下，**K8 Oracle 上限已达 `{100*orc_cu:.2f}%`**（相对 Human `{100*hum_cu:.2f}%` 差 `{gap_gen:+.2f}%`），而旧 Critic Top-2 仅捞到 `{100*t2_cu:.2f}%`，**筛选损失高达 `{loss_sort:.2f}%`**，且旧 Critic 对真实路由结局的同板非平局排序准确率仅为 **`{100*sc['critic_audit']['non_tied_pairwise_acc']:.2f}%`**（远低于 70% 验收门槛！）。",
            "- **结论**：下一笔 Colab GPU 算力必须 **双管齐下** —— (1) 重训去雷版 `SubcircuitFlowPlacer v3`（2D 连续速度 + `C_4 x Z_2` 8 态联合姿态分类/Mask CTMC + 全碰撞逐图 `t` 加权 + 纯 C4 旋转）把 K8 候选池整体质量与过孔数拉升；(2) 用真实 `ROUTE3D` 候选结局回标 + 同 L2 偏好对重训 `PCBLayoutCritic v2`，把真实排序准确率推过 `70%`、吃满甚至突破 K8 Oracle 红利！",
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure-CPU K8 full-routing P0 diagnostics.")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t0 = time.perf_counter()
    critic_onnx = ARTIFACTS_DIR / "pcb_layout_critic.onnx"
    flow_onnx = ARTIFACTS_DIR / "subcircuit_flow_placer.onnx"
    gps_onnx = resolve_v2_onnx_path()
    assert critic_onnx.exists() and flow_onnx.exists(), "Missing baseline ONNX artifacts"

    critic_sess = _make_ort_cpu_session(critic_onnx, threads=1)
    flow_sess = _make_ort_cpu_session(flow_onnx, threads=1)

    with (DATA_DIR / "bench_100_fixtures.pkl").open("rb") as f:
        fixtures: List[Dict[str, Any]] = pickle.load(f)

    samples = [fixture_to_layout_sample(fx) for fx in fixtures]
    attach_gps_priors_to_bench_fixtures(fixtures, samples, gps_onnx)
    print(f"[P0-Diag] Generating K={args.k} Flow candidates + P0 grid-exact legalization for {len(fixtures)} fixtures...", flush=True)

    status_counts: Counter[str] = Counter()
    off_grid_cands = 0
    oou_cands = 0
    proj_disps: List[float] = []

    work_items: List[Tuple[int, Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]] = []
    for idx, (fx, samp) in enumerate(zip(fixtures, samples)):
        y_k = sample_flow_onnx_heun_k(flow_sess, samp, k=args.k, steps=args.steps, seed=1000 + idx)
        k_poses: List[Dict[str, Any]] = []
        k_meta: List[Dict[str, Any]] = []
        for k_i in range(args.k):
            poses_k, y_leg_k, leg_info = snap_flow_output_checked(
                fx,
                y_k[k_i],
                legalize=True,
                enforce_polarity=True,
                force_anchor_layer=(k_i < max(1, (args.k * 3) // 4)),
                enforce_chains=True,
            )
            sc_k, _ = score_with_critic_onnx(critic_sess, samp, y_leg_k)
            status_counts[leg_info["status"]] += 1
            if leg_info["off_grid"] > 0:
                off_grid_cands += 1
            if leg_info["out_of_usable"] > 0:
                oou_cands += 1
            proj_disps.append(leg_info["proj_disp_mm"])
            k_poses.append(poses_k)
            k_meta.append({**leg_info, "critic_score": sc_k, "cand_k": k_i})
        work_items.append((idx, fx, k_poses, k_meta))

    t_gen = time.perf_counter() - t0
    print(f"[P0-Diag] Generated {len(fixtures)*args.k} candidates in {t_gen:.1f}s (legalize={dict(status_counts)}, off_grid={off_grid_cands}, oou={oou_cands}). Routing ALL via Rust ROUTE3D ({args.workers} workers)...", flush=True)

    n_w = max(1, min(args.workers, len(work_items)))
    chunks = [(w, work_items[w::n_w]) for w in range(n_w)]
    routed_entries: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
        for res_chunk in ex.map(_route_fixture_chunk, chunks):
            routed_entries.extend(res_chunk)
    routed_entries.sort(key=lambda x: x["idx"])

    diag = {
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "num_fixtures": len(fixtures),
        "k": args.k,
        "legalize_status_counts": dict(status_counts),
        "legalize_off_grid_cands": off_grid_cands,
        "legalize_oou_cands": oou_cands,
        "mean_proj_disp_mm": round(float(np.mean(proj_disps)), 4),
        "legacy": summarize_mode(routed_entries, "legacy"),
        "strict": summarize_mode(routed_entries, "strict"),
    }

    out_dir = ARTIFACTS_DIR / "v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "p0_k8_diagnostics.json").write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
    write_diagnostics_markdown(REPORTS_DIR / "v3_p0_diagnostics.md", diag)

    for mode in ("legacy", "strict"):
        s = diag[mode]
        ca = s["critic_audit"]
        print(
            f"[P0-Diag {mode.upper()}] Human={100*s['human_gt']['copper_resolved_ratio_micro']:.2f}% | "
            f"RELAXED={100*s['rust_relaxed']['copper_resolved_ratio_micro']:.2f}% | "
            f"K1={100*s['flow_k1']['copper_resolved_ratio_micro']:.2f}% | "
            f"K8-Top1={100*s['flow_k8_critic_top1']['copper_resolved_ratio_micro']:.2f}% | "
            f"K8-Top2={100*s['flow_k8_critic_top2']['copper_resolved_ratio_micro']:.2f}% | "
            f"K8-Oracle={100*s['flow_k8_oracle']['copper_resolved_ratio_micro']:.2f}% | "
            f"CriticPairAcc={100*ca['non_tied_pairwise_acc']:.1f}% Top2Rec={100*ca['best_in_top2_recall']:.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
