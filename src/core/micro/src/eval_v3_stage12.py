"""Stage 2 Final Evaluation (Pure CPU): Dual-Mode (`legacy` + `strict`) Rust `bench_100` Eval for V3 Models.

Evaluates on all 100 unseen `bench_100` fixtures using real Rust `eda-core-cli.exe ROUTE3D`:
  1. Human Engineer GT
  2. Rust `RELAXED`
  3. Flow V3 5D P0-Fixed Baseline (`subcircuit_flow_v3_5d_baseline.onnx`) + Critic v2
  4. Flow V3 Hybrid 2D + C_4 x Z_2 Dual-Clock Mask CTMC (`subcircuit_flow_v3_ctmc.onnx`, damped proj) + Critic v2
  5. Hybrid Portfolio (Flow V3 CTMC K=8 + RELAXED) ranked by Critic v2 (Top-2 verified)

Reports paired board-clustered bootstrap 95% CIs, Critic v2 blind real-routing ranking audit
(non-tied pairwise acc, baked-in raw ECE, Top-2 recall, regret), ONNX pure-Rust compliance,
and writes:
  - artifacts/v3/v3_stage12_eval.json
  - reports/v3_stage12_eval.md
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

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
from src.common import ARTIFACTS_DIR, DATA_DIR, FAMILIES_7, REPORTS_DIR, resolve_v2_onnx_path
from src.eval_flow_and_critic import (
    _make_ort_cpu_session,
    attach_gps_priors_to_bench_fixtures,
    poses_to_mov_y,
    sample_flow_onnx_heun_k,
)
from src.layout_tensors import assemble_full_pose, build_cond_and_adj, fixture_to_layout_sample
from src.model_flow_v3 import sample_flow_v3_ctmc_onnx
from src.rust_bridge import EdaCoreWorker
from src.v3_p0_diagnostics import _phys_rank_key, compute_critic_ranking_audit, snap_flow_output_checked


def score_with_critic_v2_onnx(
    critic_sess: ort.InferenceSession,
    sample: Dict[str, Any],
    y_mov: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    cond, adj = build_cond_and_adj(sample)
    pose = assemble_full_pose(sample, y_mov)
    outs = critic_sess.run(None, {"cond_feats": cond, "pose": pose, "adj": adj})
    phys_score = float(outs[0][0])
    def_logits = outs[1][1 : 1 + sample["n_mov"]]
    phys_aux = outs[2] if len(outs) > 2 else np.zeros(2, dtype=np.float32)
    pref_score = float(outs[3][0]) if len(outs) > 3 else 0.0
    return phys_score, def_logits, phys_aux, pref_score


def _route_eval_chunk(args_tuple: Tuple[int, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    _, items = args_tuple
    out: List[Dict[str, Any]] = []
    with EdaCoreWorker() as worker:
        assert worker.ping()
        for item in items:
            idx = item["idx"]
            fx = item["fx"]
            spec = build_strict_eval_spec(fx)
            h_poses = poses_from_gt(fx)
            r_poses = run_relaxed_on_fixture(worker, fx)
            r_y = poses_to_mov_y(fx, r_poses)

            rec: Dict[str, Any] = {
                "idx": idx,
                "fixture_id": fx["fixture_id"],
                "family": fx["family"],
                "relaxed_y_mov": r_y,
            }
            for mode in ("legacy", "strict"):
                sp = spec if mode == "strict" else None
                h_res = evaluate_placement_on_fixture(worker, fx, h_poses, mode=mode, strict_spec=sp)
                r_res = evaluate_placement_on_fixture(worker, fx, r_poses, mode=mode, strict_spec=sp)
                mode_dict: Dict[str, Any] = {"human": h_res, "relaxed": r_res, "models": {}}
                for mname, (k_poses_list, k_meta_list) in item["model_cands"].items():
                    k_res = []
                    for poses_k, meta_k in zip(k_poses_list, k_meta_list):
                        rk = evaluate_placement_on_fixture(
                            worker,
                            fx,
                            poses_k,
                            mode=mode,
                            strict_spec=sp,
                            proj_disp_mm=meta_k["proj_disp_mm"],
                            legalize_ok=(meta_k["status"] == "ok"),
                        )
                        rk["critic_score"] = meta_k["critic_score"]
                        rk["pref_score"] = meta_k["pref_score"]
                        rk["legalize_status"] = meta_k["status"]
                        rk["cand_k"] = meta_k["cand_k"]
                        k_res.append(rk)
                    mode_dict["models"][mname] = k_res
                rec[mode] = mode_dict
            out.append(rec)
    return out


def summarize_model_on_mode(
    routed_entries: List[Dict[str, Any]],
    model_name: str,
    mode: str,
    relaxed_critic_scores: Optional[List[float]] = None,
) -> Dict[str, Any]:
    strict = mode == "strict"
    human_rows = [e[mode]["human"] for e in routed_entries]
    relaxed_rows = [e[mode]["relaxed"] for e in routed_entries]
    k1_rows, top1_rows, top2_rows, oracle_rows, hybrid_top2_rows = [], [], [], [], []

    # Build adapter entries for compute_critic_ranking_audit
    audit_entries = []
    tier_non_tied = 0
    tier_correct = 0
    top2_tier_hits = 0

    for i_fx, e in enumerate(routed_entries):
        cands = e[mode]["models"][model_name]
        audit_entries.append({mode: {"k_cands": cands}})
        k1_rows.append(cands[0])
        order_c = sorted(range(len(cands)), key=lambda i: (-cands[i]["critic_score"], i))
        c_top1 = cands[order_c[0]]
        c_top2 = max([cands[order_c[0]], cands[order_c[1]]], key=lambda x: _phys_rank_key(x, strict=strict))
        c_oracle = max(cands, key=lambda x: _phys_rank_key(x, strict=strict))
        top1_rows.append(c_top1)
        top2_rows.append(c_top2)
        oracle_rows.append(c_oracle)

        # Hybrid: add RELAXED into candidate pool ranked by Critic v2, verify Top-2 via ROUTE3D
        r_row = dict(e[mode]["relaxed"])
        r_row["critic_score"] = relaxed_critic_scores[i_fx] if relaxed_critic_scores is not None else -1e6
        pool = list(cands) + [r_row]
        ord_p = sorted(range(len(pool)), key=lambda i: (-pool[i]["critic_score"], i))
        hyb_t2 = max([pool[ord_p[0]], pool[ord_p[1]]], key=lambda x: _phys_rank_key(x, strict=strict))
        hybrid_top2_rows.append(hyb_t2)

        # Tier-level (feasible, resolved, -vias) audit
        tiers = [
            (1 if (c.get("strict_feasible_300um", False) if strict else c["zero_collision_300um"]) else 0, int(c["resolved_conns"]), -int(c["num_vias"]))
            for c in cands
        ]
        best_tier = max(tiers)
        best_tier_set = {idx for idx, tk in enumerate(tiers) if tk == best_tier}
        if order_c[0] in best_tier_set or order_c[1] in best_tier_set:
            top2_tier_hits += 1
        for a in range(len(cands)):
            for b in range(a + 1, len(cands)):
                if tiers[a] != tiers[b]:
                    tier_non_tied += 1
                    yt = 1.0 if tiers[a] > tiers[b] else 0.0
                    dt = float(cands[a]["critic_score"] - cands[b]["critic_score"])
                    if (dt > 0 and yt == 1.0) or (dt < 0 and yt == 0.0):
                        tier_correct += 1

    audit = compute_critic_ranking_audit(audit_entries, mode)
    audit["tier_non_tied_pairs"] = tier_non_tied
    audit["tier_pairwise_acc"] = round(tier_correct / max(1, tier_non_tied), 4)
    audit["best_tier_in_top2_recall"] = round(top2_tier_hits / max(1, len(routed_entries)), 4)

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

    return {
        "k1": aggregate_suite_metrics(k1_rows),
        "critic_top1": aggregate_suite_metrics(top1_rows),
        "critic_top2": aggregate_suite_metrics(top2_rows),
        "oracle": aggregate_suite_metrics(oracle_rows),
        "hybrid_top2": aggregate_suite_metrics(hybrid_top2_rows),
        "critic_audit": audit,
        "boot_top2_vs_human_cu": paired_board_bootstrap_ci(top2_rows, human_rows, "copper_micro"),
        "boot_top2_vs_relaxed_cu": paired_board_bootstrap_ci(top2_rows, relaxed_rows, "copper_micro"),
        "boot_top2_vs_human_col300": paired_board_bootstrap_ci(top2_rows, human_rows, "zero_collision_300um"),
        "boot_top2_vs_human_reward": paired_board_bootstrap_ci(top2_rows, human_rows, "reward_strict"),
        "boot_top2_vs_relaxed_reward": paired_board_bootstrap_ci(top2_rows, relaxed_rows, "reward_strict"),
        "boot_hyb_vs_human_cu": paired_board_bootstrap_ci(hybrid_top2_rows, human_rows, "copper_micro"),
        "boot_hyb_vs_relaxed_cu": paired_board_bootstrap_ci(hybrid_top2_rows, relaxed_rows, "copper_micro"),
        "by_family": by_fam,
        "_top2_rows": top2_rows,
        "_oracle_rows": oracle_rows,
    }


def write_stage12_report(report_path: Path, res: Dict[str, Any]) -> None:
    lines: List[str] = [
        "# V3 Stage 1+2 端到端实测评估报告（`legacy` + 冻结 `strict` 双口径）",
        "",
        f"> 生成时间：`{res['timestamp_utc']}` | 评测环境：纯 CPU + Rust `eda-core-cli.exe ROUTE3D` | 盲测集：`bench_100`（100 块未见仓库 IC 子电路，1,141 连接）",
        f"> 云端训练产物：`artifacts/v3/subcircuit_flow_v3_ctmc.onnx` · `artifacts/v3/subcircuit_flow_v3_5d_baseline.onnx` · `artifacts/v3/pcb_layout_critic_v2.onnx`",
        "",
    ]

    # ONNX Contract table
    if res.get("train_summaries"):
        lines.extend(
            [
                "## 1. 新模型 ONNX Opset-17 纯 Rust 契约与训练指标摘要",
                "",
                "| 模型 | ONNX 体积 | 违规 Op | PyTorch vs ORT Diff | 核心验证/测试指标 |",
                "| --- | ---: | ---: | ---: | --- |",
            ]
        )
        for label, key in (
            ("`SubcircuitFlowPlacerV3` (2D + `C_4×Z_2` Mask CTMC)", "flow_ctmc"),
            ("`SubcircuitFlowPlacer` (P0 修复版 5D 基线)", "flow_5d"),
            ("`PCBLayoutCriticV2` (物理排序头 + 断梯度同 L2 偏好头)", "critic_v2"),
        ):
            ts = res["train_summaries"].get(key)
            if not ts:
                continue
            ox = ts.get("onnx_verification", {})
            if key == "critic_v2":
                rv = ts.get("val_real_routing_metrics", {})
                sv = ts.get("test_synth_metrics", {})
                m_str = (
                    f"RealPairAcc={100*rv.get('non_tied_pairwise_acc',0):.1f}% (Tier={100*rv.get('tier_pairwise_acc',0):.1f}%), "
                    f"ECE_raw={rv.get('ece_10bin_raw',0):.4f}, Top2Rec={100*rv.get('best_tier_in_top2_recall',0):.1f}%, "
                    f"SynAcc={100*sv.get('synth_pairwise_acc',0):.1f}%, NodeAUC={sv.get('macro_node_auc',0):.4f}"
                )
            else:
                tm = ts.get("test_metrics", {})
                extra_z = f", z_acc={100*tm['z_exact_acc']:.1f}%" if "z_exact_acc" in tm else ""
                m_str = (
                    f"med_err={tm.get('median_centroid_err_mm',0):.3f}mm, cos={tm.get('orient_cos_sim',0):.3f}{extra_z}, "
                    f"pol={100*tm.get('polarity_facing_rate',0):.1f}%, lay={100*tm.get('layer_acc',0):.1f}%, "
                    f"col0={100*tm.get('collision_rate_0mm',0):.1f}%"
                )
            lines.append(
                f"| {label} | {ox.get('size_mb', 0):.3f} MB | {len(ox.get('non_safe_ops', []))} | "
                f"{ox.get('max_abs_diff_all', 0):.2e} | {m_str} |"
            )
        lines.append("")

    for mode, sec_title in (
        ("legacy", "2. Legacy 口径对比（1,141 连接，兼容历史基线）"),
        ("strict", "3. Frozen Strict 口径对比（防作弊冻结窗口/需求/参考焊盘 ID）"),
    ):
        md = res[mode]
        h = md["human_gt"]
        r = md["rust_relaxed"]
        lines.extend(
            [
                f"## {sec_title}",
                "",
                "| 方法 | Zero-Coll (0.30mm) | OOU% | Copper% (Micro) | Resolved/Total | 100% 板占比 | Mean Vias | Wire (mm) | Reward (Strict) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )

        rows_tbl = [
            ("Human Engineer GT", h),
            ("Rust `RELAXED`", r),
        ]
        if res.get("p0_diag_baseline") and mode in res["p0_diag_baseline"]:
            p0m = res["p0_diag_baseline"][mode]
            rows_tbl.append(("Old Baseline Flow + Old Critic (Top-2, P0 Leg)", p0m["flow_k8_critic_top2"]))
        for mkey, mlabel in (
            ("flow_5d", "V3 5D P0-Fixed Flow + Critic v2"),
            ("flow_ctmc", "V3 2D+C4xZ2 Mask CTMC + Critic v2"),
        ):
            if mkey not in md["models"]:
                continue
            mm = md["models"][mkey]
            rows_tbl.extend(
                [
                    (f"{mlabel} [K=1]", mm["k1"]),
                    (f"{mlabel} [K=8 Critic Top-1]", mm["critic_top1"]),
                    (f"**{mlabel} [K=8 Critic Top-2]**", mm["critic_top2"]),
                    (f"{mlabel} [K=8 Oracle]", mm["oracle"]),
                    (f"{mlabel} + RELAXED [Hybrid Top-2]", mm["hybrid_top2"]),
                ]
            )

        for name, m in rows_tbl:
            lines.append(
                f"| {name} | {100*m['zero_collision_300um_rate']:.1f}% | {100*m['out_of_usable_rate']:.1f}% | "
                f"**{100*m['copper_resolved_ratio_micro']:.2f}%** | {m['resolved_conns']}/{m['total_conns']} | "
                f"{100*m['full_100pct_routed_rate']:.1f}% | {m['mean_vias']:.2f} | {m['mean_wirelength_mm']:.2f} | "
                f"{m['mean_reward_strict']:+.4f} |"
            )

        lines.append("")
        lines.append(f"### 配对板聚类 Bootstrap 95% 置信区间 & Critic v2 盲测真实路由审计（`{mode}`）")
        for mkey, mlabel in (("flow_ctmc", "V3 Mask CTMC + Critic v2"), ("flow_5d", "V3 5D Fixed + Critic v2")):
            if mkey not in md["models"]:
                continue
            mm = md["models"][mkey]
            ca = mm["critic_audit"]
            bh = mm["boot_top2_vs_human_cu"]
            br = mm["boot_top2_vs_relaxed_cu"]
            bc = mm["boot_top2_vs_human_col300"]
            bw = mm["boot_top2_vs_human_reward"]
            bwr = mm["boot_top2_vs_relaxed_reward"]
            lines.extend(
                [
                    f"- **{mlabel} (Top-2)**：",
                    f"  - Copper vs Human：`{100*bh['point_delta']:+.2f}%`（95% CI: `[{100*bh['ci95_low']:+.2f}%, {100*bh['ci95_high']:+.2f}%]`）| vs RELAXED：`{100*br['point_delta']:+.2f}%`（95% CI: `[{100*br['ci95_low']:+.2f}%, {100*br['ci95_high']:+.2f}%]`）",
                    f"  - 0.30mm Zero-Coll vs Human：`{100*bc['point_delta']:+.1f}%`（95% CI: `[{100*bc['ci95_low']:+.1f}%, {100*bc['ci95_high']:+.1f}%]`）",
                    f"  - Strict Physical Reward vs Human：`{bw['point_delta']:+.4f}`（95% CI: `[{bw['ci95_low']:+.4f}, {bw['ci95_high']:+.4f}]`）| vs RELAXED：`{bwr['point_delta']:+.4f}`（95% CI: `[{bwr['ci95_low']:+.4f}, {bwr['ci95_high']:+.4f}]`）",
                    f"  - **Critic v2 盲测真实路由排序**：非平局准确率 **`{100*ca['non_tied_pairwise_acc']:.2f}%`**（铜线/过孔档位准确率 **`{100*ca['tier_pairwise_acc']:.2f}%`**）、原生 10-bin ECE=`{ca['ece_10bin_raw']:.4f}`（温度校准=`{ca['ece_10bin_temp_calibrated']:.4f}`）、Top-2 召回=`{100*ca['best_in_top2_recall']:.1f}%`（最优档位 Top-2 召回 **`{100*ca['best_tier_in_top2_recall']:.1f}%`**）、Regret=`{ca['mean_regret_top2']:.4f}`",
                ]
            )
        if "boot_ctmc_vs_5d_cu" in md:
            ba = md["boot_ctmc_vs_5d_cu"]
            lines.append(
                f"- **消融对照（V3 Mask CTMC vs V3 5D P0-Fixed，Top-2）**：Copper 差 `{100*ba['point_delta']:+.2f}%`（95% CI: `[{100*ba['ci95_low']:+.2f}%, {100*ba['ci95_high']:+.2f}%]`）"
            )
        lines.append("")

        # Per-family table for primary model (flow_ctmc if available else flow_5d)
        prim_key = "flow_ctmc" if "flow_ctmc" in md["models"] else next(iter(md["models"]))
        lines.extend(
            [
                f"### 分 7 大家族对比（`{mode}` · 主模型 `{prim_key}` + Critic v2）",
                "",
                "| 家族 | n | Human Cu% | RELAXED Cu% | V3 Top-2 Cu% | V3 K8 Oracle Cu% |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for fam, fm in md["models"][prim_key]["by_family"].items():
            lines.append(
                f"| `{fam}` | {fm['n']} | {100*fm['human_cu']:.1f}% | {100*fm['relaxed_cu']:.1f}% | "
                f"**{100*fm['top2_cu']:.1f}%** | {100*fm['oracle_cu']:.1f}% |"
            )
        lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local CPU dual-mode Rust bench_100 eval for V3 models.")
    parser.add_argument("--v3-dir", type=str, default=str(ARTIFACTS_DIR / "v3"))
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--damped-alpha", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t0 = time.perf_counter()
    v3_dir = Path(args.v3_dir)
    ctmc_onnx = v3_dir / "subcircuit_flow_v3_ctmc.onnx"
    f5d_onnx = v3_dir / "subcircuit_flow_v3_5d_baseline.onnx"
    critic_onnx = v3_dir / "pcb_layout_critic_v2.onnx"
    assert critic_onnx.exists(), f"Missing {critic_onnx}"
    assert ctmc_onnx.exists() or f5d_onnx.exists(), "Missing V3 Flow ONNX models!"

    critic_sess = _make_ort_cpu_session(critic_onnx, threads=1)
    ctmc_sess = _make_ort_cpu_session(ctmc_onnx, threads=1) if ctmc_onnx.exists() else None
    f5d_sess = _make_ort_cpu_session(f5d_onnx, threads=1) if f5d_onnx.exists() else None
    gps_onnx = resolve_v2_onnx_path()

    with (DATA_DIR / "bench_100_fixtures.pkl").open("rb") as f:
        fixtures: List[Dict[str, Any]] = pickle.load(f)
    samples = [fixture_to_layout_sample(fx) for fx in fixtures]
    attach_gps_priors_to_bench_fixtures(fixtures, samples, gps_onnx)
    print(f"[Eval-V3] Generating K={args.k} candidates on {len(fixtures)} unseen bench_100 fixtures...", flush=True)

    leg_counts: Dict[str, Counter[str]] = defaultdict(Counter)
    lat_ms: Dict[str, List[float]] = defaultdict(list)
    work_items: List[Dict[str, Any]] = []

    for idx, (fx, samp) in enumerate(zip(fixtures, samples)):
        model_cands: Dict[str, Tuple[List[List[Dict[str, Any]]], List[Dict[str, Any]]]] = {}

        if ctmc_sess is not None:
            ts = time.perf_counter()
            y_k, _ = sample_flow_v3_ctmc_onnx(
                ctmc_sess,
                samp,
                k=args.k,
                steps=args.steps,
                unmask_steps=12,
                seed=1000 + idx,
                same_layer_quota=max(1, (args.k * 3) // 4),
                fx_for_damped_proj=fx if args.damped_alpha > 0.0 else None,
                damped_alpha=args.damped_alpha,
            )
            lat_ms["flow_ctmc"].append((time.perf_counter() - ts) * 1000.0)
            k_poses, k_meta = [], []
            for ki in range(args.k):
                poses_k, y_leg_k, leg_info = snap_flow_output_checked(
                    fx, y_k[ki], legalize=True, enforce_polarity=True,
                    force_anchor_layer=(ki < max(1, (args.k * 3) // 4)), enforce_chains=True,
                )
                sc_k, _, _, pref_k = score_with_critic_v2_onnx(critic_sess, samp, y_leg_k)
                leg_counts["flow_ctmc"][leg_info["status"]] += 1
                k_poses.append(poses_k)
                k_meta.append({**leg_info, "critic_score": sc_k, "pref_score": pref_k, "cand_k": ki})
            model_cands["flow_ctmc"] = (k_poses, k_meta)

        if f5d_sess is not None:
            ts = time.perf_counter()
            y_k5 = sample_flow_onnx_heun_k(f5d_sess, samp, k=args.k, steps=args.steps, seed=1000 + idx)
            lat_ms["flow_5d"].append((time.perf_counter() - ts) * 1000.0)
            k_poses, k_meta = [], []
            for ki in range(args.k):
                poses_k, y_leg_k, leg_info = snap_flow_output_checked(
                    fx, y_k5[ki], legalize=True, enforce_polarity=True,
                    force_anchor_layer=(ki < max(1, (args.k * 3) // 4)), enforce_chains=True,
                )
                sc_k, _, _, pref_k = score_with_critic_v2_onnx(critic_sess, samp, y_leg_k)
                leg_counts["flow_5d"][leg_info["status"]] += 1
                k_poses.append(poses_k)
                k_meta.append({**leg_info, "critic_score": sc_k, "pref_score": pref_k, "cand_k": ki})
            model_cands["flow_5d"] = (k_poses, k_meta)

        work_items.append({"idx": idx, "fx": fx, "model_cands": model_cands})

    print(
        f"[Eval-V3] Candidate gen done in {time.perf_counter()-t0:.1f}s | legalize={ {k: dict(v) for k, v in leg_counts.items()} }. "
        f"Routing via Rust ROUTE3D ({args.workers} workers)...",
        flush=True,
    )

    n_w = max(1, min(args.workers, len(work_items)))
    chunks = [(w, work_items[w::n_w]) for w in range(n_w)]
    routed_entries: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
        for r_chunk in ex.map(_route_eval_chunk, chunks):
            routed_entries.extend(r_chunk)
    routed_entries.sort(key=lambda x: x["idx"])

    # Score RELAXED poses with Critic v2 for Hybrid portfolio comparison
    relaxed_scores = [
        score_with_critic_v2_onnx(critic_sess, samples[e["idx"]], e["relaxed_y_mov"])[0]
        for e in routed_entries
    ]

    # Load training summaries & p0 diagnostics if present
    train_summaries: Dict[str, Any] = {}
    for k_name, fname in (
        ("flow_ctmc", "flow_v3_ctmc_metrics.json"),
        ("flow_5d", "flow_v3_5d_metrics.json"),
        ("critic_v2", "critic_v2_metrics.json"),
    ):
        p = v3_dir / fname
        if p.exists():
            train_summaries[k_name] = json.loads(p.read_text(encoding="utf-8"))
    p0_diag = None
    if (v3_dir / "p0_k8_diagnostics.json").exists():
        p0_diag = json.loads((v3_dir / "p0_k8_diagnostics.json").read_text(encoding="utf-8"))

    out_eval: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "legalize_counts": {k: dict(v) for k, v in leg_counts.items()},
        "flow_k8_cpu_p50_ms": {k: round(float(np.median(v)), 2) for k, v in lat_ms.items()},
        "train_summaries": train_summaries,
        "p0_diag_baseline": p0_diag,
    }

    for mode in ("legacy", "strict"):
        human_rows = [e[mode]["human"] for e in routed_entries]
        relaxed_rows = [e[mode]["relaxed"] for e in routed_entries]
        models_out: Dict[str, Any] = {}
        top2_by_model: Dict[str, List[Dict[str, Any]]] = {}
        for mkey in list(work_items[0]["model_cands"].keys()):
            ms = summarize_model_on_mode(routed_entries, mkey, mode, relaxed_critic_scores=relaxed_scores)
            top2_by_model[mkey] = ms.pop("_top2_rows")
            ms.pop("_oracle_rows")
            models_out[mkey] = ms

        mode_summary: Dict[str, Any] = {
            "human_gt": aggregate_suite_metrics(human_rows),
            "rust_relaxed": aggregate_suite_metrics(relaxed_rows),
            "models": models_out,
        }
        if "flow_ctmc" in top2_by_model and "flow_5d" in top2_by_model:
            mode_summary["boot_ctmc_vs_5d_cu"] = paired_board_bootstrap_ci(
                top2_by_model["flow_ctmc"], top2_by_model["flow_5d"], "copper_micro"
            )
        out_eval[mode] = mode_summary

    (v3_dir / "v3_stage12_eval.json").write_text(json.dumps(out_eval, indent=2, ensure_ascii=False), encoding="utf-8")
    write_stage12_report(REPORTS_DIR / "v3_stage12_eval.md", out_eval)

    for mode in ("legacy", "strict"):
        md = out_eval[mode]
        print(
            f"[Eval-V3 {mode.upper()}] Human={100*md['human_gt']['copper_resolved_ratio_micro']:.2f}% "
            f"RELAXED={100*md['rust_relaxed']['copper_resolved_ratio_micro']:.2f}%",
            flush=True,
        )
        for mkey, mm in md["models"].items():
            ca = mm["critic_audit"]
            print(
                f"  {mkey:10s}: K1={100*mm['k1']['copper_resolved_ratio_micro']:.2f}% "
                f"Top1={100*mm['critic_top1']['copper_resolved_ratio_micro']:.2f}% "
                f"Top2={100*mm['critic_top2']['copper_resolved_ratio_micro']:.2f}% (vias={mm['critic_top2']['mean_vias']:.2f}) "
                f"Oracle={100*mm['oracle']['copper_resolved_ratio_micro']:.2f}% "
                f"HybTop2={100*mm['hybrid_top2']['copper_resolved_ratio_micro']:.2f}% | "
                f"CriticAcc={100*ca['non_tied_pairwise_acc']:.1f}% (Tier={100*ca['tier_pairwise_acc']:.1f}%) "
                f"ECE={ca['ece_10bin_raw']:.4f} TierTop2Rec={100*ca['best_tier_in_top2_recall']:.1f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
