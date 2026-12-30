"""Phase 3 Step 3C (Pure CPU): 4-Way Factorized Ablation + Joint Evaluation on Frozen `bench_100`.

Compares all 4 factorized combinations on the exact same 100 unseen `bench_100` fixtures (1,141 conns)
in BOTH `strict` (frozen anti-cheat) and `legacy` modes with paired board-clustered Bootstrap 95% CIs:
  1. Stage 2 Baseline:     V3 CTMC (Stage 2)      + Critic v2 (Stage 2)
  2. Critic-Only Upgrade:  V3 CTMC (Stage 2)      + Critic v2.5 DAgger (Phase 3)
  3. GRPO-Only Upgrade:    V3 CTMC-GRPO (Phase 3) + Critic v2 (Stage 2)
  4. Full Phase 3:         V3 CTMC-GRPO (Phase 3) + Critic v2.5 DAgger (Phase 3)
  (Plus V3 5D + Critic v2.5 DAgger, Human GT, and Rust RELAXED references!)

Writes strictly under Phase 3 paths (never overwrites Stage 2 artifacts/reports):
  - artifacts/v3_phase3/v3_phase3_eval.json
  - reports/v3_phase3_grpo_dagger.md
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
from src.eval_v3_stage12 import score_with_critic_v2_onnx
from src.layout_tensors import fixture_to_layout_sample
from src.model_flow_v3 import sample_flow_v3_ctmc_onnx
from src.rust_bridge import EdaCoreWorker
from src.v3_p0_diagnostics import _phys_rank_key, compute_critic_ranking_audit, snap_flow_output_checked


def _route_phase3_chunk(args_tuple: Tuple[int, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    _, items = args_tuple
    out: List[Dict[str, Any]] = []
    with EdaCoreWorker() as worker:
        assert worker.ping()
        for item in items:
            fx = item["fx"]
            spec = build_strict_eval_spec(fx)
            h_poses = poses_from_gt(fx)
            r_poses = run_relaxed_on_fixture(worker, fx)
            r_y = poses_to_mov_y(fx, r_poses)
            rec: Dict[str, Any] = {
                "idx": item["idx"],
                "fixture_id": fx["fixture_id"],
                "family": fx["family"],
                "relaxed_y_mov": r_y,
            }
            for mode in ("legacy", "strict"):
                sp = spec if mode == "strict" else None
                h_res = evaluate_placement_on_fixture(worker, fx, h_poses, mode=mode, strict_spec=sp)
                r_res = evaluate_placement_on_fixture(worker, fx, r_poses, mode=mode, strict_spec=sp)
                gens_out: Dict[str, List[Dict[str, Any]]] = {}
                for gname, (k_poses_list, k_meta_list) in item["gen_cands"].items():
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
                        rk["scores_by_critic"] = meta_k["scores_by_critic"]
                        rk["legalize_status"] = meta_k["status"]
                        rk["cand_k"] = meta_k["cand_k"]
                        k_res.append(rk)
                    gens_out[gname] = k_res
                rec[mode] = {"human": h_res, "relaxed": r_res, "gens": gens_out}
            out.append(rec)
    return out


def summarize_combo(
    routed_entries: List[Dict[str, Any]],
    gen_name: str,
    critic_name: str,
    mode: str,
    relaxed_scores_by_critic: Dict[str, List[float]],
) -> Dict[str, Any]:
    strict = mode == "strict"
    human_rows = [e[mode]["human"] for e in routed_entries]
    relaxed_rows = [e[mode]["relaxed"] for e in routed_entries]
    k1_rows, top1_rows, top2_rows, oracle_rows, hyb_top2_rows = [], [], [], [], []
    audit_entries = []
    tier_nt, tier_ok, top2_tier_hits = 0, 0, 0

    for i_fx, e in enumerate(routed_entries):
        raw_cands = e[mode]["gens"][gen_name]
        cands = []
        for c in raw_cands:
            cc = dict(c)
            cc["critic_score"] = float(c["scores_by_critic"][critic_name])
            cands.append(cc)
        audit_entries.append({mode: {"k_cands": cands}})
        k1_rows.append(cands[0])
        ord_c = sorted(range(len(cands)), key=lambda i: (-cands[i]["critic_score"], i))
        c_top1 = cands[ord_c[0]]
        c_top2 = max([cands[ord_c[0]], cands[ord_c[1]]], key=lambda x: _phys_rank_key(x, strict=strict))
        c_orc = max(cands, key=lambda x: _phys_rank_key(x, strict=strict))
        top1_rows.append(c_top1)
        top2_rows.append(c_top2)
        oracle_rows.append(c_orc)

        r_row = dict(e[mode]["relaxed"])
        r_row["critic_score"] = relaxed_scores_by_critic[critic_name][i_fx]
        pool = list(cands) + [r_row]
        ord_p = sorted(range(len(pool)), key=lambda i: (-pool[i]["critic_score"], i))
        hyb_top2_rows.append(max([pool[ord_p[0]], pool[ord_p[1]]], key=lambda x: _phys_rank_key(x, strict=strict)))

        tiers = [
            (1 if (c.get("strict_feasible_300um", False) if strict else c["zero_collision_300um"]) else 0, int(c["resolved_conns"]), -int(c["num_vias"]))
            for c in cands
        ]
        best_tier = max(tiers)
        best_tier_set = {idx for idx, tk in enumerate(tiers) if tk == best_tier}
        if ord_c[0] in best_tier_set or ord_c[1] in best_tier_set:
            top2_tier_hits += 1
        for a in range(len(cands)):
            for b in range(a + 1, len(cands)):
                if tiers[a] != tiers[b]:
                    tier_nt += 1
                    yt = 1.0 if tiers[a] > tiers[b] else 0.0
                    dt = float(cands[a]["critic_score"] - cands[b]["critic_score"])
                    if (dt > 0 and yt == 1.0) or (dt < 0 and yt == 0.0):
                        tier_ok += 1

    audit = compute_critic_ranking_audit(audit_entries, mode)
    audit["tier_non_tied_pairs"] = tier_nt
    audit["tier_pairwise_acc"] = round(tier_ok / max(1, tier_nt), 4)
    audit["best_tier_in_top2_recall"] = round(top2_tier_hits / max(1, len(routed_entries)), 4)

    return {
        "k1": aggregate_suite_metrics(k1_rows),
        "critic_top1": aggregate_suite_metrics(top1_rows),
        "critic_top2": aggregate_suite_metrics(top2_rows),
        "oracle": aggregate_suite_metrics(oracle_rows),
        "hybrid_top2": aggregate_suite_metrics(hyb_top2_rows),
        "critic_audit": audit,
        "boot_top2_vs_human_cu": paired_board_bootstrap_ci(top2_rows, human_rows, "copper_micro"),
        "boot_top2_vs_relaxed_cu": paired_board_bootstrap_ci(top2_rows, relaxed_rows, "copper_micro"),
        "boot_top2_vs_human_vias": paired_board_bootstrap_ci(top2_rows, human_rows, "mean_vias"),
        "boot_top2_vs_human_reward": paired_board_bootstrap_ci(top2_rows, human_rows, "reward_strict"),
        "boot_top2_vs_relaxed_reward": paired_board_bootstrap_ci(top2_rows, relaxed_rows, "reward_strict"),
        "boot_hyb_vs_human_cu": paired_board_bootstrap_ci(hyb_top2_rows, human_rows, "copper_micro"),
        "boot_hyb_vs_relaxed_cu": paired_board_bootstrap_ci(hyb_top2_rows, relaxed_rows, "copper_micro"),
        "_top2_rows": top2_rows,
        "_top1_rows": top1_rows,
    }


def write_phase3_report(report_path: Path, res: Dict[str, Any]) -> None:
    lines: List[str] = [
        "# V3 Phase 3 终局冲刺验收报告：`Critic DAgger Round 2` + 真黑盒 Rust `ROUTE3D` `LOO Flow-GRPO`",
        "",
        f"> 生成时间：`{res['timestamp_utc']}` | 评测环境：纯 CPU + 真 Rust `eda-core-cli.exe ROUTE3D` | 盲测集：`bench_100`（100 块未见仓库，1,141 连接）",
        "> 产物隔离：全部 Phase 3 检查点、ONNX 与 JSON 存放于 `artifacts/v3_phase3/`，阶段 2 资产零覆盖。",
        "",
    ]

    # 1. Training & ONNX contract summary + v2_test geometry anti-drift check
    c25 = res.get("train_summaries", {}).get("critic_v25", {})
    grpo = res.get("train_summaries", {}).get("flow_grpo", {})
    lines.extend(["## 1. Phase 3 训练摘要、ONNX 纯 Rust 契约与 `v2_test` 防漂移审计", ""])
    if c25:
        ox = c25.get("onnx_verification", {})
        va = c25.get("val_v3_all", {})
        vc = c25.get("val_v3_ctmc", {})
        sv = c25.get("test_synth", {})
        lines.extend(
            [
                f"- **`PCBLayoutCriticV25` (DAgger Round 2 + 飞线交叉/通道遮挡物理特征)**：`artifacts/v3_phase3/pcb_layout_critic_v25_dagger.onnx`",
                f"  - ONNX 契约：`{ox.get('size_mb', 0):.3f} MB`（< 5.0 MB）、Opset 17、违规 Op=`{len(ox.get('non_safe_ops', []))}`、PyTorch-ORT diff=`{ox.get('max_abs_diff_all', 0):.2e}`、内嵌校准温度 `T={c25.get('baked_temperature', 1.0):.3f}`",
                f"  - 留出 V3 DAgger Round 2 验证集：全候选非平局准确率 **`{100*va.get('non_tied_pairwise_acc',0):.2f}%`**（档位 `{100*va.get('tier_pairwise_acc',0):.2f}%`）、原生 `ECE={va.get('ece_10bin_raw',0):.4f}`、CTMC 最优档位 Top-2 召回 **`{100*vc.get('best_tier_in_top2_recall',0):.1f}%`**、合成 8 类缺陷 `SynAcc={100*sv.get('synth_pairwise_acc',0):.1f}%` / `NodeAUC={sv.get('macro_node_auc',0):.4f}`",
            ]
        )
    if grpo:
        ox = grpo.get("onnx_verification", {})
        tg_ref = grpo.get("test_geom_ref", {})
        tg_new = grpo.get("test_geom_grpo", {})
        vr0 = grpo.get("val_rust_ref", {}).get("mean_all", {})
        vr1 = grpo.get("val_rust_best", {}).get("mean_all", {})
        lines.extend(
            [
                f"- **`SubcircuitFlowPlacerV3-GRPO` (真黑盒 Linux Rust `ROUTE3D` 在线 `LOO Flow-GRPO`)**：`artifacts/v3_phase3/subcircuit_flow_v3_grpo.onnx`",
                f"  - 模式：`{grpo.get('mode')}` | 骨干：`{grpo.get('backbone')}` | 在线真路由轨迹数：`{grpo.get('total_online_routed_trajectories', 0)}` | 最佳步：`{grpo.get('best_grpo_step', 0)}/{grpo.get('outer_steps', 0)}` | 回滚次数：`{grpo.get('rollbacks', 0)}`",
                f"  - ONNX 契约：`{ox.get('size_mb', 0):.3f} MB`（< 9.0 MB）、Opset 17、违规 Op=`{len(ox.get('non_safe_ops', []))}`、PyTorch-ORT diff=`{ox.get('max_abs_diff_all', 0):.2e}`",
                f"  - 留出 `val` 真路由收益：Reward `{vr0.get('mean_reward_strict',0):+.4f} -> {vr1.get('mean_reward_strict',0):+.4f}` | Copper `{100*vr0.get('copper_micro',0):.2f}% -> {100*vr1.get('copper_micro',0):.2f}%` | Mean Vias `{vr0.get('mean_vias',0):.2f} -> {vr1.get('mean_vias',0):.2f}`",
                f"  - **`v2_test` 几何保真度防漂移核查（Ref -> GRPO）**：",
                f"    - Median Centroid Err：`{tg_ref.get('median_centroid_err_mm',0):.3f} mm -> {tg_new.get('median_centroid_err_mm',0):.3f} mm`（Δ `{tg_new.get('median_centroid_err_mm',0)-tg_ref.get('median_centroid_err_mm',0):+.3f} mm`）",
                f"    - Orient Cos Sim：`{tg_ref.get('orient_cos_sim',0):.4f} -> {tg_new.get('orient_cos_sim',0):.4f}` | Exact `z` Acc：`{100*tg_ref.get('z_exact_acc',0):.1f}% -> {100*tg_new.get('z_exact_acc',0):.1f}%` | Layer Acc：`{100*tg_ref.get('layer_acc',0):.1f}% -> {100*tg_new.get('layer_acc',0):.1f}%`",
            ]
        )
    lines.append("")

    # 2 & 3. Strict and Legacy 4-way factorized comparison tables
    for mode, title in (
        ("strict", "2. Frozen `strict` 口径：4 组单因子 + 联合终极消融（1,141 连接，防作弊冻结窗口/需求/参考焊盘）"),
        ("legacy", "3. `legacy` 口径：4 组单因子 + 联合终极消融（1,141 连接，兼容历史基线）"),
    ):
        md = res[mode]
        h = md["human_gt"]
        r = md["rust_relaxed"]
        c_base = md["combos"]["ctmc__critic_v2"]
        c_crit = md["combos"]["ctmc__critic_v25"]
        c_grpo = md["combos"]["grpo__critic_v2"]
        c_full = md["combos"]["grpo__critic_v25"]
        c_5d25 = md["combos"].get("f5d__critic_v25")

        lines.extend(
            [
                f"## {title}",
                "",
                "| 方案（均 K=8 Top-2 经 ROUTE3D 验真，另列 K1/Top-1/Oracle） | Zero-Coll (0.30mm) | OOU% | Copper% (Micro) | Resolved | 100% 板 | Mean Vias | Wire (mm) | Reward (Strict) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        rows = [
            ("Human Engineer GT", h),
            ("Rust `RELAXED`", r),
            ("(1) Stage 2 基线：`V3 CTMC + Critic v2` [Top-2]", c_base["critic_top2"]),
            ("(2) 仅升 Critic：`V3 CTMC + Critic v2.5 DAgger` [Top-2]", c_crit["critic_top2"]),
            ("(3) 仅升 GRPO：`V3 CTMC-GRPO + Critic v2` [Top-2]", c_grpo["critic_top2"]),
            ("**(4) 全套 Phase 3：`V3 CTMC-GRPO + Critic v2.5` [Top-2]**", c_full["critic_top2"]),
            ("  └─ Phase 3 [K=1 Single-Shot]", c_full["k1"]),
            ("  └─ Phase 3 [K=8 Critic Top-1]", c_full["critic_top1"]),
            ("  └─ Phase 3 [K=8 Oracle 上限]", c_full["oracle"]),
            ("  └─ Phase 3 + RELAXED [Hybrid Top-2]", c_full["hybrid_top2"]),
        ]
        if c_5d25 is not None:
            rows.append(("(参照) `V3 5D Fixed + Critic v2.5 DAgger` [Top-2]", c_5d25["critic_top2"]))
            rows.append(("  └─ `V3 5D + Critic v2.5` + RELAXED [Hybrid Top-2]", c_5d25["hybrid_top2"]))

        for name, m in rows:
            lines.append(
                f"| {name} | {100*m['zero_collision_300um_rate']:.1f}% | {100*m['out_of_usable_rate']:.1f}% | "
                f"**{100*m['copper_resolved_ratio_micro']:.2f}%** | {m['resolved_conns']}/{m['total_conns']} | "
                f"{100*m['full_100pct_routed_rate']:.1f}% | **{m['mean_vias']:.2f}** | {m['mean_wirelength_mm']:.2f} | "
                f"{m['mean_reward_strict']:+.4f} |"
            )

        # Factorized gain breakdown + Bootstrap 95% CI + Critic blind audit
        d_crit_cu = 100.0 * (c_crit["critic_top2"]["copper_resolved_ratio_micro"] - c_base["critic_top2"]["copper_resolved_ratio_micro"])
        d_crit_vias = c_crit["critic_top2"]["mean_vias"] - c_base["critic_top2"]["mean_vias"]
        d_grpo_cu = 100.0 * (c_grpo["critic_top2"]["copper_resolved_ratio_micro"] - c_base["critic_top2"]["copper_resolved_ratio_micro"])
        d_grpo_vias = c_grpo["critic_top2"]["mean_vias"] - c_base["critic_top2"]["mean_vias"]
        d_full_cu = 100.0 * (c_full["critic_top2"]["copper_resolved_ratio_micro"] - c_base["critic_top2"]["copper_resolved_ratio_micro"])
        d_full_vias = c_full["critic_top2"]["mean_vias"] - c_base["critic_top2"]["mean_vias"]

        bh_cu = c_full["boot_top2_vs_human_cu"]
        br_cu = c_full["boot_top2_vs_relaxed_cu"]
        bh_v = c_full["boot_top2_vs_human_vias"]
        bh_r = c_full["boot_top2_vs_human_reward"]
        br_r = c_full["boot_top2_vs_relaxed_reward"]

        ca_base = c_base["critic_audit"]
        ca_crit = c_crit["critic_audit"]
        ca_full = c_full["critic_audit"]

        lines.extend(
            [
                "",
                f"### 单因子收益拆解与板聚类 Bootstrap 95% CI（`{mode}`）",
                f"- **仅升 Critic v2.5 DAgger 净收益 (`(2) - (1)`)**：Copper `{d_crit_cu:+.2f}%` | Mean Vias `{d_crit_vias:+.2f}` | 盲测真实路由准确率 `{100*ca_base['non_tied_pairwise_acc']:.2f}% -> {100*ca_crit['non_tied_pairwise_acc']:.2f}%` | 原生 ECE `{ca_base['ece_10bin_raw']:.4f} -> {ca_crit['ece_10bin_raw']:.4f}` | 最优档位 Top-2 召回 `{100*ca_base['best_tier_in_top2_recall']:.1f}% -> {100*ca_crit['best_tier_in_top2_recall']:.1f}%`",
                f"- **仅升在线 Rust `LOO Flow-GRPO` 净收益 (`(3) - (1)`)**：Copper `{d_grpo_cu:+.2f}%` | Mean Vias `{d_grpo_vias:+.2f}` | K=1 Copper `{100*c_base['k1']['copper_resolved_ratio_micro']:.2f}% -> {100*c_grpo['k1']['copper_resolved_ratio_micro']:.2f}%`（K1 Vias `{c_base['k1']['mean_vias']:.2f} -> {c_grpo['k1']['mean_vias']:.2f}`）",
                f"- **全套 Phase 3 (`(4)`) 联合净收益 (`(4) - (1)`)**：Copper `{d_full_cu:+.2f}%` | Mean Vias `{d_full_vias:+.2f}` | 盲测 Critic v2.5 准确率 **`{100*ca_full['non_tied_pairwise_acc']:.2f}%`**（档位 **`{100*ca_full['tier_pairwise_acc']:.2f}%`**）、原生 **ECE=`{ca_full['ece_10bin_raw']:.4f}`**（校准=`{ca_full['ece_10bin_temp_calibrated']:.4f}`）、最优档位 Top-2 召回 **`{100*ca_full['best_tier_in_top2_recall']:.1f}%`**（精确召回 `{100*ca_full['best_in_top2_recall']:.1f}%`）",
                f"- **全套 Phase 3 vs Human GT (Bootstrap 95% CI)**：Copper `{100*bh_cu['point_delta']:+.2f}%` `[{100*bh_cu['ci95_low']:+.2f}%, {100*bh_cu['ci95_high']:+.2f}%]` | Vias `{bh_v['point_delta']:+.2f}` `[{bh_v['ci95_low']:+.2f}, {bh_v['ci95_high']:+.2f}]` | Reward `{bh_r['point_delta']:+.4f}` `[{bh_r['ci95_low']:+.4f}, {bh_r['ci95_high']:+.4f}]`",
                f"- **全套 Phase 3 vs Rust `RELAXED` (Bootstrap 95% CI)**：Copper `{100*br_cu['point_delta']:+.2f}%` `[{100*br_cu['ci95_low']:+.2f}%, {100*br_cu['ci95_high']:+.2f}%]` | Reward `{br_r['point_delta']:+.4f}` `[{br_r['ci95_low']:+.4f}, {br_r['ci95_high']:+.4f}]`",
                "",
            ]
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 4-way factorized evaluation on bench_100 (strict & legacy).")
    parser.add_argument("--v3-dir", type=str, default=str(ARTIFACTS_DIR / "v3"))
    parser.add_argument("--p3-dir", type=str, default=str(ARTIFACTS_DIR / "v3_phase3"))
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--damped-alpha", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    t0 = time.perf_counter()
    v3_dir = Path(args.v3_dir)
    p3_dir = Path(args.p3_dir)

    ctmc_sess = _make_ort_cpu_session(v3_dir / "subcircuit_flow_v3_ctmc.onnx", threads=1)
    grpo_sess = _make_ort_cpu_session(p3_dir / "subcircuit_flow_v3_grpo.onnx", threads=1)
    f5d_path = v3_dir / "subcircuit_flow_v3_5d_baseline.onnx"
    f5d_sess = _make_ort_cpu_session(f5d_path, threads=1) if f5d_path.exists() else None

    critic_v2_sess = _make_ort_cpu_session(v3_dir / "pcb_layout_critic_v2.onnx", threads=1)
    critic_v25_sess = _make_ort_cpu_session(p3_dir / "pcb_layout_critic_v25_dagger.onnx", threads=1)
    critics = {"critic_v2": critic_v2_sess, "critic_v25": critic_v25_sess}

    gps_onnx = resolve_v2_onnx_path()
    with (DATA_DIR / "bench_100_fixtures.pkl").open("rb") as f:
        fixtures: List[Dict[str, Any]] = pickle.load(f)
    samples = [fixture_to_layout_sample(fx) for fx in fixtures]
    attach_gps_priors_to_bench_fixtures(fixtures, samples, gps_onnx)
    print(f"[Eval-Phase3] Generating K={args.k} candidates across CTMC / GRPO / 5D on {len(fixtures)} bench_100 fixtures...", flush=True)

    leg_counts: Dict[str, Counter[str]] = defaultdict(Counter)
    work_items: List[Dict[str, Any]] = []
    same_q = max(1, (args.k * 3) // 4)

    for idx, (fx, samp) in enumerate(zip(fixtures, samples)):
        gen_cands: Dict[str, Tuple[List[List[Dict[str, Any]]], List[Dict[str, Any]]]] = {}

        for gname, gsess in (("ctmc", ctmc_sess), ("grpo", grpo_sess)):
            y_k, _ = sample_flow_v3_ctmc_onnx(
                gsess,
                samp,
                k=args.k,
                steps=args.steps,
                unmask_steps=12,
                seed=1000 + idx,
                same_layer_quota=same_q,
                fx_for_damped_proj=fx if args.damped_alpha > 0.0 else None,
                damped_alpha=args.damped_alpha,
            )
            k_poses, k_meta = [], []
            for ki in range(args.k):
                poses_k, y_leg_k, leg_info = snap_flow_output_checked(
                    fx, y_k[ki], legalize=True, enforce_polarity=True,
                    force_anchor_layer=(ki < same_q), enforce_chains=True,
                )
                leg_counts[gname][leg_info["status"]] += 1
                scores_c = {cn: score_with_critic_v2_onnx(csess, samp, y_leg_k)[0] for cn, csess in critics.items()}
                k_poses.append(poses_k)
                k_meta.append({**leg_info, "scores_by_critic": scores_c, "cand_k": ki})
            gen_cands[gname] = (k_poses, k_meta)

        if f5d_sess is not None:
            y_k5 = sample_flow_onnx_heun_k(f5d_sess, samp, k=args.k, steps=args.steps, seed=1000 + idx)
            k_poses, k_meta = [], []
            for ki in range(args.k):
                poses_k, y_leg_k, leg_info = snap_flow_output_checked(
                    fx, y_k5[ki], legalize=True, enforce_polarity=True,
                    force_anchor_layer=(ki < same_q), enforce_chains=True,
                )
                leg_counts["f5d"][leg_info["status"]] += 1
                scores_c = {cn: score_with_critic_v2_onnx(csess, samp, y_leg_k)[0] for cn, csess in critics.items()}
                k_poses.append(poses_k)
                k_meta.append({**leg_info, "scores_by_critic": scores_c, "cand_k": ki})
            gen_cands["f5d"] = (k_poses, k_meta)

        work_items.append({"idx": idx, "fx": fx, "gen_cands": gen_cands})

    print(
        f"[Eval-Phase3] Candidate gen + dual-Critic scoring done in {time.perf_counter()-t0:.1f}s "
        f"| legalize={ {k: dict(v) for k, v in leg_counts.items()} }. Routing ALL via Rust ROUTE3D ({args.workers} workers)...",
        flush=True,
    )

    n_w = max(1, min(args.workers, len(work_items)))
    chunks = [(w, work_items[w::n_w]) for w in range(n_w)]
    routed_entries: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
        for rc in ex.map(_route_phase3_chunk, chunks):
            routed_entries.extend(rc)
    routed_entries.sort(key=lambda x: x["idx"])

    relaxed_scores = {
        cn: [score_with_critic_v2_onnx(csess, samples[e["idx"]], e["relaxed_y_mov"])[0] for e in routed_entries]
        for cn, csess in critics.items()
    }

    train_summaries: Dict[str, Any] = {}
    for k_name, fname in (("critic_v25", "critic_v25_dagger_metrics.json"), ("flow_grpo", "flow_v3_grpo_metrics.json")):
        p = p3_dir / fname
        if p.exists():
            train_summaries[k_name] = json.loads(p.read_text(encoding="utf-8"))

    out_eval: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "legalize_counts": {k: dict(v) for k, v in leg_counts.items()},
        "train_summaries": train_summaries,
    }

    combo_specs = [
        ("ctmc", "critic_v2"),
        ("ctmc", "critic_v25"),
        ("grpo", "critic_v2"),
        ("grpo", "critic_v25"),
    ]
    if f5d_sess is not None:
        combo_specs.append(("f5d", "critic_v25"))

    for mode in ("strict", "legacy"):
        human_rows = [e[mode]["human"] for e in routed_entries]
        relaxed_rows = [e[mode]["relaxed"] for e in routed_entries]
        combos_out: Dict[str, Any] = {}
        top2_map: Dict[str, List[Dict[str, Any]]] = {}
        for gname, cname in combo_specs:
            ckey = f"{gname}__{cname}"
            cs = summarize_combo(routed_entries, gname, cname, mode, relaxed_scores)
            top2_map[ckey] = cs.pop("_top2_rows")
            cs.pop("_top1_rows")
            combos_out[ckey] = cs

        out_eval[mode] = {
            "human_gt": aggregate_suite_metrics(human_rows),
            "rust_relaxed": aggregate_suite_metrics(relaxed_rows),
            "combos": combos_out,
            "boot_phase3_vs_stage2_cu": paired_board_bootstrap_ci(
                top2_map["grpo__critic_v25"], top2_map["ctmc__critic_v2"], "copper_micro"
            ),
            "boot_phase3_vs_stage2_vias": paired_board_bootstrap_ci(
                top2_map["grpo__critic_v25"], top2_map["ctmc__critic_v2"], "mean_vias"
            ),
        }

    (p3_dir / "v3_phase3_eval.json").write_text(json.dumps(out_eval, indent=2, ensure_ascii=False), encoding="utf-8")
    write_phase3_report(REPORTS_DIR / "v3_phase3_grpo_dagger.md", out_eval)

    for mode in ("strict", "legacy"):
        md = out_eval[mode]
        print(
            f"[Phase3 {mode.upper()}] Human={100*md['human_gt']['copper_resolved_ratio_micro']:.2f}% (vias={md['human_gt']['mean_vias']:.2f}) | "
            f"RELAXED={100*md['rust_relaxed']['copper_resolved_ratio_micro']:.2f}% (vias={md['rust_relaxed']['mean_vias']:.2f})",
            flush=True,
        )
        for ckey, cm in md["combos"].items():
            ca = cm["critic_audit"]
            print(
                f"  {ckey:18s}: K1={100*cm['k1']['copper_resolved_ratio_micro']:.2f}% "
                f"Top1={100*cm['critic_top1']['copper_resolved_ratio_micro']:.2f}% "
                f"Top2={100*cm['critic_top2']['copper_resolved_ratio_micro']:.2f}% (vias={cm['critic_top2']['mean_vias']:.2f}) "
                f"Oracle={100*cm['oracle']['copper_resolved_ratio_micro']:.2f}% | "
                f"CritAcc={100*ca['non_tied_pairwise_acc']:.1f}% (Tier={100*ca['tier_pairwise_acc']:.1f}%) "
                f"ECE={ca['ece_10bin_raw']:.4f} TierTop2={100*ca['best_tier_in_top2_recall']:.1f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
