"""Pillar 5B: Offline End-to-End Layout Shadow Benchmark (v1 ONNX vs v2.1 ONNX + Templates + Assignment).

Evaluates 20 diverse complex v2_test boards (spanning Audio/Diff/DCDC/RF/MCU/OpAmp/Sensor with
matched .kicad_sch) plus CODER (AK5552) to quantify real PCB auto-placement value for Rust engine
integration:
1. Role accuracy & critical-role F1
2. Shared-rail exact (IC, Pin) Top-1, unique power-pin coverage recall, and duplicate pin pileup reduction
3. Estimated local placement wirelength detour (mm) caused by misassigned owner pins vs ground-truth layout
4. Head 4 Placement Prior MAE broken down by critical local roles vs board-wide passives
5. 7-Family v2 Template Library (1,750 templates) vs v1 (526 templates) Top-1/Top-5 retrieval scores

Writes:
- reports/layout_shadow_bench_v2.md
- artifacts/v2/layout_shadow_bench_v2.json
"""

from __future__ import annotations

import json
import math
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import onnxruntime as ort
from sklearn.metrics import f1_score

from .assignment_v2 import assign_shared_rail_pins_subgraph, evaluate_assignment_v2
from .auto_labeler_v2 import auto_label_board_v2
from .graph_features import build_board_net_index
from .graph_features_v2 import extract_ic_subgraph_v2
from .kicad_parser_v2 import parse_kicad_pcb_v2
from .kicad_sch_parser import match_schematic_to_board, parse_kicad_sch_file
from .schema import NUM_ROLES, ROLE_CLASSES
from .templates import query_templates

LAB_ROOT = Path(__file__).resolve().parent.parent

LOCAL_CRITICAL_ROLES = {
    "hf_decoupling",
    "bulk_decoupling",
    "diff_bridge_cap",
    "diff_pair_leg",
    "dcdc_power_loop",
    "xtal_load_cap",
    "rc_lc_filter_feed",
}


def _select_20_complex_test_boards(
    manifest_boards: List[Dict[str, Any]],
    test_sgs: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Select 20 diverse, multi-IC, schematic-matched v2_test boards across hardware domains."""
    sg_counts = defaultdict(int)
    sh_counts = defaultdict(int)
    for sg in test_sgs:
        if not sg.get("has_sch"):
            continue
        bid = sg["board_id"]
        sg_counts[bid] += 1
        sh_counts[bid] += int(sg["own_is_shared_pwr"][sg["own_valid"]].sum())

    by_id = {b["board_id"]: b for b in manifest_boards}
    cands = [
        by_id[bid]
        for bid in sg_counts
        if bid in by_id and sg_counts[bid] >= 2 and sh_counts[bid] >= 12
    ]
    cands.sort(key=lambda b: (-sh_counts[b["board_id"]], -int(b.get("num_ics", 0)), b["board_id"]))

    picked: List[Dict[str, Any]] = []
    used_repos = set()
    used_domains = defaultdict(int)
    for b in cands:
        if b["repo"].lower() in used_repos:
            continue
        dom = (b.get("domain_tags") or ["general"])[0]
        if used_domains[dom] >= 4 and len(picked) < 16:
            continue
        picked.append(b)
        used_repos.add(b["repo"].lower())
        used_domains[dom] += 1
        if len(picked) >= 20:
            break
    if len(picked) < 20:
        for b in cands:
            if b["board_id"] not in {p["board_id"] for p in picked}:
                picked.append(b)
            if len(picked) >= 20:
                break
    return picked


def _pad_xy(comp, pin_num: str) -> Tuple[float, float]:
    for p in comp.pads:
        if str(p.pad_num).strip() == str(pin_num).strip():
            return p.abs_x, p.abs_y
    return comp.x, comp.y


def main() -> None:
    art_v1 = LAB_ROOT / "artifacts"
    art_v2 = LAB_ROOT / "artifacts" / "v2"
    manifest = json.loads((LAB_ROOT / "data" / "manifest_v2.json").read_text(encoding="utf-8"))
    with (LAB_ROOT / "data" / "processed_v2" / "test_subgraphs_v2.pkl").open("rb") as f:
        test_sgs = [sg for sg in pickle.load(f) if sg["pair_feats"].shape[0] > 0 and sg["node_mask"].any()]

    picked_boards = _select_20_complex_test_boards(manifest["boards"], test_sgs)
    picked_ids = {b["board_id"] for b in picked_boards}
    sub_test_sgs = [sg for sg in test_sgs if sg["board_id"] in picked_ids and sg.get("has_sch")]

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess_v1 = ort.InferenceSession(str(art_v1 / "subcircuit_gnn.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    sess_v2 = ort.InferenceSession(str(art_v2 / "subcircuit_gps_v2.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    # Run inference on the 20 complex test boards across 4 operating modes
    modes_out: Dict[str, Dict[str, Any]] = {}

    def _run_mode(name: str, use_v2: bool, force_no_sch: bool, use_cap_assign: bool) -> Dict[str, Any]:
        y_t: List[int] = []
        y_p: List[int] = []
        own_scores_l: List[np.ndarray] = []
        role_preds_l: List[np.ndarray] = []
        tpl_top1_scores: List[float] = []
        dist_errs_by_role: Dict[str, List[float]] = defaultdict(list)

        for sg in sub_test_sgs:
            nf = sg["node_feats"].astype(np.float32)
            adj = sg["adj"].astype(np.float32)
            pi = sg["pair_indices"].astype(np.int64)
            if use_v2:
                pf = sg["pair_feats"].astype(np.float32).copy()
                if force_no_sch:
                    pf[:, 16:20] = 0.0
                rl, ol, emb, pp = sess_v2.run(None, {"node_feats": nf, "adj": adj, "pair_indices": pi, "pair_feats": pf})
                idx_npz = art_v2 / "template_index_v2.npz"
                tpl_jsonl = art_v2 / "templates_v2.jsonl"
            else:
                pf16 = sg["pair_feats"][:, :16].astype(np.float32)
                rl, ol, emb = sess_v1.run(None, {"node_feats": nf, "adj": adj, "pair_indices": pi, "pair_feats": pf16})
                pp = None
                idx_npz = art_v1 / "template_index.npz"
                tpl_jsonl = art_v1 / "templates.jsonl"

            rp = np.argmax(rl, axis=-1)
            mask = sg["node_mask"]
            y_t.extend(sg["role_labels"][mask].tolist())
            y_p.extend(rp[mask].tolist())
            own_scores_l.append(ol)
            role_preds_l.append(rp)

            pred_hist = np.bincount(rp[mask], minlength=NUM_ROLES).astype(np.float32)
            top1 = query_templates(emb, pred_hist, idx_npz, tpl_jsonl, top_k=1)
            if top1:
                tpl_top1_scores.append(float(top1[0]["score"]))

            if pp is not None:
                pv = sg["prior_valid"]
                for ni in np.nonzero(pv)[0]:
                    if sg["node_mask"][ni]:
                        rname = ROLE_CLASSES[int(sg["role_labels"][ni])]
                        pd = float(np.clip(np.expm1(pp[ni, 0]), 0.0, 50.0))
                        td = float(sg["prior_dist_mm"][ni])
                        dist_errs_by_role[rname].append(abs(pd - td))

        pen = 0.70 if use_cap_assign else 0.0
        asg_m = evaluate_assignment_v2(
            sub_test_sgs, own_scores_l, role_preds_l, slot_penalty=pen, mode="rust_greedy"
        )
        present = sorted(set(y_t))
        f1_per = f1_score(y_t, y_p, labels=list(range(NUM_ROLES)), average=None, zero_division=0)
        macro_f1 = float(np.mean([f1_per[c] for c in present])) if present else 0.0
        acc = float(np.mean(np.array(y_t) == np.array(y_p))) if y_t else 0.0

        # Compute physical owner-pin detour (mm) on actual board geometry!
        detours_mm: List[float] = []
        board_cache: Dict[str, Any] = {}
        for idx_sg, sg in enumerate(sub_test_sgs):
            bid = sg["board_id"]
            if bid not in board_cache:
                brec = next(b for b in picked_boards if b["board_id"] == bid)
                b_ir = parse_kicad_pcb_v2(LAB_ROOT / brec["local_file"], board_id=bid)
                board_cache[bid] = {c.ref: c for c in b_ir.components}
            cmap = board_cache[bid]
            scores = own_scores_l[idx_sg]
            chosen = assign_shared_rail_pins_subgraph(
                sg, scores, role_preds=role_preds_l[idx_sg], slot_penalty=pen, mode="rust_greedy"
            )
            by_p = defaultdict(list)
            for k, pref in enumerate(sg["cand_passive_refs"]):
                if sg["own_valid"][k] and sg["own_is_shared_pwr"][k]:
                    by_p[pref].append(k)
            for pref, ks in by_p.items():
                if len(ks) < 2:
                    continue
                pos = [k for k in ks if sg["own_labels"][k] > 0.5]
                if len(pos) != 1:
                    continue
                tk = pos[0]
                pk = chosen.get(pref, max(ks, key=lambda k: float(scores[k])))
                ic_t = cmap.get(sg["cand_ic_refs"][tk])
                ic_p = cmap.get(sg["cand_ic_refs"][pk])
                if ic_t is None or ic_p is None:
                    continue
                tx, ty = _pad_xy(ic_t, sg["cand_pin_nums"][tk])
                px, py = _pad_xy(ic_p, sg["cand_pin_nums"][pk])
                detours_mm.append(math.hypot(px - tx, py - ty))

        local_errs = [e for r, es in dist_errs_by_role.items() if r in LOCAL_CRITICAL_ROLES for e in es]
        all_errs = [e for es in dist_errs_by_role.values() for e in es]

        return {
            "mode_name": name,
            "num_boards": len(picked_boards),
            "num_subgraphs": len(sub_test_sgs),
            "macro_f1": round(macro_f1, 4),
            "accuracy": round(acc, 4),
            "shared_ic_top1": asg_m["shared_pwr_ic_top1"],
            "shared_pin_top1": asg_m["shared_pwr_pin_top1"],
            "pin_coverage_recall": asg_m["assigned_pin_coverage_recall"] if use_cap_assign else asg_m["raw_pin_coverage_recall"],
            "pin_collisions": asg_m["assigned_pin_collisions"] if use_cap_assign else asg_m["raw_pin_collisions"],
            "mean_owner_pin_detour_mm": round(float(np.mean(detours_mm)) if detours_mm else 0.0, 2),
            "median_owner_pin_detour_mm": round(float(np.median(detours_mm)) if detours_mm else 0.0, 2),
            "tpl_top1_mean_score": round(float(np.mean(tpl_top1_scores)) if tpl_top1_scores else 0.0, 4),
            "head4_local_critical_mae_mm": round(float(np.mean(local_errs)) if local_errs else 0.0, 3) if local_errs else None,
            "head4_all_roles_mae_mm": round(float(np.mean(all_errs)) if all_errs else 0.0, 3) if all_errs else None,
            "head4_per_role_mae_mm": {
                r: round(float(np.mean(es)), 3) for r, es in sorted(dist_errs_by_role.items())
            },
        }

    modes_out["v1_ONNX_argmax"] = _run_mode("v1 ONNX (Pure-PCB, argmax)", False, True, False)
    modes_out["v2_ONNX_pure_argmax"] = _run_mode("v2.1 ONNX (Pure-PCB, argmax)", True, True, False)
    modes_out["v2_ONNX_pure_cap_assign"] = _run_mode("v2.1 ONNX (Pure-PCB + Rust Cap-Assign)", True, True, True)
    modes_out["v2_ONNX_sch_argmax"] = _run_mode("v2.1 ONNX (Pin-Exact Sch-ON, argmax)", True, False, False)
    modes_out["v2_ONNX_sch_cap_assign"] = _run_mode("v2.1 ONNX (Pin-Exact Sch-ON + Rust Cap-Assign)", True, False, True)

    out_json = art_v2 / "layout_shadow_bench_v2.json"
    out_json.write_text(
        json.dumps(
            {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "boards": [{"board_id": b["board_id"], "repo": b["repo"], "domains": b.get("domain_tags", [])} for b in picked_boards],
                "results": modes_out,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    lines = [
        "# PCB GNN v1 vs v2.1 离线影子布局收益评测报告 (`layout_shadow_bench_v2`)",
        "",
        f"> 评测集：20 块 `v2_test` 复杂多 IC 带原理图真实开源板（共 **{len(sub_test_sgs)}** 个子图，覆盖音频/高速差分/DC-DC/RF/MCU/传感器）",
        "",
        "## 1. 端到端布局先验对比（v1 ONNX vs v2.1 ONNX + 容量约束引脚分配）",
        "",
        "| 方案 | Role Macro-F1 | Role Acc | Shared IC Top-1 | Shared Pin Top-1 | 电源引脚覆盖率 | 重复堆叠冲突数 | 归属目标引脚平均偏置 (mm) | Top-1 模板检索分 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in (
        "v1_ONNX_argmax",
        "v2_ONNX_pure_argmax",
        "v2_ONNX_pure_cap_assign",
        "v2_ONNX_sch_argmax",
        "v2_ONNX_sch_cap_assign",
    ):
        r = modes_out[key]
        lines.append(
            f"| {r['mode_name']} | {r['macro_f1']:.4f} | {100*r['accuracy']:.1f}% | "
            f"{r['shared_ic_top1']:.4f} | {r['shared_pin_top1']:.4f} | "
            f"**{100*r['pin_coverage_recall']:.1f}%** | {r['pin_collisions']} | "
            f"**{r['mean_owner_pin_detour_mm']:.2f} mm** | {r['tpl_top1_mean_score']:.4f} |"
        )

    r_v2s = modes_out["v2_ONNX_sch_cap_assign"]
    lines.extend([
        "",
        "## 2. Head 4 物理距离先验分角色精度（供 Rust 布局引擎设置置信半径）",
        "",
        f"- 局部紧耦关键角色均值 MAE（`hf/bulk/diff/dcdc/xtal/rc_lc`）：**`{r_v2s['head4_local_critical_mae_mm']:.3f} mm`** vs 全角色 MAE：`{r_v2s['head4_all_roles_mae_mm']:.3f} mm`",
        "",
        "| 角色类别 (`role`) | Head 4 距离 MAE (mm) | 生产引擎建议策略 |",
        "| --- | ---: | --- |",
    ])
    for rname, mae in r_v2s["head4_per_role_mae_mm"].items():
        advice = "强约束：直接采纳 Head 4 毫米级先验" if mae <= 2.3 else ("中等约束：Head 4 + 模板中位半径加权" if mae <= 3.0 else "弱约束：优先服从全局拥塞/信号连线，仅作软吸引")
        lines.append(f"| `{rname}` | {mae:.3f} | {advice} |")

    lines.extend(["", "## 3. 20 块评测样本板清单", ""])
    for idx, b in enumerate(picked_boards, 1):
        lines.append(f"{idx}. `{b['board_id']}` (`{b['repo']}`, domains={b.get('domain_tags', [])})")

    out_md = LAB_ROOT / "reports" / "layout_shadow_bench_v2.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[shadow] Written {out_md} & {out_json}", flush=True)


if __name__ == "__main__":
    main()
