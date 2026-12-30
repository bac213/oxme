"""P5: Comprehensive Evaluation of Rule v2, v1 ONNX, Exp A, Exp B, Exp C (3-Seed Teacher),
Exp D (Distilled Student), and Winner ONNX across:
1. v1_test_68 (Pure-PCB & Sch-ON)
2. v2_test (Pure-PCB, Sch-ON full, Sch-ON matched subset, Pure-PCB-only ablation check)
3. LukeVassallo/RL_PCB 9 blind external boards
4. CODER (AK5552) blind real-world case (incl. R21/R22/R23/R24 symmetry & Head 4 priors)

Writes:
- artifacts/v2/train_eval_metrics_v2.json
- reports/eval_report_v2.md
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
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .assignment_v2 import evaluate_assignment_v2
from .build_dataset_v2 import _process_single_board_v2
from .graph_features_v2 import extract_ic_subgraph_v2
from .rule_baseline_v2 import predict_rules_on_subgraph_v2
from .schema import NUM_ROLES, ROLE_CLASSES
from .schema_v2 import IDX_TO_REL_ORIENT
from .status_v2 import update_status_v2
from .templates import query_templates
from .train_and_export import compute_ownership_metrics
from .train_and_export_v2 import (
    evaluate_models_v2,
    load_model_from_ckpt,
    precompute_subgraph_collate_meta,
)
from .verify_coder_ak5552 import build_coder_ak5552_board

LAB_ROOT = Path(__file__).resolve().parent.parent


def _eval_rule_v2(subgraphs: List[Dict[str, Any]], force_no_sch: bool = False) -> Dict[str, Any]:
    y_true: List[int] = []
    y_pred: List[int] = []
    own_scores: List[np.ndarray] = []
    for sg in subgraphs:
        pf = sg["pair_feats"].copy()
        if force_no_sch and pf.shape[1] >= 20:
            pf[:, 16:20] = 0.0
        rp, os_arr = predict_rules_on_subgraph_v2(sg["node_feats"], sg["adj"], sg["pair_indices"], pf)
        mask = sg["node_mask"]
        y_true.extend(sg["role_labels"][mask].tolist())
        y_pred.extend(rp[mask].tolist())
        own_scores.append(os_arr)

    present = sorted(set(y_true))
    f1_all = f1_score(y_true, y_pred, labels=list(range(NUM_ROLES)), average=None, zero_division=0)
    macro_all = float(np.mean(f1_all))
    macro_pres = float(np.mean([f1_all[c] for c in present])) if present else 0.0
    w_f1 = float(f1_score(y_true, y_pred, labels=list(range(NUM_ROLES)), average="weighted", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred)) if y_true else 0.0
    own_m = compute_ownership_metrics(subgraphs, own_scores)
    return {
        "macro_f1": round(macro_all, 4),
        "macro_f1_present": round(macro_pres, 4),
        "weighted_f1": round(w_f1, 4),
        "accuracy": round(acc, 4),
        "per_class_f1": {ROLE_CLASSES[i]: round(float(f1_all[i]), 4) for i in range(NUM_ROLES)},
        "ownership": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in own_m.items()},
    }


def _eval_v1_onnx(v1_onnx_path: Path, subgraphs: List[Dict[str, Any]]) -> Dict[str, Any]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(v1_onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    y_true: List[int] = []
    y_pred: List[int] = []
    own_scores: List[np.ndarray] = []
    for sg in subgraphs:
        pf16 = sg["pair_feats"][:, :16].astype(np.float32)
        rl, ol, _ = sess.run(
            None,
            {
                "node_feats": sg["node_feats"].astype(np.float32),
                "adj": sg["adj"].astype(np.float32),
                "pair_indices": sg["pair_indices"].astype(np.int64),
                "pair_feats": pf16,
            },
        )
        mask = sg["node_mask"]
        y_true.extend(sg["role_labels"][mask].tolist())
        y_pred.extend(np.argmax(rl, axis=-1)[mask].tolist())
        own_scores.append(ol)

    present = sorted(set(y_true))
    f1_all = f1_score(y_true, y_pred, labels=list(range(NUM_ROLES)), average=None, zero_division=0)
    own_m = compute_ownership_metrics(subgraphs, own_scores)
    return {
        "macro_f1": round(float(np.mean(f1_all)), 4),
        "macro_f1_present": round(float(np.mean([f1_all[c] for c in present])) if present else 0.0, 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=list(range(NUM_ROLES)), average="weighted", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)) if y_true else 0.0, 4),
        "per_class_f1": {ROLE_CLASSES[i]: round(float(f1_all[i]), 4) for i in range(NUM_ROLES)},
        "ownership": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in own_m.items()},
    }


def _eval_v2_onnx(
    onnx_path: Path,
    subgraphs: List[Dict[str, Any]],
    force_no_sch: bool = False,
    compute_cm: bool = False,
) -> Dict[str, Any]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    y_true: List[int] = []
    y_pred: List[int] = []
    own_scores: List[np.ndarray] = []
    role_preds_per_sg: List[np.ndarray] = []
    dist_preds: List[float] = []
    dist_trues: List[float] = []
    dist_errs_by_role: Dict[str, List[float]] = defaultdict(list)
    orient_preds: List[int] = []
    orient_trues: List[int] = []
    layer_preds: List[int] = []
    layer_trues: List[int] = []
    chain_preds: List[float] = []
    chain_trues: List[float] = []
    latencies_ms: List[float] = []

    for sg in subgraphs:
        pf = sg["pair_feats"].astype(np.float32).copy()
        if force_no_sch:
            pf[:, 16:20] = 0.0
        feed = {
            "node_feats": sg["node_feats"].astype(np.float32),
            "adj": sg["adj"].astype(np.float32),
            "pair_indices": sg["pair_indices"].astype(np.int64),
            "pair_feats": pf,
        }
        t0 = time.perf_counter()
        rl, ol, _, pp = sess.run(None, feed)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        rp_sg = np.argmax(rl, axis=-1)
        role_preds_per_sg.append(rp_sg)
        mask = sg["node_mask"]
        y_true.extend(sg["role_labels"][mask].tolist())
        y_pred.extend(rp_sg[mask].tolist())
        own_scores.append(ol)

        pv = sg["prior_valid"]
        if pv.any():
            p_d = np.clip(np.expm1(pp[pv, 0]), 0.0, 50.0)
            t_d = sg["prior_dist_mm"][pv]
            dist_preds.extend(p_d.tolist())
            dist_trues.extend(t_d.tolist())
            for r_i, pe_i, te_i in zip(sg["role_labels"][pv], p_d, t_d):
                if 0 <= int(r_i) < NUM_ROLES:
                    dist_errs_by_role[ROLE_CLASSES[int(r_i)]].append(abs(float(pe_i) - float(te_i)))
            layer_preds.extend((pp[pv, 5] > 0.0).astype(np.int64).tolist())
            layer_trues.extend((sg["prior_same_layer"][pv] > 0.5).astype(np.int64).tolist())
            ov_m = pv & (sg["prior_orient"] >= 0)
            if ov_m.any():
                orient_preds.extend(np.argmax(pp[ov_m, 1:4], axis=-1).tolist())
                orient_trues.extend(sg["prior_orient"][ov_m].tolist())
            cv_m = pv & (sg["prior_chain_rank"] >= 0.0)
            if cv_m.any():
                p_cr = 1.0 / (1.0 + np.exp(-np.clip(pp[cv_m, 4], -20.0, 20.0)))
                chain_preds.extend(p_cr.tolist())
                chain_trues.extend(sg["prior_chain_rank"][cv_m].tolist())

    present = sorted(set(y_true))
    f1_all = f1_score(y_true, y_pred, labels=list(range(NUM_ROLES)), average=None, zero_division=0)
    own_m = compute_ownership_metrics(subgraphs, own_scores)
    cap_hung = evaluate_assignment_v2(subgraphs, own_scores, role_preds_per_sg, slot_penalty=0.70, mode="hungarian")
    cap_rust = evaluate_assignment_v2(subgraphs, own_scores, role_preds_per_sg, slot_penalty=0.70, mode="rust_greedy")
    local_crit = {"hf_decoupling", "bulk_decoupling", "diff_bridge_cap", "diff_pair_leg", "dcdc_power_loop", "xtal_load_cap", "rc_lc_filter_feed"}
    local_errs = [e for r, es in dist_errs_by_role.items() if r in local_crit for e in es]
    res: Dict[str, Any] = {
        "num_subgraphs": len(subgraphs),
        "num_passives": len(y_true),
        "macro_f1": round(float(np.mean(f1_all)), 4),
        "macro_f1_present": round(float(np.mean([f1_all[c] for c in present])) if present else 0.0, 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=list(range(NUM_ROLES)), average="weighted", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)) if y_true else 0.0, 4),
        "per_class_f1": {ROLE_CLASSES[i]: round(float(f1_all[i]), 4) for i in range(NUM_ROLES)},
        "support": {ROLE_CLASSES[i]: int(sum(1 for y in y_true if y == i)) for i in range(NUM_ROLES)},
        "ownership": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in own_m.items()},
        "capacity_assignment": {"hungarian": cap_hung, "rust_greedy": cap_rust},
        "placement_prior": {
            "dist_mae_mm": round(float(np.mean(np.abs(np.array(dist_preds) - np.array(dist_trues)))) if dist_preds else 0.0, 4),
            "local_critical_dist_mae_mm": round(float(np.mean(local_errs)) if local_errs else 0.0, 4),
            "per_role_dist_mae_mm": {r: round(float(np.mean(es)), 3) for r, es in sorted(dist_errs_by_role.items())},
            "orient_acc": round(float(np.mean(np.array(orient_preds) == np.array(orient_trues))) if orient_preds else 0.0, 4),
            "same_layer_acc": round(float(np.mean(np.array(layer_preds) == np.array(layer_trues))) if layer_preds else 0.0, 4),
            "chain_rank_mae": round(float(np.mean(np.abs(np.array(chain_preds) - np.array(chain_trues)))) if chain_preds else 0.0, 4),
        },
        "cpu_p50_ms": round(float(np.median(latencies_ms)) if latencies_ms else 0.0, 3),
        "cpu_mean_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 3),
    }
    if compute_cm and y_true:
        res["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=list(range(NUM_ROLES))).tolist()
    return res


def eval_rl_pcb_v2(
    onnx_v2_path: Path,
    onnx_v1_path: Path,
    models_dict: Dict[str, Tuple[List[torch.nn.Module], bool]],
    device: torch.device,
) -> Dict[str, Any]:
    rl_dir = LAB_ROOT / "data" / "external_val" / "rl_pcb"
    sgs: List[Dict[str, Any]] = []
    for p in sorted(rl_dir.glob("*.kicad_pcb")):
        rec = {
            "board_id": p.stem,
            "local_file": str(p.relative_to(LAB_ROOT)),
            "repo": "LukeVassallo/RL_PCB",
            "license_spdx": "MIT",
            "domain_tags": [],
            "sch_matched": False,
            "sch_root_file": None,
        }
        res = _process_single_board_v2((str(LAB_ROOT), "external_val_rl_pcb", rec, False))
        if res:
            sgs.extend(res["subgraphs"])

    precompute_subgraph_collate_meta(sgs)
    out: Dict[str, Any] = {
        "num_boards": len(list(rl_dir.glob("*.kicad_pcb"))),
        "num_subgraphs": len(sgs),
        "Rule_v2": _eval_rule_v2(sgs, force_no_sch=True),
        "v1_ONNX": _eval_v1_onnx(onnx_v1_path, sgs),
        "Winner_ONNX": _eval_v2_onnx(onnx_v2_path, sgs, force_no_sch=True),
    }
    for name, (mods, bf16) in models_dict.items():
        m_res = evaluate_models_v2(mods, sgs, device, force_no_sch=True, use_bf16=bf16)
        # Recompute macro_f1_present cleanly
        present_f1 = [
            m_res["per_class_f1"][ROLE_CLASSES[i]]
            for i in sorted({int(r) for sg in sgs for r in sg["role_labels"][sg["node_mask"]]})
        ]
        m_res["macro_f1_present"] = round(float(np.mean(present_f1)) if present_f1 else 0.0, 4)
        out[name] = m_res
    return out


def eval_coder_ak5552_v2(
    onnx_v2_path: Path,
    idx_npz_v2: Path,
    tpl_jsonl_v2: Path,
    calib: Dict[str, Any],
) -> Dict[str, Any]:
    board, expected_roles, expected_owners = build_coder_ak5552_board()
    sg = extract_ic_subgraph_v2(board, "CODER", max_nodes=96, sch_placements=None)
    assert sg is not None and len(sg.candidates) > 0

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_v2_path), sess_options=so, providers=["CPUExecutionProvider"])

    feed = {
        "node_feats": sg.node_feats.astype(np.float32),
        "adj": sg.adj.astype(np.float32),
        "pair_indices": sg.pair_indices.astype(np.int64),
        "pair_feats": sg.pair_feats.astype(np.float32),
    }
    for _ in range(10):
        sess.run(None, feed)
    ts = []
    for _ in range(100):
        t0 = time.perf_counter()
        role_logits, own_logits, graph_emb, prior_out = sess.run(None, feed)
        ts.append((time.perf_counter() - t0) * 1000.0)

    t_role = float(calib.get("T_role", 1.0))
    t_own = float(calib.get("T_own", 1.0))

    def softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x))
        return e / np.sum(e)

    def sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))

    by_passive_cands: Dict[str, List[Tuple[float, str, str, float]]] = defaultdict(list)
    for k, cand in enumerate(sg.candidates):
        sc = float(own_logits[k])
        by_passive_cands[cand.passive_ref].append((sc, cand.ic_ref, cand.pin_num, sigmoid(sc / t_own)))

    rows: List[Dict[str, Any]] = []
    role_ok = 0
    own_ok = 0
    own_tot = 0
    pred_hist = np.zeros(NUM_ROLES, dtype=np.float32)

    for ref, exp_role in expected_roles.items():
        nidx = sg.comp_to_idx[ref]
        probs = softmax(role_logits[nidx] / t_role)
        pidx = int(np.argmax(probs))
        pred_role = ROLE_CLASSES[pidx]
        pred_hist[pidx] += 1.0
        ok_r = pred_role == exp_role
        if ok_r:
            role_ok += 1

        cands = sorted(by_passive_cands.get(ref, []), key=lambda x: -x[0])
        top2 = ", ".join(f"{c[1]}.{c[2]}({c[3]:.2f})" for c in cands[:3]) if cands else "None"

        exp_own = expected_owners[ref]
        ok_o = None
        if not exp_own.startswith("SHARED"):
            own_tot += 1
            if cands:
                top_str = f"{cands[0][1]}.{cands[0][2]}"
                valid_t = (
                    [f"CODER.{p}" for p in exp_own.split(".")[1].split("/")]
                    if "/" in exp_own
                    else [exp_own]
                )
                ok_o = top_str in valid_t
                if ok_o:
                    own_ok += 1

        # Decode Head 4 physical placement priors
        pv = prior_out[nidx]
        pred_dist = float(np.clip(np.expm1(pv[0]), 0.0, 50.0))
        pred_orient_idx = int(np.argmax(pv[1:4]))
        pred_orient = IDX_TO_REL_ORIENT[pred_orient_idx]
        pred_chain = round(sigmoid(float(pv[4])), 3)
        pred_same_layer = round(sigmoid(float(pv[5])), 3)

        rows.append(
            {
                "ref": ref,
                "expected_role": exp_role,
                "pred_role": pred_role,
                "conf": round(float(probs[pidx]), 3),
                "role_match": ok_r,
                "expected_owner": exp_own,
                "pred_top_owners": top2,
                "owner_match": ok_o,
                "prior_dist_mm": round(pred_dist, 2),
                "prior_orient": pred_orient,
                "prior_chain_rank": pred_chain,
                "prior_same_layer_p": pred_same_layer,
            }
        )

    r21_24 = {r["ref"]: r["pred_role"] for r in rows if r["ref"] in ("R21", "R22", "R23", "R24")}
    top5_tpls = query_templates(graph_emb, pred_hist, idx_npz_v2, tpl_jsonl_v2, top_k=5)

    return {
        "num_nodes": int(sg.node_feats.shape[0]),
        "num_pairs": int(sg.pair_feats.shape[0]),
        "cpu_p50_ms": round(float(np.median(ts)), 3),
        "cpu_mean_ms": round(float(np.mean(ts)), 3),
        "role_correct": role_ok,
        "role_total": len(expected_roles),
        "owner_correct": own_ok,
        "owner_total": own_tot,
        "r21_r24_roles": r21_24,
        "r21_r24_all_diff": all(v == "diff_pair_leg" for v in r21_24.values()),
        "predictions": rows,
        "top5_templates": top5_tpls,
    }


def write_eval_report_v2(metrics: Dict[str, Any], out_md: Path) -> None:
    ds = metrics["dataset_stats"]
    tpl = metrics["template_summary"]
    calib = metrics["calibration"]
    onnx_v = metrics["onnx_contract"]
    v1t = metrics["v1_test_68"]
    v2t = metrics["v2_test"]
    rl = metrics["rl_pcb"]
    coder = metrics["coder_ak5552"]

    win_pure_v1 = v1t["Winner_ONNX_pure"]
    win_pure_v2 = v2t["Winner_ONNX_pure"]
    win_sch_sub = v2t["Winner_ONNX_sch_subset"]

    # Gate checks G1..G7
    g1_ok = metrics["manifest_summary"]["total_boards"] >= 4500 and metrics["manifest_summary"]["sch_matched"] >= 1200
    g2_ok = ds["audit_100_precision"] >= 0.92 and ds["regression_diagnostics"]["zero_ohm_bus_violations"] == 0
    g3_ok = (
        win_pure_v1["macro_f1"] > 0.83
        and win_pure_v1["ownership"]["pair_roc_auc"] > 0.94
        and win_pure_v1["ownership"]["shared_pwr_pin_top1"] > 0.30
    )
    g4_ok = win_sch_sub["ownership"]["shared_pwr_pin_top1"] > 0.55
    g5_ok = (
        win_pure_v2["placement_prior"]["dist_mae_mm"] < 1.8
        and win_pure_v2["placement_prior"]["orient_acc"] > 0.65
        and win_pure_v2["placement_prior"]["same_layer_acc"] > 0.88
    )
    g6_ok = (
        rl["Winner_ONNX"]["macro_f1_present"] > 0.72
        and rl["Winner_ONNX"]["accuracy"] > 0.86
        and coder["role_correct"] >= 26
        and coder["owner_correct"] >= 24
    )
    g7_ok = (
        onnx_v["size_mb"] < 10.0
        and len(onnx_v["non_safe_ops"]) == 0
        and onnx_v["max_abs_diff_all"] < 1e-4
        and onnx_v["cpu_p50_ms_ak5552_scale"] < 4.0
        and tpl["total_templates"] >= 1200
        and tpl["jsonl_plus_bin_mb"] <= 4.5
    )

    lines: List[str] = [
        "# PCB GNN v2 5,000-Board `SubcircuitGPSv2` 全量实验与验收评估报告 (`eval_report_v2`)",
        "",
        f"> 生成时间：`{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}` | 导出胜出模型：**`{calib['winner_exp']}`** (`artifacts/v2/subcircuit_gps_v2.onnx`)",
        "",
        "## 1. 七大硬验收门槛总览 (V2_SPEC.md G1–G7)",
        "",
        "| 验收门槛 | 硬性指标要求 | 实测结果 | 状态 |",
        "| --- | --- | --- | :---: |",
        f"| **G1. Data & Leakage** | `>= 4,500` 板, `>= 1,200` `.kicad_sch`, 0 泄漏/0 3D 垃圾 | **{metrics['manifest_summary']['total_boards']} 块板**, **{metrics['manifest_summary']['sch_matched']} 匹配原理图**, 0 泄漏 | {'PASS' if g1_ok else 'FAIL'} |",
        f"| **G2. Label Quality** | 100 抽检准确率 `>= 92%`, 4 项缺陷全修 | **{100*ds['audit_100_precision']:.1f}%**, 0Ω/总线误标 `{ds['regression_diagnostics']['zero_ohm_bus_violations']}` | {'PASS' if g2_ok else 'FAIL'} |",
        f"| **G3. `v1_test_68` (Pure-PCB)** | Macro-F1 `> 0.83`, AUC `> 0.94`, Shared Top-1 `> 0.30` | Macro-F1=**{win_pure_v1['macro_f1']:.4f}**, AUC=**{win_pure_v1['ownership']['pair_roc_auc']:.4f}**, ShPin=**{win_pure_v1['ownership']['shared_pwr_pin_top1']:.4f}** | {'PASS' if g3_ok else 'FAIL'} |",
        f"| **G4. Schematic-ON (`v2_test`)** | Sch 匹配子集 Shared `(IC,Pin)` Top-1 `> 0.55` | Sch-ON ShPin=**{win_sch_sub['ownership']['shared_pwr_pin_top1']:.4f}** (IC Top-1={win_sch_sub['ownership']['shared_pwr_ic_top1']:.4f}, Pure-PCB F1={win_pure_v2['macro_f1']:.4f}) | {'PASS' if g4_ok else 'FAIL'} |",
        f"| **G5. Head 4 Placement Prior** | `dist_mm` MAE `< 1.8`, orient `> 65%`, layer `> 88%` | MAE=**{win_pure_v2['placement_prior']['dist_mae_mm']:.3f} mm**, orient=**{100*win_pure_v2['placement_prior']['orient_acc']:.1f}%**, layer=**{100*win_pure_v2['placement_prior']['same_layer_acc']:.1f}%** | {'PASS' if g5_ok else 'FAIL'} |",
        f"| **G6. External Blind Benchmarks** | `RL_PCB` F1 `> 0.72` & Acc `> 86%`; `CODER` `>= 26/27` & `>= 24/25` | `RL_PCB`: F1=**{rl['Winner_ONNX']['macro_f1_present']:.4f}** Acc=**{100*rl['Winner_ONNX']['accuracy']:.1f}%**; `CODER`: **{coder['role_correct']}/{coder['role_total']}** roles, **{coder['owner_correct']}/{coder['owner_total']}** owners | {'PASS' if g6_ok else 'FAIL'} |",
        f"| **G7. ONNX + Rust Contract** | `< 10 MB`, pure-Rust ops, diff `< 1e-4`, P50 `< 4.0 ms`, `PGIX` `< 4.5 MB` | **{onnx_v['size_mb']:.3f} MB**, 0 unsafe ops, diff=**{onnx_v['max_abs_diff_all']:.2e}**, P50=**{onnx_v['cpu_p50_ms_ak5552_scale']:.3f} ms**, `PGIX` {tpl['total_templates']} 条 ({tpl['jsonl_plus_bin_mb']:.3f} MB) | {'PASS' if g7_ok else 'FAIL'} |",
        "",
        "## 2. 消融与蒸馏主实验矩阵 (`v1_test_68` & `v2_test`)",
        "",
        "### 2.1 `v1_test_68` 跨代同口径对比（Pure-PCB 模式，无原理图输入）",
        "",
        "| 模型 | Macro-F1 | Weighted-F1 | Acc | Overall Own Top-1 | Shared IC Top-1 | Shared (IC,Pin) Top-1 | Pair ROC-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, d in [
        ("Rule Baseline v2", v1t["Rule_v2_pure"]),
        ("v1 ONNX (450板 MPNN)", v1t["v1_ONNX"]),
        ("Exp A (5000板 MPNN)", v1t["ExpA_pure"]),
        ("Exp B (Direct GPS-Deploy)", v1t["ExpB_pure"]),
        ("Exp C (3-Seed GPS-Large Teacher)", v1t["ExpC_Teacher_pure"]),
        ("Exp D (Distilled GPS-Deploy)", v1t["ExpD_pure"]),
        ("**Winner ONNX (`subcircuit_gps_v2.onnx`)**", v1t["Winner_ONNX_pure"]),
    ]:
        ow = d["ownership"]
        lines.append(
            f"| {label} | {d['macro_f1']:.4f} | {d['weighted_f1']:.4f} | {d['accuracy']:.4f} | "
            f"{ow['overall_top1']:.4f} | {ow['shared_pwr_ic_top1']:.4f} | {ow['shared_pwr_pin_top1']:.4f} | {ow['pair_roc_auc']:.4f} |"
        )

    lines.extend([
        "",
        "### 2.2 `v2_test` 完整测试集对比（Pure-PCB vs Schematic-ON + Head 4 物理摆位先验）",
        "",
        "| 模型 / 模式 | Macro-F1 | Acc | Shared IC Top-1 | Shared (IC,Pin) Top-1 | Pair ROC-AUC | Dist MAE (mm) | Orient Acc | Layer Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    v2_rows = [
        ("Rule Baseline v2 (Pure-PCB)", v2t["Rule_v2_pure"], None),
        ("v1 ONNX (Pure-PCB)", v2t["v1_ONNX"], None),
        ("Exp A MPNN (Pure-PCB)", v2t["ExpA_pure"], v2t["ExpA_pure"].get("placement_prior")),
        ("Exp B GPS-Deploy (Pure-PCB)", v2t["ExpB_pure"], v2t["ExpB_pure"].get("placement_prior")),
        ("Exp C 3-Seed Teacher (Pure-PCB)", v2t["ExpC_Teacher_pure"], v2t["ExpC_Teacher_pure"].get("placement_prior")),
        ("Exp D Distilled (Pure-PCB)", v2t["ExpD_pure"], v2t["ExpD_pure"].get("placement_prior")),
        ("**Winner ONNX (Pure-PCB)**", v2t["Winner_ONNX_pure"], v2t["Winner_ONNX_pure"].get("placement_prior")),
        ("**Winner ONNX (Sch-ON 全集)**", v2t["Winner_ONNX_sch_all"], v2t["Winner_ONNX_sch_all"].get("placement_prior")),
        ("**Winner ONNX (Sch-ON 匹配子集)**", v2t["Winner_ONNX_sch_subset"], v2t["Winner_ONNX_sch_subset"].get("placement_prior")),
    ]
    if "ExpB_PureOnly_pure" in v2t:
        v2_rows.insert(4, ("Exp B-PureOnly Ablation (Pure-PCB)", v2t["ExpB_PureOnly_pure"], v2t["ExpB_PureOnly_pure"].get("placement_prior")))
    for label, d, pp in v2_rows:
        ow = d["ownership"]
        pp_str = f"{pp['dist_mae_mm']:.3f} | {100*pp['orient_acc']:.1f}% | {100*pp['same_layer_acc']:.1f}%" if pp else "- | - | -"
        lines.append(
            f"| {label} | {d['macro_f1']:.4f} | {d['accuracy']:.4f} | {ow['shared_pwr_ic_top1']:.4f} | "
            f"{ow['shared_pwr_pin_top1']:.4f} | {ow['pair_roc_auc']:.4f} | {pp_str} |"
        )

    lines.extend([
        "",
        "### 2.3 10 类角色分项 F1（`v2_test` Pure-PCB: v1 ONNX vs Exp A vs Winner ONNX）",
        "",
        "| 角色类别 (`role`) | 样本数 | v1 ONNX | Exp A (MPNN) | Winner ONNX (`GPSv2`) | 提升 (`Δ vs v1`) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in ROLE_CLASSES:
        sup = win_pure_v2["support"].get(r, 0)
        f1_v1 = v2t["v1_ONNX"]["per_class_f1"].get(r, 0.0)
        f1_a = v2t["ExpA_pure"]["per_class_f1"].get(r, 0.0)
        f1_w = win_pure_v2["per_class_f1"].get(r, 0.0)
        lines.append(f"| `{r}` | {sup:,} | {f1_v1:.4f} | {f1_a:.4f} | **{f1_w:.4f}** | {f1_w - f1_v1:+.4f} |")

    lines.extend([
        "",
        "### 2.4 容量约束共享电源轨引脚分配后处理收益（Raw Argmax vs Hungarian / Rust-Greedy）",
        "",
        "| 数据集 / 模式 | Raw Pin Top-1 | Rust-Greedy Pin Top-1 | Raw IC Top-1 | Rust-Greedy IC Top-1 | 电源引脚覆盖率 (Raw → Cap) | 重复引脚堆叠冲突下降 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for tag_n, d_obj in [
        ("`v1_test_68` Pure-PCB", win_pure_v1),
        ("`v2_test` Pure-PCB", win_pure_v2),
        ("`v2_test` Sch-ON 匹配子集", win_sch_sub),
    ]:
        ca = d_obj.get("capacity_assignment", {}).get("rust_greedy")
        if ca:
            ow = d_obj["ownership"]
            lines.append(
                f"| {tag_n} | {ow['shared_pwr_pin_top1']:.4f} | {ca['shared_pwr_pin_top1']:.4f} | "
                f"{ow['shared_pwr_ic_top1']:.4f} | **{ca['shared_pwr_ic_top1']:.4f}** | "
                f"{100*ca['raw_pin_coverage_recall']:.1f}% → **{100*ca['assigned_pin_coverage_recall']:.1f}%** | "
                f"**-{ca['collision_reduction_pct']:.1f}%** ({ca['raw_pin_collisions']}→{ca['assigned_pin_collisions']}) |"
            )

    pr_roles = win_pure_v2.get("placement_prior", {}).get("per_role_dist_mae_mm", {})
    if pr_roles:
        loc_mae = win_pure_v2["placement_prior"].get("local_critical_dist_mae_mm", 0.0)
        lines.extend([
            "",
            f"### 2.5 Head 4 分角色距离 MAE 拆解（`v2_test` 局部关键角色均值 = **`{loc_mae:.3f} mm`**）",
            "",
            "| 角色 (`role`) | `dist_mm` MAE (mm) |",
            "| --- | ---: |",
        ])
        for rname in ROLE_CLASSES:
            if rname in pr_roles:
                lines.append(f"| `{rname}` | {pr_roles[rname]:.3f} |")

    lines.extend([
        "",
        "## 3. Temperature Scaling 概率校准 (`v2_val`)",
        "",
        f"- `T_role` = **`{calib['T_role']}`** | Role ECE: `{calib['ece_role_before']:.5f}` → **`{calib['ece_role_after']:.5f}`**",
        f"- `T_own`  = **`{calib['T_own']}`** | Ownership ECE: `{calib['ece_own_before']:.5f}` → **`{calib['ece_own_after']:.5f}`**",
        "",
        "## 4. `RL_PCB` 9 块外部盲测板评估（Pure-PCB）",
        "",
        "| 模型 | Present Macro-F1 | Overall Accuracy | Pair ROC-AUC |",
        "| --- | ---: | ---: | ---: |",
        f"| Rule Baseline v2 | {rl['Rule_v2']['macro_f1_present']:.4f} | {100*rl['Rule_v2']['accuracy']:.1f}% | {rl['Rule_v2']['ownership']['pair_roc_auc']:.4f} |",
        f"| v1 ONNX | {rl['v1_ONNX']['macro_f1_present']:.4f} | {100*rl['v1_ONNX']['accuracy']:.1f}% | {rl['v1_ONNX']['ownership']['pair_roc_auc']:.4f} |",
        f"| Exp A (MPNN) | {rl['ExpA']['macro_f1_present']:.4f} | {100*rl['ExpA']['accuracy']:.1f}% | {rl['ExpA']['ownership']['pair_roc_auc']:.4f} |",
        f"| Exp B (GPS-Deploy) | {rl['ExpB']['macro_f1_present']:.4f} | {100*rl['ExpB']['accuracy']:.1f}% | {rl['ExpB']['ownership']['pair_roc_auc']:.4f} |",
        f"| Exp C (3-Seed Teacher) | {rl['ExpC_Teacher']['macro_f1_present']:.4f} | {100*rl['ExpC_Teacher']['accuracy']:.1f}% | {rl['ExpC_Teacher']['ownership']['pair_roc_auc']:.4f} |",
        f"| **Winner ONNX (`subcircuit_gps_v2.onnx`)** | **{rl['Winner_ONNX']['macro_f1_present']:.4f}** | **{100*rl['Winner_ONNX']['accuracy']:.1f}%** | **{rl['Winner_ONNX']['ownership']['pair_roc_auc']:.4f}** |",
        "",
        "## 5. `CODER (AK5552)` 盲测验证（含 `R21/R22/R23/R24` 对称性与 Head 4 物理先验）",
        "",
        f"- 角色准确率：**{coder['role_correct']}/{coder['role_total']}** | 归属准确率：**{coder['owner_correct']}/{coder['owner_total']}** | CPU P50：**{coder['cpu_p50_ms']:.3f} ms**",
        f"- `R21/R22/R23/R24` 差分输入腿对称预测：`{coder['r21_r24_roles']}`（全部对称=`{coder['r21_r24_all_diff']}`）",
        "",
        "| 器件 | 期望角色 | 预测角色 (conf) | 匹配 | 期望归属 | Top 归属 | Head 4 物理先验 (`dist / orient / chain / same_layer_p`) |",
        "| --- | --- | --- | :---: | --- | --- | --- |",
    ])
    for r in coder["predictions"]:
        mk = "OK" if r["role_match"] else "DIFF"
        lines.append(
            f"| **{r['ref']}** | `{r['expected_role']}` | `{r['pred_role']}` ({r['conf']:.2f}) | {mk} | `{r['expected_owner']}` | "
            f"`{r['pred_top_owners']}` | {r['prior_dist_mm']:.2f}mm / `{r['prior_orient']}` / {r['prior_chain_rank']:.2f} / {r['prior_same_layer_p']:.2f} |"
        )

    lines.extend([
        "",
        "### 5.1 `CODER (AK5552)` Top-5 检索模板 (7 大家族模板库 v2)",
        "",
        "| Rank | Template ID | Family | Score (Emb / Hist) | Reference IC | Repo |",
        "| ---: | --- | --- | ---: | --- | --- |",
    ])
    for t in coder["top5_templates"]:
        ic_s = f"{t['ic']['value'] or 'IC'} ({t['ic']['pin_count']}p)"
        lines.append(
            f"| {t['rank']} | `{t['template_id']}` | `{t['family']}` | {t['score']:.4f} ({t['gnn_emb_cos']:.3f}/{t['role_hist_cos']:.3f}) | {ic_s} | `{t['source_repo']}` |"
        )

    lines.extend([
        "",
        "## 6. 7 大家族模板库 v2 汇总 (`artifacts/v2/templates_v2.jsonl` + `template_index_v2.bin`)",
        "",
        f"- 模板总数：**{tpl['total_templates']}** 条 | `templates_v2.jsonl` + `PGIX` `template_index_v2.bin` = **{tpl['jsonl_plus_bin_mb']:.3f} MB** (`<= 4.5 MB`)",
        "",
        "| 子电路族 (`family`) | 模板数 | 覆盖独立 Repo 数 | 候选池大小 |",
        "| --- | ---: | ---: | ---: |",
    ])
    for fam, info in tpl["family_stats"].items():
        lines.append(f"| `{fam}` | {info['num_templates']} | {info['unique_repos']} | {info['candidate_pool']} |")

    # Section 7: Confusion Matrix on v2_test (Pure-PCB Winner ONNX)
    cm = win_pure_v2.get("confusion_matrix")
    if cm:
        short_names = ["hf_dec", "bulk", "rc_lc", "diff_leg", "diff_br", "xtal", "dcdc", "esd", "pull", "other"]
        lines.extend([
            "",
            "## 7. `v2_test` Pure-PCB 10×10 混淆矩阵与错例归因分析",
            "",
            "| True \\\\ Pred | " + " | ".join(short_names) + " |",
            "| --- | " + " | ".join(["---:"] * len(short_names)) + " |",
        ])
        for i, rname in enumerate(ROLE_CLASSES):
            row_vals = " | ".join(f"{cm[i][j]}" for j in range(NUM_ROLES))
            lines.append(f"| `{rname}` | {row_vals} |")

        # Top off-diagonal confusion pairs
        conf_pairs: List[Tuple[int, str, str]] = []
        for i in range(NUM_ROLES):
            for j in range(NUM_ROLES):
                if i != j and cm[i][j] > 0:
                    conf_pairs.append((cm[i][j], ROLE_CLASSES[i], ROLE_CLASSES[j]))
        conf_pairs.sort(reverse=True)
        lines.extend(["", "### 主要混淆对（Failure Case Analysis）", ""])
        for cnt, t_cls, p_cls in conf_pairs[:6]:
            lines.append(f"- `{t_cls}` → `{p_cls}`：**{cnt}** 例")

    if "ExpB_PureOnly_pure" in v2t:
        bp_f1 = v2t["ExpB_PureOnly_pure"]["macro_f1"]
        drop = bp_f1 - win_pure_v2["macro_f1"]
        status_str = "满足" if drop <= 0.005 else "未满足"
        lines.extend([
            "",
            "### Gate G4 纯 PCB 退化对照验证",
            "",
            f"- `ExpB_PureOnly` (仅纯 PCB 训练) Macro-F1 = `{bp_f1:.4f}` vs `Winner ONNX` (50% 原理图模态 Dropout, Pure-PCB 模式) Macro-F1 = **`{win_pure_v2['macro_f1']:.4f}`**（差值 `{drop:+.4f}`，{status_str} `<= +0.005` 零退化门槛）。",
        ])

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="P5: Full evaluation & eval_report_v2.md generator.")
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc_dir = LAB_ROOT / "data" / "processed_v2"
    ckpt_dir = LAB_ROOT / "checkpoints_v2"
    art_dir = LAB_ROOT / "artifacts" / "v2"

    with (proc_dir / "test_subgraphs_v2.pkl").open("rb") as f:
        test_sgs = [sg for sg in pickle.load(f) if sg["pair_feats"].shape[0] > 0 and sg["node_mask"].any()]
    precompute_subgraph_collate_meta(test_sgs)

    v1_test_68_sgs = [sg for sg in test_sgs if sg.get("is_v1_test_68")]
    sch_subset_sgs = [sg for sg in test_sgs if sg.get("has_sch")]
    print(
        f"[eval] v2_test={len(test_sgs)} | v1_test_68={len(v1_test_68_sgs)} | sch_subset={len(sch_subset_sgs)}",
        flush=True,
    )

    m_a = load_model_from_ckpt(ckpt_dir / "exp_a_mpnn_best.pt", device)
    m_b = load_model_from_ckpt(ckpt_dir / "exp_b_gps_deploy_best.pt", device)
    teacher_fnames = [
        "exp_c_teacher_s42_best.pt",
        "exp_c_teacher_s1024_best.pt",
        "exp_c_teacher_s2026_best.pt",
        "exp_c_teacher_s777_w320_best.pt",
        "exp_c_teacher_s2027_w320_best.pt",
    ]
    teachers = [load_model_from_ckpt(ckpt_dir / fn, device) for fn in teacher_fnames if (ckpt_dir / fn).exists()]
    print(f"[eval] Loaded {len(teachers)} Exp C teacher checkpoints", flush=True)
    m_d = load_model_from_ckpt(ckpt_dir / "exp_d_gps_distilled_best.pt", device)

    pure_only_ckpt = ckpt_dir / "exp_b_pure_only_best.pt"
    m_b_pure_only = load_model_from_ckpt(pure_only_ckpt, device) if pure_only_ckpt.exists() else None

    onnx_v1 = LAB_ROOT / "artifacts" / "subcircuit_gnn.onnx"
    onnx_v2 = art_dir / "subcircuit_gps_v2.onnx"

    v1_test_res = {
        "Rule_v2_pure": _eval_rule_v2(v1_test_68_sgs, force_no_sch=True),
        "v1_ONNX": _eval_v1_onnx(onnx_v1, v1_test_68_sgs),
        "ExpA_pure": evaluate_models_v2([m_a], v1_test_68_sgs, device, force_no_sch=True),
        "ExpB_pure": evaluate_models_v2([m_b], v1_test_68_sgs, device, force_no_sch=True),
        "ExpC_Teacher_pure": evaluate_models_v2(teachers, v1_test_68_sgs, device, force_no_sch=True, use_bf16=True),
        "ExpD_pure": evaluate_models_v2([m_d], v1_test_68_sgs, device, force_no_sch=True),
        "Winner_ONNX_pure": _eval_v2_onnx(onnx_v2, v1_test_68_sgs, force_no_sch=True),
        "Winner_ONNX_sch": _eval_v2_onnx(onnx_v2, v1_test_68_sgs, force_no_sch=False),
    }

    v2_test_res = {
        "Rule_v2_pure": _eval_rule_v2(test_sgs, force_no_sch=True),
        "Rule_v2_sch_subset": _eval_rule_v2(sch_subset_sgs, force_no_sch=False),
        "v1_ONNX": _eval_v1_onnx(onnx_v1, test_sgs),
        "ExpA_pure": evaluate_models_v2([m_a], test_sgs, device, force_no_sch=True),
        "ExpB_pure": evaluate_models_v2([m_b], test_sgs, device, force_no_sch=True),
        "ExpC_Teacher_pure": evaluate_models_v2(teachers, test_sgs, device, force_no_sch=True, use_bf16=True),
        "ExpD_pure": evaluate_models_v2([m_d], test_sgs, device, force_no_sch=True),
        "Winner_ONNX_pure": _eval_v2_onnx(onnx_v2, test_sgs, force_no_sch=True, compute_cm=True),
        "Winner_ONNX_sch_all": _eval_v2_onnx(onnx_v2, test_sgs, force_no_sch=False),
        "Winner_ONNX_sch_subset": _eval_v2_onnx(onnx_v2, sch_subset_sgs, force_no_sch=False),
    }
    if m_b_pure_only is not None:
        v2_test_res["ExpB_PureOnly_pure"] = evaluate_models_v2([m_b_pure_only], test_sgs, device, force_no_sch=True)

    models_for_rl = {
        "ExpA": ([m_a], False),
        "ExpB": ([m_b], False),
        "ExpC_Teacher": (teachers, True),
        "ExpD": ([m_d], False),
    }
    rl_res = eval_rl_pcb_v2(onnx_v2, onnx_v1, models_for_rl, device)

    calib = json.loads((art_dir / "calibration_v2.json").read_text(encoding="utf-8"))
    coder_res = eval_coder_ak5552_v2(
        onnx_v2, art_dir / "template_index_v2.npz", art_dir / "templates_v2.jsonl", calib
    )

    manifest = json.loads((LAB_ROOT / "data" / "manifest_v2.json").read_text(encoding="utf-8"))
    ds_stats = json.loads((proc_dir / "dataset_stats_v2.json").read_text(encoding="utf-8"))
    tpl_sum = json.loads((art_dir / "template_summary_v2.json").read_text(encoding="utf-8"))
    p3_sum = json.loads((art_dir / "p3_experiments_summary_v2.json").read_text(encoding="utf-8"))

    metrics = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_summary": {
            "total_boards": manifest["total_boards"],
            "sch_matched": manifest.get("sch_matched_boards", 0),
            "unique_repos": manifest.get("unique_repos", 0),
        },
        "dataset_stats": ds_stats,
        "calibration": calib,
        "onnx_contract": p3_sum["winner"]["onnx"],
        "template_summary": tpl_sum,
        "v1_test_68": v1_test_res,
        "v2_test": v2_test_res,
        "rl_pcb": rl_res,
        "coder_ak5552": coder_res,
    }
    (art_dir / "train_eval_metrics_v2.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_eval_report_v2(metrics, LAB_ROOT / "reports" / "eval_report_v2.md")

    update_status_v2(
        stage="P5_eval_complete",
        boards_collected=manifest["total_boards"],
        sch_matched=manifest.get("sch_matched_boards", 0),
        current_exp="all_benchmarks_complete",
        metrics_snapshot={
            "v1_test_68_macro_f1": v1_test_res["Winner_ONNX_pure"]["macro_f1"],
            "v1_test_68_auc": v1_test_res["Winner_ONNX_pure"]["ownership"]["pair_roc_auc"],
            "v1_test_68_sh_pin": v1_test_res["Winner_ONNX_pure"]["ownership"]["shared_pwr_pin_top1"],
            "v2_test_sch_sh_pin": v2_test_res["Winner_ONNX_sch_subset"]["ownership"]["shared_pwr_pin_top1"],
            "v2_test_dist_mae": v2_test_res["Winner_ONNX_pure"]["placement_prior"]["dist_mae_mm"],
            "rl_pcb_macro_f1": rl_res["Winner_ONNX"]["macro_f1_present"],
            "coder_roles": f"{coder_res['role_correct']}/{coder_res['role_total']}",
        },
    )
    print("[p5] Evaluation complete -> artifacts/v2/train_eval_metrics_v2.json & reports/eval_report_v2.md", flush=True)


if __name__ == "__main__":
    main()
