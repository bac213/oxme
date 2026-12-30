"""Local Pure-CPU Evaluation, Opset-17 ONNX Export, and 568-Board Latency Benchmark for BoardFlow-HG v2.1 Compact."""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import onnx
import onnxruntime as ort
import torch

V21_DIR = Path(__file__).resolve().parent
LAB_ROOT = V21_DIR.parent
for p in (str(LAB_ROOT), str(LAB_ROOT / "v2_exp"), str(V21_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.train_and_eval_boardflow import (
    apply_shuffled_sch,
    collate_macro_batch,
    evaluate_single_placement,
    load_bundle,
    paired_repo_bootstrap_ci,
    summarize_metrics,
    unpack_split_to_boards,
)
from v2_exp.model_boardflow_v2 import PadAwarePoseV2Head
from v2_exp.run_v2_ablation import analytical_refine_v2, load_frozen_armA
from v21_closure.model_v21_compact import BoardFlowHGv21CompactSch, export_v21_compact_onnx
from v21_closure.refiner_v21 import analytical_refine_v21_damped
from v21_closure.run_local_closures_1_2 import count_decoup_collision_free


def load_v21(ckpt_path: Path, base_a) -> BoardFlowHGv21CompactSch:
    m = BoardFlowHGv21CompactSch(base_a, sch_dim=32, edge_hidden=64, sch_dropout=0.0, freeze_backbone=True)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["state_dict"], strict=True)
    return m.eval()


@torch.no_grad()
def predict_all(model: BoardFlowHGv21CompactSch, boards: List[Dict[str, Any]], force_drop_sch: bool = False, shuffle_sch: bool = False):
    qs, ps, hs = [], [], []
    for bi, bd in enumerate(boards):
        bd_e = apply_shuffled_sch(bd, seed=10000 + bi) if shuffle_sch else bd
        c = collate_macro_batch([bd_e], device=torch.device("cpu"))
        o = model(
            Xv=c["Xv"], Xu=c["Xu"], Xp=c["Xp"], b=c["b"],
            pad_comp=c["pad_comp"], pad_net=c["pad_net"], pad_role=c["pad_role"], pad_to_nc=c["pad_to_nc"],
            nc_comp=c["nc_comp"], nc_net=c["nc_net"], nc_to_nm=c["nc_to_nm"], nm_net=c["nm_net"],
            nc_same_mod_cnt=c["nc_same_mod_cnt"], net_type=c["net_type"],
            net_deg_pad=c["net_deg_pad"], net_deg_comp=c["net_deg_comp"], net_deg_mod=c["net_deg_mod"],
            group=c["group"], mod_board_id=c["mod_board_id"], node_board_id=c["node_board_id"],
            lock_mask=c["lock_mask"], q_lock=c["q_lock"], pose_lock=c["pose_lock"],
            Xs=c["Xs"], sch_valid=c["sch_valid"], sch_q=c["sch_q"],
            sch_edge_index=c["sch_edge_index"], sch_edge_attr=c["sch_edge_attr"], has_sch=c["has_sch"],
            force_drop_sch=force_drop_sch, return_aux=False,
        )
        qs.append(o["q_pred"].numpy())
        ps.append(o["pose_logits"].argmax(-1).numpy())
        hs.append(np.expm1(np.clip(o["halo_log_pred"].numpy(), 0.0, 5.0)))
    return qs, ps, hs


def run_ref(boards, qs, ps, hs, mode: str):
    def _one(i):
        bd = boards[i]
        if mode == "ref4":
            qr = analytical_refine_v2(bd, qs[i], ps[i], steps=25, r_T=0.08, r_AD=0.15, w_decoup=1.5)
        else:
            qr, _ = analytical_refine_v21_damped(bd, qs[i], ps[i], steps=25, r_T=0.08, r_AD=0.15, w_decoup=1.5)
        ev = evaluate_single_placement(bd, qr, ps[i], hs[i])
        dc = count_decoup_collision_free(bd, qr, ps[i], dist_thresh_mm=5.0)
        return ev, dc

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(14, os.cpu_count() or 4)) as ex:
        res = list(ex.map(_one, range(len(boards))))
    rows = [r[0] for r in res]
    dc = {k: sum(r[1][k] for r in res) for k in ("total_mov_pairs", "le5mm", "le5mm_cap_free", "le5mm_both_free", "cap_colliding")}
    return rows, dc


def bench_onnx_568(onnx_path: Path, boards: List[Dict[str, Any]]) -> Dict[str, Any]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    # Warmup
    for bd in boards[:3]:
        c = collate_macro_batch([bd], device=torch.device("cpu"))
        sess.run(None, {k: c[k].numpy() for k in in_names})

    by_bucket: Dict[str, List[float]] = {
        "all_568": [], "sch_350": [], "nosch_218": [],
        "comps_le79": [], "comps_80_199": [], "comps_200plus": [],
        "edges_0": [], "edges_1_500": [], "edges_501_1500": [], "edges_gt1500": [],
    }
    max_lk = 0.0
    nonfin = 0
    for bd in boards:
        c = collate_macro_batch([bd], device=torch.device("cpu"))
        feed = {k: c[k].numpy() for k in in_names}
        t0 = time.perf_counter()
        oq, op, oh = sess.run(None, feed)
        dt = (time.perf_counter() - t0) * 1000.0
        if not (np.isfinite(oq).all() and np.isfinite(op).all() and np.isfinite(oh).all()):
            nonfin += 1
        lk = c["lock_mask"].numpy() > 0.5
        if lk.any():
            max_lk = max(max_lk, float(np.max(np.abs(oq[lk] - c["q_lock"].numpy()[lk]))))

        by_bucket["all_568"].append(dt)
        by_bucket["sch_350" if bd["meta"]["has_sch"] else "nosch_218"].append(dt)
        v = bd["meta"]["num_comps"]
        by_bucket["comps_le79" if v <= 79 else ("comps_80_199" if v <= 199 else "comps_200plus")].append(dt)
        e = bd["sch_edge_index"].size(1)
        by_bucket["edges_0" if e == 0 else ("edges_1_500" if e <= 500 else ("edges_501_1500" if e <= 1500 else "edges_gt1500"))].append(dt)

    stats = {}
    for k, vals in by_bucket.items():
        if not vals:
            continue
        a = np.asarray(vals)
        stats[k] = {
            "n": len(vals),
            "p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
            "max_ms": round(float(a.max()), 2),
        }
    return {
        "file": onnx_path.name,
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "nonfin": nonfin,
        "max_lock_drift": max_lk,
        "buckets": stats,
    }


def main() -> None:
    t0 = time.time()
    bundle = load_bundle(LAB_ROOT / "data" / "boardflow_macro_v1.pt.gz")
    test_boards = unpack_split_to_boards(bundle["test"])
    sch_idx = [i for i, bd in enumerate(test_boards) if bd["meta"]["has_sch"]]
    nosch_idx = [i for i, bd in enumerate(test_boards) if not bd["meta"]["has_sch"]]
    is_sch = lambda bd: bool(bd["meta"]["has_sch"])

    base_a = load_frozen_armA(LAB_ROOT / "artifacts" / "ckpt_armA_netlist_hier.pt", torch.device("cpu"))
    mB = load_v21(V21_DIR / "artifacts" / "ckpt_armB_v21_compact.pt", base_a)
    mC = load_v21(V21_DIR / "artifacts" / "ckpt_armC_v21_shuffled.pt", base_a)

    pose_eq = PadAwarePoseV2Head(hidden_dim=base_a.hidden_dim).eval()
    pose_eq.load_state_dict(torch.load(LAB_ROOT / "v2_exp" / "artifacts" / "poseV2_eq.pt", map_location="cpu", weights_only=False))
    p_eq = []
    with torch.no_grad():
        for bd in test_boards:
            c = collate_macro_batch([bd], device=torch.device("cpu"))
            bo = base_a(
                Xv=c["Xv"], Xu=c["Xu"], Xp=c["Xp"], b=c["b"],
                pad_comp=c["pad_comp"], pad_net=c["pad_net"], pad_role=c["pad_role"], pad_to_nc=c["pad_to_nc"],
                nc_comp=c["nc_comp"], nc_net=c["nc_net"], nc_to_nm=c["nc_to_nm"], nm_net=c["nm_net"],
                nc_same_mod_cnt=c["nc_same_mod_cnt"], net_type=c["net_type"],
                net_deg_pad=c["net_deg_pad"], net_deg_comp=c["net_deg_comp"], net_deg_mod=c["net_deg_mod"],
                group=c["group"], mod_board_id=c["mod_board_id"], node_board_id=c["node_board_id"],
                lock_mask=c["lock_mask"], q_lock=c["q_lock"], pose_lock=c["pose_lock"],
                force_drop_sch=True, return_diags=False,
            )
            lg = pose_eq(bo["h_node"], c["Xv"], bo["q_pred"], c["pad_comp"], c["pad_net"], c["pad_local_q"], c["net_type"], c["net_deg_comp"], c["Xu"].size(0), c["lock_mask"], c["pose_lock"])
            p_eq.append(lg.argmax(-1).numpy())

    qA, pA, hA = predict_all(mB, test_boards, force_drop_sch=True, shuffle_sch=False)
    qB, pB, hB = predict_all(mB, test_boards, force_drop_sch=False, shuffle_sch=False)
    qB_shuf, _, hB_shuf = predict_all(mB, test_boards, force_drop_sch=False, shuffle_sch=True)  # same-weights inference shuffle!
    qC, pC, hC = predict_all(mC, test_boards, force_drop_sch=False, shuffle_sch=True)

    all_pose_mismatches = sum(int(np.sum(a != b)) for a, b in zip(pA, pB))
    nosch_max_q = max(float(np.max(np.abs(qA[i] - qB[i]))) for i in nosch_idx)
    print(f"[INVARIANTS] all_568_pose_mismatches={all_pose_mismatches} (0.00 pp reg!) | nosch_218_max_q_diff={nosch_max_q:.2e}")

    raw_A = [evaluate_single_placement(bd, q, p, h) for bd, q, p, h in zip(test_boards, qA, pA, hA)]
    raw_B = [evaluate_single_placement(bd, q, p, h) for bd, q, p, h in zip(test_boards, qB, pB, hB)]
    raw_Bsh = [evaluate_single_placement(bd, q, p, h) for bd, q, p, h in zip(test_boards, qB_shuf, pA, hB_shuf)]
    raw_C = [evaluate_single_placement(bd, q, p, h) for bd, q, p, h in zip(test_boards, qC, pC, hC)]

    ref4_A, _ = run_ref(test_boards, qA, pA, hA, "ref4")
    ref4_B, _ = run_ref(test_boards, qB, pB, hB, "ref4")
    ref4_C, _ = run_ref(test_boards, qC, pC, hC, "ref4")

    ref4_eq_A, dc_ref4_A = run_ref(test_boards, qA, p_eq, hA, "ref4")
    ref4_eq_B, dc_ref4_B = run_ref(test_boards, qB, p_eq, hB, "ref4")
    ref4_eq_C, dc_ref4_C = run_ref(test_boards, qC, p_eq, hC, "ref4")

    damp_eq_A, dc_damp_A = run_ref(test_boards, qA, p_eq, hA, "ref4_damped")
    damp_eq_B, dc_damp_B = run_ref(test_boards, qB, p_eq, hB, "ref4_damped")
    damp_eq_C, dc_damp_C = run_ref(test_boards, qC, p_eq, hC, "ref4_damped")

    cis = {}
    for lbl, rA, rB, rC in (
        ("raw", raw_A, raw_B, raw_C),
        ("ref4_Apose", ref4_A, ref4_B, ref4_C),
        ("ref4_poseEq", ref4_eq_A, ref4_eq_B, ref4_eq_C),
        ("damped_poseEq", damp_eq_A, damp_eq_B, damp_eq_C),
    ):
        for m in ("coord_mae_norm", "coord_mae_mm", "hpwl_ratio", "pose_acc_8", "decoup_p95_mm", "overlap_comp_rate"):
            cis[f"{lbl}_B_vs_A_sch_{m}"] = paired_repo_bootstrap_ci(test_boards, rA, rB, m, filter_fn=is_sch)
            cis[f"{lbl}_B_vs_C_sch_{m}"] = paired_repo_bootstrap_ci(test_boards, rC, rB, m, filter_fn=is_sch)
    cis["raw_B_vs_BsameWshuf_sch_coord_mae_norm"] = paired_repo_bootstrap_ci(test_boards, raw_Bsh, raw_B, "coord_mae_norm", filter_fn=is_sch)

    print("\n=== CLOSURE 3: COMPACT v2.1 CAUSAL EVALUATION (has_sch=1, n=350, 221 repos) ===")
    for name, rows in (
        ("raw_A", raw_A), ("raw_B_v21", raw_B), ("raw_B_sameWshuf", raw_Bsh), ("raw_C_v21", raw_C),
        ("ref4_Apose_A", ref4_A), ("ref4_Apose_B_v21", ref4_B), ("ref4_Apose_C_v21", ref4_C),
        ("ref4_poseEq_A", ref4_eq_A), ("ref4_poseEq_B_v21", ref4_eq_B), ("ref4_poseEq_C_v21", ref4_eq_C),
        ("damped_poseEq_A", damp_eq_A), ("damped_poseEq_B_v21", damp_eq_B), ("damped_poseEq_C_v21", damp_eq_C),
    ):
        s = summarize_metrics([rows[i] for i in sch_idx])
        print(f"  {name:20s} | mae={s['coord_mae_norm']['mean']:.4f} ({s['coord_mae_mm']['median']:.2f}mm) hpwl={s['hpwl_ratio']['median']:.4f} pose={s['pose_acc_8']['mean']:.4f} decoup={s['decoup_p95_mm']['median']:.2f} ov={s['overlap_comp_rate']['mean']:.4f}")

    print("\n=== CLOSURE 3 BOOTSTRAP 95% CIs (has_sch=1, n=350) ===")
    for k in (
        "raw_B_vs_A_sch_coord_mae_norm", "raw_B_vs_C_sch_coord_mae_norm", "raw_B_vs_BsameWshuf_sch_coord_mae_norm",
        "ref4_Apose_B_vs_A_sch_coord_mae_norm", "ref4_Apose_B_vs_C_sch_coord_mae_norm",
        "ref4_Apose_B_vs_A_sch_hpwl_ratio", "ref4_Apose_B_vs_C_sch_hpwl_ratio",
        "ref4_poseEq_B_vs_A_sch_coord_mae_norm", "ref4_poseEq_B_vs_C_sch_coord_mae_norm",
        "ref4_poseEq_B_vs_A_sch_hpwl_ratio", "ref4_poseEq_B_vs_C_sch_hpwl_ratio",
        "damped_poseEq_B_vs_A_sch_coord_mae_norm", "damped_poseEq_B_vs_C_sch_coord_mae_norm",
        "damped_poseEq_B_vs_A_sch_hpwl_ratio", "damped_poseEq_B_vs_C_sch_hpwl_ratio",
        "raw_B_vs_A_sch_pose_acc_8",
    ):
        c = cis[k]
        print(f"  {k:44s}: mean={c['mean_delta']:+.5f} med={c['median_delta']:+.5f} CI95=[{c['ci95_lo']:+.5f}, {c['ci95_hi']:+.5f}]")

    # Export Opset-17 Compact ONNX & Verify Parity + Cross-ONNX has_sch=0 Bit-Exactness!
    sample_bd = next(bd for bd in test_boards if bd["meta"]["has_sch"] and bd["sch_edge_index"].size(1) > 0)
    sample_c = collate_macro_batch([sample_bd], device=torch.device("cpu"))
    onnx_p = V21_DIR / "artifacts" / "boardflow_hg_v21_sch_compact.onnx"
    export_v21_compact_onnx(mB, sample_c, str(onnx_p))
    om = onnx.load(str(onnx_p))
    onnx.checker.check_model(om)

    s_v1 = ort.InferenceSession(str(LAB_ROOT / "artifacts" / "boardflow_hg_v1_netlist.onnx"), providers=["CPUExecutionProvider"])
    s_v21 = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    in1 = [i.name for i in s_v1.get_inputs()]
    in21 = [i.name for i in s_v21.get_inputs()]

    max_pt_err = 0.0
    max_nosch_cross_err = 0.0
    max_pose_cross_err = 0.0
    for i, bd in enumerate(test_boards):
        c = collate_macro_batch([bd], device=torch.device("cpu"))
        q21, p21, h21 = s_v21.run(None, {k: c[k].numpy() for k in in21})
        if i < 30:
            max_pt_err = max(max_pt_err, float(np.max(np.abs(qB[i] - q21))), float(np.max(np.abs(hB[i] - np.expm1(np.clip(h21, 0.0, 5.0))))))
        if not bd["meta"]["has_sch"]:
            q1, p1, h1 = s_v1.run(None, {k: c[k].numpy() for k in in1})
            max_nosch_cross_err = max(max_nosch_cross_err, float(np.max(np.abs(q1 - q21))), float(np.max(np.abs(p1 - p21))), float(np.max(np.abs(h1 - h21))))
        else:
            _, p1, _ = s_v1.run(None, {k: c[k].numpy() for k in in1})
            max_pose_cross_err = max(max_pose_cross_err, float(np.max(np.abs(p1 - p21))))

    print(f"\n[ONNX PARITY] opset={om.opset_import[0].version} size={onnx_p.stat().st_size/1e6:.3f}MB max_pt_err(30)={max_pt_err:.2e} | has_sch=0_vs_v1_err(218)={max_nosch_cross_err:.2e} | has_sch=1_pose_vs_v1_err(350)={max_pose_cross_err:.2e}")

    # Full 568-board side-by-side CPU latency benchmark: v1_netlist vs v2_sch vs v21_sch_compact!
    print("\n=== FULL 568-BOARD LOCAL CPU ONNX LATENCY BENCHMARK (v1 vs v2 vs v2.1) ===")
    bench = {}
    for tag, path in (
        ("v1_netlist", LAB_ROOT / "artifacts" / "boardflow_hg_v1_netlist.onnx"),
        ("v2_sch_128", LAB_ROOT / "v2_exp" / "artifacts" / "boardflow_hg_v2_sch.onnx"),
        ("v21_sch_compact_64", onnx_p),
    ):
        b = bench_onnx_568(path, test_boards)
        bench[tag] = b
        ba = b["buckets"]["all_568"]
        bs = b["buckets"]["sch_350"]
        bl = b["buckets"]["comps_200plus"]
        be = b["buckets"].get("edges_gt1500", {"n": 0, "p50_ms": 0, "p95_ms": 0})
        print(
            f"  {tag:20s} ({b['size_mb']:.2f}MB) | ALL(568): P50={ba['p50_ms']:5.2f}ms P95={ba['p95_ms']:5.2f}ms max={ba['max_ms']:5.2f}ms "
            f"| SCH(350): P50={bs['p50_ms']:5.2f}ms P95={bs['p95_ms']:5.2f}ms "
            f"| 200+(13): P50={bl['p50_ms']:5.2f}ms P95={bl['p95_ms']:5.2f}ms "
            f"| E>1500({be['n']}): P50={be['p50_ms']:5.2f}ms P95={be['p95_ms']:5.2f}ms | lk={b['max_lock_drift']:.1f}"
        )

    out = {
        "wall_sec": round(time.time() - t0, 1),
        "invariants": {
            "all_pose_mismatches": all_pose_mismatches,
            "nosch_218_max_q_diff_pt": nosch_max_q,
            "nosch_218_cross_onnx_vs_v1_max_diff": max_nosch_cross_err,
            "sch_350_pose_logits_vs_v1_max_diff": max_pose_cross_err,
            "onnx_30_boards_fp32_max_err": max_pt_err,
        },
        "test_sch350": {
            "raw_A": summarize_metrics([raw_A[i] for i in sch_idx]),
            "raw_B_v21": summarize_metrics([raw_B[i] for i in sch_idx]),
            "raw_B_sameWshuf": summarize_metrics([raw_Bsh[i] for i in sch_idx]),
            "raw_C_v21": summarize_metrics([raw_C[i] for i in sch_idx]),
            "ref4_Apose_A": summarize_metrics([ref4_A[i] for i in sch_idx]),
            "ref4_Apose_B_v21": summarize_metrics([ref4_B[i] for i in sch_idx]),
            "ref4_Apose_C_v21": summarize_metrics([ref4_C[i] for i in sch_idx]),
            "ref4_poseEq_A": summarize_metrics([ref4_eq_A[i] for i in sch_idx]),
            "ref4_poseEq_B_v21": summarize_metrics([ref4_eq_B[i] for i in sch_idx]),
            "ref4_poseEq_C_v21": summarize_metrics([ref4_eq_C[i] for i in sch_idx]),
            "damped_poseEq_A": summarize_metrics([damp_eq_A[i] for i in sch_idx]),
            "damped_poseEq_B_v21": summarize_metrics([damp_eq_B[i] for i in sch_idx]),
            "damped_poseEq_C_v21": summarize_metrics([damp_eq_C[i] for i in sch_idx]),
        },
        "test_all568": {
            "ref4_poseEq_B_v21": summarize_metrics(ref4_eq_B),
            "damped_poseEq_B_v21": summarize_metrics(damp_eq_B),
            "decoup_coll_free": {
                "ref4_poseEq_A": dc_ref4_A, "ref4_poseEq_B_v21": dc_ref4_B, "ref4_poseEq_C_v21": dc_ref4_C,
                "damped_poseEq_A": dc_damp_A, "damped_poseEq_B_v21": dc_damp_B, "damped_poseEq_C_v21": dc_damp_C,
            },
        },
        "bootstrap_cis_sch": cis,
        "onnx_568_latency_benchmark": bench,
    }
    res_p = V21_DIR / "artifacts" / "closure3_v21_results.json"
    res_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[CLOSURE 3 DONE] Saved {res_p} in {out['wall_sec']}s!")


if __name__ == "__main__":
    main()
