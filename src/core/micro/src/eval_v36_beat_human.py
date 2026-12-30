"""V3.6 Stage 4: Full 2x4 Matrix (`bench_100` strict-v1/v2 + Corridor-NMS Top-2 + K=12 + FlowPlace Ablation)
& 200-Board Independent Unseen `v2_test` Generalization Verification.

Runs via multi-worker persistent native `eda-core-cli` (Linux on Colab L4 OR Windows locally).
Writes complete structured JSON (`v36_beat_human_eval.json`) for honest G1–G7 GO/NO-GO adjudication.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx

LAB_ROOT = Path(__file__).resolve().parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from src.bench_rust_100 import (
    aggregate_suite_metrics,
    evaluate_placement_on_fixture,
    paired_board_bootstrap_ci,
    poses_from_gt,
    run_relaxed_on_fixture,
)
from src.eval_flow_and_critic import _make_ort_cpu_session, poses_to_mov_y
from src.layout_tensors import assemble_full_pose, build_cond_and_adj
from src.model_flow_v3 import sample_flow_v3_ctmc_onnx


def score_with_critic_v2_onnx(sess: Any, sample: Dict[str, Any], y_mov: np.ndarray) -> Tuple[float, float]:
    cond, adj = build_cond_and_adj(sample)
    pose = assemble_full_pose(sample, y_mov)
    outs = sess.run(None, {"cond_feats": cond, "pose": pose, "adj": adj})
    return float(np.asarray(outs[0]).reshape(-1)[0]), float(np.asarray(outs[3]).reshape(-1)[0])
from src.rust_bridge import EdaCoreWorker
from src.train_critic_v2 import PURE_RUST_SAFE_OPS
from src.v3_p0_diagnostics import _phys_rank_key, compute_critic_ranking_audit, snap_flow_output_checked


def _onnx_audit(p: Path) -> Dict[str, Any]:
    raw = p.read_bytes()
    om = onnx.load(str(p))
    onnx.checker.check_model(om)
    ops = sorted({n.op_type for n in om.graph.node})
    unsafe = sorted(set(ops) - PURE_RUST_SAFE_OPS)
    return {
        "path": str(p),
        "size_bytes": len(raw),
        "size_mb": round(len(raw) / (1024.0 * 1024.0), 3),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "opset": int(om.opset_import[0].version) if om.opset_import else 0,
        "non_safe_ops": unsafe,
    }


def _select_corridor_nms_top2_indices(
    cands: List[Dict[str, Any]],
    scores: List[float],
    min_l2_mm: float = 1.5,
) -> Tuple[int, int, bool]:
    """Snell Corridor-NMS Top-2: pick Top-1, then highest-scoring cand with mean L2 >= min_l2_mm from Top-1."""
    ord_c = sorted(range(len(cands)), key=lambda i: (-scores[i], i))
    i1 = ord_c[0]
    y1 = np.asarray(cands[i1]["y_leg"], dtype=np.float32)[:, :2]
    for cand_i in ord_c[1:]:
        yi = np.asarray(cands[cand_i]["y_leg"], dtype=np.float32)[:, :2]
        dist_mm = float(np.mean(np.linalg.norm(yi - y1, axis=-1)) * 10.0)
        if dist_mm >= min_l2_mm:
            return i1, cand_i, True
    return i1, ord_c[1], False


def _route_eval_chunk(args_tuple: Tuple[int, str, List[Dict[str, Any]], Tuple[str, ...]]) -> List[Dict[str, Any]]:
    _, cli_str, items, spec_keys = args_tuple
    out: List[Dict[str, Any]] = []
    with EdaCoreWorker(Path(cli_str)) as worker:
        assert worker.ping()
        for item in items:
            fx = item["fx"]
            h_poses = poses_from_gt(fx)
            r_poses = run_relaxed_on_fixture(worker, fx)
            r_y = poses_to_mov_y(fx, r_poses)
            rec: Dict[str, Any] = {
                "idx": item["idx"],
                "fixture_id": fx["fixture_id"],
                "family": fx["family"],
                "relaxed_y_mov": r_y,
            }
            for sk in spec_keys:
                sp = item[sk]
                h_res = evaluate_placement_on_fixture(worker, fx, h_poses, mode="strict", strict_spec=sp)
                r_res = evaluate_placement_on_fixture(worker, fx, r_poses, mode="strict", strict_spec=sp)
                gens_out: Dict[str, List[Dict[str, Any]]] = {}
                for gname, (k_poses_list, k_meta_list) in item["gen_cands"].items():
                    k_res = []
                    for poses_k, meta_k in zip(k_poses_list, k_meta_list):
                        rk = evaluate_placement_on_fixture(
                            worker,
                            fx,
                            poses_k,
                            mode="strict",
                            strict_spec=sp,
                            proj_disp_mm=meta_k["proj_disp_mm"],
                            legalize_ok=(meta_k["status"] == "ok"),
                        )
                        rk["scores_by_critic"] = meta_k["scores_by_critic"]
                        rk["legalize_status"] = meta_k["status"]
                        rk["cand_k"] = meta_k["cand_k"]
                        rk["y_leg"] = meta_k["y_leg"]
                        k_res.append(rk)
                    gens_out[gname] = k_res
                rec[sk] = {"human": h_res, "relaxed": r_res, "gens": gens_out}
            out.append(rec)
    return out


def summarize_v36_combo(
    routed_entries: List[Dict[str, Any]],
    gen_name: str,
    critic_name: str,
    spec_key: str,
    relaxed_scores_by_critic: Dict[str, List[float]],
    nms_l2_mm: float = 1.5,
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
    human_rows = [e[spec_key]["human"] for e in routed_entries]
    relaxed_rows = [e[spec_key]["relaxed"] for e in routed_entries]

    k1_rows, top1_rows, top2_rows, nms2_rows, oracle_rows, hyb_rows = [], [], [], [], [], []
    audit_entries = []
    tier_nt, tier_ok, top2_tier_hits, nms_triggered = 0, 0, 0, 0
    top1_cu_regrets, top2_cu_regrets, nms2_cu_regrets = [], [], []

    for i_fx, e in enumerate(routed_entries):
        raw_cands = e[spec_key]["gens"][gen_name]
        cands = []
        scores = []
        for c in raw_cands:
            cc = dict(c)
            sc = float(c["scores_by_critic"][critic_name])
            cc["critic_score"] = sc
            cands.append(cc)
            scores.append(sc)
        audit_entries.append({"strict": {"k_cands": cands}})
        k1_rows.append(cands[0])

        ord_c = sorted(range(len(cands)), key=lambda i: (-scores[i], i))
        c_top1 = cands[ord_c[0]]
        c_top2 = max([cands[ord_c[0]], cands[ord_c[1]]], key=lambda x: _phys_rank_key(x, strict=True))
        ni1, ni2, trig = _select_corridor_nms_top2_indices(cands, scores, min_l2_mm=nms_l2_mm)
        if trig and ni2 != ord_c[1]:
            nms_triggered += 1
        c_nms2 = max([cands[ni1], cands[ni2]], key=lambda x: _phys_rank_key(x, strict=True))
        c_orc = max(cands, key=lambda x: _phys_rank_key(x, strict=True))

        top1_rows.append(c_top1)
        top2_rows.append(c_top2)
        nms2_rows.append(c_nms2)
        oracle_rows.append(c_orc)

        orc_cu_r = c_orc["resolved_conns"] / max(1, c_orc["total_conns"])
        top1_cu_regrets.append(max(0.0, orc_cu_r - c_top1["resolved_conns"] / max(1, c_top1["total_conns"])))
        top2_cu_regrets.append(max(0.0, orc_cu_r - c_top2["resolved_conns"] / max(1, c_top2["total_conns"])))
        nms2_cu_regrets.append(max(0.0, orc_cu_r - c_nms2["resolved_conns"] / max(1, c_nms2["total_conns"])))

        r_row = dict(e[spec_key]["relaxed"])
        r_row["critic_score"] = relaxed_scores_by_critic[critic_name][i_fx]
        pool = list(cands) + [r_row]
        ord_p = sorted(range(len(pool)), key=lambda i: (-pool[i]["critic_score"], i))
        hyb_rows.append(max([pool[ord_p[0]], pool[ord_p[1]]], key=lambda x: _phys_rank_key(x, strict=True)))

        tiers = [
            (1 if c.get("strict_feasible_300um", False) else 0, int(c["resolved_conns"]), -int(c["num_vias"]))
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
                    dt = float(scores[a] - scores[b])
                    if (dt > 0 and yt == 1.0) or (dt < 0 and yt == 0.0):
                        tier_ok += 1

    audit = compute_critic_ranking_audit(audit_entries, "strict")
    audit["tier_non_tied_pairs"] = tier_nt
    audit["tier_pairwise_acc"] = round(tier_ok / max(1, tier_nt), 4)
    audit["best_tier_in_top2_recall"] = round(top2_tier_hits / max(1, len(routed_entries)), 4)
    audit["top1_cu_regret"] = round(float(np.mean(top1_cu_regrets)), 5)
    audit["top2_cu_regret"] = round(float(np.mean(top2_cu_regrets)), 5)
    audit["nms2_cu_regret"] = round(float(np.mean(nms2_cu_regrets)), 5)
    audit["nms_swap_rate"] = round(nms_triggered / max(1, len(routed_entries)), 4)

    summary = {
        "k1": aggregate_suite_metrics(k1_rows),
        "critic_top1": aggregate_suite_metrics(top1_rows),
        "critic_top2": aggregate_suite_metrics(top2_rows),
        "nms_top2": aggregate_suite_metrics(nms2_rows),
        "oracle": aggregate_suite_metrics(oracle_rows),
        "hybrid_top2": aggregate_suite_metrics(hyb_rows),
        "critic_audit": audit,
        "boot_top1_vs_human_cu": paired_board_bootstrap_ci(top1_rows, human_rows, "copper_micro"),
        "boot_top2_vs_human_cu": paired_board_bootstrap_ci(top2_rows, human_rows, "copper_micro"),
        "boot_top2_vs_relaxed_cu": paired_board_bootstrap_ci(top2_rows, relaxed_rows, "copper_micro"),
        "boot_top2_vs_human_vias": paired_board_bootstrap_ci(top2_rows, human_rows, "mean_vias"),
        "boot_top2_vs_human_reward": paired_board_bootstrap_ci(top2_rows, human_rows, "reward_strict"),
        "boot_nms2_vs_human_cu": paired_board_bootstrap_ci(nms2_rows, human_rows, "copper_micro"),
        "boot_nms2_vs_relaxed_cu": paired_board_bootstrap_ci(nms2_rows, relaxed_rows, "copper_micro"),
        "boot_nms2_vs_top2_cu": paired_board_bootstrap_ci(nms2_rows, top2_rows, "copper_micro"),
        "boot_hyb_vs_human_cu": paired_board_bootstrap_ci(hyb_rows, human_rows, "copper_micro"),
        "boot_hyb_vs_relaxed_cu": paired_board_bootstrap_ci(hyb_rows, relaxed_rows, "copper_micro"),
    }
    raw_rows = {"top1": top1_rows, "top2": top2_rows, "nms2": nms2_rows, "hyb": hyb_rows}
    return summary, raw_rows


def _eval_suite(
    pack_items: List[Dict[str, Any]],
    gen_specs: List[Tuple[str, Any, int, float]],  # (name, onnx_sess, k, damped_alpha)
    critics: Dict[str, Any],
    spec_keys: Tuple[str, ...],
    eda_cli: Path,
    workers: int,
    suite_name: str,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    leg_counts: Dict[str, Counter[str]] = defaultdict(Counter)
    work_items: List[Dict[str, Any]] = []

    for item in pack_items:
        idx = int(item["idx"])
        fx = item["fx"]
        samp = item["sample"]
        gen_cands: Dict[str, Tuple[List[List[Dict[str, Any]]], List[Dict[str, Any]]]] = {}
        for gname, gsess, k_val, damp_a in gen_specs:
            same_q = max(1, (k_val * 3) // 4) if k_val == 8 else max(1, (k_val * 2) // 3)
            y_k, _ = sample_flow_v3_ctmc_onnx(
                gsess,
                samp,
                k=k_val,
                steps=16,
                unmask_steps=12,
                seed=1000 + idx,
                same_layer_quota=same_q,
                fx_for_damped_proj=fx if damp_a > 0.0 else None,
                damped_alpha=damp_a,
            )
            k_poses, k_meta = [], []
            for ki in range(k_val):
                poses_k, y_leg_k, leg_info = snap_flow_output_checked(
                    fx,
                    y_k[ki],
                    legalize=True,
                    enforce_polarity=True,
                    force_anchor_layer=(ki < same_q),
                    enforce_chains=True,
                )
                leg_counts[gname][leg_info["status"]] += 1
                scores_c = {cn: score_with_critic_v2_onnx(csess, samp, y_leg_k)[0] for cn, csess in critics.items()}
                k_poses.append(poses_k)
                k_meta.append({**leg_info, "scores_by_critic": scores_c, "cand_k": ki, "y_leg": np.asarray(y_leg_k, dtype=np.float32)})
            gen_cands[gname] = (k_poses, k_meta)

        wi = {"idx": idx, "fx": fx, "gen_cands": gen_cands}
        for sk in spec_keys:
            wi[sk] = item[sk]
        work_items.append(wi)

    print(
        f"[Eval-{suite_name}] Generated & scored {len(work_items)} fixtures x {len(gen_specs)} gen configs in {time.perf_counter()-t0:.1f}s "
        f"| legalize={ {k: dict(v) for k, v in leg_counts.items()} }. Routing via {workers} Rust workers...",
        flush=True,
    )

    n_w = max(1, min(workers, len(work_items)))
    chunks = [(w, str(eda_cli), work_items[w::n_w], spec_keys) for w in range(n_w)]
    routed_entries: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
        for rc in ex.map(_route_eval_chunk, chunks):
            routed_entries.extend(rc)
    routed_entries.sort(key=lambda x: x["idx"])

    samp_by_idx = {int(it["idx"]): it["sample"] for it in pack_items}
    relaxed_scores = {
        cn: [score_with_critic_v2_onnx(csess, samp_by_idx[e["idx"]], e["relaxed_y_mov"])[0] for e in routed_entries]
        for cn, csess in critics.items()
    }

    suite_out: Dict[str, Any] = {
        "num_fixtures": len(routed_entries),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "legalize_counts": {k: dict(v) for k, v in leg_counts.items()},
    }
    for sk in spec_keys:
        human_rows = [e[sk]["human"] for e in routed_entries]
        relaxed_rows = [e[sk]["relaxed"] for e in routed_entries]
        combos_out: Dict[str, Any] = {}
        rows_cache: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for gname, _, _, _ in gen_specs:
            for cname in critics.keys():
                ckey = f"{gname}__{cname}"
                cs, rc = summarize_v36_combo(routed_entries, gname, cname, sk, relaxed_scores, nms_l2_mm=1.5)
                combos_out[ckey] = cs
                rows_cache[ckey] = rc

        # Direct paired head-to-head Bootstrap CIs vs Full-120 + v2.6-45 baseline!
        base_key = "full120__v26_45"
        vs_base_ci: Dict[str, Any] = {}
        if base_key in rows_cache:
            for ckey, rc in rows_cache.items():
                if ckey == base_key:
                    continue
                vs_base_ci[ckey] = {
                    "top1_cu": paired_board_bootstrap_ci(rc["top1"], rows_cache[base_key]["top1"], "copper_micro"),
                    "top2_cu": paired_board_bootstrap_ci(rc["top2"], rows_cache[base_key]["top2"], "copper_micro"),
                    "nms2_cu": paired_board_bootstrap_ci(rc["nms2"], rows_cache[base_key]["top2"], "copper_micro"),
                    "top2_vias": paired_board_bootstrap_ci(rc["top2"], rows_cache[base_key]["top2"], "mean_vias"),
                }

        suite_out[sk] = {
            "human_gt": aggregate_suite_metrics(human_rows),
            "rust_relaxed": aggregate_suite_metrics(relaxed_rows),
            "combos": combos_out,
            "vs_full120_v26_45_ci": vs_base_ci,
        }
        print(
            f"[Eval-{suite_name} {sk.upper()}] Human={100*suite_out[sk]['human_gt']['copper_resolved_ratio_micro']:.2f}% "
            f"({suite_out[sk]['human_gt']['resolved_conns']}/{suite_out[sk]['human_gt']['total_conns']}, v={suite_out[sk]['human_gt']['mean_vias']:.2f}) | "
            f"RELAXED={100*suite_out[sk]['rust_relaxed']['copper_resolved_ratio_micro']:.2f}%",
            flush=True,
        )
        for ckey, cm in combos_out.items():
            ca = cm["critic_audit"]
            print(
                f"  {ckey:28s}: T1={100*cm['critic_top1']['copper_resolved_ratio_micro']:.2f}% "
                f"T2={100*cm['critic_top2']['copper_resolved_ratio_micro']:.2f}% ({cm['critic_top2']['resolved_conns']}, v={cm['critic_top2']['mean_vias']:.2f}) "
                f"NMS2={100*cm['nms_top2']['copper_resolved_ratio_micro']:.2f}% ({cm['nms_top2']['resolved_conns']}, v={cm['nms_top2']['mean_vias']:.2f}) "
                f"Hyb={100*cm['hybrid_top2']['copper_resolved_ratio_micro']:.2f}% (v={cm['hybrid_top2']['mean_vias']:.2f}) "
                f"Orc={100*cm['oracle']['copper_resolved_ratio_micro']:.2f}% ({cm['oracle']['resolved_conns']}, v={cm['oracle']['mean_vias']:.2f}) | "
                f"Acc={100*ca['non_tied_pairwise_acc']:.1f}% ECE={ca['ece_10bin_raw']:.4f} CuR2={ca['top2_cu_regret']:.4f}",
                flush=True,
            )

    return suite_out


def main() -> None:
    parser = argparse.ArgumentParser(description="V3.6 Full 2x4 bench_100 + 200-board blind unseen evaluation.")
    parser.add_argument("--bench-pack", type=str, required=True)
    parser.add_argument("--blind200-pack", type=str, required=True)
    parser.add_argument("--flow-full120", type=str, required=True)
    parser.add_argument("--flow-v36", type=str, required=True)
    parser.add_argument("--critic-v26-45", type=str, required=True)
    parser.add_argument("--critic-a1", type=str, required=True)
    parser.add_argument("--critic-a2", type=str, required=True)
    parser.add_argument("--critic-a3-r4", type=str, required=True)
    parser.add_argument("--eda-cli", type=str, required=True)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    t0 = time.perf_counter()
    eda_cli = Path(args.eda_cli)

    onnx_audits = {
        "flow_full120": _onnx_audit(Path(args.flow_full120)),
        "flow_v36_domino": _onnx_audit(Path(args.flow_v36)),
        "critic_v26_45": _onnx_audit(Path(args.critic_v26_45)),
        "critic_a1_listcal": _onnx_audit(Path(args.critic_a1)),
        "critic_a2_verihgn": _onnx_audit(Path(args.critic_a2)),
        "critic_a3_r4": _onnx_audit(Path(args.critic_a3_r4)),
    }

    s_full120 = _make_ort_cpu_session(Path(args.flow_full120), threads=1)
    s_v36 = _make_ort_cpu_session(Path(args.flow_v36), threads=1)
    critics = {
        "v26_45": _make_ort_cpu_session(Path(args.critic_v26_45), threads=1),
        "a1_listcal": _make_ort_cpu_session(Path(args.critic_a1), threads=1),
        "a2_verihgn": _make_ort_cpu_session(Path(args.critic_a2), threads=1),
        "a3_r4": _make_ort_cpu_session(Path(args.critic_a3_r4), threads=1),
    }

    bench_pack = pickle.load(Path(args.bench_pack).open("rb"))
    blind_pack = pickle.load(Path(args.blind200_pack).open("rb"))

    # 1. Full bench_100: 2x4 matrix + FlowPlace damped=0.0 ablation + K=12 Snell hard-board check (strict-v1 & strict-v2!)
    bench_gens = [
        ("full120", s_full120, 8, 0.25),
        ("v36_domino", s_v36, 8, 0.25),
        ("v36_domino_nodamp", s_v36, 8, 0.0),
        ("full120_k12", s_full120, 12, 0.25),
        ("v36_domino_k12", s_v36, 12, 0.25),
    ]
    bench_res = _eval_suite(
        bench_pack, bench_gens, critics, ("spec_v1", "spec_v2"), eda_cli, args.workers, "BENCH100"
    )

    # 2. Independent 200-board unseen v2_test blind check (strict-v2 only, K=8, 2 generators x 4 critics!)
    blind_gens = [
        ("full120", s_full120, 8, 0.25),
        ("v36_domino", s_v36, 8, 0.25),
    ]
    blind_res = _eval_suite(
        blind_pack, blind_gens, critics, ("spec_v2",), eda_cli, args.workers, "BLIND200"
    )

    out_data = {
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
        "onnx_audits": onnx_audits,
        "bench_100": bench_res,
        "blind_200": blind_res,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Eval-V36 ALL DONE in {out_data['total_elapsed_sec']}s] saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
