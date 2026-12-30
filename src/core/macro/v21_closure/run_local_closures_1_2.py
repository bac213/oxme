"""Local Pure-CPU Runner for BoardFlow-HG v2.1 Closure 1 & Closure 2.

STRICTLY CPU ONLY (`CUDA_VISIBLE_DEVICES="-1"`), read-only reuse of archived v1/v2 checkpoints!
Outputs strictly to `e:\rwkk\tools\pcb-macro-lab\v21_closure\artifacts\closures_1_2_results.json`.

Closure 1: Disentangle `Arm B_v2(no_dpose)` coordinates + `poseV2_eq` on full 568 test boards
           (and `has_sch=1 n=350, 221 repos` subset), verifying S2's HPWL -8.8% & causal Sch gain.
Closure 2: Exact S2 §2.3.3 `±1e-7` micro-perturbation stability test on the 13 `200+` large boards
           comparing original `ref4` vs contact-normalized penetration-capped `ref4_damped`, plus
           full 568-board and 13-large-board quality/collision-free decoupling audit.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Strictly disable local GPU (RTX 5060 Ti reserved by another agent!)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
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
from v2_exp.model_boardflow_v2 import BoardFlowHGv2SchAdapter, PadAwarePoseV2Head
from v2_exp.run_v2_ablation import analytical_refine_v2, load_frozen_armA
from v21_closure.refiner_v21 import analytical_refine_v21_damped, analytical_refine_v2_traced


def count_decoup_collision_free(
    board: Dict[str, Any],
    q_pred: np.ndarray,
    pose_pred: np.ndarray,
    dist_thresh_mm: float = 5.0,
) -> Dict[str, int]:
    """Replicate S2 §2.3.2 collision-free short-range decoupling audit on movable cap pairs."""
    dpairs = board["decoup_pairs"].numpy()
    if len(dpairs) == 0:
        return {"total_mov_pairs": 0, "le5mm": 0, "le5mm_cap_free": 0, "le5mm_both_free": 0, "cap_colliding": 0}

    D = float(board["meta"]["D_mm"])
    p_mm = q_pred * D
    lock_mask = board["lock_mask"].numpy() > 0.5
    csz = board["comp_size_mm"].numpy()
    rot_odd = (pose_pred & 1) == 1
    hw = 0.5 * np.where(rot_odd, csz[:, 1], csz[:, 0])
    hh = 0.5 * np.where(rot_odd, csz[:, 0], csz[:, 1])
    is_bot_c = (pose_pred & 4) != 0
    dx = np.abs(p_mm[:, 0:1] - p_mm[None, :, 0])
    dy = np.abs(p_mm[:, 1:2] - p_mm[None, :, 1])
    same_l = is_bot_c[:, None] == is_bot_c[None, :]
    np.fill_diagonal(same_l, False)
    ov_mat = same_l & (dx < (hw[:, None] + hw[None, :])) & (dy < (hh[:, None] + hh[None, :]))
    comp_coll = ov_mat.any(axis=1)

    pad_c = board["pad_comp"].numpy()
    pad_n = board["pad_net"].numpy()
    local_xy = board["pad_local_xy"].numpy()
    pz = pose_pred[pad_c]
    is_b = (pz & 4) != 0
    kx = np.where(is_b, -local_xy[:, 0], local_xy[:, 0])
    ky = local_xy[:, 1]
    kr = pz & 3
    ox = np.where(kr == 0, kx, np.where(kr == 1, -ky, np.where(kr == 2, -kx, ky)))
    oy = np.where(kr == 0, ky, np.where(kr == 1, kx, np.where(kr == 2, -ky, -kx)))
    px = q_pred[pad_c, 0] * D + ox
    py = q_pred[pad_c, 1] * D + oy
    cn_to_pts: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)
    for pidx, (c, u) in enumerate(zip(pad_c, pad_n)):
        cn_to_pts[(int(c), int(u))].append((float(px[pidx]), float(py[pidx])))

    tot = le5 = le5_cap_f = le5_both_f = cap_col = 0
    for cap_i, ic_i, u_pwr in dpairs:
        cap_i, ic_i, u_pwr = int(cap_i), int(ic_i), int(u_pwr)
        if lock_mask[cap_i]:
            continue
        pts_c = cn_to_pts.get((cap_i, u_pwr))
        pts_ic = cn_to_pts.get((ic_i, u_pwr))
        if not pts_c or not pts_ic:
            continue
        tot += 1
        c_hit = bool(comp_coll[cap_i])
        ic_hit = bool(comp_coll[ic_i])
        if c_hit:
            cap_col += 1
        d_min = min(math.hypot(a[0] - b[0], a[1] - b[1]) for a in pts_c for b in pts_ic)
        if d_min <= dist_thresh_mm:
            le5 += 1
            if not c_hit:
                le5_cap_f += 1
                if not ic_hit:
                    le5_both_f += 1

    return {
        "total_mov_pairs": tot,
        "le5mm": le5,
        "le5mm_cap_free": le5_cap_f,
        "le5mm_both_free": le5_both_f,
        "cap_colliding": cap_col,
    }


def load_v2_adapter(ckpt_path: Path, base_a, device: torch.device) -> BoardFlowHGv2SchAdapter:
    m = BoardFlowHGv2SchAdapter(base_a, sch_dim=64, sch_dropout=0.0, freeze_backbone=True)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["state_dict"], strict=True)
    return m.to(device).eval()


@torch.no_grad()
def infer_all_archived(
    boards: List[Dict[str, Any]],
    base_a,
    model_b,
    model_c,
    pose_eq,
    device: torch.device,
) -> Dict[str, List[np.ndarray]]:
    """Run CPU inference ONCE to collect A/B/C coordinates, A_pose, B_pose, and poseV2_eq."""
    q_A, q_B, q_C = [], [], []
    p_A, p_B_full, p_eq = [], [], []
    h_A, h_B, h_C = [], [], []

    for bi, bd in enumerate(boards):
        c = collate_macro_batch([bd], device=device)
        oA = base_a(
            Xv=c["Xv"], Xu=c["Xu"], Xp=c["Xp"], b=c["b"],
            pad_comp=c["pad_comp"], pad_net=c["pad_net"], pad_role=c["pad_role"], pad_to_nc=c["pad_to_nc"],
            nc_comp=c["nc_comp"], nc_net=c["nc_net"], nc_to_nm=c["nc_to_nm"], nm_net=c["nm_net"],
            nc_same_mod_cnt=c["nc_same_mod_cnt"], net_type=c["net_type"],
            net_deg_pad=c["net_deg_pad"], net_deg_comp=c["net_deg_comp"], net_deg_mod=c["net_deg_mod"],
            group=c["group"], mod_board_id=c["mod_board_id"], node_board_id=c["node_board_id"],
            lock_mask=c["lock_mask"], q_lock=c["q_lock"], pose_lock=c["pose_lock"],
            force_drop_sch=True, return_diags=False,
        )
        oB = model_b(
            Xv=c["Xv"], Xu=c["Xu"], Xp=c["Xp"], b=c["b"],
            pad_comp=c["pad_comp"], pad_net=c["pad_net"], pad_role=c["pad_role"], pad_to_nc=c["pad_to_nc"],
            nc_comp=c["nc_comp"], nc_net=c["nc_net"], nc_to_nm=c["nc_to_nm"], nm_net=c["nm_net"],
            nc_same_mod_cnt=c["nc_same_mod_cnt"], net_type=c["net_type"],
            net_deg_pad=c["net_deg_pad"], net_deg_comp=c["net_deg_comp"], net_deg_mod=c["net_deg_mod"],
            group=c["group"], mod_board_id=c["mod_board_id"], node_board_id=c["node_board_id"],
            lock_mask=c["lock_mask"], q_lock=c["q_lock"], pose_lock=c["pose_lock"],
            Xs=c["Xs"], sch_valid=c["sch_valid"], sch_q=c["sch_q"],
            sch_edge_index=c["sch_edge_index"], sch_edge_attr=c["sch_edge_attr"], has_sch=c["has_sch"],
            force_drop_sch=False, return_aux=False,
        )
        bd_sh = apply_shuffled_sch(bd, seed=10000 + bi)
        cs = collate_macro_batch([bd_sh], device=device)
        oC = model_c(
            Xv=cs["Xv"], Xu=cs["Xu"], Xp=cs["Xp"], b=cs["b"],
            pad_comp=cs["pad_comp"], pad_net=cs["pad_net"], pad_role=cs["pad_role"], pad_to_nc=cs["pad_to_nc"],
            nc_comp=cs["nc_comp"], nc_net=cs["nc_net"], nc_to_nm=cs["nc_to_nm"], nm_net=cs["nm_net"],
            nc_same_mod_cnt=cs["nc_same_mod_cnt"], net_type=cs["net_type"],
            net_deg_pad=cs["net_deg_pad"], net_deg_comp=cs["net_deg_comp"], net_deg_mod=cs["net_deg_mod"],
            group=cs["group"], mod_board_id=cs["mod_board_id"], node_board_id=cs["node_board_id"],
            lock_mask=cs["lock_mask"], q_lock=cs["q_lock"], pose_lock=cs["pose_lock"],
            Xs=cs["Xs"], sch_valid=cs["sch_valid"], sch_q=cs["sch_q"],
            sch_edge_index=cs["sch_edge_index"], sch_edge_attr=cs["sch_edge_attr"], has_sch=cs["has_sch"],
            force_drop_sch=False, return_aux=False,
        )
        logits_eq = pose_eq(
            h_final=oA["h_node"], Xv=c["Xv"], q_pred=oA["q_pred"],
            pad_comp=c["pad_comp"], pad_net=c["pad_net"], pad_local_q=c["pad_local_q"],
            net_type=c["net_type"], net_deg_comp=c["net_deg_comp"],
            U=c["Xu"].size(0), lock_mask=c["lock_mask"], pose_lock=c["pose_lock"],
        )

        q_A.append(oA["q_pred"].numpy())
        q_B.append(oB["q_pred"].numpy())
        q_C.append(oC["q_pred"].numpy())
        p_A.append(oA["pose_logits"].argmax(-1).numpy())
        p_B_full.append(oB["pose_logits"].argmax(-1).numpy())
        p_eq.append(logits_eq.argmax(-1).numpy())
        h_A.append(np.expm1(np.clip(oA["halo_log_pred"].numpy(), 0.0, 5.0)))
        h_B.append(np.expm1(np.clip(oB["halo_log_pred"].numpy(), 0.0, 5.0)))
        h_C.append(np.expm1(np.clip(oC["halo_log_pred"].numpy(), 0.0, 5.0)))

    return {
        "q_A": q_A, "q_B": q_B, "q_C": q_C,
        "p_A": p_A, "p_B_full": p_B_full, "p_eq": p_eq,
        "h_A": h_A, "h_B": h_B, "h_C": h_C,
    }


def run_ref_batch(
    boards: List[Dict[str, Any]],
    qs: List[np.ndarray],
    ps: List[np.ndarray],
    hs: List[np.ndarray],
    mode: str,
    steps: int = 25,
) -> Tuple[List[Dict[str, float]], Dict[str, int]]:
    def _one(idx: int):
        bd = boards[idx]
        if mode == "ref4":
            qr = analytical_refine_v2(bd, qs[idx], ps[idx], steps=steps, r_T=0.08, r_AD=0.15, w_decoup=1.5)
        elif mode == "ref4_damped":
            qr, _ = analytical_refine_v21_damped(bd, qs[idx], ps[idx], steps=steps, r_T=0.08, r_AD=0.15, w_decoup=1.5)
        else:
            raise ValueError(mode)
        ev = evaluate_single_placement(bd, qr, ps[idx], hs[idx])
        dc = count_decoup_collision_free(bd, qr, ps[idx], dist_thresh_mm=5.0)
        return ev, dc

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        res = list(ex.map(_one, range(len(boards))))

    rows = [r[0] for r in res]
    dc_tot = {k: sum(r[1][k] for r in res) for k in ("total_mov_pairs", "le5mm", "le5mm_cap_free", "le5mm_both_free", "cap_colliding")}
    return rows, dc_tot


def run_perturbation_stress_test(
    large_boards: List[Dict[str, Any]],
    large_qs: List[np.ndarray],
    large_ps: List[np.ndarray],
    steps: int = 25,
) -> Dict[str, Any]:
    """Exact replica of Wave-3 S2 §2.3.3 `±1e-7` micro-perturbation stress test on 13 `200+` boards!"""
    rng = np.random.default_rng(42)
    pert_qs: List[np.ndarray] = []
    max_init_mm = 0.0
    for bd, q0 in zip(large_boards, large_qs):
        lk = bd["lock_mask"].numpy() > 0.5
        noise = rng.uniform(-1e-7, 1e-7, size=q0.shape).astype(np.float64)
        noise[lk] = 0.0
        qp = (q0.astype(np.float64) + noise).astype(np.float32)
        qp[lk] = q0[lk]
        pert_qs.append(qp)
        D = float(bd["meta"]["D_mm"])
        diff = np.hypot(qp[~lk, 0] - q0[~lk, 0], qp[~lk, 1] - q0[~lk, 1]) * D
        max_init_mm = max(max_init_mm, float(diff.max()))

    out: Dict[str, Any] = {"n_large_boards": len(large_boards), "max_init_offset_mm": max_init_mm, "methods": {}}
    for mname, fn in (
        ("ref4_orig", lambda bd, q, p: analytical_refine_v2_traced(bd, q, p, steps=steps, r_T=0.08, r_AD=0.15, w_decoup=1.5)),
        ("ref4_damped", lambda bd, q, p: analytical_refine_v21_damped(bd, q, p, steps=steps, r_T=0.08, r_AD=0.15, w_decoup=1.5, record_trace=True)),
    ):
        sep_by_step: Dict[int, List[float]] = defaultdict(list)
        clip_by_step: Dict[int, List[float]] = defaultdict(list)
        last_disp_list: List[float] = []
        hpwl_abs_diffs: List[float] = []
        decoup_abs_diffs: List[float] = []

        for bd, q0, qp, p0 in zip(large_boards, large_qs, pert_qs, large_ps):
            lk = bd["lock_mask"].numpy() > 0.5
            mov = ~lk
            q_a, tr_a = fn(bd, q0, p0)
            q_b, tr_b = fn(bd, qp, p0)
            for s in (1, 3, 5, 6, 10, 25):
                pa, pb = tr_a["p_steps"][s], tr_b["p_steps"][s]
                d_mm = np.hypot(pa[mov, 0] - pb[mov, 0], pa[mov, 1] - pb[mov, 1])
                sep_by_step[s].append(float(d_mm.mean()))
                clip_by_step[s].append(float(tr_a["clip_rates"][s]))
            last_disp_list.append(float(tr_a["step_disp_mm"][25]))

            ev_a = evaluate_single_placement(bd, q_a, p0)
            ev_b = evaluate_single_placement(bd, q_b, p0)
            hpwl_abs_diffs.append(abs(ev_a["hpwl_ratio"] - ev_b["hpwl_ratio"]))
            if not math.isnan(ev_a["decoup_p95_mm"]) and not math.isnan(ev_b["decoup_p95_mm"]):
                decoup_abs_diffs.append(abs(ev_a["decoup_p95_mm"] - ev_b["decoup_p95_mm"]))

        out["methods"][mname] = {
            "median_sep_mm_by_step": {str(s): round(float(np.median(sep_by_step[s])), 6) for s in (1, 3, 5, 6, 10, 25)},
            "mean_sep_mm_by_step": {str(s): round(float(np.mean(sep_by_step[s])), 6) for s in (1, 3, 5, 6, 10, 25)},
            "median_clip_rate_by_step": {str(s): round(float(np.median(clip_by_step[s])), 4) for s in (1, 3, 5, 6, 10, 25)},
            "step24_25_disp_mm_median": round(float(np.median(last_disp_list)), 4),
            "step24_25_disp_mm_mean": round(float(np.mean(last_disp_list)), 4),
            "terminal_hpwl_abs_diff_median": round(float(np.median(hpwl_abs_diffs)), 6),
            "terminal_decoup_abs_diff_median_mm": round(float(np.median(decoup_abs_diffs)), 6) if decoup_abs_diffs else float("nan"),
        }
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cpu")
    print("[v2.1 local] Loading test split (n=568) & archived v1/v2 checkpoints on PURE CPU...")
    bundle = load_bundle(LAB_ROOT / "data" / "boardflow_macro_v1.pt.gz")
    test_boards = unpack_split_to_boards(bundle["test"])
    print(f"[v2.1 local] Loaded test={len(test_boards)} boards in {time.time()-t0:.1f}s")

    base_a = load_frozen_armA(LAB_ROOT / "artifacts" / "ckpt_armA_netlist_hier.pt", device=device)
    model_b = load_v2_adapter(LAB_ROOT / "v2_exp" / "artifacts" / "ckpt_armB_v2_sch.pt", base_a, device=device)
    model_c = load_v2_adapter(LAB_ROOT / "v2_exp" / "artifacts" / "ckpt_armC_v2_shuffled.pt", base_a, device=device)
    pose_eq = PadAwarePoseV2Head(hidden_dim=base_a.hidden_dim).to(device).eval()
    pose_eq.load_state_dict(torch.load(LAB_ROOT / "v2_exp" / "artifacts" / "poseV2_eq.pt", map_location="cpu", weights_only=False))

    t1 = time.time()
    inf = infer_all_archived(test_boards, base_a, model_b, model_c, pose_eq, device)
    print(f"[v2.1 local] Forward inference complete for A/B/C/poseV2_eq in {time.time()-t1:.1f}s")

    # =========================================================================
    # CLOSURE 1: Bq(no_dpose) + poseV2_eq Factorial into ref4 & ref4_damped
    # =========================================================================
    print("\n=== CLOSURE 1: Bq(no_dpose) + poseV2_eq FULL 568 & SCH 350 FACTORIAL ===")
    combos = [
        ("A_Apose_ref4", inf["q_A"], inf["p_A"], inf["h_A"], "ref4"),
        ("A_eq_ref4", inf["q_A"], inf["p_eq"], inf["h_A"], "ref4"),
        ("Bq_Apose_ref4", inf["q_B"], inf["p_A"], inf["h_B"], "ref4"),
        ("Bq_eq_ref4", inf["q_B"], inf["p_eq"], inf["h_B"], "ref4"),
        ("Cq_eq_ref4", inf["q_C"], inf["p_eq"], inf["h_C"], "ref4"),
        ("A_Apose_damped", inf["q_A"], inf["p_A"], inf["h_A"], "ref4_damped"),
        ("A_eq_damped", inf["q_A"], inf["p_eq"], inf["h_A"], "ref4_damped"),
        ("Bq_Apose_damped", inf["q_B"], inf["p_A"], inf["h_B"], "ref4_damped"),
        ("Bq_eq_damped", inf["q_B"], inf["p_eq"], inf["h_B"], "ref4_damped"),
        ("Cq_eq_damped", inf["q_C"], inf["p_eq"], inf["h_C"], "ref4_damped"),
    ]
    rows_by_combo: Dict[str, List[Dict[str, float]]] = {}
    dc_by_combo: Dict[str, Dict[str, int]] = {}
    sch_idx = [i for i, bd in enumerate(test_boards) if bd["meta"]["has_sch"]]
    large_idx = [i for i, bd in enumerate(test_boards) if bd["meta"]["num_comps"] >= 200]
    is_sch = lambda bd: bool(bd["meta"]["has_sch"])

    for cname, qs, ps, hs, rmode in combos:
        rows, dc = run_ref_batch(test_boards, qs, ps, hs, mode=rmode, steps=25)
        rows_by_combo[cname] = rows
        dc_by_combo[cname] = dc
        sa = summarize_metrics(rows)
        ss = summarize_metrics([rows[i] for i in sch_idx])
        print(
            f"  {cname:16s} | ALL(568): mae={sa['coord_mae_norm']['mean']:.4f} hpwl={sa['hpwl_ratio']['median']:.4f} "
            f"decoup={sa['decoup_p95_mm']['median']:.2f} ov={sa['overlap_comp_rate']['mean']:.4f} T={sa['thermal_peak']['median']:.2f} "
            f"| SCH(350): mae={ss['coord_mae_norm']['mean']:.4f} hpwl={ss['hpwl_ratio']['median']:.4f} "
            f"| <=5mm:{dc['le5mm']}/{dc['total_mov_pairs']} capFree:{dc['le5mm_cap_free']} bothFree:{dc['le5mm_both_free']}"
        )

    c1_cis: Dict[str, Any] = {}
    pairs_to_test = [
        ("all_A_eq_vs_A_Apose_ref4", "A_Apose_ref4", "A_eq_ref4", None),
        ("all_Bq_eq_vs_A_Apose_ref4", "A_Apose_ref4", "Bq_eq_ref4", None),
        ("sch_Bq_eq_vs_A_eq_ref4", "A_eq_ref4", "Bq_eq_ref4", is_sch),
        ("sch_Bq_eq_vs_Cq_eq_ref4", "Cq_eq_ref4", "Bq_eq_ref4", is_sch),
        ("sch_Bq_Apose_vs_A_Apose_ref4", "A_Apose_ref4", "Bq_Apose_ref4", is_sch),
        ("all_A_eq_vs_A_Apose_damped", "A_Apose_damped", "A_eq_damped", None),
        ("sch_Bq_eq_vs_A_eq_damped", "A_eq_damped", "Bq_eq_damped", is_sch),
        ("sch_Bq_eq_vs_Cq_eq_damped", "Cq_eq_damped", "Bq_eq_damped", is_sch),
        ("all_damped_vs_ref4_A_Apose", "A_Apose_ref4", "A_Apose_damped", None),
        ("all_damped_vs_ref4_Bq_eq", "Bq_eq_ref4", "Bq_eq_damped", None),
    ]
    for pname, ca, cb, flt in pairs_to_test:
        c1_cis[pname] = {}
        for m in ("coord_mae_norm", "hpwl_ratio", "decoup_p95_mm", "overlap_comp_rate", "thermal_peak", "oob_rate"):
            c1_cis[pname][m] = paired_repo_bootstrap_ci(test_boards, rows_by_combo[ca], rows_by_combo[cb], m, filter_fn=flt)

    print("\n=== CLOSURE 1 & 2 KEY BOOTSTRAP 95% CIs ===")
    for pname in ("all_A_eq_vs_A_Apose_ref4", "sch_Bq_eq_vs_A_eq_ref4", "sch_Bq_eq_vs_Cq_eq_ref4", "all_A_eq_vs_A_Apose_damped", "sch_Bq_eq_vs_A_eq_damped", "sch_Bq_eq_vs_Cq_eq_damped", "all_damped_vs_ref4_A_Apose", "all_damped_vs_ref4_Bq_eq"):
        print(f"  [{pname}]")
        for m in ("coord_mae_norm", "hpwl_ratio", "decoup_p95_mm", "overlap_comp_rate", "thermal_peak"):
            c = c1_cis[pname][m]
            print(f"    {m:20s}: mean={c['mean_delta']:+.5f} med={c['median_delta']:+.5f} CI95=[{c['ci95_lo']:+.5f}, {c['ci95_hi']:+.5f}]")

    # =========================================================================
    # CLOSURE 2: S2 §2.3.3 `±1e-7` Perturbation Stress Test on 13 `200+` Large Boards
    # =========================================================================
    print(f"\n=== CLOSURE 2: S2 §2.3.3 ±1e-7 PERTURBATION STRESS TEST (n={len(large_idx)} 200+ boards) ===")
    large_bds = [test_boards[i] for i in large_idx]
    large_qs = [inf["q_A"][i] for i in large_idx]
    large_ps = [inf["p_A"][i] for i in large_idx]
    stress = run_perturbation_stress_test(large_bds, large_qs, large_ps, steps=25)
    print(json.dumps(stress, indent=2))

    # Also summarize 13 large boards quality for ref4 vs ref4_damped
    large_summary = {}
    for cname in ("A_Apose_ref4", "A_Apose_damped", "Bq_eq_ref4", "Bq_eq_damped"):
        lrows = [rows_by_combo[cname][i] for i in large_idx]
        large_summary[cname] = summarize_metrics(lrows)
        ls = large_summary[cname]
        print(
            f"  LARGE(13) {cname:16s} | mae={ls['coord_mae_norm']['mean']:.4f} hpwl={ls['hpwl_ratio']['median']:.4f} "
            f"decoup={ls['decoup_p95_mm']['median']:.2f} ov={ls['overlap_comp_rate']['mean']:.4f} "
            f"T={ls['thermal_peak']['median']:.2f} oob={ls['oob_rate']['mean']:.4f}"
        )

    out_payload = {
        "wall_sec": round(time.time() - t0, 1),
        "counts": {"test_all": len(test_boards), "test_has_sch": len(sch_idx), "test_large_200plus": len(large_idx)},
        "closure1_all568": {k: summarize_metrics(v) for k, v in rows_by_combo.items()},
        "closure1_sch350": {k: summarize_metrics([v[i] for i in sch_idx]) for k, v in rows_by_combo.items()},
        "closure1_decoup_collision_free_all568": dc_by_combo,
        "closure1_and_2_bootstrap_cis": c1_cis,
        "closure2_perturbation_stress_13large": stress,
        "closure2_large13_quality": large_summary,
    }
    out_path = V21_DIR / "artifacts" / "closures_1_2_results.json"
    out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} in {out_payload['wall_sec']}s!")


if __name__ == "__main__":
    main()
