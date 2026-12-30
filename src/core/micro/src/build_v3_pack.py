"""Phase 2 Prep (Pure CPU): Build Clean P0-Repaired V3 Training Pack for Colab GPU.

Produces strictly isolated files under `artifacts/v3/pack/` (NEVER overwrites baseline `data/`):
  1. `v3_layout_{train,val,test}.pkl`
     - Extracted with P0-fixed `extract_canonical_layout_sample`:
       * ZERO hidden-GT obstacle filtering leakage
       * Deterministic inference-visible IC pin selection
       * 3-way `pad_match_mode` (exact / multi_same_net / fallback) + `polarity_valid` mask
       * Exact `z_gt` (C_4 x Z_2 token) + `anchor_layer`
       * Frozen `subcircuit_gps_v2.onnx` GNN priors
  2. `v3_critic_routed_{train,val}.pkl`
     - Repo-disjoint real `ROUTE3D` (frozen `strict` mode) candidate rollouts on ~360 train
       fixtures and ~100 val fixtures (0 repo overlap with `bench_100` / `test`!).
     - Each fixture includes Human GT, Rust RELAXED, K=8 Flow candidates (P0 grid-exact legalized),
       and (on train) 2 legalized geometric perturbations — ALL routed through real Rust `ROUTE3D`!
  3. `v3_same_l2_prefs.json`
     - Strict same-L2 preference pairs (`pcb_judge_preferences_same_l2.jsonl`) mapped via
       `paired_master_records.jsonl` -> exact `(board_id, ic_ref)` indices in `v3_layout_train/val`,
       zero cross-split edges, zero test leakage, degree-normalized `min(1, |margin|)/sqrt(d_a*d_b)`.
  4. `v3_pack_stats.json`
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

LAB_ROOT = Path(__file__).resolve().parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from src.bench_rust_100 import (
    build_strict_eval_spec,
    evaluate_placement_on_fixture,
    extract_canonical_fixture,
    poses_from_gt,
    run_relaxed_on_fixture,
)
from src.build_layout_dataset import _process_board_stage_b, verify_d4_symmetry_equivariance
from src.common import (
    ARTIFACTS_DIR,
    FAMILIES_7,
    GNN_LAB_ROOT,
    load_gnn_lab_module,
    read_json_retry,
    resolve_v2_onnx_path,
)
from src.critic_dataset import apply_degradation_modes, find_applicable_defects
from src.eval_flow_and_critic import (
    _make_ort_cpu_session,
    attach_gps_priors_to_bench_fixtures,
    poses_to_mov_y,
    sample_flow_onnx_heun_k,
)
from src.layout_tensors import (
    PAD_MATCH_EXACT,
    PAD_MATCH_FALLBACK,
    PAD_MATCH_MULTI_SAME_NET,
    compute_gnn_priors_for_samples,
    fixture_to_layout_sample,
)
from src.rust_bridge import EdaCoreWorker
from src.v3_p0_diagnostics import snap_flow_output_checked


def _extract_fixtures_for_board(args_tuple: Tuple[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    lab_root_str, rec = args_tuple
    p = Path(lab_root_str) / rec["local_file"]
    if not p.exists():
        return []
    kp = load_gnn_lab_module("kicad_parser_v2")
    al = load_gnn_lab_module("auto_labeler_v2")
    gf = load_gnn_lab_module("graph_features")
    try:
        board = kp.parse_kicad_pcb_v2(p, board_id=rec["board_id"])
    except Exception:
        return []
    gt_map = al.auto_label_board_v2(board)
    comp_by_ref = {c.ref: c for c in board.components if not c.dnp}
    ics = [c for c in board.components if c.category == "IC" and c.pin_count >= 4 and not c.dnp]
    ic_pins_cache: Dict[str, Any] = {}
    out: List[Dict[str, Any]] = []
    for ic in ics:
        fx = extract_canonical_fixture(
            board, rec, ic, gt_map, comp_by_ref, ic_pins_cache, gf.PASSIVE_CATS,
            filter_gt_colliding_obs=False,
        )
        if fx is not None:
            # Keep compact cap on max usable area for blazing fast ROUTE3D rollouts (still diverse!)
            if fx["usable_nm"].width() <= 66_000_000 and fx["usable_nm"].height() <= 66_000_000:
                out.append(fx)
    return out


def select_stratified_fixtures(candidates: List[Dict[str, Any]], target_n: int) -> List[Dict[str, Any]]:
    by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for fx in candidates:
        by_fam[fx["family"]].append(fx)
    for fam, items in by_fam.items():
        items.sort(
            key=lambda fx: (
                0 if fx["pkg_type"] in ("QFN/DFN", "LQFP/QFP", "TSSOP/SSOP") else 1,
                -(len(fx["chains"]) * 3 + len(fx["pairs"]) * 2),
                abs(len(fx["parts"]) - 9),
                fx["fixture_id"],
            )
        )
    per_fam = max(1, target_n // len(FAMILIES_7))
    picked: List[Dict[str, Any]] = []
    picked_ids = set()
    repo_cnt: Counter[str] = Counter()
    for max_repo in (1, 2, 4, 8):
        for fam in FAMILIES_7:
            cur = sum(1 for x in picked if x["family"] == fam)
            need = per_fam - cur
            if need <= 0:
                continue
            for fx in by_fam[fam]:
                if fx["fixture_id"] in picked_ids:
                    continue
                rk = fx["repo"].lower()
                if repo_cnt[rk] >= max_repo:
                    continue
                picked.append(fx)
                picked_ids.add(fx["fixture_id"])
                repo_cnt[rk] += 1
                need -= 1
                if need <= 0:
                    break
    if len(picked) < target_n:
        rest = [fx for fx in candidates if fx["fixture_id"] not in picked_ids]
        rest.sort(key=lambda fx: (repo_cnt[fx["repo"].lower()], abs(len(fx["parts"]) - 9), fx["fixture_id"]))
        for fx in rest:
            picked.append(fx)
            picked_ids.add(fx["fixture_id"])
            repo_cnt[fx["repo"].lower()] += 1
            if len(picked) >= target_n:
                break
    return picked[:target_n]


def _route_critic_chunk(
    args_tuple: Tuple[int, List[Tuple[int, Dict[str, Any], Dict[str, Any], List[Tuple[str, List[Dict[str, Any]], np.ndarray, Dict[str, Any]]]]]]
) -> List[Dict[str, Any]]:
    _, items = args_tuple
    out: List[Dict[str, Any]] = []
    with EdaCoreWorker() as worker:
        assert worker.ping()
        for idx, fx, samp, cand_specs in items:
            spec = build_strict_eval_spec(fx)
            if len(spec["connections_spec"]) == 0:
                continue
            # Also add RELAXED candidate
            try:
                r_poses = run_relaxed_on_fixture(worker, fx)
                r_y = poses_to_mov_y(fx, r_poses)
                all_cands = list(cand_specs) + [("relaxed", r_poses, r_y, {"status": "ok", "proj_disp_mm": 0.0})]
            except Exception:
                all_cands = list(cand_specs)

            routed_cands: List[Dict[str, Any]] = []
            for source_tag, poses_c, y_mov_c, leg_info in all_cands:
                try:
                    ev = evaluate_placement_on_fixture(
                        worker,
                        fx,
                        poses_c,
                        mode="strict",
                        strict_spec=spec,
                        proj_disp_mm=float(leg_info.get("proj_disp_mm", 0.0)),
                        legalize_ok=(leg_info.get("status", "ok") == "ok"),
                    )
                except Exception:
                    continue
                routed_cands.append(
                    {
                        "source": source_tag,
                        "y_mov": y_mov_c.astype(np.float32),
                        "strict_feasible_300um": bool(ev["strict_feasible_300um"]),
                        "strict_feasible_0um": bool(ev["strict_feasible_0um"]),
                        "resolved_conns": int(ev["resolved_conns"]),
                        "total_conns": int(ev["total_conns"]),
                        "resolved_ratio": float(ev["resolved_ratio"]),
                        "num_vias": int(ev["num_vias"]),
                        "wirelength_mm": float(ev["wirelength_mm"]),
                        "reward_strict": float(ev["reward_strict"]),
                        "proj_disp_mm": float(ev["proj_disp_mm"]),
                        "overlaps": int(ev["overlaps"]),
                        "collisions_300um": int(ev["collisions_300um"]),
                        "crossings": int(ev["crossings"]),
                        "chain_ok": int(ev["chain_ok"]),
                        "chain_total": int(ev["chain_total"]),
                        "polarity_ok": int(ev["polarity_ok"]),
                    }
                )
            if len(routed_cands) >= 2:
                # Keep compact sample without gps_cache
                samp_clean = {k: v for k, v in samp.items() if k != "gps_cache"}
                out.append(
                    {
                        "fixture_id": fx["fixture_id"],
                        "board_id": fx["board_id"],
                        "repo": fx["repo"],
                        "family": fx["family"],
                        "sample": samp_clean,
                        "candidates": routed_cands,
                    }
                )
    return out


def build_same_l2_preference_index(
    train_samples: List[Dict[str, Any]],
    val_samples: List[Dict[str, Any]],
) -> Dict[str, Any]:
    rag_root = LAB_ROOT.parent / "pcb-rag-judge-lab" / "outputs"
    master_p = rag_root / "paired_master_records.jsonl"
    prefs_p = rag_root / "pcb_judge_preferences_same_l2.jsonl"
    if not master_p.exists() or not prefs_p.exists():
        return {"train_pairs": [], "val_pairs": [], "stats": {"missing_files": True}}

    id_to_meta: Dict[str, Tuple[str, str]] = {}
    for line in master_p.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sm = r.get("_source_meta", {})
        bid = sm.get("board_id", "")
        iref = sm.get("anchor_ic", {}).get("ref", "")
        if bid and iref:
            id_to_meta[r["id"]] = (bid, iref)

    train_key_to_idx = {(s["board_id"], s["ic_ref"]): i for i, s in enumerate(train_samples)}
    val_key_to_idx = {(s["board_id"], s["ic_ref"]): i for i, s in enumerate(val_samples)}

    raw_prefs = [json.loads(l) for l in prefs_p.read_text(encoding="utf-8-sig").splitlines() if l.strip()]

    def _collect(key_map: Dict[Tuple[str, str], int]) -> List[Dict[str, Any]]:
        matched: List[Tuple[int, int, float, str, str, str]] = []
        deg: Counter[int] = Counter()
        for r in raw_prefs:
            if not r.get("same_l2", False):
                continue
            wk = id_to_meta.get(r["winner_id"])
            lk = id_to_meta.get(r["loser_id"])
            if wk is None or lk is None:
                continue
            wi = key_map.get(wk)
            li = key_map.get(lk)
            if wi is None or li is None or wi == li:
                continue
            margin = abs(float(r.get("margin", 0.0)))
            if margin <= 1e-6:
                continue
            matched.append((wi, li, margin, str(r.get("winner_l2", "")), str(r["winner_id"]), str(r["loser_id"])))
            deg[wi] += 1
            deg[li] += 1
        out_rows: List[Dict[str, Any]] = []
        for wi, li, margin, l2, wid, lid in matched:
            w = min(1.0, margin) / math.sqrt(float(max(1, deg[wi]) * max(1, deg[li])))
            out_rows.append(
                {
                    "winner_idx": int(wi),
                    "loser_idx": int(li),
                    "margin": round(margin, 4),
                    "weight": round(float(w), 6),
                    "l2": l2,
                    "winner_id": wid,
                    "loser_id": lid,
                }
            )
        return out_rows

    tr_pairs = _collect(train_key_to_idx)
    va_pairs = _collect(val_key_to_idx)
    return {
        "train_pairs": tr_pairs,
        "val_pairs": va_pairs,
        "stats": {
            "raw_same_l2_total": len(raw_prefs),
            "mapped_train_pairs": len(tr_pairs),
            "mapped_val_pairs": len(va_pairs),
            "unique_train_nodes": len({x["winner_idx"] for x in tr_pairs} | {x["loser_idx"] for x in tr_pairs}),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean V3 dataset & real-ROUTE3D Critic pack on CPU.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--train-route-fixtures", type=int, default=320)
    parser.add_argument("--val-route-fixtures", type=int, default=100)
    parser.add_argument("--skip-layout-rebuild", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    pack_dir = ARTIFACTS_DIR / "v3" / "pack"
    pack_dir.mkdir(parents=True, exist_ok=True)

    mf = read_json_retry(GNN_LAB_ROOT / "data" / "manifest_v2.json")
    sp = read_json_retry(GNN_LAB_ROOT / "data" / "splits_v2.json")
    board_splits = sp["board_splits"]
    by_id = {b["board_id"]: b for b in mf["boards"]}
    onnx_path = resolve_v2_onnx_path()
    print(f"[V3-Pack] Starting pure-CPU build (workers={args.workers}, gps_onnx={onnx_path})", flush=True)

    # 1. Clean P0-fixed layout_{train,val,test}.pkl
    layout_stats: Dict[str, Any] = {}
    splits_data: Dict[str, List[Dict[str, Any]]] = {}
    if args.skip_layout_rebuild and all((pack_dir / f"v3_layout_{s}.pkl").exists() for s in ("train", "val", "test")):
        for s_name in ("train", "val", "test"):
            with (pack_dir / f"v3_layout_{s_name}.pkl").open("rb") as f:
                splits_data[s_name] = pickle.load(f)
        print(f"[V3-Pack] Loaded existing clean v3_layout splits: { {k: len(v) for k, v in splits_data.items()} }", flush=True)
    else:
        for split_name in ("train", "val", "test"):
            ts = time.perf_counter()
            recs = [by_id[bid] for bid in board_splits[split_name] if bid in by_id]
            tasks = [(str(GNN_LAB_ROOT), split_name, r, True) for r in recs]
            samples: List[Dict[str, Any]] = []
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
                for res in ex.map(_process_board_stage_b, tasks, chunksize=24):
                    samples.extend(res)
            if samples:
                verify_d4_symmetry_equivariance(samples[0])
                compute_gnn_priors_for_samples(samples, onnx_path)
            for s in samples:
                s.pop("gps_cache", None)
            with (pack_dir / f"v3_layout_{split_name}.pkl").open("wb") as f:
                pickle.dump(samples, f, protocol=pickle.HIGHEST_PROTOCOL)
            splits_data[split_name] = samples

            # Count pad_match_mode distribution
            modes = np.concatenate([s["pad_match_mode"] for s in samples]) if samples else np.array([], dtype=np.uint8)
            n_m = max(1, len(modes))
            layout_stats[split_name] = {
                "subgraphs": len(samples),
                "total_mov": int(len(modes)),
                "pad_match_exact_rate": round(float(np.sum(modes == PAD_MATCH_EXACT)) / n_m, 4),
                "pad_match_multi_rate": round(float(np.sum(modes == PAD_MATCH_MULTI_SAME_NET)) / n_m, 4),
                "pad_match_fallback_rate": round(float(np.sum(modes == PAD_MATCH_FALLBACK)) / n_m, 4),
                "elapsed_sec": round(time.perf_counter() - ts, 1),
            }
            print(f"[V3-Pack] Clean {split_name}: {layout_stats[split_name]}", flush=True)

    # 2. Same-L2 preference mapping (strictly within train & val)
    pref_bundle = build_same_l2_preference_index(splits_data["train"], splits_data["val"])
    (pack_dir / "v3_same_l2_prefs.json").write_text(
        json.dumps(pref_bundle, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[V3-Pack] Same-L2 preferences: {pref_bundle['stats']}", flush=True)

    # 3. Real ROUTE3D Critic rollout datasets on repo-disjoint train & val fixtures
    flow_onnx = ARTIFACTS_DIR / "subcircuit_flow_placer.onnx"
    flow_sess = _make_ort_cpu_session(flow_onnx, threads=1)
    rng = np.random.default_rng(20261217)
    critic_route_stats: Dict[str, Any] = {}

    for split_name, target_n, add_perturbed in (
        ("val", args.val_route_fixtures, False),
        ("train", args.train_route_fixtures, True),
    ):
        ts = time.perf_counter()
        recs = [by_id[bid] for bid in board_splits[split_name] if bid in by_id]
        # Scan enough boards to get rich stratified candidates without scanning all 4555 train boards unnecessarily
        if split_name == "train":
            # Deterministically subsample 900 train boards across diverse repos for fast fixture discovery
            recs_scan = recs[:: max(1, len(recs) // 900)][:900]
        else:
            recs_scan = recs

        cand_fxs: List[Dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_extract_fixtures_for_board, [(str(GNN_LAB_ROOT), r) for r in recs_scan], chunksize=16):
                cand_fxs.extend(res)
        selected = select_stratified_fixtures(cand_fxs, target_n=target_n)
        samps = [fixture_to_layout_sample(fx) for fx in selected]
        attach_gps_priors_to_bench_fixtures(selected, samps, onnx_path)
        print(f"[V3-Pack] Critic-Route {split_name}: selected {len(selected)} fixtures from {len(cand_fxs)} cands ({time.perf_counter()-ts:.1f}s). Generating candidates...", flush=True)

        work_items = []
        for idx, (fx, samp) in enumerate(zip(selected, samps)):
            cands_for_fx: List[Tuple[str, List[Dict[str, Any]], np.ndarray, Dict[str, Any]]] = []
            # 1) Human GT
            h_poses = poses_from_gt(fx)
            cands_for_fx.append(("human_gt", h_poses, poses_to_mov_y(fx, h_poses), {"status": "ok", "proj_disp_mm": 0.0}))

            # 2) K=8 Flow candidates (diverse temps + same/dual layer + P0 grid-exact legalizer)
            y_k = sample_flow_onnx_heun_k(flow_sess, samp, k=8, steps=16, seed=5000 + idx)
            for k_i in range(8):
                poses_k, y_leg_k, leg_info = snap_flow_output_checked(
                    fx,
                    y_k[k_i],
                    legalize=True,
                    enforce_polarity=True,
                    force_anchor_layer=(k_i < 6),
                    enforce_chains=True,
                )
                cands_for_fx.append((f"flow_k{k_i}", poses_k, y_leg_k, leg_info))

            # 3) On train, add 2 legalized realistic perturbations (real ROUTE3D outcomes of subtle defects!)
            if add_perturbed:
                app = find_applicable_defects(samp)
                if app:
                    avail = list(app.keys())
                    for p_i in range(2):
                        m_pick = [int(rng.choice(avail))]
                        y_neg, _, _, _ = apply_degradation_modes(samp, m_pick, rng, applicable=app)
                        poses_p, y_leg_p, leg_p = snap_flow_output_checked(
                            fx, y_neg, legalize=True, enforce_polarity=False, force_anchor_layer=False, enforce_chains=False
                        )
                        cands_for_fx.append((f"perturb_{p_i}", poses_p, y_leg_p, leg_p))

            work_items.append((idx, fx, samp, cands_for_fx))

        n_w = max(1, min(args.workers, len(work_items)))
        chunks = [(w, work_items[w::n_w]) for w in range(n_w)]
        routed_rows: List[Dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
            for r_chunk in ex.map(_route_critic_chunk, chunks):
                routed_rows.extend(r_chunk)

        with (pack_dir / f"v3_critic_routed_{split_name}.pkl").open("wb") as f:
            pickle.dump(routed_rows, f, protocol=pickle.HIGHEST_PROTOCOL)

        n_cands = sum(len(r["candidates"]) for r in routed_rows)
        critic_route_stats[split_name] = {
            "fixtures": len(routed_rows),
            "total_routed_candidates": n_cands,
            "elapsed_sec": round(time.perf_counter() - ts, 1),
        }
        print(f"[V3-Pack] Critic-Route {split_name} DONE: {critic_route_stats[split_name]}", flush=True)

    summary = {
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
        "layout_splits": layout_stats,
        "same_l2_prefs": pref_bundle["stats"],
        "critic_routed": critic_route_stats,
    }
    (pack_dir / "v3_pack_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[V3-Pack ALL DONE in {summary['total_elapsed_sec']}s]", flush=True)


if __name__ == "__main__":
    main()
