"""Phase 3 Prep (Pure CPU, 0 Local GPU, 0 CU): Build V3 DAgger Round 2 + Online GRPO Fixture Pack.

Strictly enforces ZERO leakage vs `bench_100` and `v2_test` (asserts 0 overlapping board_ids & repos).
Writes strictly under `artifacts/v3_phase3/pack/` (NEVER touches `artifacts/v3/` Stage 2 baselines):
  1. `v3_phase3_dagger_train.pkl`: 300 train fixtures x (6 V3-CTMC + 6 V3-5D + Human + RELAXED) -> ~4,200 real strict ROUTE3D trajectories
  2. `v3_phase3_dagger_val.pkl`:   100 val fixtures   x (6 V3-CTMC + 6 V3-5D + Human + RELAXED) -> ~1,400 real strict ROUTE3D trajectories
  3. `v3_grpo_fixtures_train.pkl`: 300 compact train (fx, sample) pairs with frozen strict_spec & GNN priors for live Colab online Rust ROUTE3D GRPO
  4. `v3_grpo_fixtures_val.pkl`:    60 compact val   (fx, sample) pairs for live GRPO validation & anti-drift gating
  5. `phase3_pack_stats.json`
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

LAB_ROOT = Path(__file__).resolve().parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from src.bench_rust_100 import (
    build_strict_eval_spec,
    poses_from_gt,
)
from src.build_v3_pack import (
    _extract_fixtures_for_board,
    _route_critic_chunk,
    select_stratified_fixtures,
)
from src.common import ARTIFACTS_DIR, DATA_DIR, GNN_LAB_ROOT, read_json_retry, resolve_v2_onnx_path
from src.eval_flow_and_critic import (
    _make_ort_cpu_session,
    attach_gps_priors_to_bench_fixtures,
    poses_to_mov_y,
    sample_flow_onnx_heun_k,
)
from src.layout_tensors import fixture_to_layout_sample
from src.model_flow_v3 import sample_flow_v3_ctmc_onnx
from src.v3_p0_diagnostics import snap_flow_output_checked


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 3 DAgger Round 2 + GRPO fixture pack on pure CPU.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--train-fixtures", type=int, default=300)
    parser.add_argument("--val-fixtures", type=int, default=100)
    parser.add_argument("--k-per-model", type=int, default=6)
    args = parser.parse_args()

    t0 = time.perf_counter()
    v3_dir = ARTIFACTS_DIR / "v3"
    pack_dir = ARTIFACTS_DIR / "v3_phase3" / "pack"
    pack_dir.mkdir(parents=True, exist_ok=True)

    ctmc_onnx = v3_dir / "subcircuit_flow_v3_ctmc.onnx"
    f5d_onnx = v3_dir / "subcircuit_flow_v3_5d_baseline.onnx"
    gps_onnx = resolve_v2_onnx_path()
    assert ctmc_onnx.exists() and f5d_onnx.exists(), "Missing Stage 2 V3 ONNX models in artifacts/v3/"

    ctmc_sess = _make_ort_cpu_session(ctmc_onnx, threads=1)
    f5d_sess = _make_ort_cpu_session(f5d_onnx, threads=1)

    mf = read_json_retry(GNN_LAB_ROOT / "data" / "manifest_v2.json")
    sp = read_json_retry(GNN_LAB_ROOT / "data" / "splits_v2.json")
    board_splits = sp["board_splits"]
    by_id = {b["board_id"]: b for b in mf["boards"]}

    # Strict zero-leakage sentinel sets from test split & bench_100
    test_board_ids = set(board_splits["test"])
    test_repos = {r.lower() for r in sp["repo_splits"]["test"]}
    with (DATA_DIR / "bench_100_fixtures.pkl").open("rb") as f:
        bench_fxs = pickle.load(f)
    test_board_ids |= {fx["board_id"] for fx in bench_fxs}
    test_repos |= {fx["repo"].lower() for fx in bench_fxs}

    stats: Dict[str, Any] = {}
    for split_name, target_n, grpo_cap in (
        ("val", args.val_fixtures, 60),
        ("train", args.train_fixtures, args.train_fixtures),
    ):
        ts = time.perf_counter()
        recs = [by_id[bid] for bid in board_splits[split_name] if bid in by_id]
        if split_name == "train":
            # Scan 950 diverse train boards (different stride from Stage 2 for even broader coverage)
            recs_scan = recs[:: max(1, len(recs) // 950)][:950]
        else:
            recs_scan = recs

        cand_fxs: List[Dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_extract_fixtures_for_board, [(str(GNN_LAB_ROOT), r) for r in recs_scan], chunksize=16):
                cand_fxs.extend(res)

        selected = select_stratified_fixtures(cand_fxs, target_n=target_n)
        # Hard leakage assertions
        sel_bids = {fx["board_id"] for fx in selected}
        sel_repos = {fx["repo"].lower() for fx in selected}
        assert not (sel_bids & test_board_ids), f"LEAKAGE DETECTED in {split_name} board_ids!"
        assert not (sel_repos & test_repos), f"LEAKAGE DETECTED in {split_name} repos!"

        samps = [fixture_to_layout_sample(fx) for fx in selected]
        attach_gps_priors_to_bench_fixtures(selected, samps, gps_onnx)
        print(
            f"[Phase3-Pack {split_name}] Selected {len(selected)} leak-free fixtures from {len(cand_fxs)} cands ({time.perf_counter()-ts:.1f}s). "
            f"Generating {args.k_per_model} CTMC + {args.k_per_model} 5D candidates per fixture...",
            flush=True,
        )

        # Save compact GRPO fixtures bundle (strictly train/val only) for native Colab online Rust ROUTE3D!
        grpo_items = []
        for fx, samp in zip(selected[:grpo_cap], samps[:grpo_cap]):
            spec = build_strict_eval_spec(fx)
            if len(spec["connections_spec"]) == 0:
                continue
            samp_clean = {k: v for k, v in samp.items() if k != "gps_cache"}
            grpo_items.append({"fx": fx, "sample": samp_clean, "strict_spec": spec})
        with (pack_dir / f"v3_grpo_fixtures_{split_name}.pkl").open("wb") as f:
            pickle.dump(grpo_items, f, protocol=pickle.HIGHEST_PROTOCOL)

        work_items = []
        leg_cnt: Counter[str] = Counter()
        k_m = int(args.k_per_model)
        same_q = max(1, (k_m * 2) // 3)  # e.g. 4 same-layer + 2 dual-layer out of 6

        for idx, (fx, samp) in enumerate(zip(selected, samps)):
            cands_for_fx: List[Tuple[str, List[Dict[str, Any]], np.ndarray, Dict[str, Any]]] = []
            # 1) Human GT
            h_poses = poses_from_gt(fx)
            cands_for_fx.append(("human_gt", h_poses, poses_to_mov_y(fx, h_poses), {"status": "ok", "proj_disp_mm": 0.0}))

            # 2) K candidates from Stage 2 V3-CTMC (with damped projection)
            y_ctmc, _ = sample_flow_v3_ctmc_onnx(
                ctmc_sess,
                samp,
                k=k_m,
                steps=16,
                unmask_steps=12,
                seed=7000 + idx,
                same_layer_quota=same_q,
                fx_for_damped_proj=fx,
                damped_alpha=0.25,
            )
            for ki in range(k_m):
                poses_k, y_leg_k, leg_info = snap_flow_output_checked(
                    fx,
                    y_ctmc[ki],
                    legalize=True,
                    enforce_polarity=True,
                    force_anchor_layer=(ki < same_q),
                    enforce_chains=True,
                )
                leg_cnt[leg_info["status"]] += 1
                cands_for_fx.append((f"v3_ctmc_k{ki}", poses_k, y_leg_k, leg_info))

            # 3) K candidates from Stage 2 V3-5D P0-Fixed Baseline
            y_5d = sample_flow_onnx_heun_k(f5d_sess, samp, k=k_m, steps=16, seed=8000 + idx)
            for ki in range(k_m):
                poses_k, y_leg_k, leg_info = snap_flow_output_checked(
                    fx,
                    y_5d[ki],
                    legalize=True,
                    enforce_polarity=True,
                    force_anchor_layer=(ki < same_q),
                    enforce_chains=True,
                )
                leg_cnt[leg_info["status"]] += 1
                cands_for_fx.append((f"v3_5d_k{ki}", poses_k, y_leg_k, leg_info))

            work_items.append((idx, fx, samp, cands_for_fx))

        print(
            f"[Phase3-Pack {split_name}] Generated {len(work_items)*2*k_m} V3 candidates (legalize={dict(leg_cnt)}) "
            f"in {time.perf_counter()-ts:.1f}s. Routing ALL via Rust ROUTE3D ({args.workers} workers)...",
            flush=True,
        )

        n_w = max(1, min(args.workers, len(work_items)))
        chunks = [(w, work_items[w::n_w]) for w in range(n_w)]
        routed_rows: List[Dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
            for r_chunk in ex.map(_route_critic_chunk, chunks):
                routed_rows.extend(r_chunk)

        with (pack_dir / f"v3_phase3_dagger_{split_name}.pkl").open("wb") as f:
            pickle.dump(routed_rows, f, protocol=pickle.HIGHEST_PROTOCOL)

        tot_c = sum(len(r["candidates"]) for r in routed_rows)
        stats[split_name] = {
            "fixtures": len(routed_rows),
            "grpo_fixtures": len(grpo_items),
            "total_routed_candidates": tot_c,
            "legalize_counts": dict(leg_cnt),
            "zero_test_repo_overlap": True,
            "elapsed_sec": round(time.perf_counter() - ts, 1),
        }
        print(f"[Phase3-Pack {split_name} DONE] {stats[split_name]}", flush=True)

    summary = {
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
        "splits": stats,
    }
    (pack_dir / "phase3_pack_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Phase3-Pack ALL DONE in {summary['total_elapsed_sec']}s]", flush=True)


if __name__ == "__main__":
    main()
