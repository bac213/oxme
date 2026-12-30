"""Stage B (CPU-Only): Build 20,000-30,000 IC-Intrinsic Local 2D Layout Dataset.

Strictly enforces zero-leakage train/val/test splits from `splits_v2.json`.
Extracts canonical IC-intrinsic 2D coordinates, pad vectors, multi-relational graphs,
topology pairs/chains, and frozen SubcircuitGPS v2/v2.1 priors.

Writes:
- data/layout_{train,val,test}.pkl
- data/layout_gps_inputs_{train,val,test}.pkl  (for instant v2.1 prior refresh)
- data/layout_dataset_stats.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pickle
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .common import (
    DATA_DIR,
    GNN_LAB_ROOT,
    load_gnn_lab_module,
    read_json_retry,
    resolve_v2_onnx_path,
    update_status,
)
from .layout_tensors import (
    apply_d4_sample,
    compute_gnn_priors_for_samples,
    extract_canonical_layout_sample,
)


def _process_board_stage_b(args_tuple: Tuple[str, str, Dict[str, Any], bool]) -> List[Dict[str, Any]]:
    lab_root_str, split_name, rec, use_sch = args_tuple
    lab_root = Path(lab_root_str)
    pcb_path = lab_root / rec["local_file"]
    if not pcb_path.exists():
        return []

    kp = load_gnn_lab_module("kicad_parser_v2")
    al = load_gnn_lab_module("auto_labeler_v2")
    gf = load_gnn_lab_module("graph_features")

    try:
        board = kp.parse_kicad_pcb_v2(pcb_path, board_id=rec["board_id"])
    except Exception:
        return []

    sch_placements = None
    if use_sch and rec.get("sch_matched") and rec.get("sch_root_file"):
        sch_path = lab_root / rec["sch_root_file"]
        if sch_path.exists():
            try:
                ksch = load_gnn_lab_module("kicad_sch_parser")
                sch_data = ksch.parse_kicad_sch_file(sch_path)
                ok, _, matched_pls = ksch.match_schematic_to_board(board, sch_data, min_match_ratio=0.60)
                if ok:
                    sch_placements = matched_pls
            except Exception:
                sch_placements = None

    gt_map = al.auto_label_board_v2(board)
    preindexed = gf.build_board_net_index(board)
    ic_pins_cache: Dict[str, Any] = {}
    ics = [c for c in board.components if c.category == "IC" and c.pin_count >= 4 and not c.dnp]

    out: List[Dict[str, Any]] = []
    for ic in ics:
        s = extract_canonical_layout_sample(
            board=board,
            rec=rec,
            ic=ic,
            gt_map=gt_map,
            preindexed=preindexed,
            ic_pins_cache=ic_pins_cache,
            sch_placements=sch_placements,
            min_parts=3,
            max_parts=32,
        )
        if s is not None:
            s["split"] = split_name
            out.append(s)
    return out


def verify_d4_symmetry_equivariance(sample: Dict[str, Any]) -> None:
    """Assert C4 proper rotations (1..3) and explicit chirality-synced mirrors (4..7) preserve distances & polarity."""
    n_p = sample["n_mov"]
    px0 = sample["pin_xy"][1 : 1 + n_p]
    pn0 = sample["pin_normal"][1 : 1 + n_p]
    y0 = sample["y_gt"]
    d0 = np.hypot(y0[:, 0], y0[:, 1])
    dot0 = y0[:, 2] * pn0[:, 0] + y0[:, 3] * pn0[:, 1]
    for sym in range(1, 8):
        s_aug = apply_d4_sample(sample, sym, allow_mirror=(sym >= 4))
        pn_a = s_aug["pin_normal"][1 : 1 + n_p]
        y_a = s_aug["y_gt"]
        d_a = np.hypot(y_a[:, 0], y_a[:, 1])
        dot_a = y_a[:, 2] * pn_a[:, 0] + y_a[:, 3] * pn_a[:, 1]
        assert np.allclose(d0, d_a, atol=1e-5), f"D4 dist mismatch on sym={sym}"
        assert np.allclose(dot0, dot_a, atol=1e-5), f"D4 dot mismatch on sym={sym}"
        # Verify fixed anchor/exit positions transformed consistently with pin_xy
        px_a = s_aug["pin_xy"][1 : 1 + n_p]
        assert np.allclose(
            np.hypot(px0[:, 0], px0[:, 1]), np.hypot(px_a[:, 0], px_a[:, 1]), atol=1e-5
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage B: Build canonical 2D local layout dataset.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--no-sch", action="store_true", help="Skip .kicad_sch parsing for faster build")
    args = parser.parse_args()

    t0 = time.perf_counter()
    update_status("StageB_building_dataset")
    mf = read_json_retry(GNN_LAB_ROOT / "data" / "manifest_v2.json")
    sp = read_json_retry(GNN_LAB_ROOT / "data" / "splits_v2.json")

    board_splits = sp["board_splits"]
    split_sets = {s: set(board_splits[s]) for s in ("train", "val", "test")}
    # Assert 0 board/repo overlap
    repo_sets = {s: {r.lower() for r in sp["repo_splits"][s]} for s in ("train", "val", "test")}
    assert not (repo_sets["train"] & repo_sets["val"])
    assert not (repo_sets["train"] & repo_sets["test"])
    assert not (repo_sets["val"] & repo_sets["test"])

    by_id = {b["board_id"]: b for b in mf["boards"]}
    onnx_path = resolve_v2_onnx_path()
    print(f"[Stage B] Using frozen GNN ONNX: {onnx_path}", flush=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    stats: Dict[str, Any] = {
        "total_boards_manifest": len(by_id),
        "onnx_prior_source": str(onnx_path) if onnx_path else None,
        "splits": {},
    }
    sg_counts: Dict[str, int] = {}

    for split_name in ("train", "val", "test"):
        ts = time.perf_counter()
        recs = [by_id[bid] for bid in board_splits[split_name] if bid in by_id]
        tasks = [(str(GNN_LAB_ROOT), split_name, r, not args.no_sch) for r in recs]
        samples: List[Dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_process_board_stage_b, tasks, chunksize=24):
                samples.extend(res)

        if samples:
            verify_d4_symmetry_equivariance(samples[0])
            compute_gnn_priors_for_samples(samples, onnx_path)

        # Detach gps_cache into separate file to keep training pickles compact & blazing fast
        gps_inputs = []
        for idx, s in enumerate(samples):
            gc = s.pop("gps_cache", None)
            gps_inputs.append({"idx": idx, "board_id": s["board_id"], "ic_ref": s["ic_ref"], "gps_cache": gc})

        with (DATA_DIR / f"layout_{split_name}.pkl").open("wb") as f:
            pickle.dump(samples, f, protocol=pickle.HIGHEST_PROTOCOL)
        with (DATA_DIR / f"layout_gps_inputs_{split_name}.pkl").open("wb") as f:
            pickle.dump(gps_inputs, f, protocol=pickle.HIGHEST_PROTOCOL)

        mov_counts = [s["n_mov"] for s in samples]
        fam_cnt = Counter(s["family"] for s in samples)
        chain_cnt = sum(len(s["chains"]) for s in samples)
        pair_cnt = sum(len(s["pairs"]) for s in samples)
        same_layer_ratio = (
            float(np.mean([float(np.mean(s["y_gt"][:, 4] > 0.0)) for s in samples]))
            if samples
            else 0.0
        )

        sg_counts[split_name] = len(samples)
        stats["splits"][split_name] = {
            "boards": len(recs),
            "subgraphs": len(samples),
            "effective_8x_aug_train_samples": len(samples) * 8 if split_name == "train" else len(samples),
            "total_movable_passives": int(sum(mov_counts)),
            "mean_movable_passives": round(float(np.mean(mov_counts)) if mov_counts else 0.0, 2),
            "total_chains": int(chain_cnt),
            "total_pairs": int(pair_cnt),
            "same_layer_ratio": round(same_layer_ratio, 4),
            "families": dict(fam_cnt),
            "elapsed_sec": round(time.perf_counter() - ts, 1),
        }
        print(
            f"  [Stage B {split_name:5s}] {len(recs)} boards -> {len(samples)} subgraphs "
            f"({sum(mov_counts)} passives, {chain_cnt} chains, {pair_cnt} pairs) in {time.perf_counter()-ts:.1f}s",
            flush=True,
        )

    total_sgs = sum(sg_counts.values())
    stats["total_subgraphs"] = total_sgs
    stats["total_elapsed_sec"] = round(time.perf_counter() - t0, 1)
    (DATA_DIR / "layout_dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    update_status("StageB_layout_dataset_done", dataset_subgraphs=sg_counts, extra={"dataset_stats": stats})
    print(f"[Stage B DONE] Total subgraphs={total_sgs} ({sg_counts}) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
