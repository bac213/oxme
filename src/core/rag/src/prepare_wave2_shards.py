"""Prepare Wave 2 paired Sch+PCB shards (strictly excluding Wave 1 + anchors + test splits)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

RAG_LAB = Path(r"e:\rwkk\tools\pcb-rag-judge-lab")
GNN_LAB = Path(r"e:\rwkk\tools\pcb-gnn-lab")
SCH_LAB = Path(r"e:\rwkk\tools\pcb-sch-lab")

sys.path.insert(0, str(RAG_LAB / "src"))
sys.path.insert(0, str(GNN_LAB))

from prepare_paired_shards import (  # noqa: E402
    _copy_items_to_dir,
    _render_paired_board_group,
)


def _collect_wave1_used_ids() -> set:
    used = set()
    fm = RAG_LAB / "shards" / "fleet_manifest.json"
    if fm.exists():
        data = json.loads(fm.read_text(encoding="utf-8"))
        for sh in [data.get("calibration_anchors")] + list(data.get("paired_shards", [])):
            if not sh:
                continue
            mp = Path(sh["dir"]) / "manifest.json"
            if mp.exists():
                for it in json.loads(mp.read_text(encoding="utf-8")).get("items", []):
                    used.add(it["id"])
    return used


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-size", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    used_ids = _collect_wave1_used_ids()
    print(f"[wave2] excluding {len(used_ids)} Wave 1 + anchor IDs", flush=True)

    splits = json.loads((GNN_LAB / "data" / "splits_v2.json").read_text(encoding="utf-8"))
    bs = splits.get("board_splits", {})
    test_boards = set(bs["test"]) if "test" in bs and isinstance(bs["test"], list) else {k for k, v in bs.items() if v == "test"}

    manifest = json.loads((GNN_LAB / "data" / "manifest_v2.json").read_text(encoding="utf-8"))["boards"]
    bmap = {b["board_id"]: b for b in manifest}

    curated = json.loads((SCH_LAB / "data" / "curated_sheets.json").read_text(encoding="utf-8"))
    bench_50 = {str(Path(p).resolve()).lower() for p in curated.get("test_bench_50", [])}
    curated_map = {str(Path(s["path"]).resolve()).lower(): s for s in curated.get("kept_sheets", [])}
    curated_by_board = {
        s.get("board_id", "")
        for s in curated.get("kept_sheets", [])
        if s.get("split") in ("train", "val") and str(Path(s["path"]).resolve()).lower() not in bench_50
    }

    sch_root = GNN_LAB / "data" / "raw_v2_sch"
    tpl_path = GNN_LAB / "artifacts" / "v2" / "templates_v2.jsonl"

    cands: List[Dict[str, Any]] = []
    for line in tpl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        tid = t.get("template_id", "")
        bid = t.get("board_id", "")
        if tid in used_ids or bid in test_boards or bid not in bmap:
            continue
        local_pcb = GNN_LAB / bmap[bid]["local_file"]
        sch_dir = sch_root / bid
        if not local_pcb.exists() or not sch_dir.exists():
            continue
        sch_files = [p for p in sch_dir.glob("*.kicad_sch") if str(p.resolve()).lower() not in bench_50]
        if not sch_files:
            continue
        t["_pcb_path"] = str(local_pcb)
        t["_sch_files"] = [str(p) for p in sch_files]
        t["_has_curated_sch"] = bid in curated_by_board
        t["_stars"] = bmap[bid].get("stars", 0)
        cands.append(t)

    print(f"[wave2] remaining non-test paired candidates: {len(cands)}", flush=True)
    by_board: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in cands:
        by_board[t["_pcb_path"]].append(t)

    renders_root = RAG_LAB / "renders"
    shards_root = RAG_LAB / "shards"
    jobs = [(p, ts, renders_root, curated_map) for p, ts in by_board.items()]
    rendered: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_render_paired_board_group, jobs), 1):
            rendered.extend(res)
            if i % 50 == 0 or i == len(jobs):
                print(f"  [wave2] boards {i}/{len(jobs)} -> matched & rendered {len(rendered)} pairs ({time.time()-t0:.1f}s)", flush=True)

    # Sort highest quality curated pairs first, then interleave families for balanced shards
    rendered.sort(
        key=lambda x: ((20.0 if x["is_curated_sch"] else 0.0) + float(x["auto_quality_score"])),
        reverse=True,
    )
    # Place top 250 (Batch A: 5 shards x 50) first with family balance, and rest into Batch B shards
    rng = random.Random(2026)
    top_250 = rendered[: min(250, len(rendered))]
    rest = rendered[min(250, len(rendered)) :]
    rng.shuffle(top_250)
    rng.shuffle(rest)
    ordered = top_250 + rest

    # Slice into chunks of shard_size (merge tiny tail < 20 into last shard)
    chunks: List[List[Dict[str, Any]]] = []
    for i in range(0, len(ordered), args.shard_size):
        chunks.append(ordered[i : i + args.shard_size])
    if len(chunks) >= 2 and len(chunks[-1]) < 20:
        chunks[-2].extend(chunks[-1])
        chunks.pop()

    shard_summaries = []
    for idx, ch in enumerate(chunks, 1):
        sname = f"wave2_{idx:02d}"
        shard_summaries.append(_copy_items_to_dir(ch, shards_root / sname, sname))

    fam_dist = defaultdict(int)
    for it in ordered:
        fam_dist[it["family"]] += 1

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "wave2_total_pairs": len(ordered),
        "wave2_curated_sch_pairs": sum(1 for it in ordered if it["is_curated_sch"]),
        "family_distribution": dict(sorted(fam_dist.items())),
        "wave2_shards": shard_summaries,
    }
    (shards_root / "wave2_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
