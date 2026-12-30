"""Build V3 training tensors & slim Colab upload bundle strictly on local CPU.

Outputs (inside artifacts/v3/data/, never overwriting legacy data/processed/):
  - layout_v3_train.pkl, layout_v3_val.pkl, layout_v3_test.pkl
  - critic_prefs_same_l2_v3.pkl (from 1,811 strict same-L2 preference pairs, repo-split, degree-weighted)
  - artifacts/v3/v3_colab_bundle.tar.gz (slim code + V3 tensors + critic defect packs, ZERO raw .kicad_sch!)
"""

from __future__ import annotations

import json
import math
import pickle
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .sch_aesthetic_filter import _load_split_lookup
from .sch_critic_dataset import extract_critic_graph
from .sch_dataset import build_layout_graph_from_sheet
from .sch_parser import parse_kicad_sch_sheet

LAB_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = LAB_ROOT.parent.parent
RAW_SCH_ROOT = REPO_ROOT / "tools" / "pcb-gnn-lab" / "data" / "raw_v2_sch"
RAG_OUT_ROOT = REPO_ROOT / "tools" / "pcb-rag-judge-lab" / "outputs"
V3_ROOT = LAB_ROOT / "artifacts" / "v3"
V3_DATA = V3_ROOT / "data"


def build_layout_v3(max_nodes: int = 360) -> Dict[str, int]:
    t0 = time.time()
    curated = json.loads((LAB_ROOT / "data" / "curated_sheets.json").read_text(encoding="utf-8"))
    kept = curated["kept_sheets"]

    V3_DATA.mkdir(parents=True, exist_ok=True)
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    skipped = 0
    for idx, rec in enumerate(kept, 1):
        sh = parse_kicad_sch_sheet(rec["path"])
        if sh is None or len(sh.components) < 5 or len(sh.nets) < 2:
            skipped += 1
            continue
        if len(sh.components) + len(sh.nets) > max_nodes:
            skipped += 1
            continue
        g = build_layout_graph_from_sheet(
            sh,
            split=rec["split"],
            board_id=rec["board_id"],
            repo=rec["repo"],
            include_targets=True,
        )
        splits[rec["split"]].append(g)
        if idx % 500 == 0 or idx == len(kept):
            print(
                f"[LayoutV3 {idx}/{len(kept)}] train={len(splits['train'])} val={len(splits['val'])} "
                f"test={len(splits['test'])} skipped={skipped} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    for sp, items in splits.items():
        with open(V3_DATA / f"layout_v3_{sp}.pkl", "wb") as fh:
            pickle.dump(items, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return {sp: len(items) for sp, items in splits.items()}


def build_same_l2_prefs_v3(max_comps: int = 260) -> Dict[str, Any]:
    t0 = time.time()
    curated = json.loads((LAB_ROOT / "data" / "curated_sheets.json").read_text(encoding="utf-8"))
    _, _, repo_to_split = _load_split_lookup()

    # Locked test & val repos (STRICT zero leakage into train!)
    test_repos: Set[str] = {rp.lower() for rp, sp in repo_to_split.items() if sp == "test"}
    val_repos: Set[str] = {rp.lower() for rp, sp in repo_to_split.items() if sp == "val"}
    for r in curated["kept_sheets"]:
        rp = (r.get("repo") or "").lower()
        if not rp:
            continue
        if r["split"] == "test":
            test_repos.add(rp)
        elif r["split"] == "val":
            val_repos.add(rp)
    val_repos -= test_repos

    # Map sample_id -> (board_id, sheet_name, source_repo) from paired_master_records.jsonl
    id_meta: Dict[str, Tuple[str, str, str]] = {}
    master_p = RAG_OUT_ROOT / "paired_master_records.jsonl"
    with open(master_p, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sid = rec.get("id", "")
            sm = rec.get("_source_meta") or {}
            bid = sm.get("board_id", "")
            sname = sm.get("sheet_name", "")
            srepo = (sm.get("source_repo") or "").lower()
            if sid and bid:
                id_meta[sid] = (bid, sname, srepo)

    prefs_p = RAG_OUT_ROOT / "sch_judge_preferences_same_l2.jsonl"
    raw_prefs = [
        json.loads(line)
        for line in prefs_p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"[SameL2] Loaded {len(raw_prefs)} raw same-L2 sch preferences", flush=True)

    # Cache extracted critic graphs per unique (board_id, sheet_name)
    graph_cache: Dict[Tuple[str, str], Optional[Dict[str, Any]]] = {}

    def _resolve_graph(sample_id: str, fallback_board: str) -> Tuple[Optional[Dict[str, Any]], str]:
        bid, sname, srepo = id_meta.get(sample_id, (fallback_board, "", ""))
        if not srepo and "__" in bid:
            srepo = bid.split("__")[0].replace("_", "/", 1).lower()
        key = (bid, sname)
        if key not in graph_cache:
            bdir = RAW_SCH_ROOT / bid
            cand_path: Optional[Path] = None
            if sname and (bdir / sname).exists():
                cand_path = bdir / sname
            elif bdir.exists():
                schs = sorted(bdir.glob("*.kicad_sch"))
                if schs:
                    # Pick largest non-trivial sheet
                    cand_path = max(schs, key=lambda p: p.stat().st_size)
            if cand_path is None:
                graph_cache[key] = None
            else:
                sh = parse_kicad_sch_sheet(cand_path)
                if sh is None or len(sh.components) < 3 or len(sh.components) > max_comps:
                    graph_cache[key] = None
                else:
                    nf, adj = extract_critic_graph(sh)
                    graph_cache[key] = {
                        "node_feats": nf.astype(np.float32),
                        "adj": adj.astype(np.float32),
                        "n_comps": int(nf.shape[0]),
                        "board_id": bid,
                        "sheet_name": cand_path.name,
                    }
        return graph_cache[key], srepo

    # First pass: resolve valid pairs and compute node appearance degrees
    resolved: List[Dict[str, Any]] = []
    deg_cnt: Counter[str] = Counter()
    for p in raw_prefs:
        wid = p.get("winner_id", "")
        lid = p.get("loser_id", "")
        wg, w_repo = _resolve_graph(wid, p.get("winner_board", ""))
        lg, l_repo = _resolve_graph(lid, p.get("loser_board", ""))
        if wg is None or lg is None:
            continue
        # Strict anti-leakage split: if EITHER side belongs to locked test repo -> test; else val -> val; else train
        if w_repo in test_repos or l_repo in test_repos:
            sp = "test"
        elif w_repo in val_repos or l_repo in val_repos:
            sp = "val"
        else:
            sp = "train"
        deg_cnt[wid] += 1
        deg_cnt[lid] += 1
        resolved.append({
            "split": sp,
            "winner_id": wid,
            "loser_id": lid,
            "winner_repo": w_repo,
            "loser_repo": l_repo,
            "l2": p.get("winner_l2", ""),
            "margin": float(p.get("margin", 1.0)),
            "winner": wg,
            "loser": lg,
        })

    # Degree-weighted importance sampling weight (prevents hub winners from dominating!)
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for sp in ("train", "val", "test"):
        sp_items = [r for r in resolved if r["split"] == sp]
        if not sp_items:
            continue
        raw_ws = []
        for r in sp_items:
            dw = max(1, deg_cnt[r["winner_id"]])
            dl = max(1, deg_cnt[r["loser_id"]])
            m_fac = min(2.0, max(0.3, r["margin"] / 1.5))
            raw_ws.append(m_fac / math.sqrt(float(dw * dl)))
        mean_w = float(np.mean(raw_ws)) if raw_ws else 1.0
        for r, w in zip(sp_items, raw_ws):
            r["weight"] = round(w / max(1e-6, mean_w), 4)
            splits[sp].append(r)

    # Verify ZERO repo leakage between train and test!
    tr_repos = {r["winner_repo"] for r in splits["train"]} | {r["loser_repo"] for r in splits["train"]}
    leak = len(tr_repos & test_repos)
    assert leak == 0, f"Repo leak detected in same-L2 preference split: {leak}"

    out_pkl = V3_DATA / "critic_prefs_same_l2_v3.pkl"
    with open(out_pkl, "wb") as fh:
        pickle.dump(splits, fh, protocol=pickle.HIGHEST_PROTOCOL)

    stats = {
        "total_raw": len(raw_prefs),
        "total_resolved": len(resolved),
        "unique_graphs": sum(1 for v in graph_cache.values() if v is not None),
        "split_counts": {sp: len(v) for sp, v in splits.items()},
        "train_test_repo_leaks": leak,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print("[SameL2] Built:", json.dumps(stats, indent=2), flush=True)
    return stats


def pack_colab_bundle() -> Path:
    """Create a slim compressed tar.gz containing ONLY src/*.py + V3 layout/critic tensors (NO raw schematics!)."""
    bundle_path = V3_ROOT / "v3_colab_bundle.tar.gz"
    src_files = [
        "__init__.py",
        "sch_schema.py",
        "sch_parser.py",
        "sch_models.py",
        "sch_dataset.py",
        "sch_critic_dataset.py",
        "sch_match_verifier.py",
        "train_sch_layout.py",
        "train_sch_critic.py",
        "gpu_wait.py",
        "status.py",
    ]
    t0 = time.time()
    with tarfile.open(bundle_path, "w:gz", compresslevel=6) as tf:
        for fn in src_files:
            fp = LAB_ROOT / "src" / fn
            if fp.exists():
                tf.add(fp, arcname=f"pcb_sch_lab/src/{fn}")
        # Add V3 layout tensors & same-L2 preferences
        for fn in (
            "layout_v3_train.pkl",
            "layout_v3_val.pkl",
            "layout_v3_test.pkl",
            "critic_prefs_same_l2_v3.pkl",
        ):
            fp = V3_DATA / fn
            assert fp.exists(), f"Missing {fp}"
            tf.add(fp, arcname=f"pcb_sch_lab/data/{fn}")
        # Add existing 6-mode defect critic tensors (13,200 train pairs + val + test)
        for fn in ("critic_train.pkl", "critic_val.pkl", "critic_test.pkl"):
            fp = LAB_ROOT / "data" / "processed" / fn
            assert fp.exists(), f"Missing {fp}"
            tf.add(fp, arcname=f"pcb_sch_lab/data/{fn}")

    mb = bundle_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[Bundle] Created {bundle_path} ({mb:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
    return bundle_path


def main() -> None:
    l_stats = build_layout_v3()
    p_stats = build_same_l2_prefs_v3()
    b_path = pack_colab_bundle()
    manifest = {
        "layout_v3_counts": l_stats,
        "same_l2_prefs": p_stats,
        "bundle_path": str(b_path),
        "bundle_mb": round(b_path.stat().st_size / (1024.0 * 1024.0), 2),
    }
    (V3_ROOT / "v3_dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[Done] Manifest written to", V3_ROOT / "v3_dataset_manifest.json", flush=True)


if __name__ == "__main__":
    main()
