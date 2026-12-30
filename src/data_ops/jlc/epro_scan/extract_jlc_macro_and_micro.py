# -*- coding: utf-8 -*-
r"""Extract clean JLC Native v1 datasets for BOTH Macro (BoardFlow-HG) and Micro (Micro v3) from the 346 4-gate-verified JLC Pro boards.

Reuses the exact canonical tensor builders & schema assertions from AD26 Macro & Micro extractors,
enforces zero overlap with KiCad & AD26, and creates a deterministic repo-disjoint 85%/15% train/val
split so we have a true competition-domain `jlc_val` benchmark!

Outputs under E:\rwkk\tools\pcb-foundation\expansion\jlc_scale\epro_scan\datasets\:
  - jlc_macro_boardflow_v1.pt.gz  (train + val CSR packs)
  - jlc_macro_summary_v1.json
  - jlc_micro_train_v1.pkl        (train split rows, exact SCHEMA_KEYS)
  - jlc_micro_val_v1.pkl          (repo-disjoint jlc_val rows, exact SCHEMA_KEYS)
  - jlc_micro_summary_v1.json
"""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import torch

SCAN_DIR = Path(r"E:\rwkk\tools\pcb-foundation\expansion\jlc_scale\epro_scan")
EXPORTS = SCAN_DIR / "exports"
OUT_DIR = SCAN_DIR / "datasets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AD_SCALE = Path(r"E:\rwkk\tools\pcb-foundation\expansion\ad_scale")
sys.path.insert(0, str(AD_SCALE / "extractors" / "macro"))
sys.path.insert(0, str(AD_SCALE / "extractors" / "micro"))

import extract_ad_macro as AM  # noqa: E402
import extract_ad_micro as AU  # noqa: E402


def _norm_repo(s: str) -> str:
    return (s or "").strip().lower()


def _split_by_repo(repo: str, board_id: str, val_frac: float = 0.15) -> str:
    key = _norm_repo(repo) or board_id.lower()
    h = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    return "val" if h < val_frac else "train"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _adapt_jlc_for_extractors(jlc_pcb: Dict[str, Any], flip_y_for_micro: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Adapt jlc_pcb_geometry.json fields to exact AD26 v2 adapter expectations."""
    pads_out = []
    for pd in jlc_pcb.get("pads") or []:
        hole = float(pd.get("hole_mm") or 0.0)
        y = float(pd["y_mm"])
        pads_out.append({
            "ref": pd["ref"],
            "pad_name": str(pd.get("pin") or pd.get("pad_name") or ""),
            "x_mm": float(pd["x_mm"]),
            "y_mm": (-y if flip_y_for_micro else y),
            "size_x_mm": float(pd.get("size_x_mm") or 0.5),
            "size_y_mm": float(pd.get("size_y_mm") or 0.5),
            "hole_mm": hole,
            "is_smd": hole <= 0.0,
            "layer": pd.get("layer", "Top Layer"),
            "net": str(pd.get("net") or ""),
        })

    comps_out = []
    ir_comps = []
    for c in jlc_pcb.get("components") or []:
        y = float(c["y_mm"])
        bb = c.get("bbox_mm") or [c["x_mm"] - 1, y - 1, c["x_mm"] + 1, y + 1]
        if flip_y_for_micro:
            bb = [float(bb[0]), -float(bb[3]), float(bb[2]), -float(bb[1])]
        comps_out.append({
            "ref": c["ref"],
            "value": str(c.get("value") or ""),
            "footprint": str(c.get("footprint") or ""),
            "lcsc_part": str(c.get("lcsc_part") or ""),
            "x_mm": float(c["x_mm"]),
            "y_mm": (-y if flip_y_for_micro else y),
            "rotation_deg": float(c.get("rotation_deg") or 0.0),
            "layer": c.get("layer", "Top Layer"),
            "bbox_mm": bb,
        })
        ir_comps.append({
            "ref": c["ref"],
            "value": str(c.get("value") or ""),
            "comment": str(c.get("value") or ""),
            "description": str(c.get("mpn") or ""),
            "footprint": str(c.get("footprint") or ""),
            "lcsc_part": str(c.get("lcsc_part") or ""),
        })

    outline = jlc_pcb.get("board_outline_mm") or []
    if flip_y_for_micro:
        outline = [[float(pt[0]), -float(pt[1])] for pt in outline]

    g = {
        "geometry_source": "JLC_PRO_NATIVE_V1",
        "coordinate_units": "mm",
        "copper_layer_count": int(jlc_pcb.get("copper_layer_count") or 2),
        "board_outline_mm": outline,
        "components": comps_out,
        "pads": pads_out,
        "tracks": jlc_pcb.get("tracks") or [],
        "vias": jlc_pcb.get("vias") or [],
    }
    sch = {"geometry_source": "JLC_PRO_NATIVE_V1", "coordinate_units": "mm", "sheets": []}
    ir = {"sheets": [{"file": "jlc_native", "components": ir_comps}]}
    return g, sch, ir


def main() -> int:
    t0 = time.time()
    qman = json.loads((SCAN_DIR / "jlc_v1_quality_manifest.json").read_text(encoding="utf-8"))["boards"]
    accepted_ids = sorted(bid for bid, q in qman.items() if q.get("accepted"))
    print(f"[jlc-extract] processing {len(accepted_ids)} 4-gate-verified JLC Pro boards...", flush=True)

    # Load KiCad + AD26 target sets to guarantee strictly zero overlap!
    macro_target_bids, macro_target_repos, macro_target_fps = AM.target_sets()
    micro_target_bids, micro_target_repos, micro_target_hashes = AU._target_sets()

    # Also exclude any repo already in AD26 board_plan so train/val across 3 CADs stays repo-clean
    ad_repos: Set[str] = set()
    bp = AD_SCALE / "board_plan.jsonl"
    if bp.is_file():
        for l in bp.read_text(encoding="utf-8", errors="replace").splitlines():
            if l.strip():
                try:
                    ad_repos.add(_norm_repo(json.loads(l).get("repo", "")))
                except Exception:
                    pass

    # --- 1. Extract Macro (BoardFlow-HG) ---
    macro_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    macro_skips = collections.Counter()
    seen_macro_fps: Set[str] = set()

    for bid in accepted_ids:
        pf = EXPORTS / bid / "jlc_pcb_geometry.json"
        if not pf.is_file():
            macro_skips["missing_file"] += 1
            continue
        qinfo = qman[bid]
        repo = str(qinfo.get("repo") or "")
        rn = _norm_repo(repo)
        if rn in macro_target_repos or bid.lower() in macro_target_bids:
            macro_skips["kicad_overlap"] += 1
            continue
        if rn in ad_repos:
            macro_skips["ad_repo_overlap"] += 1
            continue
        jlc_pcb = json.loads(pf.read_text(encoding="utf-8"))
        g, sch, ir = _adapt_jlc_for_extractors(jlc_pcb, flip_y_for_micro=False)
        parsed, sch_data, stats, reason = AM.build_parsed_board(g, sch, ir)
        if reason or parsed is None:
            macro_skips[reason or "adapter_failed"] += 1
            continue
        fp = AM.structural_fingerprint(parsed)
        if fp.lower() in macro_target_fps or fp in seen_macro_fps:
            macro_skips["dup_struct_fp"] += 1
            continue
        split = _split_by_repo(repo, bid, val_frac=0.15)
        entry = {
            "board_id": bid,
            "local_file": str(pf),
            "split": split,
            "repo": repo,
            "struct_fp": fp,
            "sch_matched": False,
            "sch_root_file": "",
        }
        old_parse = AM.M.parse_pcb_macro
        old_sch = AM.M._parse_sch_tree_rich
        AM.M.parse_pcb_macro = lambda _p: parsed
        AM.M._parse_sch_tree_rich = lambda _p: sch_data
        try:
            board, st = AM.M.extract_single_board(entry)
        finally:
            AM.M.parse_pcb_macro = old_parse
            AM.M._parse_sch_tree_rich = old_sch
        if board is None or st != "ok":
            macro_skips[f"boardflow_gate:{st}"] += 1
            continue
        # Finite check
        bad_fin = False
        for key in ("b", "Xv", "Xu", "Xp", "pad_role", "pad_local_xy", "pad_lock_abs_xy", "q_lock", "Y_q", "Y_rot_deg", "Y_halo", "comp_size_mm", "heat_weight"):
            if not np.isfinite(board[key]).all():
                macro_skips[f"nonfinite:{key}"] += 1
                bad_fin = True
                break
        if bad_fin:
            continue
        board["meta"].update({
            "source_cad": "jlc_pro_native_v1",
            "license_spdx": qinfo.get("license", ""),
            "format": qinfo.get("format", ""),
            "geom_quality_tier": qinfo.get("tier"),
            "geom_quality_score": qinfo.get("geom_quality_score"),
            "tracks_count": len(jlc_pcb.get("tracks") or []),
            "vias_count": len(jlc_pcb.get("vias") or []),
            "copper_layers": int(stats["copper_layers"]),
        })
        seen_macro_fps.add(fp)
        macro_by_split[split].append(board)

    macro_bundle = {
        s: (AM.M.pack_boards_csr(macro_by_split[s]) if macro_by_split[s] else AM.empty_pack())
        for s in ("train", "val", "test")
    }
    macro_out = OUT_DIR / "jlc_macro_boardflow_v1.pt.gz"
    with macro_out.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=4, mtime=0) as f:
            torch.save(macro_bundle, f)

    all_macro = macro_by_split["train"] + macro_by_split["val"]
    macro_summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "output_bundle": str(macro_out),
        "output_size_bytes": macro_out.stat().st_size,
        "output_sha256": _sha256(macro_out),
        "accepted_boards": len(all_macro),
        "split_board_counts": {s: len(macro_by_split[s]) for s in ("train", "val", "test")},
        "unique_repos_total": len({_norm_repo(b["meta"]["repo"]) for b in all_macro}),
        "unique_repos_val": len({_norm_repo(b["meta"]["repo"]) for b in macro_by_split["val"]}),
        "copper_layers_distribution": {str(k): v for k, v in sorted(collections.Counter(int(b["meta"]["copper_layers"]) for b in all_macro).items())},
        "total_comps": sum(int(b["meta"]["num_comps"]) for b in all_macro),
        "total_pads": sum(int(b["meta"]["num_pads"]) for b in all_macro),
        "total_nets": sum(int(b["meta"]["num_nets"]) for b in all_macro),
        "skip_reasons": dict(macro_skips),
    }
    (OUT_DIR / "jlc_macro_summary_v1.json").write_text(json.dumps(macro_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("JLC_MACRO_V1:", json.dumps(macro_summary, ensure_ascii=False, indent=2), flush=True)

    # --- 2. Extract Micro (Micro v3) ---
    runner = AU._SenseRunner()
    micro_train: List[Dict[str, Any]] = []
    micro_val: List[Dict[str, Any]] = []
    seen_micro_hashes: Set[str] = set()
    micro_skips = collections.Counter()

    for bid in accepted_ids:
        pf = EXPORTS / bid / "jlc_pcb_geometry.json"
        if not pf.is_file():
            continue
        qinfo = qman[bid]
        repo = str(qinfo.get("repo") or "")
        rn = _norm_repo(repo)
        if rn in micro_target_repos or bid in micro_target_bids:
            micro_skips["kicad_overlap"] += 1
            continue
        if rn in ad_repos:
            micro_skips["ad_repo_overlap"] += 1
            continue
        jlc_pcb = json.loads(pf.read_text(encoding="utf-8"))
        # For Micro, extract_canonical_layout_sample flips Y-down -> Y-up, so pass Y-down (flip_y_for_micro=True)!
        g, _, ir = _adapt_jlc_for_extractors(jlc_pcb, flip_y_for_micro=True)
        ir_refs = {c["ref"]: c for c in ir["sheets"][0]["components"]}
        try:
            board = AU._convert_ad_to_board_ir(g, ir_refs, bid, pf)
            preindexed = AU.GF.build_board_net_index(board)
            gt_map = AU.AUTO.auto_label_board(board)
        except Exception as exc:
            micro_skips[f"ir_err:{type(exc).__name__}"] += 1
            continue

        trk_nets = {str(t.get("net") or "").strip() for t in (g.get("tracks") or []) if str(t.get("net") or "").strip()}
        pad_net_deg = collections.Counter(str(p.get("net") or "").strip() for p in (g.get("pads") or []) if str(p.get("net") or "").strip())
        split = _split_by_repo(repo, bid, val_frac=0.15)
        rec = {"board_id": bid, "repo": repo, "domain_tags": [str(qinfo.get("format", "jlc_pro"))]}
        pin_cache: Dict[str, Any] = {}
        board_rows = 0
        for ic in board.components:
            if ic.category != "IC" or ic.pin_count < 4:
                continue
            if trk_nets:
                ic_multi = {str(p.net_name or "").strip() for p in ic.pads if str(p.net_name or "").strip() and pad_net_deg.get(str(p.net_name or "").strip(), 0) >= 2}
                if len(ic_multi) >= 3 and (len(ic_multi & trk_nets) / len(ic_multi)) < 0.65:
                    micro_skips["unrouted_local_ic"] += 1
                    continue
            sample = AU.extract_canonical_layout_sample(
                board=board, rec=rec, ic=ic, gt_map=gt_map, preindexed=preindexed,
                ic_pins_cache=pin_cache, sch_placements=None,
                min_parts=AU.GATE_MIN_PARTS, max_parts=AU.GATE_MAX_PARTS, check_gt_clean=True,
            )
            if sample is None:
                continue
            sample.pop("gps_cache", None)
            sample["split"] = split
            AU._attach_gnn_priors(runner, board, sample, preindexed, pin_cache)
            sh = AU._sample_fingerprint(sample)
            if sh in micro_target_hashes or sh in seen_micro_hashes:
                micro_skips["dup_hash"] += 1
                continue
            if list(sample.keys()) != AU.SCHEMA_KEYS:
                micro_skips["schema_mismatch"] += 1
                continue
            seen_micro_hashes.add(sh)
            (micro_val if split == "val" else micro_train).append(sample)
            board_rows += 1
        if board_rows == 0:
            micro_skips["no_eligible_ic_subgraphs"] += 1

    tr_p = OUT_DIR / "jlc_micro_train_v1.pkl"
    va_p = OUT_DIR / "jlc_micro_val_v1.pkl"
    with tr_p.open("wb") as f:
        pickle.dump(micro_train, f, protocol=pickle.HIGHEST_PROTOCOL)
    with va_p.open("wb") as f:
        pickle.dump(micro_val, f, protocol=pickle.HIGHEST_PROTOCOL)

    all_micro = micro_train + micro_val
    micro_summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "total_rows": len(all_micro),
        "train_rows": len(micro_train),
        "val_rows": len(micro_val),
        "boards_with_rows": len({r["board_id"] for r in all_micro}),
        "unique_repos_total": len({_norm_repo(r["repo"]) for r in all_micro}),
        "unique_repos_val": len({_norm_repo(r["repo"]) for r in micro_val}),
        "family_distribution": dict(collections.Counter(str(r.get("family", "")) for r in all_micro)),
        "train_sha256": _sha256(tr_p),
        "val_sha256": _sha256(va_p),
        "skip_reasons": dict(micro_skips),
    }
    (OUT_DIR / "jlc_micro_summary_v1.json").write_text(json.dumps(micro_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("JLC_MICRO_V1:", json.dumps(micro_summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
