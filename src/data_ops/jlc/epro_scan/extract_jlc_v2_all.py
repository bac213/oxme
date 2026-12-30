# -*- coding: utf-8 -*-
r"""Extract 5-Gate Ultra-Clean + SCH-Paired JLC Native v2 datasets for Macro (BoardFlow-HG) & Micro (Micro v3),
and persist per-board `jlc_sch_geometry.json` for 3-CAD Sense extraction!

Upgrades over v1:
  1. Gate-5 autorouter staircase blacklist (removes ~7 autorouted boards like cybertrack_a4 / AuroraOS)
  2. Full EasyEDA Pro schematic coordinate extraction (.epro2/.epru, .eprj3/.esch2, .epro/.esch)
     -> populates real `Xs`, `sch_valid`, `sch_q`, `sch_edge_index`, `sch_edge_attr` for Macro!
  3. Saves `exports/<bid>/jlc_sch_geometry.json` (10 mil = 0.254 mm units) so Sense & Macro share 1 canonical SCH IR.
  4. Preserves exact deterministic 85%/15% repo-disjoint `jlc_val` holdout (0 KiCad/AD repo overlap).

Outputs under E:\rwkk\tools\pcb-foundation\expansion\jlc_scale\epro_scan\datasets\:
  - jlc_macro_boardflow_v2.pt.gz
  - jlc_macro_summary_v2.json
  - jlc_micro_train_v2.pkl
  - jlc_micro_val_v2.pkl
  - jlc_micro_summary_v2.json
"""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
import math
import os
import pickle
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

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
sys.path.insert(0, str(SCAN_DIR))

import extract_ad_macro as AM  # noqa: E402
import extract_ad_micro as AU  # noqa: E402
from extract_jlc_macro_and_micro import _adapt_jlc_for_extractors, _norm_repo, _sha256, _split_by_repo  # noqa: E402

# EasyEDA Pro schematic canvas unit = 10 mil = 0.254 mm (verified: A4 1170x825 -> 297.2x209.6 mm)
SCH_UNIT_MM = 0.254


def is_autorouter_pcb(pcb: Dict[str, Any]) -> Tuple[bool, str]:
    """Gate-5 staircase autorouter detector."""
    tracks = pcb.get("tracks") or []
    pads = pcb.get("pads") or []
    n_trk = len(tracks)
    n_pad = max(len(pads), 1)
    if n_trk < 200:
        return False, ""
    tp = n_trk / n_pad
    trk_nets = set()
    seg_lens = []
    for t in tracks:
        x1 = t.get("x1_mm", t.get("x1"))
        y1 = t.get("y1_mm", t.get("y1"))
        x2 = t.get("x2_mm", t.get("x2"))
        y2 = t.get("y2_mm", t.get("y2"))
        if all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x1, y1, x2, y2)):
            sl = math.hypot(float(x2) - float(x1), float(y2) - float(y1))
            if sl > 1e-4:
                seg_lens.append(sl)
        net = str(t.get("net") or "").strip()
        if net:
            trk_nets.add(net)
    spn = n_trk / max(len(trk_nets), 1)
    seg_lens.sort()
    med = seg_lens[len(seg_lens) // 2] if seg_lens else 1.0
    if (tp > 5.5 and spn > 28.0 and med < 0.55) or (tp > 8.5 and med < 0.70):
        return True, f"tp={tp:.1f},spn={spn:.1f},med={med:.2f}mm"
    return False, ""


def _extract_v3_sch_sheets(lines: Iterable[str]) -> List[Dict[str, Any]]:
    """Extract canonical schematic sheets [{file, symbols:[{ref, x, y, bbox_mm}]}] from .epru/.esch2 lines."""
    sym_bbox: Dict[str, List[float]] = {}
    dev_sym: Dict[str, str] = {}
    sheets_raw: List[Dict[str, Any]] = []
    cur_doc = ""
    cur_uuid = ""
    cur_sh: Optional[Dict[str, Any]] = None

    for raw in lines:
        if "||" not in raw:
            continue
        h, _, rest = raw.partition("||")
        rest = rest.rstrip("|\r\n ")
        if not rest:
            continue
        try:
            hj = json.loads(h)
            pj = json.loads(rest)
        except Exception:
            continue
        if not isinstance(hj, dict) or not isinstance(pj, dict):
            continue
        t = hj.get("type")
        if t == "DOCHEAD":
            cur_doc = str(pj.get("docType") or "")
            cur_uuid = str(pj.get("uuid") or "")
            cur_sh = None
            if cur_doc in ("SCH_PAGE", "SCH", "SCHEMATIC"):
                cur_sh = {"title": f"Sheet_{len(sheets_raw)+1}", "comps": {}, "attrs": collections.defaultdict(dict)}
                sheets_raw.append(cur_sh)
            continue
        if cur_doc == "DEVICE" and t == "META":
            attrs = pj.get("attributes")
            if isinstance(attrs, dict) and attrs.get("Symbol"):
                dev_sym[cur_uuid] = str(attrs["Symbol"]).strip()
        elif cur_doc == "SYMBOL" and t == "PART":
            bb = pj.get("BBOX")
            if isinstance(bb, list) and len(bb) == 4 and cur_uuid not in sym_bbox:
                try:
                    sym_bbox[cur_uuid] = [float(v) for v in bb]
                except Exception:
                    pass
        elif cur_sh is not None:
            if t == "META" and pj.get("title"):
                cur_sh["title"] = str(pj["title"])
            elif t == "COMPONENT":
                cid = str(hj.get("id") or "")
                try:
                    cur_sh["comps"][cid] = (float(pj.get("x") or 0.0), float(pj.get("y") or 0.0))
                except Exception:
                    pass
            elif t == "ATTR":
                pid = str(pj.get("parentId") or "")
                k = str(pj.get("key") or "")
                v = str(pj.get("value") or "").strip() if pj.get("value") is not None else ""
                if pid and k and v:
                    cur_sh["attrs"][pid][k] = v

    out_sheets = []
    for sh in sheets_raw:
        syms = []
        for cid, (cx, cy) in sh["comps"].items():
            am = sh["attrs"].get(cid, {})
            des = am.get("Designator") or ""
            if not des or des.upper().startswith("BORDER") or "?" in des:
                continue
            su = am.get("Symbol") or dev_sym.get(am.get("Device", ""), "")
            bb = sym_bbox.get(su)
            # EasyEDA SCH canvas is Y-up (10 mil); extract_ad_macro flips y -> -y assuming Y-up -> Y-down,
            # so store y_mm = cy * SCH_UNIT_MM directly (consistent with AD26 SCHServer Y-up mm!)
            xm = cx * SCH_UNIT_MM
            ym = cy * SCH_UNIT_MM
            rec: Dict[str, Any] = {"ref": des, "x": round(xm, 3), "y": round(ym, 3)}
            if bb:
                x0, y0, x1, y1 = [v * SCH_UNIT_MM for v in bb]
                rec["bbox_mm"] = [round(xm + min(x0, x1), 3), round(ym + min(y0, y1), 3), round(xm + max(x0, x1), 3), round(ym + max(y0, y1), 3)]
            syms.append(rec)
        if len(syms) >= 2:
            out_sheets.append({"file": sh["title"], "symbols": syms})
    return out_sheets


def _extract_epro_v1_sch_sheets(zf: Path) -> List[Dict[str, Any]]:
    """Extract schematic sheets from legacy .epro ZIP (JSON-array .esch files)."""
    out_sheets = []
    if not zf.is_file() or not zipfile.is_zipfile(zf):
        return out_sheets
    try:
        with zipfile.ZipFile(zf) as z:
            eschs = [n for n in z.namelist() if n.lower().endswith(".esch")]
            for en in eschs:
                comps: Dict[str, Tuple[float, float]] = {}
                des_map: Dict[str, str] = {}
                for line in z.read(en).decode("utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if not line.startswith("["):
                        continue
                    try:
                        arr = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(arr, list) or len(arr) < 5:
                        continue
                    tag = arr[0]
                    if tag == "COMPONENT" and len(arr) >= 6:
                        cid = str(arr[1])
                        try:
                            comps[cid] = (float(arr[3]), float(arr[4]))
                        except Exception:
                            pass
                    elif tag == "ATTR" and len(arr) >= 5:
                        pid = str(arr[2])
                        if str(arr[3]) == "Designator" and arr[4]:
                            des_map[pid] = str(arr[4]).strip()
                syms = []
                for cid, (cx, cy) in comps.items():
                    des = des_map.get(cid, "")
                    if des and not des.upper().startswith("BORDER") and "?" not in des:
                        syms.append({"ref": des, "x": round(cx * SCH_UNIT_MM, 3), "y": round(cy * SCH_UNIT_MM, 3)})
                if len(syms) >= 2:
                    out_sheets.append({"file": Path(en).stem, "symbols": syms})
    except Exception:
        pass
    return out_sheets


def extract_jlc_sch_geometry(rec: Dict[str, Any]) -> Dict[str, Any]:
    fmt = rec.get("format", "")
    repo_root = Path(rec["local_repo"])
    sheets: List[Dict[str, Any]] = []
    if fmt == "epro2":
        zf = repo_root / rec["file"].replace("/", os.sep)
        if zf.is_file() and zipfile.is_zipfile(zf):
            try:
                with zipfile.ZipFile(zf) as z:
                    eprus = [n for n in z.namelist() if n.lower().endswith(".epru")]
                    if eprus:
                        lines = z.read(eprus[0]).decode("utf-8", errors="replace").splitlines()
                        sheets = _extract_v3_sch_sheets(lines)
            except Exception:
                pass
    elif fmt == "eprj3":
        lines = []
        for rel in rec.get("sch_files") or []:
            sp = repo_root / rel.replace("/", os.sep)
            if sp.is_file():
                try:
                    lines.extend(sp.read_text(encoding="utf-8", errors="replace").splitlines())
                except Exception:
                    pass
        if lines:
            sheets = _extract_v3_sch_sheets(lines)
    elif fmt == "epro":
        zf = repo_root / rec["file"].replace("/", os.sep)
        sheets = _extract_epro_v1_sch_sheets(zf)
    return {
        "geometry_source": "JLC_PRO_NATIVE_V2",
        "coordinate_units": "mm",
        "sheets": sheets,
    }


def main() -> int:
    t0 = time.time()
    qman = json.loads((SCAN_DIR / "jlc_v1_quality_manifest.json").read_text(encoding="utf-8"))["boards"]
    res_map = {}
    for l in (SCAN_DIR / "clone_v2_results.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
        if l.strip():
            r = json.loads(l)
            res_map[r["board_id"]] = r

    accepted_ids = sorted(bid for bid, q in qman.items() if q.get("accepted"))
    print(f"[jlc-v2] processing {len(accepted_ids)} 4-gate boards with Gate-4(Codex) + Gate-5 + SCH extraction...", flush=True)

    # Load latest Codex visual audit blacklist (Gate-4) from paired_submodule_rag_v3.jsonl
    codex_flawed: Set[str] = set()
    audit_p = AD_SCALE / "rag" / "outputs" / "codex_visual_audit_boards.json"
    if audit_p.is_file():
        codex_flawed = {k.lower() for k in json.loads(audit_p.read_text(encoding="utf-8")).get("flawed_boards", {})}
    print(f"[jlc-v2] loaded {len(codex_flawed)} Codex-visually-flawed boards (Gate-4)", flush=True)

    # 1. Extract & cache jlc_sch_geometry.json + apply Gate-4 + Gate-5 filter
    clean_ids: List[str] = []
    ar_skipped: List[Tuple[str, str]] = []
    codex_skipped: List[str] = []
    sch_stats = collections.Counter()
    for bid in accepted_ids:
        if bid.lower() in codex_flawed:
            codex_skipped.append(bid)
            continue
        pf = EXPORTS / bid / "jlc_pcb_geometry.json"
        if not pf.is_file():
            continue
        pcb = json.loads(pf.read_text(encoding="utf-8"))
        is_ar, ar_reason = is_autorouter_pcb(pcb)
        if is_ar:
            ar_skipped.append((bid, ar_reason))
            continue
        clean_ids.append(bid)
        rec = res_map.get(qman[bid].get("source_board_id", ""))
        sch_obj = extract_jlc_sch_geometry(rec) if rec else {"geometry_source": "JLC_PRO_NATIVE_V2", "coordinate_units": "mm", "sheets": []}
        (EXPORTS / bid / "jlc_sch_geometry.json").write_text(json.dumps(sch_obj, ensure_ascii=False), encoding="utf-8")
        if sch_obj["sheets"]:
            sch_stats["boards_with_sch"] += 1
            sch_stats["total_sheets"] += len(sch_obj["sheets"])
            sch_stats["total_symbols"] += sum(len(s["symbols"]) for s in sch_obj["sheets"])
        else:
            sch_stats["boards_without_sch"] += 1

    print(f"[jlc-v2] Gate-5 clean: {len(clean_ids)}/{len(accepted_ids)} (autorouter skipped={len(ar_skipped)}) | SCH={dict(sch_stats)}", flush=True)
    for b, r in ar_skipped:
        print(f"  [GATE5-SKIP] {b} ({r})", flush=True)

    macro_target_bids, macro_target_repos, macro_target_fps = AM.target_sets()
    micro_target_bids, micro_target_repos, micro_target_hashes = AU._target_sets()
    ad_repos: Set[str] = set()
    bp = AD_SCALE / "board_plan.jsonl"
    if bp.is_file():
        for l in bp.read_text(encoding="utf-8", errors="replace").splitlines():
            if l.strip():
                try:
                    ad_repos.add(_norm_repo(json.loads(l).get("repo", "")))
                except Exception:
                    pass

    # --- 2. Extract Macro v2 (SCH-Paired + 5-Gate Clean) ---
    macro_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    macro_skips = collections.Counter()
    seen_macro_fps: Set[str] = set()
    macro_sch_boards = 0

    for bid in clean_ids:
        pf = EXPORTS / bid / "jlc_pcb_geometry.json"
        sf = EXPORTS / bid / "jlc_sch_geometry.json"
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
        g, _, ir = _adapt_jlc_for_extractors(jlc_pcb, flip_y_for_micro=False)
        sch = json.loads(sf.read_text(encoding="utf-8")) if sf.is_file() else {"sheets": []}
        parsed, sch_data, stats, reason = AM.build_parsed_board(g, sch, ir)
        if reason or parsed is None:
            macro_skips[reason or "adapter_failed"] += 1
            continue
        fp = AM.structural_fingerprint(parsed)
        if fp.lower() in macro_target_fps or fp in seen_macro_fps:
            macro_skips["dup_struct_fp"] += 1
            continue
        split = _split_by_repo(repo, bid, val_frac=0.15)
        has_sch = bool(sch_data.get("by_ref"))
        entry = {
            "board_id": bid,
            "local_file": str(pf),
            "split": split,
            "repo": repo,
            "struct_fp": fp,
            "sch_matched": has_sch,
            "sch_root_file": str(sf) if has_sch else "",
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
        # Finite + Xp sanity guard
        bad_fin = False
        for key in ("b", "Xv", "Xu", "Xp", "pad_role", "pad_local_xy", "pad_lock_abs_xy", "q_lock", "Y_q", "Y_rot_deg", "Y_halo", "comp_size_mm", "heat_weight"):
            if not np.isfinite(board[key]).all():
                macro_skips[f"nonfinite:{key}"] += 1
                bad_fin = True
                break
        if bad_fin:
            continue
        if float(np.abs(board["Xp"]).max()) > 12.0:
            macro_skips["extreme_xp_outlier"] += 1
            continue
        if int(board["sch_edge_index"].shape[1]) > 0:
            macro_sch_boards += 1
        board["meta"].update({
            "source_cad": "jlc_pro_native_v2_5gate",
            "license_spdx": qinfo.get("license", ""),
            "format": qinfo.get("format", ""),
            "geom_quality_tier": qinfo.get("tier"),
            "geom_quality_score": qinfo.get("geom_quality_score"),
            "tracks_count": len(jlc_pcb.get("tracks") or []),
            "vias_count": len(jlc_pcb.get("vias") or []),
            "copper_layers": int(stats["copper_layers"]),
            "sch_edges": int(board["sch_edge_index"].shape[1]),
        })
        seen_macro_fps.add(fp)
        macro_by_split[split].append(board)

    macro_bundle = {
        s: (AM.M.pack_boards_csr(macro_by_split[s]) if macro_by_split[s] else AM.empty_pack())
        for s in ("train", "val", "test")
    }
    macro_out = OUT_DIR / "jlc_macro_boardflow_v2.pt.gz"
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
        "boards_with_sch_edges": macro_sch_boards,
        "total_sch_edges": sum(int(b["meta"]["sch_edges"]) for b in all_macro),
        "split_board_counts": {s: len(macro_by_split[s]) for s in ("train", "val", "test")},
        "unique_repos_total": len({_norm_repo(b["meta"]["repo"]) for b in all_macro}),
        "unique_repos_val": len({_norm_repo(b["meta"]["repo"]) for b in macro_by_split["val"]}),
        "copper_layers_distribution": {str(k): v for k, v in sorted(collections.Counter(int(b["meta"]["copper_layers"]) for b in all_macro).items())},
        "autorouter_skipped": len(ar_skipped),
        "skip_reasons": dict(macro_skips),
    }
    (OUT_DIR / "jlc_macro_summary_v2.json").write_text(json.dumps(macro_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("JLC_MACRO_V2:", json.dumps(macro_summary, ensure_ascii=False, indent=2), flush=True)

    # --- 3. Extract Micro v2 (5-Gate Clean) ---
    runner = AU._SenseRunner()
    micro_train: List[Dict[str, Any]] = []
    micro_val: List[Dict[str, Any]] = []
    seen_micro_hashes: Set[str] = set()
    micro_skips = collections.Counter()

    for bid in clean_ids:
        pf = EXPORTS / bid / "jlc_pcb_geometry.json"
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

    tr_p = OUT_DIR / "jlc_micro_train_v2.pkl"
    va_p = OUT_DIR / "jlc_micro_val_v2.pkl"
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
        "autorouter_skipped": len(ar_skipped),
        "family_distribution": dict(collections.Counter(str(r.get("family", "")) for r in all_micro)),
        "train_sha256": _sha256(tr_p),
        "val_sha256": _sha256(va_p),
        "skip_reasons": dict(micro_skips),
    }
    (OUT_DIR / "jlc_micro_summary_v2.json").write_text(json.dumps(micro_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("JLC_MICRO_V2:", json.dumps(micro_summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
