# -*- coding: utf-8 -*-
r"""Read-Only 3-CAD Pre-Screener, Structural Deduplicator & Balanced Pilot-24 Selector.

Scans ALL 3 raw CAD pools without modifying a single legacy file:
  - KiCad (`datasets/raw_cad/kicad_raw_v2/{pcb,sch}`) : paired `.kicad_pcb` + full `.kicad_sch` directory
  - AD26  (`datasets/raw_cad/ad26_exports`)           : `ad26_compiled_ir.json` + `ad26_pcb_geometry.json` + valid `sch_pcb_export.pdf`
  - JLC   (`datasets/raw_cad/jlc_raw/epro_scan/exports`): `jlc_compiled_ir.json` + `jlc_pcb_geometry.json` + `.epro/.epro2` or `renders_jlc`

Outputs strictly inside isolated `E:\oxme\datasets\v4_project_corpus\`:
  - `prescreen_manifest.jsonl` : Deduplicated, quality-ranked engineering projects ready for 1-project-1-session annotation
  - `prescreen_summary.json`   : Exact filtering funnel stats by CAD, layer count, sheet count, and complexity
  - `pilot_24_manifest.json`   : Stratified 24-project Pilot (8 KiCad + 8 AD26 + 8 JLC) + 3 Cross-CAD Calibration Anchors
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (str(OXME_ROOT), str(OXME_ROOT / "src" / "core" / "sense")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
import pymupdf  # noqa: E402

_IC_REF_RE = re.compile(r"^(U|IC|Q|M|REG|VR|MCU|FPGA|DSP|ADC|DAC)\d+", re.IGNORECASE)
_ACTIVE_IC_RE = re.compile(r"^(U|IC|MCU|FPGA|DSP|ADC|DAC)\d+", re.IGNORECASE)


def _norm_repo_from_id(cad: str, pid: str, repo_hint: str = "") -> str:
    if repo_hint:
        return repo_hint.strip().lower()
    if "__" in pid:
        return pid.split("__", 1)[0].strip().lower()
    parts = pid.split("_")
    return "_".join(parts[:2]).lower() if len(parts) >= 2 else pid.lower()


def _struct_fp(refs_and_fps: List[Tuple[str, str]]) -> str:
    sig = sorted(f"{r[:1].upper()}:{fp.lower()[:18]}" for r, fp in refs_and_fps if r)
    return hashlib.sha1("|".join(sig).encode("utf-8")).hexdigest()[:16]


def _scan_ad26(max_scan: int = 0) -> Tuple[List[Dict[str, Any]], Counter]:
    ex_root = P.DS_RAW_CAD_DIR / "ad26_exports"
    stats = Counter()
    kept: List[Dict[str, Any]] = []
    if not ex_root.is_dir():
        return kept, stats

    dirs = sorted(d for d in ex_root.iterdir() if d.is_dir())
    if max_scan > 0:
        dirs = dirs[:max_scan]

    for d in dirs:
        stats["scanned"] += 1
        ir_p = d / "ad26_compiled_ir.json"
        pcb_p = d / "ad26_pcb_geometry.json"
        pdf_p = d / "sch_pcb_export.pdf"
        if not (ir_p.is_file() and pcb_p.is_file() and pdf_p.is_file()):
            stats["drop_missing_files"] += 1
            continue
        if pdf_p.stat().st_size < 10_000:
            stats["drop_tiny_or_corrupt_pdf"] += 1
            continue
        try:
            pcb = json.loads(pcb_p.read_text(encoding="utf-8", errors="replace"))
            ir = json.loads(ir_p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            stats["drop_json_error"] += 1
            continue

        comps = pcb.get("components") or []
        tracks = pcb.get("tracks") or []
        vias = pcb.get("vias") or []
        pads = pcb.get("pads") or []
        sheets = ir.get("sheets") or []
        non_empty_sheets = [s for s in sheets if int(s.get("component_count", len(s.get("components") or []))) > 0]

        n_comps = len(comps)
        n_tracks = len(tracks)
        n_vias = len(vias)
        n_sheets = len(non_empty_sheets)
        if n_comps < 18:
            stats["drop_too_small_comps"] += 1
            continue
        if n_tracks < 25:
            stats["drop_unrouted"] += 1
            continue
        if n_sheets < 1:
            stats["drop_no_sch_sheets"] += 1
            continue

        # Count active ICs (>=4 pads or U/IC prefix)
        pads_by_ref: Counter = Counter(str(p.get("ref", "")) for p in pads if p.get("ref"))
        active_ics = [
            c for c in comps
            if _ACTIVE_IC_RE.match(str(c.get("ref", ""))) and pads_by_ref[str(c.get("ref", ""))] >= 5
        ]
        if len(active_ics) < 1:
            stats["drop_no_active_ic"] += 1
            continue

        # Verify PDF opens cleanly with pymupdf
        try:
            doc = pymupdf.open(str(pdf_p))
            pdf_pages = len(doc)
            doc.close()
        except Exception:
            stats["drop_corrupt_pdf"] += 1
            continue
        if pdf_pages < 2:
            stats["drop_pdf_lt2_pages"] += 1
            continue

        nets = {str(p.get("net", "")).strip() for p in pads if p.get("net")}
        fp = _struct_fp([(str(c.get("ref", "")), str(c.get("footprint", ""))) for c in comps])
        layers = int(pcb.get("copper_layer_count") or 2)
        proj_info = ir.get("project") if isinstance(ir.get("project"), dict) else {}
        repo = _norm_repo_from_id("ad26", d.name, str(proj_info.get("repo", "")))

        # Engineering richness score (prefers routed, multi-IC, multi-sheet, 4+ layer boards without pathological monsters)
        rich = (
            min(4.0, len(active_ics) * 0.6)
            + min(3.0, n_sheets * 0.7)
            + min(2.0, layers * 0.4)
            + min(2.0, n_comps / 60.0)
            + (0.5 if 30 <= n_comps <= 350 else -0.5 if n_comps > 700 else 0.0)
        )
        stats["kept_pre_dedup"] += 1
        kept.append({
            "project_id": f"ad26__{d.name}",
            "raw_id": d.name,
            "cad_source": "ad26",
            "repo": repo,
            "comp_count": n_comps,
            "active_ic_count": len(active_ics),
            "net_count": len(nets),
            "track_count": n_tracks,
            "via_count": n_vias,
            "sheet_count": n_sheets,
            "pdf_pages": pdf_pages,
            "copper_layers": layers,
            "struct_fp": fp,
            "richness_score": round(rich, 3),
            "source_dir": str(d),
        })
    return kept, stats


def _scan_jlc(max_scan: int = 0) -> Tuple[List[Dict[str, Any]], Counter]:
    scan_dir = P.DS_RAW_CAD_DIR / "jlc_raw" / "epro_scan"
    ex_root = scan_dir / "exports"
    renders_jlc = P.DS_RAG_DIR / "renders_jlc"
    stats = Counter()
    kept: List[Dict[str, Any]] = []
    if not ex_root.is_dir():
        return kept, stats

    # Build board_id -> local epro/epro2/eprj3 source spec from jlc_v1_quality_manifest.json + clone_v2_results.jsonl
    qman_p = scan_dir / "jlc_v1_quality_manifest.json"
    qman = json.loads(qman_p.read_text(encoding="utf-8", errors="replace")).get("boards", {}) if qman_p.is_file() else {}
    res_map: Dict[str, Dict[str, Any]] = {}
    res_jsonl = scan_dir / "clone_v2_results.jsonl"
    if res_jsonl.is_file():
        for ln in res_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                if rec.get("board_id"):
                    res_map[str(rec["board_id"])] = rec
            except Exception:
                pass

    def _resolve_jlc_local_source(bid: str) -> Tuple[str, List[str]]:
        q = qman.get(bid)
        if not q:
            return "", []
        rec = res_map.get(str(q.get("source_board_id", "")))
        if not rec:
            return "", []
        fmt = str(rec.get("format") or q.get("format") or "")
        orig_repo = Path(str(rec.get("local_repo", "")))
        cand_roots = [
            orig_repo,
            scan_dir / "repos" / orig_repo.name,
            P.DS_RAW_CAD_DIR / "jlc_raw" / "oshwhub_scan" / "git_repos" / orig_repo.name,
            P.DS_RAW_CAD_DIR / "jlc_raw" / "oshwhub_scan" / "downloads" / orig_repo.name,
        ]
        repo_root = next((r for r in cand_roots if r.is_dir()), None)
        if repo_root is None:
            return "", []
        if fmt in ("epro2", "epro"):
            rel = str(rec.get("file", "")).replace("/", os.sep)
            zf = repo_root / rel
            return (fmt, [str(zf)]) if zf.is_file() else ("", [])
        if fmt == "eprj3":
            sfiles = [str(repo_root / str(r).replace("/", os.sep)) for r in (rec.get("sch_files") or []) if (repo_root / str(r).replace("/", os.sep)).is_file()]
            return (fmt, sfiles) if sfiles else ("", [])
        return "", []

    dirs = sorted(d for d in ex_root.iterdir() if d.is_dir())
    if max_scan > 0:
        dirs = dirs[:max_scan]

    for d in dirs:
        stats["scanned"] += 1
        ir_p = d / "jlc_compiled_ir.json"
        pcb_p = d / "jlc_pcb_geometry.json"
        sch_p = d / "jlc_sch_geometry.json"
        if not (ir_p.is_file() and pcb_p.is_file()):
            stats["drop_missing_files"] += 1
            continue
        try:
            pcb = json.loads(pcb_p.read_text(encoding="utf-8", errors="replace"))
            ir = json.loads(ir_p.read_text(encoding="utf-8", errors="replace"))
            sch = json.loads(sch_p.read_text(encoding="utf-8", errors="replace")) if sch_p.is_file() else {}
        except Exception:
            stats["drop_json_error"] += 1
            continue

        comps = pcb.get("components") or []
        tracks = pcb.get("tracks") or []
        vias = pcb.get("vias") or []
        pads = pcb.get("pads") or []
        sch_sheets = sch.get("sheets") or []
        n_sheets = max(int(ir.get("sch_sheets") or 0), len(sch_sheets))
        n_comps = len(comps)
        n_tracks = len(tracks)

        if n_comps < 15:
            stats["drop_too_small_comps"] += 1
            continue
        if n_tracks < 20:
            stats["drop_unrouted"] += 1
            continue
        if n_sheets < 1:
            stats["drop_no_sch_sheets"] += 1
            continue

        pads_by_ref: Counter = Counter(str(p.get("ref", "")) for p in pads if p.get("ref"))
        active_ics = [
            c for c in comps
            if _ACTIVE_IC_RE.match(str(c.get("ref", ""))) and pads_by_ref[str(c.get("ref", ""))] >= 5
        ]
        if len(active_ics) < 1:
            stats["drop_no_active_ic"] += 1
            continue

        has_render = (renders_jlc / d.name).is_dir() and any((renders_jlc / d.name).glob("sch_*.png"))
        jlc_fmt, jlc_files = _resolve_jlc_local_source(d.name)
        has_epro = bool(jlc_fmt and jlc_files)
        if not (has_render or has_epro):
            stats["drop_no_sch_render_or_epro"] += 1
            continue

        nets = {str(p.get("net", "")).strip() for p in pads if p.get("net")}
        fp = _struct_fp([(str(c.get("ref", "")), str(c.get("footprint", ""))) for c in comps])
        layers = int(pcb.get("copper_layer_count") or 2)
        repo = _norm_repo_from_id("jlc", d.name, str(ir.get("repo", "")))

        rich = (
            min(4.0, len(active_ics) * 0.6)
            + min(3.0, n_sheets * 0.8)
            + min(2.0, layers * 0.4)
            + min(2.0, n_comps / 55.0)
            + (1.2 if has_epro else 0.0)
            + (0.4 if has_render else 0.0)
        )
        stats["kept_pre_dedup"] += 1
        kept.append({
            "project_id": f"jlc__{d.name}",
            "raw_id": d.name,
            "cad_source": "jlc",
            "repo": repo,
            "license": str(ir.get("license", "")),
            "comp_count": n_comps,
            "active_ic_count": len(active_ics),
            "net_count": len(nets),
            "track_count": n_tracks,
            "via_count": len(vias),
            "sheet_count": n_sheets,
            "copper_layers": layers,
            "has_epro": has_epro,
            "has_existing_render": has_render,
            "jlc_source_format": jlc_fmt,
            "jlc_source_files": jlc_files,
            "struct_fp": fp,
            "richness_score": round(rich, 3),
            "source_dir": str(d),
        })
    return kept, stats


def _fast_scan_kicad_pcb(pcb_path: Path) -> Dict[str, Any]:
    """Ultra-fast regex pre-scan of a `.kicad_pcb` file (~1-3 ms/file vs full s-expr parse)."""
    txt = pcb_path.read_text(encoding="utf-8", errors="replace")
    n_tracks = txt.count("(segment ") + txt.count("(arc ")
    n_vias = txt.count("(via ")
    # Footprints & references (KiCad 6/7/8/9/10 formats)
    refs = re.findall(r'\(fp_text\s+reference\s+"?([^"\s)]+)"?', txt)
    if not refs:
        refs = re.findall(r'\(property\s+"Reference"\s+"([^"]+)"', txt)
    fps = re.findall(r'\(footprint\s+"([^"]+)"', txt)
    n_comps = max(len(refs), len(fps))
    ic_refs = [r for r in refs if _ACTIVE_IC_RE.match(r)]
    nets = set(re.findall(r'\(net\s+\d+\s+"([^"]+)"\)', txt))
    in_layers = len(re.findall(r'In\d+\.Cu', txt[:20_000]))
    layers = 2 + in_layers
    pairs = [(refs[i], fps[i] if i < len(fps) else "") for i in range(len(refs))]
    return {
        "comp_count": n_comps,
        "active_ic_count": len(ic_refs),
        "net_count": len(nets),
        "track_count": n_tracks,
        "via_count": n_vias,
        "copper_layers": layers,
        "struct_fp": _struct_fp(pairs),
    }


def _scan_kicad(max_scan: int = 0) -> Tuple[List[Dict[str, Any]], Counter]:
    kr = P.DS_RAW_CAD_DIR / "kicad_raw_v2"
    pcb_dir = kr / "pcb"
    sch_dir = kr / "sch"
    stats = Counter()
    kept: List[Dict[str, Any]] = []
    if not (pcb_dir.is_dir() and sch_dir.is_dir()):
        return kept, stats

    pcb_map = {p.stem: p for p in pcb_dir.glob("*.kicad_pcb")}
    sch_dirs = sorted(d for d in sch_dir.iterdir() if d.is_dir() and d.name in pcb_map)
    if max_scan > 0:
        sch_dirs = sch_dirs[:max_scan]

    for sd in sch_dirs:
        stats["scanned"] += 1
        bid = sd.name
        pcb_p = pcb_map[bid]
        sch_files = sorted(sd.glob("*.kicad_sch"))
        if not sch_files:
            stats["drop_no_sch_files"] += 1
            continue
        if pcb_p.stat().st_size < 8_000:
            stats["drop_tiny_pcb"] += 1
            continue
        try:
            info = _fast_scan_kicad_pcb(pcb_p)
        except Exception:
            stats["drop_parse_error"] += 1
            continue

        if info["comp_count"] < 18:
            stats["drop_too_small_comps"] += 1
            continue
        if info["track_count"] < 25:
            stats["drop_unrouted"] += 1
            continue
        if info["active_ic_count"] < 1:
            stats["drop_no_active_ic"] += 1
            continue

        n_sheets = len(sch_files)
        repo = _norm_repo_from_id("kicad", bid)
        rich = (
            min(4.0, info["active_ic_count"] * 0.55)
            + min(3.5, n_sheets * 0.75)
            + min(2.0, info["copper_layers"] * 0.4)
            + min(2.0, info["comp_count"] / 65.0)
            + (0.5 if 30 <= info["comp_count"] <= 350 else -0.5 if info["comp_count"] > 700 else 0.0)
        )
        stats["kept_pre_dedup"] += 1
        kept.append({
            "project_id": f"kicad__{bid}",
            "raw_id": bid,
            "cad_source": "kicad",
            "repo": repo,
            "comp_count": info["comp_count"],
            "active_ic_count": info["active_ic_count"],
            "net_count": info["net_count"],
            "track_count": info["track_count"],
            "via_count": info["via_count"],
            "sheet_count": n_sheets,
            "copper_layers": info["copper_layers"],
            "struct_fp": info["struct_fp"],
            "richness_score": round(rich, 3),
            "pcb_path": str(pcb_p),
            "sch_dir": str(sd),
        })
    return kept, stats


def deduplicate_projects(items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Deduplicate identical forks/clones by `(cad_source, struct_fp)`, keeping highest richness."""
    ordered = sorted(items, key=lambda x: (-x["richness_score"], x["project_id"]))
    seen_fp = set()
    out: List[Dict[str, Any]] = []
    dropped = 0
    for it in ordered:
        key = (it["cad_source"], it["struct_fp"])
        if key in seen_fp:
            dropped += 1
            continue
        seen_fp.add(key)
        out.append(it)
    return out, dropped


def select_balanced_pilot(items: List[Dict[str, Any]], per_cad: int = 8) -> Dict[str, Any]:
    """Select a diverse repo-unique Pilot-24 set (8 KiCad + 8 AD26 + 8 JLC) spanning single-sheet & multi-sheet complexity."""
    pilot: List[Dict[str, Any]] = []
    by_cad: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_cad[it["cad_source"]].append(it)

    for cad in ("kicad", "ad26", "jlc"):
        pool = by_cad[cad]
        # Prefer repo-unique, readable complexity (25-260 comps, 1-8 sheets) so Pilot tests both single & multi-sheet
        multi = [x for x in pool if 2 <= x["sheet_count"] <= 8 and 30 <= x["comp_count"] <= 280]
        single = [x for x in pool if x["sheet_count"] == 1 and 25 <= x["comp_count"] <= 180]
        rest = [x for x in pool if x not in multi and x not in single]

        chosen_cad: List[Dict[str, Any]] = []
        used_repos = set()

        def _take(cands: List[Dict[str, Any]], limit: int) -> None:
            for c in cands:
                if len(chosen_cad) >= limit:
                    break
                if c["repo"] in used_repos:
                    continue
                used_repos.add(c["repo"])
                chosen_cad.append(c)

        # Target 5 multi-sheet + 3 single-sheet per CAD (fallback cleanly if fewer multi-sheet exist, e.g. JLC)
        _take(multi, min(per_cad, 5))
        _take(single, per_cad)
        _take(multi, per_cad)
        _take(rest, per_cad)
        pilot.extend(chosen_cad[:per_cad])

    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "per_cad_target": per_cad,
        "total_pilot": len(pilot),
        "counts_by_cad": dict(Counter(x["cad_source"] for x in pilot)),
        "projects": pilot,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-screen & deduplicate 3-CAD projects for isolated v4 Corpus.")
    ap.add_argument("--pilot-per-cad", type=int, default=8)
    ap.add_argument("--max-scan-per-cad", type=int, default=0, help="0 = full scan")
    args = ap.parse_args()

    t0 = time.perf_counter()
    P.V4_CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    ad_raw, ad_st = _scan_ad26(args.max_scan_per_cad)
    jlc_raw, jlc_st = _scan_jlc(args.max_scan_per_cad)
    kc_raw, kc_st = _scan_kicad(args.max_scan_per_cad)

    all_raw = kc_raw + ad_raw + jlc_raw
    deduped, n_dups = deduplicate_projects(all_raw)
    pilot = select_balanced_pilot(deduped, per_cad=args.pilot_per_cad)

    # Atomic writes into isolated `datasets/v4_project_corpus/`
    manifest_p = P.V4_CORPUS_DIR / "prescreen_manifest.jsonl"
    tmp_m = manifest_p.with_suffix(".jsonl.tmp")
    with tmp_m.open("w", encoding="utf-8") as f:
        for it in deduped:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    os.replace(tmp_m, manifest_p)

    by_cad_final = Counter(x["cad_source"] for x in deduped)
    multi_by_cad = Counter(x["cad_source"] for x in deduped if x["sheet_count"] >= 2)
    repos_by_cad = {c: len({x["repo"] for x in deduped if x["cad_source"] == c}) for c in ("kicad", "ad26", "jlc")}

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_clean_projects": len(deduped),
        "duplicates_dropped": n_dups,
        "final_by_cad": dict(by_cad_final),
        "multi_sheet_by_cad": dict(multi_by_cad),
        "unique_repos_by_cad": repos_by_cad,
        "funnel": {
            "kicad": dict(kc_st),
            "ad26": dict(ad_st),
            "jlc": dict(jlc_st),
        },
        "pilot_counts": pilot["counts_by_cad"],
    }
    (P.V4_CORPUS_DIR / "prescreen_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (P.V4_CORPUS_DIR / "pilot_24_manifest.json").write_text(json.dumps(pilot, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[V4 PRESCREEN OK in {summary['elapsed_sec']}s] clean_projects={len(deduped)} (dups_dropped={n_dups}) | "
        f"by_cad={dict(by_cad_final)} | multi_sheet={dict(multi_by_cad)} | unique_repos={repos_by_cad} | "
        f"pilot={pilot['counts_by_cad']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
