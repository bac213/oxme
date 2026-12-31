# -*- coding: utf-8 -*-
r"""Pack V4.2 Annotation Workspaces for the 49 JLC v3 GOLD + 350 New KiCad Apache-2.0 Expansion Boards.

Strictly pure-permissive (`apache2` Zone 1 ONLY). Reuses `pack_project_workspace.pack_project()`
so EVERY workspace gets:
  - Official renders: `jlc_viewer_export.mjs` (`easyeda-viewer`, Apache-2.0) for JLC .epro2/.eprj3
    and `KiCad 10 kicad-cli` for KiCad .kicad_sch/.kicad_pcb
  - Untruncated `ground_truth.json` (active ICs, pads, nets, sheets)
  - `TASK.md` with Rubric v4.2 Anti-Net-Port-Explosion Hard Rule
  - `crop_ic.py` + `validate_me.py`

Writes clean Vibe-ready manifests under `datasets/v4_project_corpus/`:
  - `v2_expansion_jlc_manifest.json`        (packed JLC v3 GOLD boards with >=1 active IC & renders)
  - `v2_expansion_kicad_manifest.json`      (packed KiCad apache2 boards with >=1 active IC & renders)
  - `v2_expansion_jlc_kicad_manifest.json`  (combined JLC-first + KiCad queue for Vibe!)
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (
    str(OXME_ROOT),
    str(HERE),
    str(OXME_ROOT / "src" / "data_ops" / "jlc" / "epro_scan"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
import pack_project_workspace as PW  # noqa: E402

ALLOWED_APACHE2 = {
    "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause",
    "0BSD", "ISC", "CC0-1.0", "Unlicense", "CERN-OHL-P-2.0",
    "CC-BY-4.0", "CC-BY-3.0", "Zlib", "BSL-1.0", "WTFPL",
}

JLC_V3_DIR = P.DATASETS_DIR / "raw_cad" / "jlc_raw" / "v3_deep_scan"
KICAD_V3_AP2 = P.DATASETS_DIR / "raw_cad" / "kicad_v3_expansion" / "apache2"
KICAD_SCH_STAGE = KICAD_V3_AP2 / "_sch_stage_per_board"
AD26_V2_AP2 = P.DATASETS_DIR / "raw_cad" / "ad26_expansion" / "apache2"


def _extract_jlc_sch_geometry_light(fmt: str, src_files: List[Path], out_json: Path) -> None:
    """Lightweight pure-Python SCH sheet->ref extractor (populates jlc_sch_geometry.json for ground_truth)."""
    if out_json.is_file() or not src_files:
        return
    sheets_raw: List[Dict[str, Any]] = []
    if fmt in ("epro2", "eprj3"):
        lines: List[str] = []
        try:
            if fmt == "epro2" and zipfile.is_zipfile(src_files[0]):
                with zipfile.ZipFile(src_files[0]) as zf:
                    for n in zf.namelist():
                        if n.lower().endswith(".epru"):
                            lines.extend(zf.read(n).decode("utf-8", errors="replace").splitlines())
            elif fmt == "eprj3":
                for sf in src_files:
                    if sf.is_file() and sf.suffix.lower() in (".esch2", ".epru"):
                        lines.extend(sf.read_text(encoding="utf-8", errors="replace").splitlines())
        except Exception:
            lines = []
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
                cur_sh = None
                if cur_doc in ("SCH_PAGE", "SCH", "SCHEMATIC"):
                    cur_sh = {"file": f"Sheet_{len(sheets_raw)+1}", "comps": {}, "attrs": collections.defaultdict(dict)}
                    sheets_raw.append(cur_sh)
            elif cur_sh is not None:
                if t == "META" and pj.get("title"):
                    cur_sh["file"] = str(pj["title"])
                elif t == "COMPONENT":
                    cid = str(hj.get("id") or "")
                    cur_sh["comps"][cid] = (float(pj.get("x") or 0.0), float(pj.get("y") or 0.0))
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
                des = sh["attrs"].get(cid, {}).get("Designator") or ""
                if not des or des.upper().startswith("BORDER") or "?" in des:
                    continue
                syms.append({"ref": des, "x": round(cx * 0.254, 3), "y": round(cy * 0.254, 3)})
            if syms:
                out_sheets.append({"file": sh["file"], "symbols": syms})
        if out_sheets:
            out_json.write_text(json.dumps({"sheets": out_sheets}, ensure_ascii=False), encoding="utf-8")


def _resolve_jlc_source_files(clone_rec: Dict[str, Any]) -> Tuple[str, List[str]]:
    fmt = str(clone_rec.get("format") or "")
    lrepo = Path(str(clone_rec.get("local_repo") or ""))
    if not lrepo.is_dir():
        return fmt, []
    if fmt in ("epro", "epro2"):
        fp = lrepo / str(clone_rec.get("file") or "").replace("/", os.sep)
        return fmt, ([str(fp)] if fp.is_file() else [])
    if fmt == "eprj3":
        files = []
        for rel in (clone_rec.get("sch_files") or []):
            fp = lrepo / rel.replace("/", os.sep)
            if fp.is_file():
                files.append(str(fp))
        if not files:
            for rel in (clone_rec.get("pcb_files") or []):
                fp = lrepo / rel.replace("/", os.sep)
                if fp.is_file():
                    files.append(str(fp))
        return fmt, files
    return fmt, []


def pack_jlc_v3(force: bool = False) -> List[Dict[str, Any]]:
    qm = json.loads((JLC_V3_DIR / "jlc_v3_real_hw_quality_manifest.json").read_text(encoding="utf-8"))
    clone_by_sbid = {}
    for l in (JLC_V3_DIR / "clone_v3_real_hw_results.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            clone_by_sbid[r["board_id"]] = r

    acc = [(bid, b) for bid, b in (qm.get("boards") or {}).items() if b.get("accepted")]
    print(f"\n[PACK JLC v3] accepted={len(acc)}", flush=True)
    eligible: List[Dict[str, Any]] = []
    skipped = collections.Counter()

    for bid, b in sorted(acc):
        lic = b.get("license", "")
        assert lic in ALLOWED_APACHE2, f"Non-permissive JLC board blocked: {bid} ({lic})"
        src_dir = JLC_V3_DIR / "exports" / bid
        pcb_p = src_dir / "jlc_pcb_geometry.json"
        if not pcb_p.is_file():
            skipped["missing_export"] += 1
            continue
        crec = clone_by_sbid.get(b.get("source_board_id", ""), {})
        fmt, src_files = _resolve_jlc_source_files(crec)
        _extract_jlc_sch_geometry_light(fmt, [Path(x) for x in src_files], src_dir / "jlc_sch_geometry.json")

        pcb_obj = json.loads(pcb_p.read_text(encoding="utf-8", errors="replace"))
        pid = f"jlc__{bid}"
        proj = {
            "project_id": pid,
            "raw_id": bid,
            "cad_source": "jlc",
            "repo": b["repo"],
            "license": lic,
            "source_dir": str(src_dir),
            "copper_layers": int(b.get("metrics", {}).get("layers") or pcb_obj.get("copper_layer_count") or 2),
            "track_count": len(pcb_obj.get("tracks") or []),
            "via_count": len(pcb_obj.get("vias") or []),
            "jlc_source_format": fmt,
            "jlc_source_files": src_files,
        }
        try:
            ws = PW.pack_project(proj, force=force)
            gt = json.loads((ws / "ground_truth.json").read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"  [ERR JLC] {pid}: {exc}", flush=True)
            skipped["pack_err"] += 1
            continue

        n_ics = len(gt.get("active_ics") or [])
        n_sch_imgs = sum(1 for im in (gt.get("rendered_images") or []) if "sch_" in im)
        has_pcb = any("pcb_" in im for im in (gt.get("rendered_images") or []))
        if n_ics < 1:
            skipped["zero_active_ics"] += 1
            continue
        if n_sch_imgs < 1:
            skipped["zero_sch_renders"] += 1
            continue
        if not has_pcb:
            skipped["zero_pcb_render"] += 1
            continue

        eligible.append({
            "project_id": pid,
            "cad_source": "jlc",
            "repo": b["repo"],
            "license_spdx": lic,
            "copper_layers": proj["copper_layers"],
            "n_comps": len(gt.get("components") or []),
            "n_ics": n_ics,
            "n_sch_imgs": n_sch_imgs,
            "priority": (1000 if proj["copper_layers"] >= 4 else 500) + min(n_ics, 30) * 10 + min(n_sch_imgs, 15) * 5,
        })

    eligible.sort(key=lambda x: (-x["priority"], x["project_id"]))
    out_m = P.V4_CORPUS_DIR / "v2_expansion_jlc_manifest.json"
    out_m.write_text(json.dumps({
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "zone": "apache2",
        "cad": "jlc",
        "total": len(eligible),
        "skipped": dict(skipped),
        "projects": eligible,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[PACK JLC v3 DONE] eligible={len(eligible)}/{len(acc)} skipped={dict(skipped)} -> {out_m.name}", flush=True)
    return eligible


def _pack_one_kicad(item: Dict[str, Any], force: bool) -> Tuple[str, Optional[Dict[str, Any]]]:
    lic = item.get("license_spdx", "")
    assert lic in ALLOWED_APACHE2, f"Non-permissive KiCad board blocked: {item['board_id']} ({lic})"
    bid = item["board_id"]
    pcb_p = KICAD_V3_AP2 / item["local_pcb"]
    if not pcb_p.is_file():
        return "missing_pcb", None
    sch_rels = item.get("local_schs") or []
    kicad_schs = [KICAD_V3_AP2 / s for s in sch_rels if s.lower().endswith(".kicad_sch") and (KICAD_V3_AP2 / s).is_file()]
    if not kicad_schs:
        return "no_kicad_sch", None

    # Stage clean per-board sch dir so _pack_kicad renders ONLY this board's sheets with clean original names
    sdir = KICAD_SCH_STAGE / bid
    sdir.mkdir(parents=True, exist_ok=True)
    prefix = f"{bid}__"
    for idx_s, sf in enumerate(kicad_schs):
        raw_name = sf.name
        clean_name = raw_name[len(prefix):] if raw_name.startswith(prefix) else raw_name
        # Strip leading `00_` index prefix added by downloader
        clean_name = re.sub(r"^\d{2}_", "", clean_name) or f"sheet_{idx_s+1:02d}.kicad_sch"
        dst = sdir / clean_name
        if not dst.is_file():
            shutil.copy2(sf, dst)

    pid = f"kicad__{bid}"
    # Estimate copper layers quickly from .kicad_pcb header
    ptxt = pcb_p.read_text(encoding="utf-8", errors="ignore")[:12000]
    in_layers = len(re.findall(r"In\d+\.Cu", ptxt))
    copper_layers = 2 + in_layers

    proj = {
        "project_id": pid,
        "raw_id": bid,
        "cad_source": "kicad",
        "repo": item["repo"],
        "license": lic,
        "pcb_path": str(pcb_p),
        "sch_dir": str(sdir),
        "copper_layers": copper_layers,
        "track_count": int(item.get("num_segments") or 0),
        "via_count": int(item.get("num_vias") or 0),
    }
    try:
        ws = PW.pack_project(proj, force=force)
        gt = json.loads((ws / "ground_truth.json").read_text(encoding="utf-8"))
        # Inject license into ground_truth.json for provenance
        if not gt.get("license"):
            gt["license"] = lic
            (ws / "ground_truth.json").write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        print(f"  [ERR KiCad] {pid[:50]}: {str(exc)[:140]}", flush=True)
        return "pack_err", None

    n_ics = len(gt.get("active_ics") or [])
    n_sch_imgs = sum(1 for im in (gt.get("rendered_images") or []) if "sch_" in im)
    has_pcb = any("pcb_" in im for im in (gt.get("rendered_images") or []))
    if n_ics < 1:
        return "zero_active_ics", None
    if n_sch_imgs < 1:
        return "zero_sch_renders", None
    if not has_pcb:
        return "zero_pcb_render", None

    return "ok", {
        "project_id": pid,
        "cad_source": "kicad",
        "repo": item["repo"],
        "license_spdx": lic,
        "copper_layers": copper_layers,
        "n_comps": len(gt.get("components") or []),
        "n_ics": n_ics,
        "n_sch_imgs": n_sch_imgs,
        "priority": (800 if copper_layers >= 4 else 400) + min(n_ics, 30) * 10 + min(n_sch_imgs, 15) * 5,
    }


def pack_kicad_v3_apache2(workers: int = 4, force: bool = False) -> List[Dict[str, Any]]:
    mp = KICAD_V3_AP2 / "manifest_apache2.jsonl"
    items = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Skip boards already in main v4 annotations
    existing_ann = {p.stem for p in P.V4_ANNOTATIONS_DIR.glob("*.json")} if P.V4_ANNOTATIONS_DIR.is_dir() else set()
    items = [it for it in items if f"kicad__{it['board_id']}" not in existing_ann]

    print(f"\n[PACK KiCad apache2] total={len(items)} workers={workers}", flush=True)
    eligible: List[Dict[str, Any]] = []
    skipped = collections.Counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_pack_one_kicad, it, force) for it in items]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            st, rec = fut.result()
            if st == "ok" and rec is not None:
                eligible.append(rec)
            else:
                skipped[st] += 1
            if idx % 25 == 0 or idx == len(items):
                print(f"  [KiCad pack {idx:3d}/{len(items)}] eligible={len(eligible)} skipped={dict(skipped)}", flush=True)

    eligible.sort(key=lambda x: (-x["priority"], x["project_id"]))
    out_m = P.V4_CORPUS_DIR / "v2_expansion_kicad_manifest.json"
    out_m.write_text(json.dumps({
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "zone": "apache2",
        "cad": "kicad",
        "total": len(eligible),
        "skipped": dict(skipped),
        "projects": eligible,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[PACK KiCad apache2 DONE] eligible={len(eligible)}/{len(items)} skipped={dict(skipped)} -> {out_m.name}", flush=True)
    return eligible


def pack_ad26_v2_apache2(force: bool = False) -> List[Dict[str, Any]]:
    qm = json.loads((AD26_V2_AP2 / "ad26_apache2_4gate_quality_manifest.json").read_text(encoding="utf-8"))
    acc = [(bid, b) for bid, b in (qm.get("boards") or {}).items() if b.get("accepted") and b.get("has_pdf")]
    existing_ann = {p.stem for p in P.V4_ANNOTATIONS_DIR.glob("*.json")} if P.V4_ANNOTATIONS_DIR.is_dir() else set()
    print(f"\n[PACK AD26 apache2] accepted_with_pdf={len(acc)}", flush=True)
    eligible: List[Dict[str, Any]] = []
    skipped = collections.Counter()

    for bid, b in sorted(acc):
        lic = b.get("license", "")
        assert lic in ALLOWED_APACHE2, f"Non-permissive AD26 board blocked: {bid} ({lic})"
        pid = f"ad26__{bid}"
        if pid in existing_ann:
            skipped["already_in_v1"] += 1
            continue
        src_dir = AD26_V2_AP2 / "exports" / bid
        pcb_p = src_dir / "ad26_pcb_geometry.json"
        if not pcb_p.is_file() or not (src_dir / "sch_pcb_export.pdf").is_file():
            skipped["missing_export"] += 1
            continue
        pcb_obj = json.loads(pcb_p.read_text(encoding="utf-8", errors="replace"))
        proj = {
            "project_id": pid,
            "raw_id": bid,
            "cad_source": "ad26",
            "repo": b["repo"],
            "license": lic,
            "source_dir": str(src_dir),
            "copper_layers": int(b.get("metrics", {}).get("layers") or pcb_obj.get("copper_layer_count") or 2),
            "track_count": len(pcb_obj.get("tracks") or []),
            "via_count": len(pcb_obj.get("vias") or []),
        }
        try:
            ws = PW.pack_project(proj, force=force)
            gt = json.loads((ws / "ground_truth.json").read_text(encoding="utf-8"))
            if not gt.get("license"):
                gt["license"] = lic
                (ws / "ground_truth.json").write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            print(f"  [ERR AD26] {pid[:50]}: {str(exc)[:140]}", flush=True)
            skipped["pack_err"] += 1
            continue

        n_ics = len(gt.get("active_ics") or [])
        n_sch_imgs = sum(1 for im in (gt.get("rendered_images") or []) if "sch_" in im)
        has_pcb = any("pcb_" in im for im in (gt.get("rendered_images") or []))
        if n_ics < 1:
            skipped["zero_active_ics"] += 1
            continue
        if n_sch_imgs < 1:
            skipped["zero_sch_renders"] += 1
            continue
        if not has_pcb:
            skipped["zero_pcb_render"] += 1
            continue

        eligible.append({
            "project_id": pid,
            "cad_source": "ad26",
            "repo": b["repo"],
            "license_spdx": lic,
            "copper_layers": proj["copper_layers"],
            "n_comps": len(gt.get("components") or []),
            "n_ics": n_ics,
            "n_sch_imgs": n_sch_imgs,
            "priority": (900 if proj["copper_layers"] >= 4 else 450) + min(n_ics, 30) * 10 + min(n_sch_imgs, 15) * 6,
        })

    eligible.sort(key=lambda x: (-x["priority"], x["project_id"]))
    out_m = P.V4_CORPUS_DIR / "v2_expansion_ad26_manifest.json"
    out_m.write_text(json.dumps({
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "zone": "apache2",
        "cad": "ad26",
        "total": len(eligible),
        "skipped": dict(skipped),
        "projects": eligible,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[PACK AD26 apache2 DONE] eligible={len(eligible)}/{len(acc)} skipped={dict(skipped)} -> {out_m.name}", flush=True)
    return eligible


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("jlc", "kicad", "ad26", "all"), default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    jlc_el: List[Dict[str, Any]] = []
    kc_el: List[Dict[str, Any]] = []
    ad_el: List[Dict[str, Any]] = []
    if args.phase in ("jlc", "all"):
        jlc_el = pack_jlc_v3(force=args.force)
    elif (P.V4_CORPUS_DIR / "v2_expansion_jlc_manifest.json").is_file():
        jlc_el = json.loads((P.V4_CORPUS_DIR / "v2_expansion_jlc_manifest.json").read_text(encoding="utf-8")).get("projects") or []

    if args.phase in ("kicad", "all"):
        kc_el = pack_kicad_v3_apache2(workers=args.workers, force=args.force)
    elif (P.V4_CORPUS_DIR / "v2_expansion_kicad_manifest.json").is_file():
        kc_el = json.loads((P.V4_CORPUS_DIR / "v2_expansion_kicad_manifest.json").read_text(encoding="utf-8")).get("projects") or []

    if args.phase in ("ad26", "all"):
        ad_el = pack_ad26_v2_apache2(force=args.force)
    elif (P.V4_CORPUS_DIR / "v2_expansion_ad26_manifest.json").is_file():
        ad_el = json.loads((P.V4_CORPUS_DIR / "v2_expansion_ad26_manifest.json").read_text(encoding="utf-8")).get("projects") or []

    combined = list(jlc_el) + list(ad_el) + list(kc_el)
    out_all = P.V4_CORPUS_DIR / "v2_expansion_jlc_kicad_manifest.json"
    out_all.write_text(json.dumps({
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "zone": "apache2",
        "total": len(combined),
        "jlc_count": len(jlc_el),
        "ad26_count": len(ad_el),
        "kicad_count": len(kc_el),
        "projects": combined,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[COMBINED MANIFEST READY] total={len(combined)} (jlc={len(jlc_el)}, ad26={len(ad_el)}, kicad={len(kc_el)}) -> {out_all}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
