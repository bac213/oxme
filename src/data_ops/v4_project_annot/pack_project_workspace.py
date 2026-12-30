# -*- coding: utf-8 -*-
r"""Zero-Violent-Chunking Whole-Project Workspace Builder for Isolated `v4_project_corpus`.

Packs any 3-CAD project (`kicad` | `ad26` | `jlc`) from `prescreen_manifest.jsonl` / `pilot_24_manifest.json`
into a completely self-contained workspace at:
  `E:\oxme\datasets\v4_project_corpus\workspaces\<project_id>\`
containing:
  - `ground_truth.json` : 100% UNTRUNCATED BOM, pads/nets, per-sheet components, and FULL IC->passive neighborhoods
  - `images/`           : ALL schematic sheets (ZERO `max_sheets=1..3` truncation!) + whole-board PCB overview(s)
  - `crop_ic.py`        : On-demand high-res PCB zoom-in around any component ref (`python crop_ic.py U1 --margin 8`)
  - `validate_me.py`    : Strict anti-hallucination validator checking `../../annotations/<project_id>.json`
  - `TASK.md`           : Anchored 0/1/2 Rubric + canonical vocabularies + exact output & verification instructions
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (
    str(OXME_ROOT),
    str(HERE),
    str(OXME_ROOT / "src" / "core" / "rag" / "src"),
    str(OXME_ROOT / "src" / "core" / "sense"),
    str(OXME_ROOT / "src" / "data_ops" / "jlc" / "epro_scan"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
import pymupdf  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
import schema_v4 as S4  # noqa: E402

_ACTIVE_IC_RE = re.compile(r"^(U|IC|MCU|FPGA|DSP|ADC|DAC)\d+", re.IGNORECASE)
_PASSIVE_RE = re.compile(r"^(R|C|L|FB|D|TVS|ESD|Y|X|Q|F|RN|RP)\d+", re.IGNORECASE)
_PWR_NET_RE = re.compile(r"^(GND|AGND|DGND|PGND|VSS|EARTH|0V|NC|UNCONNECTED)", re.IGNORECASE)


def _safe_slug(s: str, max_len: int = 36) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s)).strip("_")[:max_len] or "sheet"


def _same_side(layer_a: str, layer_b: str) -> bool:
    a = str(layer_a or "").lower()
    b = str(layer_b or "").lower()
    a_bot = ("bot" in a) or ("b.cu" in a)
    b_bot = ("bot" in b) or ("b.cu" in b)
    return a_bot == b_bot


def _build_ic_neighborhoods(
    components: List[Dict[str, Any]],
    pads_by_ref: Dict[str, List[Dict[str, Any]]],
    net_to_refs: Dict[str, List[str]],
) -> List[Dict[str, Any]]:
    """Build UNTRUNCATED active-IC -> connected-passive & signal-net neighborhood table with physical proximity."""
    import math

    comp_map = {c["ref"]: c for c in components if c.get("ref")}
    ics: List[Dict[str, Any]] = []
    for c in components:
        ref = str(c.get("ref", "")).strip()
        pads = pads_by_ref.get(ref, [])
        n_pins = max(int(c.get("pin_count") or 0), len(pads))
        if not (_ACTIVE_IC_RE.match(ref) and n_pins >= 5):
            continue
        ic_nets = sorted({str(p.get("net", "")).strip() for p in pads if p.get("net")})
        sig_nets = [n for n in ic_nets if not _PWR_NET_RE.match(n)]
        ic_x, ic_y = c.get("x_mm"), c.get("y_mm")
        ic_layer = str(c.get("layer", ""))

        # Find ALL connected passives/components sharing any non-GND net with this IC
        conn_passives: Dict[str, List[str]] = defaultdict(list)
        for net in sig_nets:
            for peer in net_to_refs.get(net, []):
                if peer != ref and peer in comp_map:
                    conn_passives[peer].append(net)
        neighbors = []
        passive_cnt = 0
        same_layer_passive_cnt = 0
        for peer, shared_nets in sorted(conn_passives.items()):
            pc = comp_map[peer]
            is_pas = bool(_PASSIVE_RE.match(peer))
            sl = _same_side(ic_layer, str(pc.get("layer", "")))
            dist_mm = None
            if ic_x is not None and ic_y is not None and pc.get("x_mm") is not None and pc.get("y_mm") is not None:
                dist_mm = round(math.hypot(float(pc["x_mm"]) - float(ic_x), float(pc["y_mm"]) - float(ic_y)), 2)
            if is_pas:
                passive_cnt += 1
                if sl:
                    same_layer_passive_cnt += 1
            neighbors.append({
                "ref": peer,
                "value": str(pc.get("value", ""))[:48],
                "footprint": str(pc.get("footprint", ""))[:48],
                "shared_nets": sorted(set(shared_nets)),
                "is_passive": is_pas,
                "min_dist_mm": dist_mm,
                "same_layer": sl,
            })
        neighbors.sort(key=lambda x: (x["min_dist_mm"] if x["min_dist_mm"] is not None else 9999.0, x["ref"]))
        ics.append({
            "ref": ref,
            "value": str(c.get("value", "")),
            "footprint": str(c.get("footprint", "")),
            "description": str(c.get("description", ""))[:120],
            "pin_count": n_pins,
            "layer": ic_layer,
            "sheet_name": str(c.get("sheet_name", "")),
            "x_mm": ic_x,
            "y_mm": ic_y,
            "bbox_mm": c.get("bbox_mm"),
            "all_nets": ic_nets,
            "placement_stats": {
                "total_owned_passives": passive_cnt,
                "same_layer_ratio": round(same_layer_passive_cnt / float(passive_cnt), 3) if passive_cnt > 0 else 1.0,
            },
            "connected_components": neighbors,
        })
    ics.sort(key=lambda x: (-x["pin_count"], x["ref"]))
    return ics


def _render_geometry_pcb_png(
    pcb: Dict[str, Any],
    out_png: Path,
    title: str,
    width_px: int = 1800,
    crop_bbox_mm: Optional[Tuple[float, float, float, float]] = None,
) -> bool:
    """Clean high-contrast PCB renderer from AD26/JLC geometry JSON (works for both overview & IC zoom-in)."""
    comps = pcb.get("components") or []
    tracks = pcb.get("tracks") or []
    vias = pcb.get("vias") or []
    pads = pcb.get("pads") or []
    outline = pcb.get("board_outline_mm") or []

    xs, ys = [], []
    if crop_bbox_mm is not None:
        min_x, min_y, max_x, max_y = crop_bbox_mm
    else:
        for pt in outline:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                xs.append(float(pt[0])); ys.append(float(pt[1]))
            elif isinstance(pt, dict) and "x_mm" in pt:
                xs.append(float(pt["x_mm"])); ys.append(float(pt["y_mm"]))
        if not xs:
            for c in comps:
                if c.get("x_mm") is not None and c.get("y_mm") is not None:
                    xs.append(float(c["x_mm"])); ys.append(float(c["y_mm"]))
            for p in pads:
                if p.get("x_mm") is not None and p.get("y_mm") is not None:
                    xs.append(float(p["x_mm"])); ys.append(float(p["y_mm"]))
        if not xs:
            return False
        pad_m = max(2.0, 0.04 * max(max(xs) - min(xs), max(ys) - min(ys), 10.0))
        min_x, max_x = min(xs) - pad_m, max(xs) + pad_m
        min_y, max_y = min(ys) - pad_m, max(ys) + pad_m

    w_mm = max(1.0, max_x - min_x)
    h_mm = max(1.0, max_y - min_y)
    scale = float(width_px) / max(w_mm, h_mm)
    img_w = max(400, min(2200, int(round(w_mm * scale)) + 40))
    img_h = max(320, min(2200, int(round(h_mm * scale)) + 60))

    def to_px(x: float, y: float) -> Tuple[int, int]:
        px = 20 + int(round((x - min_x) * scale))
        py = img_h - 20 - int(round((y - min_y) * scale))
        return px, py

    img = Image.new("RGB", (img_w, img_h), (16, 19, 25))
    dr = ImageDraw.Draw(img)

    # Board outline
    if len(outline) >= 3:
        pts = []
        for pt in outline:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                pts.append(to_px(float(pt[0]), float(pt[1])))
            elif isinstance(pt, dict) and "x_mm" in pt:
                pts.append(to_px(float(pt["x_mm"]), float(pt["y_mm"])))
        if len(pts) >= 3:
            dr.polygon(pts, outline=(220, 210, 90))

    # Tracks (bottom first, inner, top on top)
    for t in tracks:
        x1 = t.get("x1_mm", t.get("x1")); y1 = t.get("y1_mm", t.get("y1"))
        x2 = t.get("x2_mm", t.get("x2")); y2 = t.get("y2_mm", t.get("y2"))
        if None in (x1, y1, x2, y2):
            continue
        lay = str(t.get("layer", "")).lower()
        if "bot" in lay or lay == "b.cu":
            col = (65, 130, 240)
        elif "top" in lay or lay == "f.cu":
            col = (225, 75, 75)
        else:
            col = (80, 195, 125)
        w_px = max(1, int(round(float(t.get("width_mm", 0.2)) * scale)))
        dr.line([to_px(float(x1), float(y1)), to_px(float(x2), float(y2))], fill=col, width=min(6, w_px))

    # Pads
    for p in pads:
        if p.get("x_mm") is None or p.get("y_mm") is None:
            continue
        px, py = to_px(float(p["x_mm"]), float(p["y_mm"]))
        rx = max(2, int(round(0.5 * float(p.get("size_x_mm", 0.6)) * scale)))
        ry = max(2, int(round(0.5 * float(p.get("size_y_mm", 0.6)) * scale)))
        lay = str(p.get("layer", "")).lower()
        col = (235, 190, 75) if "multi" in lay else ((240, 110, 110) if "top" in lay else (100, 165, 245))
        dr.rectangle([px - rx, py - ry, px + rx, py + ry], fill=col)

    # Vias
    for v in vias:
        vx = v.get("x_mm", v.get("x")); vy = v.get("y_mm", v.get("y"))
        if vx is None or vy is None:
            continue
        px, py = to_px(float(vx), float(vy))
        r = max(2, int(round(0.35 * scale)))
        dr.ellipse([px - r, py - r, px + r, py + r], outline=(215, 225, 235), fill=(40, 45, 55))

    # Component bboxes & ref labels
    for c in comps:
        ref = str(c.get("ref", ""))
        bb = c.get("bbox_mm")
        if isinstance(bb, (list, tuple)) and len(bb) == 4:
            p0 = to_px(float(bb[0]), float(bb[3]))
            p1 = to_px(float(bb[2]), float(bb[1]))
            lay = str(c.get("layer", "")).lower()
            ocol = (235, 235, 240) if "top" in lay else (120, 200, 235)
            dr.rectangle([min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1])], outline=ocol)
        if c.get("x_mm") is not None and c.get("y_mm") is not None:
            cx, cy = to_px(float(c["x_mm"]), float(c["y_mm"]))
            if _ACTIVE_IC_RE.match(ref) or crop_bbox_mm is not None:
                dr.text((cx + 2, cy - 6), ref, fill=(255, 250, 180))

    dr.rectangle([0, 0, img_w, 26], fill=(24, 28, 36))
    legend = f"{title[:72]}  |  RED=TopCu  BLUE=BotCu  GREEN=InnerCu  GOLD=TH/Multi  RING=Via"
    dr.text((10, 7), legend[:150], fill=(240, 245, 255))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_png))
    return True


def _pack_kicad(proj: Dict[str, Any], ws_dir: Path) -> Dict[str, Any]:
    from src.kicad_parser_v2 import parse_kicad_pcb_v2
    import kicad_render as KR

    pcb_path = Path(proj["pcb_path"])
    sch_dir = Path(proj["sch_dir"])
    img_dir = ws_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    board = parse_kicad_pcb_v2(pcb_path, board_id=proj["raw_id"])
    components: List[Dict[str, Any]] = []
    pads_by_ref: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    net_to_refs: Dict[str, List[str]] = defaultdict(list)
    all_nets = set()

    for c in board.components:
        ref = str(c.ref).strip()
        if not ref:
            continue
        cx = float(getattr(c, "x", getattr(c, "x_mm", 0.0)))
        cy = float(getattr(c, "y", getattr(c, "y_mm", 0.0)))
        rot = float(getattr(c, "rot_deg", getattr(c, "rotation_deg", 0.0)))
        bb = [
            round(cx - 0.5 * float(c.length_mm), 3),
            round(cy - 0.5 * float(c.width_mm), 3),
            round(cx + 0.5 * float(c.length_mm), 3),
            round(cy + 0.5 * float(c.width_mm), 3),
        ]
        components.append({
            "ref": ref,
            "value": str(c.value or ""),
            "footprint": str(c.footprint or ""),
            "description": "",
            "layer": str(c.layer or "F.Cu"),
            "x_mm": round(cx, 3),
            "y_mm": round(cy, 3),
            "rotation_deg": round(rot, 1),
            "pin_count": len(c.pads),
            "bbox_mm": bb,
            "sheet_name": "",
        })
        comp_pads = []
        for pd in c.pads:
            n = str(pd.net_name or "").strip()
            pnum = str(getattr(pd, "pad_num", getattr(pd, "name", "")))
            item = {"pin": pnum, "net": n}
            pads_by_ref[ref].append(item)
            if n:
                comp_pads.append(item)
                all_nets.add(n)
                net_to_refs[n].append(ref)
        components[-1]["pads"] = comp_pads

    # Render ALL schematic sheets via KiCad 10 CLI (ZERO sheet cap + non-ASCII Windows filename fallback!)
    sch_files = sorted(sch_dir.glob("*.kicad_sch"))
    sheets_meta: List[Dict[str, Any]] = []
    rendered_images: List[str] = []
    tmp_ascii_dir: Optional[Path] = None
    for idx, sf in enumerate(sch_files, 1):
        out_png = img_dir / f"sch_{idx:02d}_{_safe_slug(sf.stem)}.png"
        render_ok = False
        render_src = sf
        if not sf.name.isascii():
            # Windows kicad-cli fails on non-ASCII filenames like `µEFI_rev2.kicad_sch` -> safe ASCII copy inside workspace
            tmp_ascii_dir = ws_dir / "_tmp_sch_ascii"
            tmp_ascii_dir.mkdir(parents=True, exist_ok=True)
            render_src = tmp_ascii_dir / f"{_safe_slug(sf.stem)}.kicad_sch"
            shutil.copy2(sf, render_src)
        try:
            KR.render_schematic_png(render_src, out_png, target_px=1800, timeout=60)
            render_ok = out_png.is_file()
        except Exception as e:
            print(f"  [WARN kicad sch render] {sf.name}: {e}", flush=True)
        # Lightweight ref scan on sheet so ground_truth knows which refs live on which sheet
        stxt = sf.read_text(encoding="utf-8", errors="replace")
        s_refs = sorted({r for r in re.findall(r'\(property\s+"Reference"\s+"([^"]+)"', stxt) if not r.startswith("#")})
        for c in components:
            if not c["sheet_name"] and c["ref"] in s_refs:
                c["sheet_name"] = sf.name
        sheets_meta.append({
            "sheet_name": sf.name,
            "image_rel": f"images/{out_png.name}" if render_ok else "",
            "component_refs_on_sheet": s_refs,
            "is_cover_or_empty": (len(s_refs) == 0),
        })
        if render_ok:
            rendered_images.append(f"images/{out_png.name}")
    if tmp_ascii_dir is not None and tmp_ascii_dir.exists():
        shutil.rmtree(tmp_ascii_dir, ignore_errors=True)

    # Render full-board PCB PDF (cached inside workspace for on-demand crop_ic.py!) + overview/top/bottom PNGs
    pcb_pdf = ws_dir / "_pcb_1to1.pdf"
    try:
        KR.render_pcb_pdf(pcb_path, pcb_pdf, layers="F.Cu,B.Cu,F.SilkS,F.Fab,Edge.Cuts", hide_zones=True, timeout=60)
        doc = pymupdf.open(str(pcb_pdf))
        page = doc[0]
        pr = page.rect
        # Auto-trim ink bbox
        xs0, ys0, xs1, ys1 = [], [], [], []
        for d in page.get_drawings():
            r = d.get("rect")
            if r and not r.is_empty and not (r.width >= pr.width * 0.96 and r.height >= pr.height * 0.96):
                xs0.append(r.x0); ys0.append(r.y0); xs1.append(r.x1); ys1.append(r.y1)
        clip = pymupdf.Rect(max(pr.x0, min(xs0) - 10), max(pr.y0, min(ys0) - 10), min(pr.x1, max(xs1) + 10), min(pr.y1, max(ys1) + 10)) if xs0 else pr
        zoom = max(1.0, min(8.0, 1800.0 / max(clip.width, clip.height, 1.0)))
        ov_png = img_dir / "pcb_overview.png"
        page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, alpha=False).save(str(ov_png))
        doc.close()
        rendered_images.append("images/pcb_overview.png")
    except Exception as e:
        print(f"  [WARN kicad pcb render] {pcb_path.name}: {e}", flush=True)

    active_ics = _build_ic_neighborhoods(components, pads_by_ref, net_to_refs)
    return {
        "project_id": proj["project_id"],
        "raw_id": proj["raw_id"],
        "cad_source": "kicad",
        "source_repo": proj["repo"],
        "copper_layers": proj["copper_layers"],
        "track_count": proj["track_count"],
        "via_count": proj["via_count"],
        "sheets": sheets_meta,
        "rendered_images": rendered_images,
        "components": components,
        "active_ics": active_ics,
        "nets": sorted(all_nets),
        "crop_backend": {"type": "kicad_pdf", "pdf": "_pcb_1to1.pdf"},
    }


def _pack_ad26(proj: Dict[str, Any], ws_dir: Path) -> Dict[str, Any]:
    src_dir = Path(proj["source_dir"])
    img_dir = ws_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    ir = json.loads((src_dir / "ad26_compiled_ir.json").read_text(encoding="utf-8", errors="replace"))
    pcb = json.loads((src_dir / "ad26_pcb_geometry.json").read_text(encoding="utf-8", errors="replace"))

    # Merge IR component metadata (value/description/sheet_name) into PCB component table
    ir_meta_by_ref: Dict[str, Dict[str, Any]] = {}
    sheet_refs: Dict[str, List[str]] = defaultdict(list)
    ir_sheet_order: List[Tuple[str, int]] = []
    for sh in ir.get("sheets") or []:
        sname = Path(str(sh.get("file", "sheet"))).name
        scomps = sh.get("components") or []
        ir_sheet_order.append((sname, len(scomps)))
        for c in scomps:
            ref = str(c.get("ref", "")).strip()
            if not ref:
                continue
            params = c.get("params") if isinstance(c.get("params"), dict) else {}
            val = str(params.get("Comment") or params.get("Value") or params.get("Library Reference") or c.get("value") or "").strip()
            ir_meta_by_ref[ref] = {
                "value": val,
                "description": str(c.get("description") or params.get("Description") or "").strip(),
                "sheet_name": sname,
            }
            sheet_refs[sname].append(ref)

    pads_by_ref: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    net_to_refs: Dict[str, List[str]] = defaultdict(list)
    all_nets = set()
    for pd in pcb.get("pads") or []:
        ref = str(pd.get("ref", "")).strip()
        net = str(pd.get("net", "")).strip()
        if ref:
            pads_by_ref[ref].append({"pin": str(pd.get("pad_name", "")), "net": net})
            if net:
                all_nets.add(net)
                net_to_refs[net].append(ref)

    components: List[Dict[str, Any]] = []
    seen_refs = set()
    for c in pcb.get("components") or []:
        ref = str(c.get("ref", "")).strip()
        if not ref or ref in seen_refs:
            continue
        seen_refs.add(ref)
        meta = ir_meta_by_ref.get(ref, {})
        components.append({
            "ref": ref,
            "value": meta.get("value") or str(c.get("value", "")),
            "footprint": str(c.get("footprint", "")),
            "description": meta.get("description", ""),
            "layer": str(c.get("layer", "Top Layer")),
            "x_mm": c.get("x_mm"),
            "y_mm": c.get("y_mm"),
            "rotation_deg": c.get("rotation_deg", 0),
            "pin_count": len(pads_by_ref.get(ref, [])),
            "bbox_mm": c.get("bbox_mm"),
            "sheet_name": meta.get("sheet_name", ""),
            "pads": [p for p in pads_by_ref.get(ref, []) if p.get("net")],
        })

    # Render EVERY SINGLE PAGE of native `sch_pcb_export.pdf` (ZERO `max_sheets=3` truncation!)
    pdf_p = src_dir / "sch_pcb_export.pdf"
    doc = pymupdf.open(str(pdf_p))
    sheets_meta: List[Dict[str, Any]] = []
    rendered_images: List[str] = []
    n_ir_sheets = len(ir_sheet_order)

    for pi, pg in enumerate(doc):
        txt = pg.get_text("text").strip()
        is_pcb_page = (pi >= n_ir_sheets) or (len(txt) == 0 and len(pg.get_drawings()) > 400)
        zoom = max(1.0, min(4.0, 1800.0 / max(pg.rect.width, pg.rect.height, 1.0)))
        if is_pcb_page:
            out_png = img_dir / f"pcb_pdf_p{pi+1:02d}.png"
            pg.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False).save(str(out_png))
            rendered_images.append(f"images/{out_png.name}")
        else:
            sname = ir_sheet_order[pi][0] if pi < n_ir_sheets else f"sheet_{pi+1:02d}"
            out_png = img_dir / f"sch_{pi+1:02d}_{_safe_slug(Path(sname).stem)}.png"
            pg.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False).save(str(out_png))
            rendered_images.append(f"images/{out_png.name}")
            s_refs = sorted(set(sheet_refs.get(sname, [])))
            sheets_meta.append({
                "sheet_name": sname,
                "image_rel": f"images/{out_png.name}",
                "component_refs_on_sheet": s_refs,
                "is_cover_or_empty": (len(s_refs) == 0),
            })
    doc.close()

    # Also render high-contrast ref-labeled PCB overview + copy geometry JSON ref for on-demand crop_ic.py
    ov_png = img_dir / "pcb_overview_labeled.png"
    if _render_geometry_pcb_png(pcb, ov_png, f"PCB Overview: {proj['raw_id']}", width_px=1800):
        rendered_images.append(f"images/{ov_png.name}")

    active_ics = _build_ic_neighborhoods(components, pads_by_ref, net_to_refs)
    return {
        "project_id": proj["project_id"],
        "raw_id": proj["raw_id"],
        "cad_source": "ad26",
        "source_repo": proj["repo"],
        "copper_layers": proj["copper_layers"],
        "track_count": proj["track_count"],
        "via_count": proj["via_count"],
        "sheets": sheets_meta,
        "rendered_images": rendered_images,
        "components": components,
        "active_ics": active_ics,
        "nets": sorted(all_nets),
        "crop_backend": {"type": "geom_json", "pcb_json": str(src_dir / "ad26_pcb_geometry.json")},
    }


def _pack_jlc(proj: Dict[str, Any], ws_dir: Path) -> Dict[str, Any]:
    import prepare_jlc_rag_shards as JLC_R

    src_dir = Path(proj["source_dir"])
    img_dir = ws_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    ir = json.loads((src_dir / "jlc_compiled_ir.json").read_text(encoding="utf-8", errors="replace"))
    pcb = json.loads((src_dir / "jlc_pcb_geometry.json").read_text(encoding="utf-8", errors="replace"))
    sch = json.loads((src_dir / "jlc_sch_geometry.json").read_text(encoding="utf-8", errors="replace")) if (src_dir / "jlc_sch_geometry.json").is_file() else {}

    sheet_refs: Dict[str, List[str]] = defaultdict(list)
    ref_to_sheet: Dict[str, str] = {}
    for sh in sch.get("sheets") or []:
        sname = str(sh.get("file", "P1"))
        for sym in sh.get("symbols") or []:
            r = str(sym.get("ref", "")).strip()
            if r:
                sheet_refs[sname].append(r)
                ref_to_sheet.setdefault(r, sname)

    pads_by_ref: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    net_to_refs: Dict[str, List[str]] = defaultdict(list)
    all_nets = set()
    for pd in pcb.get("pads") or []:
        ref = str(pd.get("ref", "")).strip()
        net = str(pd.get("net", "")).strip()
        if ref:
            pads_by_ref[ref].append({"pin": str(pd.get("pin", "")), "net": net})
            if net:
                all_nets.add(net)
                net_to_refs[net].append(ref)

    components: List[Dict[str, Any]] = []
    seen_refs = set()
    for c in pcb.get("components") or []:
        ref = str(c.get("ref", "")).strip()
        if not ref or ref in seen_refs:
            continue
        seen_refs.add(ref)
        components.append({
            "ref": ref,
            "value": str(c.get("value") or c.get("mpn") or ""),
            "footprint": str(c.get("footprint", "")),
            "description": str(c.get("lcsc_part") or c.get("mpn") or ""),
            "layer": str(c.get("layer", "Top Layer")),
            "x_mm": c.get("x_mm"),
            "y_mm": c.get("y_mm"),
            "rotation_deg": c.get("rotation_deg", 0),
            "pin_count": len(pads_by_ref.get(ref, [])),
            "bbox_mm": c.get("bbox_mm"),
            "sheet_name": ref_to_sheet.get(ref, "P1"),
            "pads": [p for p in pads_by_ref.get(ref, []) if p.get("net")],
        })

    # Render ALL JLC schematic sheets (Prefer official Apache-2.0 `easyeda-viewer` for .epro2/.eprj3; fallback to v3 PIL for legacy .epro)
    import subprocess
    import zipfile
    rendered_images: List[str] = []
    sheets_meta: List[Dict[str, Any]] = []
    jlc_fmt = str(proj.get("jlc_source_format") or "")
    jlc_files = [Path(x) for x in (proj.get("jlc_source_files") or []) if Path(x).is_file()]
    rendered_sch_pngs: List[Path] = []
    # Remove stale sch_*.png on repack so old renders never linger
    for old_p in img_dir.glob("sch_*.png"):
        old_p.unlink(missing_ok=True)

    viewer_mjs = HERE / "jlc_viewer_export.mjs"
    viewer_dist = OXME_ROOT / "tools" / "easyeda-viewer" / "dist" / "index.html"
    if jlc_fmt in ("epro2", "eprj3") and jlc_files and viewer_mjs.is_file() and viewer_dist.is_file():
        try:
            target = jlc_files[0]
            if jlc_fmt == "eprj3":
                cur = jlc_files[0].parent
                for _ in range(5):
                    if list(cur.glob("*.eprj3")):
                        target = cur
                        break
                    if cur.parent == cur:
                        break
                    cur = cur.parent
            cp_v = subprocess.run(
                ["node", str(viewer_mjs), str(target), str(img_dir), "--width", "2000"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                check=False,
            )
            if cp_v.returncode == 0:
                rendered_sch_pngs = sorted(img_dir.glob("sch_*.png"))
            else:
                print(f"  [WARN easyeda-viewer] {proj['raw_id']}: {(cp_v.stderr or cp_v.stdout).strip()[:180]}", flush=True)
        except Exception as e:
            print(f"  [WARN easyeda-viewer exc] {proj['raw_id']}: {e}", flush=True)

    if not rendered_sch_pngs and jlc_fmt and jlc_files:
        try:
            lines: List[str] = []
            if jlc_fmt == "epro2" and zipfile.is_zipfile(jlc_files[0]):
                with zipfile.ZipFile(jlc_files[0]) as zf:
                    eprus = [n for n in zf.namelist() if n.lower().endswith(".epru")]
                    if eprus:
                        lines = zf.read(eprus[0]).decode("utf-8", errors="replace").splitlines()
            elif jlc_fmt == "epro":
                lines = JLC_R._epro_zip_to_v3_lines(jlc_files[0])
            elif jlc_fmt == "eprj3":
                for sf in jlc_files:
                    lines.extend(sf.read_text(encoding="utf-8", errors="replace").splitlines())
            if lines:
                JLC_R.parse_and_render_v3_schematics(lines, img_dir, proj["raw_id"], max_sheets=99)
                rendered_sch_pngs = sorted(img_dir.glob("sch_*.png"))
        except Exception as e:
            print(f"  [WARN jlc full sch render] {proj['raw_id']}: {e}", flush=True)

    if not rendered_sch_pngs:
        # Fallback to existing renders_jlc dir if .epro render failed
        prev_dir = P.DS_RAG_DIR / "renders_jlc" / proj["raw_id"]
        if prev_dir.is_dir():
            for sp in sorted(prev_dir.glob("sch_*.png")):
                dst = img_dir / sp.name
                shutil.copy2(sp, dst)
                rendered_sch_pngs.append(dst)

    sch_sheet_names = [str(s.get("file", f"P{i+1}")) for i, s in enumerate(sch.get("sheets") or [])]
    for i, sp in enumerate(rendered_sch_pngs):
        sname = sch_sheet_names[i] if i < len(sch_sheet_names) else sp.stem
        s_refs = sorted(set(sheet_refs.get(sname, [])))
        rendered_images.append(f"images/{sp.name}")
        sheets_meta.append({
            "sheet_name": sname,
            "image_rel": f"images/{sp.name}",
            "component_refs_on_sheet": s_refs,
            "is_cover_or_empty": False,
        })

    # Render crisp full-board PCB overview
    ov_png = img_dir / "pcb_overview.png"
    try:
        ok = JLC_R.render_jlc_pcb_png(pcb, ov_png, f"PCB Overview: {proj['raw_id']}", width_px=1800)
    except Exception:
        ok = False
    if not ok:
        ok = _render_geometry_pcb_png(pcb, ov_png, f"PCB Overview: {proj['raw_id']}", width_px=1800)
    if ok and ov_png.is_file():
        rendered_images.append("images/pcb_overview.png")

    active_ics = _build_ic_neighborhoods(components, pads_by_ref, net_to_refs)
    return {
        "project_id": proj["project_id"],
        "raw_id": proj["raw_id"],
        "cad_source": "jlc",
        "source_repo": proj["repo"],
        "license": proj.get("license", ""),
        "copper_layers": proj["copper_layers"],
        "track_count": proj["track_count"],
        "via_count": proj["via_count"],
        "sheets": sheets_meta,
        "rendered_images": rendered_images,
        "components": components,
        "active_ics": active_ics,
        "nets": sorted(all_nets),
        "crop_backend": {"type": "geom_json", "pcb_json": str(src_dir / "jlc_pcb_geometry.json")},
    }


def _write_workspace_helpers_and_task(ws_dir: Path, gt: Dict[str, Any]) -> None:
    pid = gt["project_id"]
    annot_out = P.V4_ANNOTATIONS_DIR / f"{pid}.json"
    P.V4_ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Self-contained `validate_me.py` (writes atomic `.pass.json` receipt for headless batch monitor!)
    pass_receipt = P.V4_VAL_LOGS_DIR / f"{pid}.pass.json"
    P.V4_VAL_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    val_py = f'''# -*- coding: utf-8 -*-
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, r"{str(HERE)}")
import schema_v4 as S4

gt_p = Path(__file__).resolve().parent / "ground_truth.json"
out_p = Path(r"{str(annot_out)}")
receipt_p = Path(r"{str(pass_receipt)}")
if not out_p.is_file():
    print(f"VALIDATION_FAILED: output file not found: {{out_p}}")
    raise SystemExit(1)
ok, errs, warns = S4.validate_files(out_p, gt_p)
for w in warns:
    print(f"[WARN] {{w}}")
if ok:
    data = json.loads(out_p.read_text(encoding="utf-8"))
    rec = {{
        "project_id": data.get("project_id"),
        "schema_version": data.get("schema_version"),
        "passed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pcb_grade": data["pcb_board_audit"]["pcb_grade"],
        "sch_grades": [s["sch_grade"] for s in data["schematic_sheets"]],
        "subcircuit_count": len(data["anchor_subcircuits"]),
        "warnings": len(warns),
    }}
    receipt_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = receipt_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, receipt_p)
    print(f"VALIDATION_PASSED: {{out_p}} (schema={{rec['schema_version']}}, subs={{rec['subcircuit_count']}}, warnings={{len(warns)}})")
    raise SystemExit(0)
if receipt_p.is_file():
    receipt_p.unlink(missing_ok=True)
print(f"VALIDATION_FAILED: {{len(errs)}} error(s):")
for e in errs:
    print(f"  - {{e}}")
raise SystemExit(2)
'''
    (ws_dir / "validate_me.py").write_text(val_py, encoding="utf-8")

    # 2. Self-contained `crop_ic.py` for on-demand high-res PCB IC zoom-in
    crop_py = f'''# -*- coding: utf-8 -*-
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, r"{str(HERE)}")
sys.path.insert(0, r"{str(OXME_ROOT / 'src' / 'core' / 'rag' / 'src')}")
import pack_project_workspace as PW
import kicad_render as KR

ap = argparse.ArgumentParser(description="On-demand high-res PCB crop around any component ref.")
ap.add_argument("ref", type=str, help="Component designator (e.g. U1)")
ap.add_argument("--margin", type=float, default=8.0, help="Margin in mm around component bbox")
args = ap.parse_args()

ws = Path(__file__).resolve().parent
gt = json.loads((ws / "ground_truth.json").read_text(encoding="utf-8"))
comp = next((c for c in gt["components"] if c["ref"].upper() == args.ref.upper()), None)
if comp is None:
    raise SystemExit(f"Component {{args.ref!r}} not found in ground_truth.json")
bb = comp.get("bbox_mm")
if not bb or len(bb) != 4:
    cx, cy = float(comp["x_mm"]), float(comp["y_mm"])
    bb = [cx - 3.0, cy - 3.0, cx + 3.0, cy + 3.0]
m = float(args.margin)
out_png = ws / "images" / f"crop_{{comp['ref']}}.png"
cb = gt["crop_backend"]
if cb["type"] == "kicad_pdf":
    KR.crop_pcb_subcircuit_png(ws / cb["pdf"], out_png, tuple(bb), ic_ref=comp["ref"], ic_center_mm=(comp["x_mm"], comp["y_mm"]), margin_mm=m, target_px=1200)
else:
    pcb = json.loads(Path(cb["pcb_json"]).read_text(encoding="utf-8", errors="replace"))
    PW._render_geometry_pcb_png(pcb, out_png, f"Zoom {{comp['ref']}} ({{comp['value']}})", width_px=1200, crop_bbox_mm=(bb[0]-m, bb[1]-m, bb[2]+m, bb[3]+m))
print(f"CROP_OK: {{out_png}}")
'''
    (ws_dir / "crop_ic.py").write_text(crop_py, encoding="utf-8")

    # 3. Crystal-clear Anchored-Rubric `TASK.md`
    ic_lines = "\n".join(
        f"  - `{ic['ref']}` ({ic['value'] or 'N/A'}, {ic['pin_count']} pins, sheet=`{ic['sheet_name'] or 'unknown'}`, {len(ic['connected_components'])} connected peers)"
        for ic in gt["active_ics"][:24]
    )
    sheet_lines = "\n".join(
        f"  - `{s['sheet_name']}` -> `{s['image_rel']}` ({len(s['component_refs_on_sheet'])} refs, cover_or_empty={s['is_cover_or_empty']})"
        for s in gt["sheets"]
    )
    img_lines = "\n".join(f"  - `{im}`" for im in gt["rendered_images"])

    task_md = f"""# Whole-Project EDA Golden Annotation Task (`{S4.SCHEMA_VERSION}`)

## 1. Project Overview (Zero Violent Chunking — Full Project Context)
- **Project ID**: `{pid}`
- **Source Repo**: `{gt['source_repo']}`
- **Copper Layers**: `{gt['copper_layers']}` | **Components**: `{len(gt['components'])}` | **Active ICs**: `{len(gt['active_ics'])}` | **Nets**: `{len(gt['nets'])}` | **Tracks**: `{gt['track_count']}` | **Vias**: `{gt['via_count']}`
- **Output Path (REQUIRED)**: `{annot_out}`

### Rendered Images in This Workspace (Inspect ALL of Them!)
{img_lines}

### Schematic Sheets (Cover EVERY non-empty sheet!)
{sheet_lines}

### Active ICs in `ground_truth.json` (Full untruncated BOM & connectivity is in `ground_truth.json`)
{ic_lines}

> **Tip**: Need a closer look at any dense IC's PCB routing? Run:
> `E:\\oxme\\.venv\\Scripts\\python.exe crop_ic.py U1 --margin 8`
> and inspect `images/crop_U1.png`!

---

## 2. Anchored Objective Rubric (Eliminates Cross-Session Drift!)

Score **each of the 6 criteria** strictly as an integer in **`{{0, 1, 2}}`** (`0 = clear flaw/absent`, `1 = acceptable/average`, `2 = production-grade best practice`):

### Schematic Sheet Rubric (`sch_rubric`, per non-empty sheet — v4.2 Human-Readability Constitution)
1. `signal_flow_clarity`: 0 = chaotic/backwards OR **"net-port explosion / disconnected island" style** (local passives, filters, ESD, or analog/power stages broken into floating stubs connected only by net labels/ports instead of drawn signal wires!), 1 = mostly readable drawn wires with bends, 2 = clean left-to-right / top-to-bottom engineering flow connected by real drawn wires
2. `block_grouping_cohesion`: 0 = scattered parts, 1 = partially grouped, 2 = crisp modular functional blocks
3. `power_gnd_symbol_hygiene`: 0 = inverted/sideways rails or messy power wires, 1 = mostly upright rails, 2 = strictly upright VCC up / GND down with clean rail names
4. `label_net_readability`: 0 = overlapping text, unlabeled nets, OR gratuitous net-port spam replacing local wires, 1 = minor crowding, 2 = zero collisions, disciplined net names & bus ports used ONLY for inter-block/cross-sheet buses or high-pin-count MCU/FPGA/connector fanouts
5. `wire_crossing_and_routing_cleanliness`: 0 = heavy rat's-nest / wires through bodies / 4-way crosses, 1 = occasional crossings OR **wire-starved stub-only sheet (NEVER reward 2 merely because wires were omitted in favor of net ports!)**, 2 = clean orthogonal drawn wires connecting the actual signal chain with zero body-crossings
6. `annotation_completeness`: 0 = missing values/MPNs/notes, 1 = basic values present, 2 = complete values, decoupling/voltage notes & clear titles

- **Anti-Net-Port-Explosion Hard Rule (CRITICAL — v4.2!)**:
  - Schematics are for **human engineers**, NOT minified JSON netlists!
  - **Legitimate net-label/port use**: high-pin-count MCU/FPGA/SoC/BGA pin fanouts, cross-sheet ports, power/GND symbols, and clean inter-block bus jumps.
  - **Penalized anti-pattern ("net-port explosion / floating islands")**: breaking local signal chains (e.g., connector -> ESD diodes -> series resistors -> filter capacitors -> IC, or repeated filter/coupler/amp/power stages on the same sheet) into disconnected floating islands connected solely by matching net-port/label names instead of drawn wires.
  - Whenever a sheet relies primarily on floating net-port/label islands instead of real drawn signal wires: you MUST set `signal_flow_clarity = 0`, cap `wire_crossing_and_routing_cleanliness <= 1` (NEVER `2` for "zero crossings" caused by omitted wires!), cap `label_net_readability <= 1`, record `"net_port_explosion_unwired_islands"` in `sch_defects`, and NEVER grade it as `exemplar` (`>=4.20`)!
- **Deterministic Formula**: `sch_grade = round(1.0 + 4.0 * sum(sch_rubric.values()) / 12.0, 2)`
- **Tier Mapping**: `>=4.20 -> "exemplar"`, `3.30..4.19 -> "solid"`, `2.30..3.29 -> "mediocre"`, `<2.30 -> "flawed"`

### Whole-Board PCB Rubric (`pcb_rubric`)
1. `power_loop_and_decoupling`: 0 = far/missing decoupling or huge switching loops, 1 = basic placement, 2 = tight HF decoupling & minimal hot-loop area
2. `ground_return_and_planes`: 0 = broken/missing return paths, 1 = reasonable 2-layer/4-layer return, 2 = solid reference plane & clean via stitching
3. `high_speed_or_analog_isolation`: 0 = noisy switching/digital coupled into analog/RF/diff pairs, 1 = moderate separation, 2 = clean domain zoning & matched diff/RF routing
4. `routing_neatness_and_via_discipline`: 0 = autorouter spaghetti / acute angles / excessive vias, 1 = functional manual routing, 2 = crisp bus routing, minimal vias, proper trace widths
5. `thermal_and_mechanical_ergonomics`: 0 = connectors buried / missing thermal relief/vias, 1 = workable mechanics, 2 = clean edge connectors, mounting holes, thermal relief
6. `silkscreen_and_dfm_hygiene`: 0 = unreadable overlapping silkscreen / clearance hazards, 1 = minor overlap, 2 = clean orientation marks, pin-1 dots & DFM polish

- **Deterministic Formula**: `pcb_grade = round(1.0 + 4.0 * sum(pcb_rubric.values()) / 12.0, 2)`
- **Cross-CAD Visual Observability Fairness Rule (CRITICAL!)**:
  - Some exports only plot outer copper layers (hiding inner GND/PWR planes on 4+/6-layer boards) or omit silkscreen legends.
  - **NEVER assign `0`** solely because an inner copper plane or silkscreen layer was not rendered in the exported view!
  - If an internal plane or silkscreen layer is genuinely unobservable from the rendered views (and no overt outer-layer defect contradicts it), score **`1`** (neutral/unobservable) and list `"inner_planes_not_rendered"` and/or `"silkscreen_not_rendered"` in `pcb_board_audit.pcb_observability_flags`. Always inspect `pcb_overview_labeled.png` (color-coded RED=TopCu, BLUE=BotCu, GREEN=InnerCu, RING=Via) alongside any monochrome PDF view!
- **Cross-CAD Calibration Anchor Standard**:
  - `flawed (<2.3)`: Broken connectivity, autorouter chaos, severe overlaps/wires-through-bodies, or missing core decoupling.
  - `mediocre (2.3-3.29)`: Hobbyist/student functional board with obvious layout/readability compromises.
  - `solid (3.3-4.19)`: Clean, shippable open-source engineering design with good grouping & routing discipline.
  - `exemplar (>=4.2)`: Commercial/flagship-grade schematic clarity & PCB SI/PI/DFM execution (reserve strictly for truly top-tier designs!).

### Subcircuit Scheme Engineering Rubric (`scheme_rubric`, per `anchor_subcircuit`)
Score each of the 4 criteria in **`{{0, 1, 2}}`**:
1. `topology_soundness`: 0 = broken/improper circuit topology, 1 = standard working topology, 2 = mature best-practice engineering topology
2. `protection_and_margin`: 0 = missing critical protection/derating, 1 = basic protection, 2 = solid ESD/TVS/filtering & headroom margin
3. `peripheral_bom_completeness`: 0 = missing essential passives/values, 1 = functional BOM, 2 = complete, well-sized decoupling/feedback/matching BOM
4. `reusability_and_clarity`: 0 = bespoke/compromised/unclear, 1 = reusable with tweaks, 2 = clean drop-in reference subcircuit
- **Deterministic Formula**: `scheme_engineering_grade = round(1.0 + 4.0 * sum(scheme_rubric.values()) / 8.0, 2)`

---

## 3. Canonical Vocabularies & Strict Anti-Hallucination Rules
- **NEVER invent component designators (`ref`), net names, or sheet names**: every `ref` MUST exist verbatim in `ground_truth.json`.
- **NEVER mention ANY CAD software brand names or native file extensions** (`kicad`, `altium`, `easyeda`, `lceda`, `ngspice`, `jlceda`, `eagle`, `orcad`, `allegro`, `protel`, `schdoc`, `pcbdoc`) inside ANY summary, critique, rule, pitfall, or scheme prose field (note: `sheet_name` itself must match `ground_truth.json`).
- **Canonical `topology_l2` (28 values)**: `{list(S4.L2_TAXONOMY)}`
- **Canonical `pgix_family` (8 values — use `"other_general"` if an IC is NOT genuinely one of the 7 specific families; NEVER mislabel a motor driver/GPS/RF PA as `"audio_codec"`!)**: `{list(S4.PGIX_FAMILIES)}`
- **Canonical `verified_role` (10 Sense passive roles)**: `{list(S4.SENSE_ROLE_CLASSES)}`

---

## 4. Exact Required JSON Structure (Write to `{annot_out}`)
```json
{{
  "schema_version": "{S4.SCHEMA_VERSION}",
  "project_id": "{pid}",
  "cad_source": "{gt['cad_source']}",
  "source_repo": "{gt['source_repo']}",
  "project_architecture": {{
    "application_domain": "concise domain (e.g. robotics_motor_control / audio_dsp / iot_sensor_node)",
    "system_summary_zh": "整机系统架构、核心芯片与电源/信号链路的专业中文总结",
    "system_summary_en": "Concise English whole-system engineering summary",
    "power_tree": [
      {{"rail_name": "3V3", "source_ic_ref": "U2", "topology": "ldo_or_buck", "vin_nom": "5V", "vout_nom": "3.3V", "loads_refs": ["U1"]}}
    ],
    "functional_modules": [
      {{"module_id": "mod_power", "module_name": "Main Power Stage", "domain_type": "power", "component_refs": ["U2", "C1"], "sheet_names": ["..."], "placement_intent": "keep near power input edge"}}
    ],
    "cross_sheet_buses": [
      {{"bus_name": "SPI1", "net_names": ["SCK", "MOSI"], "from_sheet": "...", "to_sheet": "...", "signal_class": "digital_bus"}}
    ]
  }},
  "schematic_sheets": [
    {{
      "sheet_name": "<exact sheet_name from ground_truth.json>",
      "sheet_role": "functional purpose of this sheet",
      "signal_flow_direction": "left_to_right",
      "semantic_blocks": [
        {{"block_name": "...", "block_type": "power|mcu|analog|rf|interface|sensor|actuator", "component_refs": ["U1", "C1"]}}
      ],
      "sch_rubric": {{
        "signal_flow_clarity": 2,
        "block_grouping_cohesion": 2,
        "power_gnd_symbol_hygiene": 2,
        "label_net_readability": 1,
        "wire_crossing_and_routing_cleanliness": 2,
        "annotation_completeness": 1
      }},
      "sch_grade": 4.33,
      "sch_tier": "exemplar",
      "visual_critique_sch": "Specific visual observations citing real component refs",
      "sch_defects": []
    }}
  ],
  "pcb_board_audit": {{
    "pcb_rubric": {{
      "power_loop_and_decoupling": 2,
      "ground_return_and_planes": 1,
      "high_speed_or_analog_isolation": 1,
      "routing_neatness_and_via_discipline": 2,
      "thermal_and_mechanical_ergonomics": 2,
      "silkscreen_and_dfm_hygiene": 1
    }},
    "pcb_grade": 4.0,
    "pcb_tier": "solid",
    "pcb_observability_flags": [],
    "visual_critique_pcb": "Specific visual observations citing real component refs & routing",
    "pcb_defects": [],
    "sch_to_pcb_alignment_notes": "How schematic functional blocks map to physical PCB zones"
  }},
  "anchor_subcircuits": [
    {{
      "anchor_ic_ref": "U1",
      "ic_part_number": "exact part number from ground_truth",
      "topology_l2": "mcu_core_decoupling_xtal",
      "fine_topology": "rp2040_qspi_xtal_usb_min_system",
      "pgix_family": "mcu_xtal_decoupling",
      "sheet_name": "<exact sheet_name>",
      "scheme_rubric": {{
        "topology_soundness": 2,
        "protection_and_margin": 1,
        "peripheral_bom_completeness": 2,
        "reusability_and_clarity": 2
      }},
      "scheme_engineering_grade": 4.5,
      "key_passive_refs": [{{"ref": "C1", "verified_role": "hf_decoupling"}}],
      "subcircuit_title": "Concise descriptive title (CN or EN)",
      "core_ic_role": "Concise role of the anchor IC in the circuit",
      "power_rails_and_strategy": "Supply rails, regulation/decoupling strategy and return path",
      "key_peripheral_bom_pattern": "Key R/C/L/diode values and peripheral component pattern",
      "protection_and_filtering": "ESD/TVS/ferrite/filtering/protection measures (or explicit note if absent)",
      "applicable_scenarios": "Applicable design scenarios and operating boundaries",
      "electrical_specs": {{
        "vin_v": "5V",
        "vout_v": "3.3V",
        "current_or_power": null,
        "clock_or_freq": "12MHz",
        "protocol_or_interface": "USB2.0 FS / QSPI",
        "key_ic_mpn": "RP2040"
      }},
      "sch_drawing_rules": ["Actionable schematic drawing rule grounded in this subcircuit"],
      "pcb_layout_rules": ["Actionable PCB placement/routing rule grounded in this subcircuit"],
      "sch_to_pcb_mapping": "Concrete mapping from schematic blocks/refs to physical PCB placement around this IC",
      "review_pitfalls": ["Concrete design or layout pitfall to check during review"],
      "summary_zh": "该子电路中文工程解析（包含核心拓扑、外围参数与关键设计要点）",
      "summary_en": "Concise English subcircuit engineering analysis"
    }}
  ],
  "label_audit_flags": []
}}
```

## 5. Mandatory Self-Verification Before Finishing
After writing `{annot_out}`, you **MUST** run:
```powershell
E:\\oxme\\.venv\\Scripts\\python.exe validate_me.py
```
Fix EVERY reported error until it prints **`VALIDATION_PASSED`**!
"""
    (ws_dir / "TASK.md").write_text(task_md, encoding="utf-8")


def pack_project(proj: Dict[str, Any], force: bool = False) -> Path:
    pid = proj["project_id"]
    ws_dir = P.V4_WORKSPACES_DIR / pid
    gt_p = ws_dir / "ground_truth.json"
    if gt_p.is_file() and (ws_dir / "TASK.md").is_file() and not force:
        print(f"  [SKIP-PACKED] {pid}", flush=True)
        return ws_dir

    ws_dir.mkdir(parents=True, exist_ok=True)
    cad = proj["cad_source"]
    t0 = time.perf_counter()
    if cad == "kicad":
        gt = _pack_kicad(proj, ws_dir)
    elif cad == "ad26":
        gt = _pack_ad26(proj, ws_dir)
    elif cad == "jlc":
        gt = _pack_jlc(proj, ws_dir)
    else:
        raise ValueError(f"Unsupported cad_source: {cad}")

    tmp = gt_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, gt_p)
    _write_workspace_helpers_and_task(ws_dir, gt)
    print(
        f"  [PACKED OK] {pid:58s} | cad={cad:5s} sheets={len(gt['sheets']):2d} "
        f"imgs={len(gt['rendered_images']):2d} comps={len(gt['components']):3d} ics={len(gt['active_ics']):2d} "
        f"({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return ws_dir


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack zero-chunking per-project workspaces for v4 Corpus.")
    ap.add_argument("--pilot", action="store_true", help="Pack projects from pilot_24_manifest.json")
    ap.add_argument("--limit", type=int, default=0, help="Limit number of projects to pack")
    ap.add_argument("--project-id", type=str, default="", help="Pack a single specific project_id")
    ap.add_argument("--cad", type=str, default="", choices=("", "kicad", "ad26", "jlc"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.pilot:
        manifest = json.loads((P.V4_CORPUS_DIR / "pilot_24_manifest.json").read_text(encoding="utf-8"))
        projects = manifest["projects"]
    else:
        projects = [
            json.loads(ln)
            for ln in (P.V4_CORPUS_DIR / "prescreen_manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    if args.project_id:
        projects = [p for p in projects if p["project_id"] == args.project_id]
    if args.cad:
        projects = [p for p in projects if p["cad_source"] == args.cad]
    if args.limit > 0:
        projects = projects[: args.limit]

    print(f"[PACK V4 WORKSPACES] count={len(projects)} -> {P.V4_WORKSPACES_DIR}", flush=True)
    for proj in projects:
        pack_project(proj, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
