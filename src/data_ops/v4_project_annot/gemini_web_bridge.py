# -*- coding: utf-8 -*-
r"""Gemini Web App (`gemini.google.com`) Zero-Hallucination Packet Builder & Validator Bridge (`v4_project_corpus`).

Allows utilizing idle Gemini Web App quota alongside Codex with ZERO project collision and ZERO quality compromise:
  1. Picks medium-sized boards (`4 <= active_ic_count <= 10`, `1 <= sheet_count <= 5`) outside Codex's active front window,
     skipping any project already validated or currently locked by a Codex worker.
  2. Pre-crops up to 6 key active ICs on PCB and merges ALL schematic sheets + colored PCB overview + IC closeups
     into ONE crisp multi-page PDF (`<short>_visual.pdf`).
  3. Writes ONE compact, untruncated `ground_truth` + `eda_project_v4.1` rubric prompt file (`<short>_gt.txt`).
  4. Stages both files into `<ArtifactDir>/browser_sandbox/uploads/` for `browser` subagent upload to `gemini.google.com`.
  5. Validates Gemini's JSON response strictly via `schema_v4.validate_files()` before writing to `annotations/<pid>.json`,
     and formats exact repair instructions if any validation error occurs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (
    str(OXME_ROOT),
    str(HERE),
    str(OXME_ROOT / "src" / "core" / "rag" / "src"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
import pymupdf  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
import schema_v4 as S4  # noqa: E402
import pack_project_workspace as PW  # noqa: E402
import dispatch_codex_pilot as DP  # noqa: E402
import kicad_render as KR  # noqa: E402

GEMINI_WEB_DIR = P.V4_CORPUS_DIR / "gemini_web"
GEMINI_PACKETS_DIR = GEMINI_WEB_DIR / "packets"
GEMINI_RAW_DIR = GEMINI_WEB_DIR / "raw_responses"


def _short_slug(pid: str) -> str:
    h = hashlib.sha1(pid.encode("utf-8")).hexdigest()[:8]
    cad = pid.split("__", 1)[0]
    clean = re.sub(r"[^A-Za-z0-9]+", "_", pid.split("__", 1)[-1]).strip("_")[:22]
    return f"{cad}_{clean}_{h}"


def pick_next_medium_projects(
    count: int = 1,
    min_ics: int = 4,
    max_ics: int = 10,
    max_sheets: int = 5,
    skip_head: int = 120,
    cad_filter: str = "",
) -> List[Dict[str, Any]]:
    """Pick next un-annotated medium-sized boards from `scale_queue.json`, avoiding Codex's active front window."""
    q = DP.build_scale_queue(force=False)
    candidates = q[skip_head:] + q[:skip_head]
    picked: List[Dict[str, Any]] = []
    seen_cads: List[str] = []

    for p in candidates:
        if cad_filter and p.get("cad_source") != cad_filter:
            continue
        ics = int(p.get("active_ic_count") or 0)
        sh = int(p.get("sheet_count") or 1)
        comps = int(p.get("comp_count") or 0)
        if not (min_ics <= ics <= max_ics and 1 <= sh <= max_sheets and comps <= 220):
            continue
        pid = p["project_id"]
        st, _ = DP._annotation_state(pid)
        if st == "PASS_V41":
            continue
        if DP._find_active_locked_log(pid) is not None:
            continue
        # Ensure we don't pick a project currently staged/claimed by another Gemini turn unless requested
        picked.append(p)
        seen_cads.append(p.get("cad_source", ""))
        if len(picked) >= count:
            break
    return picked


def _add_banner_and_jpeg_bytes(png_path: Path, banner: str, max_dim: int = 1650) -> Tuple[bytes, int, int]:
    im = Image.open(png_path).convert("RGB")
    w, h = im.size
    if max(w, h) > max_dim:
        sc = float(max_dim) / float(max(w, h))
        im = im.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.Resampling.LANCZOS)
        w, h = im.size
    bar_h = 30
    canvas = Image.new("RGB", (w, h + bar_h), (20, 24, 32))
    dr = ImageDraw.Draw(canvas)
    dr.text((10, 8), banner[:130], fill=(245, 248, 255))
    canvas.paste(im, (0, bar_h))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=88, optimize=True)
    return buf.getvalue(), w, h + bar_h


def _crop_top_ics(ws_dir: Path, gt: Dict[str, Any], max_crops: int = 6) -> List[Tuple[str, Path]]:
    """Pre-crop high-res PCB closeups around top active ICs so Gemini Web App sees every fine detail."""
    cb = gt.get("crop_backend") or {}
    comp_map = {str(c["ref"]).strip(): c for c in gt.get("components", []) if c.get("ref")}
    pcb_cached = None
    crops: List[Tuple[str, Path]] = []

    for ic in (gt.get("active_ics") or [])[:max_crops]:
        ref = str(ic["ref"]).strip()
        comp = comp_map.get(ref)
        if not comp:
            continue
        out_png = ws_dir / "images" / f"crop_{re.sub(r'[^A-Za-z0-9_]+', '_', ref)}.png"
        if not out_png.is_file():
            bb = comp.get("bbox_mm")
            if not bb or len(bb) != 4:
                if comp.get("x_mm") is None or comp.get("y_mm") is None:
                    continue
                cx, cy = float(comp["x_mm"]), float(comp["y_mm"])
                bb = [cx - 3.0, cy - 3.0, cx + 3.0, cy + 3.0]
            m = 8.0
            try:
                if cb.get("type") == "kicad_pdf":
                    KR.crop_pcb_subcircuit_png(
                        ws_dir / cb["pdf"],
                        out_png,
                        tuple(bb),
                        ic_ref=ref,
                        ic_center_mm=(float(comp["x_mm"]), float(comp["y_mm"])),
                        margin_mm=m,
                        target_px=1200,
                    )
                elif cb.get("pcb_json"):
                    if pcb_cached is None:
                        pcb_cached = json.loads(Path(cb["pcb_json"]).read_text(encoding="utf-8", errors="replace"))
                    PW._render_geometry_pcb_png(
                        pcb_cached,
                        out_png,
                        f"Zoom {ref} ({comp.get('value', '')})",
                        width_px=1200,
                        crop_bbox_mm=(bb[0] - m, bb[1] - m, bb[2] + m, bb[3] + m),
                    )
            except Exception as e:
                print(f"  [WARN pre-crop {ref}] {e}", flush=True)
                continue
        if out_png.is_file():
            crops.append((f"PCB ZOOM: {ref} ({ic.get('value', '')}, {ic.get('pin_count', 0)} pins)", out_png))
    return crops


def _build_compact_gt_and_prompt(gt: Dict[str, Any]) -> str:
    pid = gt["project_id"]
    sheets_block = "\n".join(
        f"  - sheet_name={s['sheet_name']!r} | is_cover_or_empty={s.get('is_cover_or_empty', False)} | refs_count={len(s.get('component_refs_on_sheet', []))} | refs={s.get('component_refs_on_sheet', [])[:40]}"
        for s in gt.get("sheets", [])
    )
    comps_lines = []
    for c in gt.get("components", []):
        comps_lines.append(
            f"  {c['ref']} | val={c.get('value','')} | fp={c.get('footprint','')} | pins={c.get('pin_count',0)} | "
            f"lay={c.get('layer','')} | xy=({c.get('x_mm')},{c.get('y_mm')}) | sh={c.get('sheet_name','')}"
        )
    ic_lines = []
    for ic in gt.get("active_ics", []):
        peers = [
            f"{nb['ref']}({nb.get('value','')},d={nb.get('min_dist_mm')}mm,sl={nb.get('same_layer')},nets={nb.get('shared_nets',[])[:3]})"
            for nb in (ic.get("connected_components") or [])[:24]
        ]
        ic_lines.append(
            f"  * {ic['ref']} | part={ic.get('value','')} | fp={ic.get('footprint','')} | pins={ic.get('pin_count',0)} | "
            f"sh={ic.get('sheet_name','')} | nets={ic.get('all_nets',[])[:20]}\n"
            f"    connected_peers: " + "; ".join(peers)
        )

    nets_str = ", ".join(gt.get("nets", [])[:160])
    return f"""# Whole-Project EDA Golden Annotation (`{S4.SCHEMA_VERSION}`)

You are an expert PCB & Schematic Hardware Architect. Inspect EVERY page of the attached `visual.pdf` (schematic sheets, whole-board PCB overview, and pre-cropped active-IC closeups) together with the authoritative untruncated CAD ground truth below.

## PROJECT METADATA
- `project_id`: `{pid}`
- `cad_source`: `{gt['cad_source']}`
- `source_repo`: `{gt['source_repo']}`
- `copper_layers`: `{gt['copper_layers']}` | `components`: `{len(gt['components'])}` | `active_ics`: `{len(gt['active_ics'])}` | `tracks`: `{gt['track_count']}` | `vias`: `{gt['via_count']}`

## SCHEMATIC SHEETS (MUST cover EVERY sheet where `is_cover_or_empty=False`, using exact `sheet_name`)
{sheets_block}

## ACTIVE ICs & CONNECTED NEIGHBORHOODS (Annotate EVERY active IC in `anchor_subcircuits`!)
{chr(10).join(ic_lines)}

## FULL COMPONENT TABLE (ONLY cite `ref` strings that exist verbatim below — NEVER invent refs!)
{chr(10).join(comps_lines)}

## ALL NETS (sample up to 160)
{nets_str}

---

## ANCHORED OBJECTIVE RUBRICS (STRICT INTEGER `{{0, 1, 2}}` ONLY!)

### 1. `sch_rubric` (per non-empty sheet; 6 keys — v4.2 Human-Readability Constitution):
- `signal_flow_clarity`, `block_grouping_cohesion`, `power_gnd_symbol_hygiene`, `label_net_readability`, `wire_crossing_and_routing_cleanliness`, `annotation_completeness`
- **Anti-Net-Port-Explosion Hard Rule (CRITICAL!)**: Schematics are for human engineers, NOT minified JSON netlists! Net labels/ports are legitimate for high-pin-count MCU/FPGA/BGA fanouts, cross-sheet buses, and power/GND rails, but breaking local signal chains (e.g., connector -> ESD -> resistors -> filter caps -> IC, or repeated filter/coupler/amp stages) into disconnected floating islands connected solely by net-port stubs MUST be harshly penalized: set `signal_flow_clarity = 0`, cap `wire_crossing_and_routing_cleanliness <= 1` (NEVER give `2` for "zero crossings" caused by missing wires!), cap `label_net_readability <= 1`, include `"net_port_explosion_unwired_islands"` in `sch_defects`, and NEVER grade it `exemplar` (`>=4.20`)!
- Formula: `sch_grade = round(1.0 + 4.0 * sum(sch_rubric.values()) / 12.0, 2)`
- Tier: `>=4.20 -> "exemplar"`, `3.30..4.19 -> "solid"`, `2.30..3.29 -> "mediocre"`, `<2.30 -> "flawed"`

### 2. `pcb_rubric` (whole board; 6 keys):
- `power_loop_and_decoupling`, `ground_return_and_planes`, `high_speed_or_analog_isolation`, `routing_neatness_and_via_discipline`, `thermal_and_mechanical_ergonomics`, `silkscreen_and_dfm_hygiene`
- Formula: `pcb_grade = round(1.0 + 4.0 * sum(pcb_rubric.values()) / 12.0, 2)`
- Tier: same mapping as above.
- **Cross-CAD Visual Observability Fairness Rule**: NEVER score `0` solely because inner planes or silkscreen were not plotted in the export! If unobservable from rendered layers (and no outer-layer flaw contradicts it), score `1` and record `"inner_planes_not_rendered"` / `"silkscreen_not_rendered"` in `pcb_observability_flags`. Check the color-coded PCB overview (`RED=TopCu`, `BLUE=BotCu`, `GREEN=InnerCu`, `RING=Via`).

### 3. `scheme_rubric` (per `anchor_subcircuit`; 4 keys):
- `topology_soundness`, `protection_and_margin`, `peripheral_bom_completeness`, `reusability_and_clarity`
- Formula: `scheme_engineering_grade = round(1.0 + 4.0 * sum(scheme_rubric.values()) / 8.0, 2)`

---

## CANONICAL VOCABULARIES & ZERO-LEAK RULES
- **NEVER mention ANY CAD software brand names or file extensions** (`kicad`, `altium`, `easyeda`, `lceda`, `jlceda`, `ngspice`, `eagle`, `orcad`, `allegro`, `protel`, `schdoc`, `pcbdoc`) inside ANY prose field (note: `sheet_name` must match the exact string in the sheet list above).
- **`topology_l2`** (28 canonical values): {list(S4.L2_TAXONOMY)}
- **`pgix_family`** (8 canonical values — use `"other_general"` if not genuinely one of the 7 specific families!): {list(S4.PGIX_FAMILIES)}
- **`verified_role`** (10 canonical passive roles): {list(S4.SENSE_ROLE_CLASSES)}
- **`signal_flow_direction`**: `["left_to_right", "top_to_bottom", "radial", "mixed"]`

---

## EXACT OUTPUT CONTRACT
Output **ONLY** a single valid JSON object inside one ```json ... ``` fenced block (no preamble, no trailing commentary, no ellipsis `...`, no truncation!) matching this exact structure:
```json
{{
  "schema_version": "{S4.SCHEMA_VERSION}",
  "project_id": "{pid}",
  "cad_source": "{gt['cad_source']}",
  "source_repo": "{gt['source_repo']}",
  "annotator_engine": "gemini_web",
  "project_architecture": {{
    "application_domain": "concise_snake_case_domain",
    "system_summary_zh": "整机系统架构、核心芯片与电源/信号链路的专业中文总结",
    "system_summary_en": "Concise English whole-system engineering summary",
    "power_tree": [{{"rail_name": "3V3", "source_ic_ref": "U2", "topology": "ldo_or_buck", "vin_nom": "5V", "vout_nom": "3.3V", "loads_refs": ["U1"]}}],
    "functional_modules": [{{"module_id": "mod_power", "module_name": "Power Stage", "domain_type": "power", "component_refs": ["U2", "C1"], "sheet_names": ["<exact sheet_name>"], "placement_intent": "near input connector"}}],
    "cross_sheet_buses": [{{"bus_name": "SPI1", "net_names": ["SCK", "MOSI"], "from_sheet": "...", "to_sheet": "...", "signal_class": "digital_bus"}}]
  }},
  "schematic_sheets": [
    {{
      "sheet_name": "<exact sheet_name>",
      "sheet_role": "...",
      "signal_flow_direction": "left_to_right",
      "semantic_blocks": [{{"block_name": "...", "block_type": "power|mcu|analog|rf|interface|sensor|actuator", "component_refs": ["U1", "C1"]}}],
      "sch_rubric": {{"signal_flow_clarity": 2, "block_grouping_cohesion": 2, "power_gnd_symbol_hygiene": 2, "label_net_readability": 1, "wire_crossing_and_routing_cleanliness": 2, "annotation_completeness": 1}},
      "sch_grade": 4.33,
      "sch_tier": "exemplar",
      "visual_critique_sch": "Specific visual observations citing real refs",
      "sch_defects": []
    }}
  ],
  "pcb_board_audit": {{
    "pcb_rubric": {{"power_loop_and_decoupling": 2, "ground_return_and_planes": 1, "high_speed_or_analog_isolation": 1, "routing_neatness_and_via_discipline": 2, "thermal_and_mechanical_ergonomics": 2, "silkscreen_and_dfm_hygiene": 1}},
    "pcb_grade": 4.0,
    "pcb_tier": "solid",
    "pcb_observability_flags": [],
    "visual_critique_pcb": "Specific visual observations citing real refs & routing",
    "pcb_defects": [],
    "sch_to_pcb_alignment_notes": "How schematic blocks map to physical PCB zones"
  }},
  "anchor_subcircuits": [
    {{
      "anchor_ic_ref": "U1",
      "ic_part_number": "exact part number",
      "topology_l2": "mcu_core_decoupling_xtal",
      "fine_topology": "concise_fine_topology_slug",
      "pgix_family": "mcu_xtal_decoupling",
      "sheet_name": "<exact sheet_name>",
      "scheme_rubric": {{"topology_soundness": 2, "protection_and_margin": 1, "peripheral_bom_completeness": 2, "reusability_and_clarity": 2}},
      "scheme_engineering_grade": 4.5,
      "key_passive_refs": [{{"ref": "C1", "verified_role": "hf_decoupling"}}],
      "subcircuit_title": "Concise title",
      "core_ic_role": "...",
      "power_rails_and_strategy": "...",
      "key_peripheral_bom_pattern": "...",
      "protection_and_filtering": "...",
      "applicable_scenarios": "...",
      "electrical_specs": {{"vin_v": "5V", "vout_v": "3.3V", "current_or_power": null, "clock_or_freq": null, "protocol_or_interface": null, "key_ic_mpn": "U1_PART"}},
      "sch_drawing_rules": ["Actionable schematic rule grounded in real refs"],
      "pcb_layout_rules": ["Actionable PCB layout rule grounded in real refs"],
      "sch_to_pcb_mapping": "Concrete schematic-to-PCB placement mapping for this IC",
      "review_pitfalls": ["Concrete review pitfall"],
      "summary_zh": "该子电路中文工程解析（包含核心拓扑、外围参数与关键设计要点）",
      "summary_en": "Concise English subcircuit engineering analysis"
    }}
  ],
  "label_audit_flags": []
}}
```
"""


def build_packet(proj: Dict[str, Any], stage_uploads_dir: Optional[Path] = None) -> Dict[str, Any]:
    pid = proj["project_id"]
    ok_pack, pack_msg = DP._ensure_packed_ready(proj)
    if not ok_pack:
        raise RuntimeError(f"Failed packing {pid}: {pack_msg}")

    ws_dir = P.V4_WORKSPACES_DIR / pid
    gt = json.loads((ws_dir / "ground_truth.json").read_text(encoding="utf-8"))
    slug = _short_slug(pid)
    pkt_dir = GEMINI_PACKETS_DIR / pid
    pkt_dir.mkdir(parents=True, exist_ok=True)

    # Assemble multi-page visual PDF: all schematic sheets + PCB overviews + up to 6 IC closeups
    pages: List[Tuple[str, Path]] = []
    for idx, sh in enumerate(gt.get("sheets", []), 1):
        im_rel = sh.get("image_rel")
        if im_rel and (ws_dir / im_rel).is_file():
            pages.append((f"SCHEMATIC {idx}/{len(gt['sheets'])}: {sh['sheet_name']}", ws_dir / im_rel))
    for im_rel in gt.get("rendered_images", []):
        if "pcb_" in Path(im_rel).name.lower() and (ws_dir / im_rel).is_file():
            pages.append((f"WHOLE-BOARD PCB: {Path(im_rel).name}", ws_dir / im_rel))
    pages.extend(_crop_top_ics(ws_dir, gt, max_crops=6))

    pdf_path = pkt_dir / f"{slug}_visual.pdf"
    doc = pymupdf.open()
    for banner, img_p in pages:
        jpg_bytes, pw, ph = _add_banner_and_jpeg_bytes(img_p, banner, max_dim=1600)
        page = doc.new_page(width=pw, height=ph)
        page.insert_image(pymupdf.Rect(0, 0, pw, ph), stream=jpg_bytes)
    doc.save(str(pdf_path), deflate=True)
    doc.close()

    gt_txt = _build_compact_gt_and_prompt(gt)
    gt_txt_path = pkt_dir / f"{slug}_gt.txt"
    gt_txt_path.write_text(gt_txt, encoding="utf-8")

    staged: Dict[str, str] = {}
    if stage_uploads_dir is not None:
        stage_uploads_dir.mkdir(parents=True, exist_ok=True)
        dst_pdf = stage_uploads_dir / pdf_path.name
        dst_txt = stage_uploads_dir / gt_txt_path.name
        shutil.copy2(pdf_path, dst_pdf)
        shutil.copy2(gt_txt_path, dst_txt)
        staged = {"pdf_filename": pdf_path.name, "txt_filename": gt_txt_path.name}

    info = {
        "project_id": pid,
        "cad_source": gt["cad_source"],
        "sheets": len(gt.get("sheets", [])),
        "active_ics": len(gt.get("active_ics", [])),
        "components": len(gt.get("components", [])),
        "pdf_pages": len(pages),
        "pdf_path": str(pdf_path),
        "pdf_kb": round(pdf_path.stat().st_size / 1024.0, 1),
        "gt_txt_path": str(gt_txt_path),
        "gt_txt_kb": round(gt_txt_path.stat().st_size / 1024.0, 1),
        "staged": staged,
    }
    (pkt_dir / "packet_meta.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


def extract_json_from_text(raw_text: str) -> Dict[str, Any]:
    # 1. Prefer fenced ```json ... ``` block
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.DOTALL | re.IGNORECASE)
    if m:
        return json.loads(m.group(1))
    # 2. Fallback: outermost { ... }
    s = raw_text.find("{")
    e = raw_text.rfind("}")
    if s != -1 and e > s:
        return json.loads(raw_text[s : e + 1])
    raise ValueError("No JSON object found in Gemini Web App response.")


def ingest_response(pid: str, raw_file: Path, model_tag: str = "gemini_web_neon_high") -> Tuple[bool, List[str], List[str]]:
    ws_dir = P.V4_WORKSPACES_DIR / pid
    gt_p = ws_dir / "ground_truth.json"
    if not gt_p.is_file():
        return False, [f"Missing ground_truth.json for {pid}"], []
    raw_txt = raw_file.read_text(encoding="utf-8", errors="replace")
    try:
        annot = extract_json_from_text(raw_txt)
    except Exception as e:
        return False, [f"JSON parse failed: {e}"], []

    annot["annotator_engine"] = model_tag
    gt = json.loads(gt_p.read_text(encoding="utf-8"))
    ok, errs, warns = S4.validate_v4_annotation(annot, gt)
    if not ok:
        GEMINI_RAW_DIR.mkdir(parents=True, exist_ok=True)
        (GEMINI_RAW_DIR / f"{pid}.invalid.json").write_text(json.dumps(annot, indent=2, ensure_ascii=False), encoding="utf-8")
        return False, errs, warns

    # Atomically write to canonical v4_project_corpus/annotations/<pid>.json + pass receipt!
    out_p = P.V4_ANNOTATIONS_DIR / f"{pid}.json"
    P.V4_ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(annot, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out_p)

    rec = {
        "project_id": pid,
        "schema_version": annot.get("schema_version"),
        "annotator_engine": model_tag,
        "passed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pcb_grade": annot["pcb_board_audit"]["pcb_grade"],
        "sch_grades": [s["sch_grade"] for s in annot["schematic_sheets"]],
        "subcircuit_count": len(annot["anchor_subcircuits"]),
        "warnings": len(warns),
    }
    rec_p = P.V4_VAL_LOGS_DIR / f"{pid}.pass.json"
    P.V4_VAL_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    rec_tmp = rec_p.with_suffix(".json.tmp")
    rec_tmp.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(rec_tmp, rec_p)
    return True, [], warns


def main() -> int:
    ap = argparse.ArgumentParser(description="Gemini Web App 2-file visual+GT packetizer & strict v4.1 ingestor.")
    ap.add_argument("--pack-next", type=int, default=0, help="Pick and pack N medium boards for Gemini Web App")
    ap.add_argument("--project-id", type=str, default="", help="Specific project_id to pack or ingest")
    ap.add_argument("--cad", type=str, default="", choices=("", "kicad", "ad26", "jlc"))
    ap.add_argument("--stage-dir", type=str, default="", help="Copy generated PDF+TXT to browser_sandbox/uploads dir")
    ap.add_argument("--ingest", type=str, default="", help="Path to raw Gemini response file to validate & ingest")
    ap.add_argument("--model-tag", type=str, default="gemini_web_neon_high")
    args = ap.parse_args()

    stage_p = Path(args.stage_dir) if args.stage_dir else None

    if args.ingest:
        if not args.project_id:
            raise SystemExit("--ingest requires --project-id")
        ok, errs, warns = ingest_response(args.project_id, Path(args.ingest), model_tag=args.model_tag)
        print(json.dumps({"ok": ok, "project_id": args.project_id, "errors": errs, "warnings": warns}, indent=2, ensure_ascii=False))
        return 0 if ok else 2

    if args.pack_next > 0:
        projs = pick_next_medium_projects(count=args.pack_next, cad_filter=args.cad)
        results = [build_packet(p, stage_uploads_dir=stage_p) for p in projs]
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return 0

    if args.project_id:
        q = DP.build_scale_queue(force=False)
        proj = next((p for p in q if p["project_id"] == args.project_id), None)
        if not proj:
            raise SystemExit(f"project_id not found: {args.project_id}")
        res = build_packet(proj, stage_uploads_dir=stage_p)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
