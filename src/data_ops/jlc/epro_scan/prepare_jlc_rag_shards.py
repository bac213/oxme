# -*- coding: utf-8 -*-
r"""High-resolution pure-Python JLC Native Pro SCH+PCB renderer & Codex RAG shard builder (Wave-2 schema).

Selects repo-diverse GOLD-tier JLC Native Pro boards (.epro2 / .eprj3) with real schematics,
renders crisp 2000px Schematic PNG + 1800px multi-layer PCB PNG with readable Designators/Values/Nets/Pins,
and emits Wave-2-compatible shards (`jlc_scale_01..NN`) under:
  E:\rwkk\tools\pcb-foundation\expansion\ad_scale\rag\shards\jlc_scale_01\

Validated by:
  & "e:\rwkk\tools\pcb-rag-judge-lab\.venv\Scripts\python.exe" "E:\rwkk\tools\pcb-foundation\expansion\ad_scale\validate_ad_scale_rag.py" --shard jlc_scale_01 --wave 2
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml
from PIL import Image, ImageDraw, ImageFont

AD_SCALE = Path(r"E:\rwkk\tools\pcb-foundation\expansion\ad_scale")
RAG_ROOT = AD_SCALE / "rag"
SHARDS = RAG_ROOT / "shards"
PROMPTS = SHARDS / "prompts"
SCAN_DIR = Path(r"E:\rwkk\tools\pcb-foundation\expansion\jlc_scale\epro_scan")
JLC_EXPORTS = SCAN_DIR / "exports"
RENDERED_DIR = RAG_ROOT / "rendered_jlc"

sys.path.insert(0, str(Path(r"E:\rwkk\tools\pcb-rag-judge-lab\src")))
from generate_wave2_prompts import L2_LIST_STR  # noqa: E402

COMPETITOR_RE = re.compile(r"kicad|ngspice", re.I)
AGENT_FIXTURE_REPO_RE = re.compile(
    r"(agent|skill|doctor|preflight|sentinel|copilot|diff|lens|harness|guard|pilot|viewer|converter|format|mcp|workflow|compat|revcheck|boardcheck|netgate|pintruth|pinbridge|boardlink|boardpact|boardrev|boardwise|boardweaver|boardbringup|easyboard|wishboard|wisheda|wishforge|wish-eda|wish-hardware|easyeda-ai|easyeda-return|eprj-doctor|margin-sentinel|veriboard|eda-board-review|pcb-eco-agent|circuitguard|chip2lib|dwg-to-easyeda|jlc-ddr-tuner|jlc-pcb-fit|pcb-smt-viewer)",
    re.I,
)
PURE_IC_RE = re.compile(r"^(U|IC|Q|M)\d+", re.I)

PROMPT_TMPL = (
    "你是拥有 20 年高速/混合信号/射频/电机控制/功率电子量产经验的资深硬件架构总工，现在参与 "
    "**嘉立创 EDA 专业版（JLC Native Pro）开源名板精标（Wave 2 兼容 Schema）** 任务，审核由开源工程原文件直接解析渲染的"
    "**原理图高清矢量页 + 多层铜皮 PCB 全貌视图 + 编译器件/网表/LCSC料号事实 YAML**，产出高权威度的**电路设计方案 RAG 卡**"
    "与**子模块设计规范 RAG 卡**。\n\n"
    "## 1. 你的独占分片与文件路径\n"
    "- **共享评分校准宪法（开评前必须先全文阅读！）**：`e:\\rwkk\\tools\\pcb-rag-judge-lab\\SCORING_RUBRIC.md`\n"
    "- **3 个跨波次公共校准锚点（必须先评这 3 对，使标尺与全库严格一致！）**：\n"
    "  `{root}\\shards\\_calibration_anchors`（清单 `manifest.json`）\n"
    "  → 你的校准输出文件：`{root}\\outputs\\{shard}_calibration.json`\n"
    "- **你的独占主分片**：`{shard}`（共 `{count}` 项，严格不超过 18 项，防止上下文压缩！）\n"
    "  - 分片目录：`{root}\\shards\\{shard}`（含 `manifest.json`、`sch_images/`、`pcb_images/`、`facts/`）\n"
    "  - 你的唯一主输出文件：`{root}\\outputs\\{shard}.jsonl`\n"
    "- **强制收尾校验命令（必须通过 wave 2 口径！）**：\n"
    "  `& \"e:\\rwkk\\tools\\pcb-rag-judge-lab\\.venv\\Scripts\\python.exe\" \"{ad_scale}\\validate_ad_scale_rag.py\" --shard {shard} --wave 2`\n\n"
    "## 2. 硬纪律\n"
    "1. **严格隔离**：绝不修改 `packages/`、`scripts/`、`release/` 或其他分片，也**不要**改动 `tools/pcb-rag-judge-lab/` 下的任何文件；**只写** `{shard}_calibration.json` 与 `{shard}.jsonl`。严禁执行 `git checkout` / `git restore`。\n"
    "2. **中性术语纪律（零竞品词）**：输出 JSON 全部字段严禁出现任何第三方竞品 EDA 软件品牌词。\n"
    "3. **固定 28 类标准二级分类 `topology_category_l2`（必填，严格从以下 28 个枚举中选 1 个最贴切的）**：\n"
    "   {l2_list}\n"
    "4. **评分公式严格对齐宪法**：\n"
    "   - 所有子维度取 [1.0, 5.0] 步长 0.5；\n"
    "   - pcb_grade_overall = 0.25*compactness + 0.35*current_flow_si_pi + 0.20*symmetry_alignment + 0.20*routability_fanout（误差不超过 0.06）；\n"
    "   - sch_grade_overall = 0.30*signal_flow_clarity + 0.25*power_gnd_discipline + 0.25*whitespace_text_hygiene + 0.20*wire_vs_label_balance（误差不超过 0.06）；\n"
    "   - 档位：>= 4.45 masterpiece、3.65..4.44 solid、2.65..3.64 mediocre、< 2.65 flawed。\n"
    "   - 注意：本分片 `pcb_images/` 为多层铜皮（红=Top、蓝=Bottom、绿/橙=内层）与器件位号叠加视图；`sch_images/` 为原工程矢量原理图渲染页。请客观评价真实可见的布局、电源/信号走线、层叠、位号和原理图分区，绝不编造看不见的细节！\n"
    "5. **可执行量化规则 + 真看图 + 真实位号/料号引用**：\n"
    "   - `pcb_layout_rules` 至少 3 条、`sch_drawing_rules` 至少 2 条，**每条不少于 18 字**；\n"
    "   - `visual_critique_pcb` 与 `visual_critique_sch` 均不少于 45 字，必须点名本页图中真实可见的器件位号（如 U1/C12/R5/L1/J2）与具体布线/电路细节；\n"
    "   - `design_scheme_rag.electrical_specs` 必填 6 键：vin_v, vout_v, current_or_power, clock_or_freq, protocol_or_interface, key_ic_mpn（图中/YAML 未明示则填 null，绝不瞎猜！）；\n"
    "   - 若 YAML 中提供国产芯片或具体 MPN/LCSC 料号，可在 BOM 模式中准确引用；\n"
    "   - 每条 JSON 额外带上 source_repo 和 source_license（从对应 `facts/<id>.yaml` 原样抄录）。\n"
    "6. **真看图 + 增量落盘 + 仓库洁净**：每次读 3–4 项的 `sch_images` + `pcb_images` + `facts`，审完立即追加写入 `{root}\\outputs\\{shard}.jsonl`（每行 1 个紧凑合法 UTF-8 JSON 对象）。严禁在 `E:\\rwkk\\` 根目录创建任何临时文件（需要临时拼图/脚本一律放 `$env:TEMP`）；严禁用超长命令行一次传大量 JSON（防止 Windows `os error 206`）。\n\n"
    "## 3. 输出字段格式（与 Wave 2 校验脚本 100% 兼容）\n"
    "校准文件 `{shard}_calibration.json` 含 anchors 数组（3 个锚点），每个锚点含 id、pcb_subscores、pcb_grade_overall、pcb_tier、sch_subscores、sch_grade_overall、sch_tier、brief_rationale。\n"
    "主输出每行 JSON 必须包含：id, source_repo, source_license, family_auto（取 YAML 中 domain_hint）, topology_category_l2, fine_topology_type, subcircuit_title, pcb_subscores, pcb_grade_overall, pcb_tier, sch_subscores, sch_grade_overall, sch_tier, scheme_engineering_grade, submodule_rag (sch_drawing_rules, pcb_layout_rules, sch_to_pcb_mapping, review_pitfalls, rag_summary_zh, rag_summary_en), design_scheme_rag (core_ic_role, electrical_specs, power_rails_and_strategy, key_peripheral_bom_pattern, protection_and_filtering, applicable_scenarios, scheme_summary_zh, scheme_summary_en), visual_critique_pcb, visual_critique_sch, label_audit_flags。\n\n"
    "完成后立刻运行校验命令，确认输出 **PASS [{shard}] {count}/{count} pairs | cal=3/3** 即可完工！\n"
)


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if os.path.exists(cand):
            try:
                return ImageFont.truetype(cand, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_jlc_pcb_png(pcb: Dict[str, Any], out_png: Path, title: str, width_px: int = 1800) -> bool:
    """Render a crisp dark-mode multi-layer PCB PNG with copper tracks, vias, pads, outline, and readable refdes."""
    outline = pcb.get("board_outline_mm") or []
    comps = pcb.get("components") or []
    pads = pcb.get("pads") or []
    tracks = pcb.get("tracks") or []
    vias = pcb.get("vias") or []

    xs, ys = [], []
    for pt in outline:
        xs.append(float(pt[0]))
        ys.append(float(pt[1]))
    for c in comps:
        xs.append(float(c["x_mm"]))
        ys.append(float(c["y_mm"]))
    if not xs:
        return False

    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    bw = max(maxx - minx, 5.0)
    bh = max(maxy - miny, 5.0)

    header_h = 46
    margin = 42
    usable_w = width_px - 2 * margin
    scale = min(usable_w / bw, 1500.0 / bh)
    img_w = int(round(bw * scale)) + 2 * margin
    img_h = int(round(bh * scale)) + 2 * margin + header_h
    img_w = max(900, min(2200, img_w))
    img_h = max(700, min(1900, img_h))
    # Recompute scale to fit exact canvas
    scale = min((img_w - 2 * margin) / bw, (img_h - 2 * margin - header_h) / bh)
    ox = margin + ((img_w - 2 * margin) - bw * scale) * 0.5
    oy = header_h + margin + ((img_h - 2 * margin - header_h) - bh * scale) * 0.5

    def to_px(x_mm: float, y_mm: float) -> Tuple[float, float]:
        return (ox + (x_mm - minx) * scale, oy + (maxy - y_mm) * scale)

    img = Image.new("RGB", (img_w, img_h), (16, 20, 26))
    draw = ImageDraw.Draw(img, "RGBA")

    # Board substrate fill
    if len(outline) >= 3:
        poly_px = [to_px(float(p[0]), float(p[1])) for p in outline]
        draw.polygon(poly_px, fill=(22, 42, 34, 255), outline=(245, 220, 70, 255))

    # Layer-ordered copper tracks: Bottom -> Inner -> Top
    layer_colors = {
        "Bottom Layer": (65, 130, 255, 190),
        "Mid Layer 1": (40, 210, 140, 175),
        "Mid Layer 2": (240, 170, 45, 175),
        "Mid Layer 3": (190, 95, 240, 170),
        "Mid Layer 4": (60, 215, 225, 170),
        "Top Layer": (235, 65, 65, 215),
    }
    order = ["Bottom Layer", "Mid Layer 1", "Mid Layer 2", "Mid Layer 3", "Mid Layer 4", "Top Layer"]
    by_layer: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for t in tracks:
        by_layer[str(t.get("layer") or "Top Layer")].append(t)
    for ly in order + [k for k in by_layer if k not in order]:
        col = layer_colors.get(ly, (180, 180, 180, 170))
        for t in by_layer.get(ly, ()):
            p1 = to_px(float(t["x1_mm"]), float(t["y1_mm"]))
            p2 = to_px(float(t["x2_mm"]), float(t["y2_mm"]))
            pw = max(1, int(round(float(t.get("width_mm") or 0.2) * scale)))
            draw.line([p1, p2], fill=col, width=min(pw, 16))

    # Pads
    for pd in pads:
        px, py = to_px(float(pd["x_mm"]), float(pd["y_mm"]))
        rx = max(1.5, float(pd.get("size_x_mm") or 0.6) * scale * 0.5)
        ry = max(1.5, float(pd.get("size_y_mm") or 0.6) * scale * 0.5)
        ly = str(pd.get("layer") or "Top Layer")
        hole = float(pd.get("hole_mm") or 0.0)
        if ly == "Multi-Layer" or hole > 0.0:
            col = (230, 195, 85, 235)
        elif ly == "Bottom Layer":
            col = (95, 160, 255, 225)
        else:
            col = (250, 95, 85, 235)
        draw.rectangle([px - rx, py - ry, px + rx, py + ry], fill=col)
        if hole > 0.0:
            hr = max(1.0, hole * scale * 0.5)
            draw.ellipse([px - hr, py - hr, px + hr, py + hr], fill=(16, 20, 26, 255))

    # Vias
    for v in vias:
        vx, vy = to_px(float(v["x_mm"]), float(v["y_mm"]))
        vr = max(2.0, float(v.get("size_mm") or 0.5) * scale * 0.5)
        hr = max(1.0, float(v.get("hole_mm") or 0.25) * scale * 0.5)
        draw.ellipse([vx - vr, vy - vr, vx + vr, vy + vr], fill=(205, 212, 222, 220))
        draw.ellipse([vx - hr, vy - hr, vx + hr, vy + hr], fill=(16, 20, 26, 255))

    # Component courtyards & Designator labels
    font_sm = _get_font(12)
    font_md = _get_font(15)
    font_hd = _get_font(18)

    # Sort so ICs/connectors draw labels on top of small passives
    pad_cnt = collections.Counter(pd["ref"] for pd in pads)
    sorted_comps = sorted(comps, key=lambda c: (pad_cnt.get(c["ref"], 0), c["ref"]))
    for c in sorted_comps:
        bb = c.get("bbox_mm")
        is_bot = c.get("layer") == "Bottom Layer"
        silk_col = (120, 220, 255, 180) if is_bot else (245, 235, 150, 200)
        if bb and len(bb) == 4:
            p_tl = to_px(float(bb[0]), float(bb[3]))
            p_br = to_px(float(bb[2]), float(bb[1]))
            draw.rectangle([p_tl[0], p_tl[1], p_br[0], p_br[1]], outline=silk_col, width=1)
        cx, cy = to_px(float(c["x_mm"]), float(c["y_mm"]))
        ref = str(c.get("ref") or "")
        n_p = pad_cnt.get(ref, 0)
        if n_p >= 6 or PURE_IC_RE.match(ref) or len(comps) <= 90:
            fnt = font_md if n_p >= 8 else font_sm
            txt_col = (255, 255, 255, 255) if not is_bot else (160, 230, 255, 255)
            # Small dark backdrop for legibility
            tw = len(ref) * (9 if n_p >= 8 else 7) + 4
            th = 16 if n_p >= 8 else 13
            draw.rectangle([cx - tw / 2, cy - th / 2, cx + tw / 2, cy + th / 2], fill=(12, 16, 22, 175))
            draw.text((cx - tw / 2 + 2, cy - th / 2), ref, fill=txt_col, font=fnt)

    # Board outline crisp redraw on top
    if len(outline) >= 3:
        poly_px = [to_px(float(p[0]), float(p[1])) for p in outline]
        poly_px.append(poly_px[0])
        draw.line(poly_px, fill=(250, 225, 80, 255), width=2)

    # Header bar
    draw.rectangle([0, 0, img_w, header_h], fill=(24, 30, 40, 255))
    hdr = f"PCB: {title} | {pcb.get('copper_layer_count',2)}L | {bw:.1f}x{bh:.1f}mm | C={len(comps)} P={len(pads)} T={len(tracks)} V={len(vias)} | Red=Top Blue=Bot Grn/Org=Inner"
    draw.text((16, 12), hdr, fill=(235, 240, 248, 255), font=font_hd)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_png), optimize=True)
    return True


def _xform_sch(cx: float, cy: float, rot: float, mirror: bool, lx: float, ly: float) -> Tuple[float, float]:
    mx = -lx if mirror else lx
    rad = math.radians(rot)
    co, si = math.cos(rad), math.sin(rad)
    return (cx + mx * co - ly * si, cy + mx * si + ly * co)


def _draw_aligned_text(
    draw: ImageDraw.ImageDraw,
    pos: Tuple[float, float],
    text: str,
    fill: Tuple[int, int, int],
    font: Any,
    align: Optional[str] = None,
) -> None:
    if not text:
        return
    tx, ty = pos
    try:
        bb = draw.textbbox((0, 0), text, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
    except Exception:
        tw, th = len(text) * 6, 12
    al = (align or "LEFT_BOTTOM").upper()
    if "RIGHT" in al:
        tx -= tw
    elif "CENTER" in al:
        tx -= tw * 0.5
    if "BOTTOM" in al:
        ty -= th
    elif "MIDDLE" in al:
        ty -= th * 0.5
    draw.text((tx, ty), text, fill=fill, font=font)


def _new_sym_part() -> Dict[str, Any]:
    return {
        "bbox": None,
        "rects": [],
        "polys": [],
        "circles": [],
        "pins": {},
        "pin_attrs": collections.defaultdict(dict),
        "texts": [],
        "name_pos": None,
    }


def parse_and_render_v3_schematics(
    lines: Iterable[str],
    out_dir: Path,
    board_title: str,
    max_sheets: int = 2,
) -> List[Dict[str, Any]]:
    """Parse SYMBOL (multi-part) + DEVICE (META.attributes) + SCH_PAGE from .epru / .esch2 stream and render crisp PNGs."""
    symbols: Dict[str, Dict[str, Any]] = {}
    devices: Dict[str, Dict[str, Any]] = {}
    sheets: List[Dict[str, Any]] = []

    cur_doc: Optional[str] = None
    cur_uuid: Optional[str] = None
    cur_sheet: Optional[Dict[str, Any]] = None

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
            cur_sheet = None
            if cur_doc == "SYMBOL":
                symbols[cur_uuid] = {
                    "uuid": cur_uuid,
                    "title": "",
                    "global_net": "",
                    "parts": {},
                    "default_part": None,
                }
            elif cur_doc == "DEVICE":
                devices[cur_uuid] = {"title": "", "lcsc": "", "mpn": "", "value": "", "symbol": "", "name_expr": ""}
            elif cur_doc in ("SCH_PAGE", "SCH", "SCHEMATIC"):
                cur_sheet = {
                    "uuid": cur_uuid,
                    "title": f"Sheet_{len(sheets)+1}",
                    "comps": {},
                    "attrs": collections.defaultdict(dict),
                    "attr_meta": collections.defaultdict(dict),
                    "lines": [],
                    "net_labels": [],
                    "texts": [],
                    "junctions": [],
                }
                sheets.append(cur_sheet)
            continue

        if cur_doc == "DEVICE" and cur_uuid in devices:
            dev = devices[cur_uuid]
            if t == "META":
                dev["title"] = str(pj.get("title") or "")
                attrs = pj.get("attributes")
                if isinstance(attrs, dict):
                    if attrs.get("Symbol"):
                        dev["symbol"] = str(attrs["Symbol"]).strip()
                    if attrs.get("Supplier Part") or attrs.get("LCSC Part"):
                        dev["lcsc"] = str(attrs.get("Supplier Part") or attrs.get("LCSC Part") or "").strip()
                    if attrs.get("Manufacturer Part") or attrs.get("MPN"):
                        dev["mpn"] = str(attrs.get("Manufacturer Part") or attrs.get("MPN") or "").strip()
                    if attrs.get("Value"):
                        dev["value"] = str(attrs["Value"]).strip()
                    if attrs.get("Name"):
                        dev["name_expr"] = str(attrs["Name"]).strip()
            elif t == "ATTR":
                k, v = str(pj.get("key") or ""), str(pj.get("value") or "").strip()
                if k == "Symbol" and v:
                    dev["symbol"] = v
                elif k in ("Supplier Part", "LCSC Part") and v:
                    dev["lcsc"] = v
                elif k in ("Manufacturer Part", "MPN") and v:
                    dev["mpn"] = v
                elif k == "Value" and v:
                    dev["value"] = v
        elif cur_doc == "SYMBOL" and cur_uuid in symbols:
            sym = symbols[cur_uuid]
            part_id = str(pj.get("partId") or (hj.get("id") if t == "PART" else "") or sym.get("default_part") or "_default")
            if t == "META":
                sym["title"] = str(pj.get("title") or "")
                continue
            if part_id not in sym["parts"]:
                sym["parts"][part_id] = _new_sym_part()
                if sym["default_part"] is None:
                    sym["default_part"] = part_id
            part = sym["parts"][part_id]
            if t == "PART":
                if isinstance(pj.get("BBOX"), list) and len(pj["BBOX"]) == 4:
                    part["bbox"] = [float(x) for x in pj["BBOX"]]
            elif t == "RECT":
                try:
                    part["rects"].append((float(pj["dotX1"]), float(pj["dotY1"]), float(pj["dotX2"]), float(pj["dotY2"])))
                except Exception:
                    pass
            elif t == "POLY":
                pts = pj.get("points")
                if isinstance(pts, list) and len(pts) >= 2 and isinstance(pts[0], dict):
                    part["polys"].append(([(float(pt["x"]), float(pt["y"])) for pt in pts if "x" in pt and "y" in pt], bool(pj.get("closed"))))
            elif t == "CIRCLE":
                try:
                    part["circles"].append((float(pj["centerX"]), float(pj["centerY"]), float(pj["radius"])))
                except Exception:
                    pass
            elif t == "PIN":
                pid = str(hj.get("id") or "")
                try:
                    part["pins"][pid] = (float(pj["x"]), float(pj["y"]), float(pj.get("length") or 10.0), float(pj.get("rotation") or 0.0))
                except Exception:
                    pass
            elif t == "ATTR":
                k, v = str(pj.get("key") or ""), str(pj.get("value") or "").strip()
                pid = str(pj.get("parentId") or "")
                if k == "Global Net Name" and v:
                    sym["global_net"] = v
                elif k == "Symbol" and v and not sym["title"]:
                    sym["title"] = v
                elif k == "Name" and not pid and pj.get("x") is not None and pj.get("y") is not None:
                    try:
                        part["name_pos"] = (float(pj["x"]), float(pj["y"]), pj.get("align"))
                    except Exception:
                        pass
                elif pid and k in ("Pin Name", "Pin Number"):
                    px_a = float(pj["x"]) if pj.get("x") is not None else None
                    py_a = float(pj["y"]) if pj.get("y") is not None else None
                    vis = pj.get("valueVisible")
                    part["pin_attrs"][pid][k] = (v, px_a, py_a, pj.get("align"), vis)
            elif t == "TEXT" and pj.get("value"):
                try:
                    part["texts"].append((float(pj["x"]), float(pj["y"]), str(pj["value"]), pj.get("align")))
                except Exception:
                    pass
        elif cur_doc in ("SCH_PAGE", "SCH", "SCHEMATIC") and cur_sheet is not None:
            if t == "META" and pj.get("title"):
                cur_sheet["title"] = str(pj["title"])
            elif t == "COMPONENT":
                cid = str(hj.get("id") or "")
                cur_sheet["comps"][cid] = {
                    "id": cid, "x": float(pj.get("x") or 0.0), "y": float(pj.get("y") or 0.0),
                    "rot": float(pj.get("rotation") or 0.0), "mirror": bool(pj.get("isMirror")),
                    "partId": str(pj.get("partId") or ""),
                }
            elif t == "ATTR":
                pid = str(pj.get("parentId") or "")
                k = str(pj.get("key") or "")
                raw_v = pj.get("value")
                v = str(raw_v).strip() if raw_v is not None else ""
                if pid and k:
                    if v or k not in cur_sheet["attrs"][pid]:
                        cur_sheet["attrs"][pid][k] = v
                    px_a = float(pj["x"]) if pj.get("x") is not None else None
                    py_a = float(pj["y"]) if pj.get("y") is not None else None
                    cur_sheet["attr_meta"][pid][k] = {
                        "x": px_a,
                        "y": py_a,
                        "visible": pj.get("valueVisible"),
                        "align": pj.get("align"),
                    }
                if k == "NET" and v and pj.get("x") is not None and pj.get("y") is not None:
                    try:
                        cur_sheet["net_labels"].append((float(pj["x"]), float(pj["y"]), v, pj.get("align")))
                    except Exception:
                        pass
            elif t == "LINE":
                try:
                    cur_sheet["lines"].append((float(pj["startX"]), float(pj["startY"]), float(pj["endX"]), float(pj["endY"])))
                except Exception:
                    pass
            elif t == "JUNCTION":
                try:
                    cur_sheet["junctions"].append((float(pj["x"]), float(pj["y"])))
                except Exception:
                    pass
            elif t == "TEXT" and pj.get("value"):
                try:
                    cur_sheet["texts"].append((float(pj["x"]), float(pj["y"]), str(pj["value"]).strip(), pj.get("align")))
                except Exception:
                    pass

    def _resolve_sym_part(amap: Dict[str, str], comp: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        dev = devices.get(amap.get("Device", ""), {})
        su = amap.get("Symbol") or dev.get("symbol") or ""
        sym = symbols.get(su)
        if not sym or not sym["parts"]:
            return None, None
        pid = comp.get("partId") or ""
        if pid in sym["parts"]:
            return sym, sym["parts"][pid]
        # Fallback: exact suffix match (e.g. ".1" vs "FOO.1") or default part
        if "." in pid:
            suf = "." + pid.split(".")[-1]
            for pk, pv in sym["parts"].items():
                if pk.endswith(suf):
                    return sym, pv
        dp = sym.get("default_part")
        return sym, sym["parts"].get(dp) or next(iter(sym["parts"].values()))

    def _is_border_comp(amap: Dict[str, str], sym: Dict[str, Any], part: Dict[str, Any]) -> bool:
        des = amap.get("Designator") or ""
        if des.upper().startswith("BORDER") or amap.get("Border") == "1" or "Page Size" in amap:
            return True
        st_low = (sym.get("title") or "").lower()
        if any(k in st_low for k in ("sheet-symbol", "border", "sheet_frame", "titleblock", "drawing_frame")):
            return True
        b = part.get("bbox")
        if b and (abs(b[2] - b[0]) > 1050 or abs(b[3] - b[1]) > 720):
            return True
        return False

    # Rank sheets by real component count + wire count (skip title-block-only or cover pages)
    ranked = []
    for sh in sheets:
        real_comps = [
            cid for cid, c in sh["comps"].items()
            if sh["attrs"].get(cid, {}).get("Designator") and not sh["attrs"].get(cid, {}).get("Designator", "").upper().startswith("BORDER")
        ]
        n_wires = len(sh["lines"])
        if len(real_comps) >= 8 and n_wires >= 12:
            # Prefer sheets with richer ICs + real wires
            ic_bonus = sum(1 for cid in real_comps if PURE_IC_RE.match(sh["attrs"].get(cid, {}).get("Designator", "")))
            ranked.append((len(real_comps) * 3 + ic_bonus * 6 + min(n_wires, 400), sh, real_comps))
    ranked.sort(key=lambda x: -x[0])

    rendered = []
    for sidx, (_, sh, real_cids) in enumerate(ranked[:max_sheets], 1):
        # Compute schematic bounding box across all non-border components, wires, and net labels
        xs, ys = [], []
        for x1, y1, x2, y2 in sh["lines"]:
            xs.extend([x1, x2])
            ys.extend([y1, y2])
        for cid, c in sh["comps"].items():
            amap = sh["attrs"].get(cid, {})
            sym, part = _resolve_sym_part(amap, c)
            if not sym or not part or _is_border_comp(amap, sym, part):
                continue
            xs.append(c["x"])
            ys.append(c["y"])
            if part.get("bbox"):
                bx0, by0, bx1, by1 = part["bbox"]
                for bx, by in ((bx0, by0), (bx1, by1)):
                    px, py = _xform_sch(c["x"], c["y"], c["rot"], c["mirror"], bx, by)
                    xs.append(px)
                    ys.append(py)
        for nx, ny, _, _ in sh["net_labels"]:
            xs.append(nx)
            ys.append(ny)
        if not xs:
            continue
        minx, maxx = min(xs) - 45.0, max(xs) + 45.0
        miny, maxy = min(ys) - 45.0, max(ys) + 45.0
        sw = max(maxx - minx, 50.0)
        sh_h = max(maxy - miny, 50.0)

        header_h = 44
        margin = 40
        img_w = 2200
        max_h = 2050 if sh_h > sw * 1.15 else 1680
        scale = min((img_w - 2 * margin) / sw, (max_h - 2 * margin - header_h) / sh_h)
        img_h = max(920, min(max_h, int(round(sh_h * scale)) + 2 * margin + header_h))
        scale = min((img_w - 2 * margin) / sw, (img_h - 2 * margin - header_h) / sh_h)
        ox = margin + ((img_w - 2 * margin) - sw * scale) * 0.5
        oy = header_h + margin + ((img_h - 2 * margin - header_h) - sh_h * scale) * 0.5

        def to_px(x: float, y: float) -> Tuple[float, float]:
            return (ox + (x - minx) * scale, oy + (maxy - y) * scale)

        img = Image.new("RGB", (img_w, img_h), (252, 252, 250))
        draw = ImageDraw.Draw(img)
        font_pin = _get_font(max(9, min(11, int(round(scale * 5.2)))))
        font_lbl = _get_font(max(10, min(13, int(round(scale * 6.0)))))
        font_ref = _get_font(max(11, min(14, int(round(scale * 6.5)))))
        font_hd = _get_font(17)

        # Light grid
        grid_step = 50.0
        gx = math.floor(minx / grid_step) * grid_step
        while gx <= maxx:
            p1, p2 = to_px(gx, miny), to_px(gx, maxy)
            draw.line([p1, p2], fill=(238, 240, 242), width=1)
            gx += grid_step
        gy = math.floor(miny / grid_step) * grid_step
        while gy <= maxy:
            p1, p2 = to_px(minx, gy), to_px(maxx, gy)
            draw.line([p1, p2], fill=(238, 240, 242), width=1)
            gy += grid_step

        # Draw wires (crisp schematic green) & collect endpoint degree for T-junction dots
        endpt_cnt: Dict[Tuple[int, int], int] = collections.Counter()
        for x1, y1, x2, y2 in sh["lines"]:
            if minx - 20 <= x1 <= maxx + 20 and miny - 20 <= y1 <= maxy + 20:
                draw.line([to_px(x1, y1), to_px(x2, y2)], fill=(0, 120, 45), width=2)
                endpt_cnt[(int(round(x1 * 10)), int(round(y1 * 10)))] += 1
                endpt_cnt[(int(round(x2 * 10)), int(round(y2 * 10)))] += 1
        junc_pts = list(sh["junctions"]) + [(kx / 10.0, ky / 10.0) for (kx, ky), cnt in endpt_cnt.items() if cnt >= 3]
        for jx, jy in junc_pts:
            px, py = to_px(jx, jy)
            draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(0, 120, 45))

        # Draw components & power/GND/netport symbols (skip ONLY real page borders!)
        sheet_refs = []
        port_count = 0
        for cid, c in sh["comps"].items():
            amap = sh["attrs"].get(cid, {})
            ameta = sh["attr_meta"].get(cid, {})
            sym, part = _resolve_sym_part(amap, c)
            if not sym or not part or _is_border_comp(amap, sym, part):
                continue
            cx, cy, rot, mir = c["x"], c["y"], c["rot"], c["mirror"]
            if not (minx - 40 <= cx <= maxx + 40 and miny - 40 <= cy <= maxy + 40):
                continue

            is_ic = len(part["pins"]) >= 5
            is_port = not bool(amap.get("Designator"))
            stroke = (35, 70, 145) if is_port else (145, 25, 25)
            for x1, y1, x2, y2 in part["rects"]:
                pts = [to_px(*_xform_sch(cx, cy, rot, mir, rx, ry)) for rx, ry in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
                draw.polygon(pts, fill=(255, 250, 220) if is_ic else None, outline=stroke)
            for poly_pts, closed in part["polys"]:
                pts = [to_px(*_xform_sch(cx, cy, rot, mir, px, py)) for px, py in poly_pts]
                if len(pts) >= 2:
                    if closed and len(pts) >= 3:
                        draw.polygon(pts, fill=(255, 250, 220) if is_ic else ((232, 240, 255) if is_port else None), outline=stroke)
                    else:
                        draw.line(pts, fill=stroke, width=2)
            for ccx, ccy, cr in part["circles"]:
                px, py = to_px(*_xform_sch(cx, cy, rot, mir, ccx, ccy))
                r_px = max(2.0, cr * scale)
                draw.ellipse([px - r_px, py - r_px, px + r_px, py + r_px], outline=stroke, width=2)

            # Symbol pins + exact-coordinate Pin Names for ICs (placed INSIDE the IC box!)
            for pid, (px_l, py_l, plen, prot) in part["pins"].items():
                p_start = _xform_sch(cx, cy, rot, mir, px_l, py_l)
                prad = math.radians(prot)
                p_end_l = (px_l + plen * math.cos(prad), py_l + plen * math.sin(prad))
                p_end = _xform_sch(cx, cy, rot, mir, p_end_l[0], p_end_l[1])
                draw.line([to_px(*p_start), to_px(*p_end)], fill=stroke, width=2)
                if is_ic and scale >= 1.05:
                    pat = part["pin_attrs"].get(pid, {})
                    pn_info = pat.get("Pin Name") or pat.get("Pin Number")
                    if pn_info:
                        pnm, pnx, pny, pal, pvis = pn_info
                        # Skip densely packed vertical top/bottom IC pin names when scale is modest so labels stay clean
                        eff_rot = (prot + rot) % 180.0
                        is_vert_pin = 60.0 <= eff_rot <= 120.0
                        if pnm and pvis is not False and (not is_vert_pin or scale >= 2.2):
                            if pnx is not None and pny is not None:
                                wpos = _xform_sch(cx, cy, rot, mir, pnx, pny)
                                _draw_aligned_text(draw, to_px(*wpos), pnm[:11], (85, 30, 30), font_pin, pal)
                            else:
                                ex, ey = to_px(*p_end)
                                draw.text((ex + 2, ey - 6), pnm[:10], fill=(85, 30, 30), font=font_pin)

            # Labels: Component Designator + Value at exact SCH_PAGE ATTR coords; Netport/Power/GND labels cleanly placed
            des = amap.get("Designator") or ""
            dev = devices.get(amap.get("Device", ""), {})
            raw_val = amap.get("Value") or amap.get("Name") or ""
            if raw_val.startswith("={") or raw_val.startswith("${"):
                raw_val = ""
            val = raw_val or dev.get("value") or dev.get("mpn") or dev.get("title") or ""
            if des:
                sheet_refs.append(des)
                dm = ameta.get("Designator") or {}
                vm = ameta.get("Value") or ameta.get("Name") or {}
                if dm.get("x") is not None and dm.get("y") is not None:
                    _draw_aligned_text(draw, to_px(dm["x"], dm["y"]), des, (10, 45, 175), font_ref, dm.get("align"))
                else:
                    lx = cx
                    ly = cy + (max(abs(part["bbox"][3]), abs(part["bbox"][1])) + 4 if part.get("bbox") else 10)
                    _draw_aligned_text(draw, to_px(lx, ly), des, (10, 45, 175), font_ref, "CENTER_BOTTOM")

                if val and val != des and vm.get("visible") is not False:
                    if vm.get("x") is not None and vm.get("y") is not None:
                        _draw_aligned_text(draw, to_px(vm["x"], vm["y"]), val[:18], (0, 105, 115), font_lbl, vm.get("align"))
                    else:
                        lx = cx
                        ly = cy - (max(abs(part["bbox"][3]), abs(part["bbox"][1])) + 4 if part.get("bbox") else 10)
                        _draw_aligned_text(draw, to_px(lx, ly), val[:18], (0, 105, 115), font_lbl, "CENTER_TOP")
            else:
                port_count += 1
                st_title = sym.get("title") or ""
                fallback_gnet = ""
                if "-" in st_title and any(st_title.lower().startswith(p) for p in ("ground-", "power-", "gnd-", "vcc-")):
                    fallback_gnet = st_title.split("-", 1)[1]
                gnet = amap.get("Name") or amap.get("NET") or sym.get("global_net") or fallback_gnet
                if gnet:
                    nm_meta = ameta.get("Name") or ameta.get("NET") or {}
                    if nm_meta.get("x") is not None and nm_meta.get("y") is not None:
                        npos = to_px(nm_meta["x"], nm_meta["y"])
                        nal = nm_meta.get("align")
                    elif part.get("name_pos"):
                        npx, npy, nal = part["name_pos"]
                        npos = to_px(*_xform_sch(cx, cy, rot, mir, npx, npy))
                    else:
                        npos = to_px(cx, cy + 8)
                        nal = "CENTER_BOTTOM"
                    gu = gnet.upper()
                    if any(k in gu for k in ("VCC", "VDD", "3V3", "3.3V", "5V", "12V", "VBAT", "VIN", "VBUS")):
                        col = (185, 25, 25)
                    elif "GND" in gu or "VSS" in gu:
                        col = (40, 65, 115)
                    else:
                        col = (155, 25, 125)
                    _draw_aligned_text(draw, npos, gnet[:18], col, font_lbl, nal)

        # Standalone NET labels
        for nx, ny, ntxt, nal in sh["net_labels"]:
            if minx - 20 <= nx <= maxx + 20 and miny - 20 <= ny <= maxy + 20:
                _draw_aligned_text(draw, to_px(nx, ny), ntxt[:18], (175, 25, 25), font_lbl, nal or "LEFT_BOTTOM")

        # Schematic sheet annotations / section headers (skip Chinese-only or overly verbose lines if font lacks glyphs)
        for tx_s, ty_s, txt_s, tal in sh["texts"][:40]:
            if minx - 20 <= tx_s <= maxx + 20 and miny - 20 <= ty_s <= maxy + 20:
                clean_t = txt_s.splitlines()[0][:32]
                if clean_t:
                    _draw_aligned_text(draw, to_px(tx_s, ty_s), clean_t, (75, 85, 95), font_lbl, tal)

        # Header bar
        draw.rectangle([0, 0, img_w, header_h], fill=(32, 42, 58))
        hdr = f"SCH: {board_title} / {sh['title']} | Comps={len(sheet_refs)} | Ports={port_count} | Wires={len(sh['lines'])} | NetLabels={len(sh['net_labels'])}"
        draw.text((16, 11), hdr, fill=(245, 248, 252), font=font_hd)

        out_png = out_dir / f"sch_{sidx:02d}.png"
        out_png.parent.mkdir(parents=True, exist_ok=True)
        img.save(str(out_png), optimize=True)
        rendered.append({"sheet_title": sh["title"], "sch_png": out_png, "refs": sheet_refs, "n_wires": len(sh["lines"])})

    return rendered


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def infer_domain_hint(bid: str, comps: List[Dict[str, Any]]) -> str:
    blob = (bid + " " + " ".join(f"{c.get('value','')} {c.get('mpn','')}" for c in comps[:40])).lower()
    checks = [
        ("motor", ("foc", "esc", "bldc", "drv8", "fd6288", "eg2133", "motor", "gimbal", "inverter", "stepper")),
        ("rf_sdr", ("lora", "rf", "fm", "transmitter", "nrf24", "sx126", "gps", "gnss", "antenna", "beamform")),
        ("audio", ("audio", "amp", "tpa31", "pcm51", "codec", "dac", "speaker", "synth")),
        ("bms_charger", ("bms", "charger", "lipo", "battery", "bq2", "tp4056", "mppt", "solar", "pdb")),
        ("can_rs485", ("can", "rs485", "tja10", "max485", "usbpd", "pd")),
        ("power_dcdc", ("buck", "boost", "dcdc", "tps54", "mp1584", "lm2596", "power")),
    ]
    for dom, kws in checks:
        if any(k in blob for k in kws):
            return dom
    return "mixed_signal_embedded"


def is_autorouter_pcb(pcb: Dict[str, Any]) -> Tuple[bool, str]:
    """Gate-5 staircase autorouter detector (tracks/pad > 5.5 & seg/net > 28 & med_seg < 0.55mm)."""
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


def _epro_zip_to_v3_lines(zf: Path) -> List[str]:
    """Adapt EasyEDA Pro v2.0 `.epro` ZIP (project.json + SYMBOL/*.esym + SHEET/*/*.esch) into v3 stream lines."""
    if not zf.is_file() or not zipfile.is_zipfile(zf):
        return []
    out: List[str] = []

    def _emit(t: str, payload: Dict[str, Any], oid: str = "") -> None:
        hdr = {"type": t}
        if oid:
            hdr["id"] = oid
        out.append(json.dumps(hdr, ensure_ascii=False) + "||" + json.dumps(payload, ensure_ascii=False) + "|")

    try:
        with zipfile.ZipFile(zf) as z:
            names = z.namelist()
            # 1. Devices from project.json
            if "project.json" in names:
                try:
                    pj = json.loads(z.read("project.json").decode("utf-8", errors="replace"))
                    devs = pj.get("devices") or {}
                    if isinstance(devs, dict):
                        for duuid, dinfo in devs.items():
                            if not isinstance(dinfo, dict):
                                continue
                            _emit("DOCHEAD", {"docType": "DEVICE", "uuid": str(duuid)})
                            _emit("META", {"title": str(dinfo.get("title") or ""), "attributes": dinfo.get("attributes") or {}})
                except Exception:
                    pass

            # 2. Symbols from SYMBOL/*.esym
            for nm in names:
                if not nm.lower().endswith(".esym"):
                    continue
                suuid = Path(nm).stem
                _emit("DOCHEAD", {"docType": "SYMBOL", "uuid": suuid})
                cur_part = "_default"
                for line in z.read(nm).decode("utf-8", errors="replace").splitlines():
                    if not line.startswith("["):
                        continue
                    try:
                        arr = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(arr, list) or not arr:
                        continue
                    tag = arr[0]
                    if tag == "PART" and len(arr) >= 3:
                        cur_part = str(arr[1] or "_default")
                        meta = arr[2] if isinstance(arr[2], dict) else {}
                        _emit("PART", {"partId": cur_part, "BBOX": meta.get("BBOX")}, oid=cur_part)
                    elif tag == "RECT" and len(arr) >= 6:
                        _emit("RECT", {"partId": cur_part, "dotX1": arr[2], "dotY1": arr[3], "dotX2": arr[4], "dotY2": arr[5]}, oid=str(arr[1]))
                    elif tag == "POLY" and len(arr) >= 4 and isinstance(arr[2], list):
                        raw_p = arr[2]
                        pts = [{"x": raw_p[i], "y": raw_p[i + 1]} for i in range(0, len(raw_p) - 1, 2) if isinstance(raw_p[i], (int, float)) and isinstance(raw_p[i + 1], (int, float))]
                        if len(pts) >= 2:
                            _emit("POLY", {"partId": cur_part, "points": pts, "closed": bool(arr[3])}, oid=str(arr[1]))
                    elif tag == "CIRCLE" and len(arr) >= 5:
                        _emit("CIRCLE", {"partId": cur_part, "centerX": arr[2], "centerY": arr[3], "radius": arr[4]}, oid=str(arr[1]))
                    elif tag == "PIN" and len(arr) >= 8:
                        _emit("PIN", {"partId": cur_part, "x": arr[4], "y": arr[5], "length": arr[6], "rotation": arr[7]}, oid=str(arr[1]))
                    elif tag == "ATTR" and len(arr) >= 9:
                        k = str(arr[3] or "")
                        if k == "NAME":
                            k = "Pin Name"
                        elif k == "NUMBER":
                            k = "Pin Number"
                        _emit("ATTR", {
                            "partId": cur_part, "parentId": str(arr[2] or ""), "key": k, "value": arr[4],
                            "valueVisible": bool(arr[6]), "x": arr[7], "y": arr[8],
                        }, oid=str(arr[1]))
                    elif tag == "TEXT" and len(arr) >= 6:
                        _emit("TEXT", {"partId": cur_part, "x": arr[2], "y": arr[3], "value": arr[5]}, oid=str(arr[1]))

            # 3. Schematic sheets from SHEET/*/*.esch
            esch_names = sorted(n for n in names if n.lower().endswith(".esch"))
            for idx, nm in enumerate(esch_names, 1):
                _emit("DOCHEAD", {"docType": "SCH_PAGE", "uuid": f"sheet_{idx}"})
                _emit("META", {"title": Path(nm).parent.name[:12] + "_" + Path(nm).stem})
                for line in z.read(nm).decode("utf-8", errors="replace").splitlines():
                    if not line.startswith("["):
                        continue
                    try:
                        arr = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(arr, list) or not arr:
                        continue
                    tag = arr[0]
                    if tag == "COMPONENT" and len(arr) >= 7:
                        _emit("COMPONENT", {
                            "partId": str(arr[2] or ""), "x": arr[3], "y": arr[4],
                            "rotation": arr[5], "isMirror": bool(arr[6]),
                        }, oid=str(arr[1]))
                    elif tag == "ATTR" and len(arr) >= 9:
                        _emit("ATTR", {
                            "parentId": str(arr[2] or ""), "key": str(arr[3] or ""), "value": arr[4],
                            "valueVisible": bool(arr[6]), "x": arr[7], "y": arr[8],
                        }, oid=str(arr[1]))
                    elif tag == "WIRE" and len(arr) >= 3 and isinstance(arr[2], list):
                        for seg in arr[2]:
                            if isinstance(seg, list) and len(seg) >= 4:
                                for i in range(0, len(seg) - 3, 2):
                                    if all(isinstance(seg[i + k], (int, float)) for k in range(4)):
                                        _emit("LINE", {"startX": seg[i], "startY": seg[i + 1], "endX": seg[i + 2], "endY": seg[i + 3]})
                    elif tag == "TEXT" and len(arr) >= 6:
                        _emit("TEXT", {"x": arr[2], "y": arr[3], "value": arr[5]}, oid=str(arr[1]))
                    elif tag == "JUNCTION" and len(arr) >= 4:
                        _emit("JUNCTION", {"x": arr[2], "y": arr[3]}, oid=str(arr[1]))
    except Exception:
        return []
    return out


def load_covered_jlc_boards(exclude_shards: set[str]) -> Tuple[set[str], collections.Counter]:
    """Scan existing jlc_scale_* shard facts so incremental shards never duplicate boards."""
    covered_bids: set[str] = set()
    covered_repos: collections.Counter = collections.Counter()
    if not SHARDS.is_dir():
        return covered_bids, covered_repos
    for sdir in sorted(SHARDS.glob("jlc_scale_*")):
        if not sdir.is_dir() or sdir.name in exclude_shards:
            continue
        for yf in (sdir / "facts").glob("*.yaml"):
            try:
                obj = yaml.safe_load(yf.read_text(encoding="utf-8")) or {}
            except Exception:
                continue
            bid = str(obj.get("board_id") or "").strip()
            repo = str(obj.get("source_repo") or "").strip()
            if bid:
                covered_bids.add(bid)
            if repo:
                covered_repos[repo] += 1
    return covered_bids, covered_repos


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-index", type=int, default=1)
    ap.add_argument("--max-shards", type=int, default=1)
    ap.add_argument("--items-per-shard", type=int, default=18)
    ap.add_argument("--max-per-repo", type=int, default=1)
    args = ap.parse_args()

    t0 = time.time()
    target_shard_names = {f"jlc_scale_{args.start_index + i:02d}" for i in range(args.max_shards)}
    covered_bids, covered_repos = load_covered_jlc_boards(target_shard_names)
    print(f"[jlc-rag] excluding {len(covered_bids)} already-covered JLC boards across {len(covered_repos)} repos", flush=True)

    qman = json.loads((SCAN_DIR / "jlc_v1_quality_manifest.json").read_text(encoding="utf-8"))["boards"]
    res_map = {}
    for l in (SCAN_DIR / "clone_v2_results.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
        if l.strip():
            r = json.loads(l)
            res_map[r["board_id"]] = r

    # Filter to GOLD/SILVER real-world projects (exclude EDA-agent fixture/skill repos and competitor repo names)
    cands = []
    for bid, q in qman.items():
        if bid in covered_bids:
            continue
        if not q.get("accepted"):
            continue
        if q.get("format") not in ("epro2", "eprj3", "epro"):
            continue
        repo = str(q.get("repo") or "")
        if COMPETITOR_RE.search(bid) or COMPETITOR_RE.search(repo):
            continue
        if AGENT_FIXTURE_REPO_RE.search(repo):
            continue
        m = q["metrics"]
        if m["n_comp"] < 20 or m["n_trk"] < 80:
            continue
        # Score for RAG diversity: multilayer + component richness + routed ratio + LCSC parts
        sc = (
            float(q["geom_quality_score"])
            + (25.0 if m["layers"] >= 4 else 0.0)
            + min(20.0, m["n_comp"] * 0.12)
            + min(15.0, int(q.get("lcsc_part_count") or 0) * 1.5)
        )
        cands.append((sc, bid, q))
    cands.sort(key=lambda x: -x[0])
    print(f"[jlc-rag] eligible uncovered real-world GOLD JLC Pro boards: {len(cands)}", flush=True)

    target_total = args.max_shards * args.items_per_shard
    repo_cnt = collections.Counter(covered_repos)
    items = []
    chosen_boards = []
    skipped_autorouter = 0

    for sc, bid, q in cands:
        if len(items) >= target_total:
            break
        repo = q["repo"]
        if repo_cnt[repo] >= args.max_per_repo:
            continue
        pf = JLC_EXPORTS / bid / "jlc_pcb_geometry.json"
        rec = res_map.get(q["source_board_id"])
        if not pf.is_file() or not rec:
            continue
        pcb = json.loads(pf.read_text(encoding="utf-8"))
        is_ar, ar_reason = is_autorouter_pcb(pcb)
        if is_ar:
            skipped_autorouter += 1
            print(f"  [GATE5-SKIP autorouter] {bid} ({ar_reason})", flush=True)
            continue

        # Load raw v3 stream lines for schematic rendering
        repo_root = Path(rec["local_repo"])
        lines: List[str] = []
        if rec["format"] == "epro2":
            zf = repo_root / rec["file"].replace("/", os.sep)
            if zf.is_file() and zipfile.is_zipfile(zf):
                with zipfile.ZipFile(zf) as z:
                    eprus = [n for n in z.namelist() if n.lower().endswith(".epru")]
                    if eprus:
                        lines = z.read(eprus[0]).decode("utf-8", errors="replace").splitlines()
        elif rec["format"] == "eprj3":
            for rel in rec.get("sch_files") or []:
                sp = repo_root / rel.replace("/", os.sep)
                if sp.is_file():
                    lines.extend(sp.read_text(encoding="utf-8", errors="replace").splitlines())
        elif rec["format"] == "epro":
            zf = repo_root / rec["file"].replace("/", os.sep)
            lines = _epro_zip_to_v3_lines(zf)
        if not lines:
            continue

        b_render = RENDERED_DIR / bid
        sch_rendered = parse_and_render_v3_schematics(lines, b_render, bid, max_sheets=1)
        if not sch_rendered:
            continue
        pcb_png = b_render / "pcb_overview.png"
        if not render_jlc_pcb_png(pcb, pcb_png, bid):
            continue

        # Build Wave-2 rich fact YAML
        pads_by_ref = collections.defaultdict(list)
        net_cnt = collections.Counter()
        for pd in pcb["pads"]:
            pads_by_ref[pd["ref"]].append(pd)
            if pd.get("net") and not str(pd["net"]).startswith("$"):
                net_cnt[pd["net"]] += 1

        comps_rich = []
        for c in pcb["components"]:
            ref = c["ref"]
            ps = pads_by_ref.get(ref, [])
            cnets = sorted({p["net"] for p in ps if p.get("net") and not str(p["net"]).startswith("$")})
            comps_rich.append({
                "ref": ref,
                "value": c.get("value", ""),
                "mpn": c.get("mpn", ""),
                "lcsc_part": c.get("lcsc_part", ""),
                "footprint": c.get("footprint", ""),
                "pin_count": len(ps),
                "nets": cnets[:12],
            })
        ics = sorted([c for c in comps_rich if PURE_IC_RE.match(c["ref"]) and c["pin_count"] >= 4], key=lambda x: (-x["pin_count"], x["ref"]))
        dom = infer_domain_hint(bid, comps_rich)

        sh0 = sch_rendered[0]
        h4 = hashlib.md5(f"{bid}:{sh0['sheet_title']}".encode("utf-8")).hexdigest()[:4]
        iid = f"jlc_{re.sub(r'[^A-Za-z0-9_]+','_',bid)[:36]}_{h4}__s01"

        fact_obj = {
            "id": iid,
            "board_id": bid,
            "source_cad": "jlc_pro_native_v1",
            "source_repo": repo,
            "source_license": q.get("license", ""),
            "domain_hint": dom,
            "sheet_file": sh0["sheet_title"],
            "has_pcb_overview": True,
            "pcb_v2_stats": {
                "copper_layer_count": q["metrics"]["layers"],
                "components": q["metrics"]["n_comp"],
                "pads": q["metrics"]["n_pad"],
                "tracks": q["metrics"]["n_trk"],
                "vias": q["metrics"]["n_via"],
                "routed_net_ratio": q["metrics"]["routed_net_ratio"],
                "geom_quality_score": q["geom_quality_score"],
            },
            "stats": {
                "active_components": len(comps_rich),
                "ic_and_active_count": len(ics),
                "named_net_count": len(net_cnt),
                "sch_wires": sh0["n_wires"],
            },
            "key_ics": ics[:12],
            "sample_components": comps_rich[:45],
            "top_named_nets": [n for n, _ in net_cnt.most_common(35)],
        }
        items.append({
            "id": iid, "board_id": bid, "repo": repo, "license": q.get("license", ""),
            "domain": dom, "sch_png": sh0["sch_png"], "pcb_png": pcb_png, "fact_obj": fact_obj,
        })
        repo_cnt[repo] += 1
        chosen_boards.append({"board_id": bid, "repo": repo, "layers": q["metrics"]["layers"], "comps": q["metrics"]["n_comp"], "score": round(sc, 1)})
        print(f"  [PICK {len(items):2d}/{target_total}] {bid:48s} | {q['metrics']['layers']}L C={q['metrics']['n_comp']:3d} T={q['metrics']['n_trk']:4d} | {repo}", flush=True)

    if not items:
        print("NO_ITEMS_RENDERED", flush=True)
        return 1

    # Write shards & register cleanly into shards_index.json
    new_shards = []
    for offset, start in enumerate(range(0, len(items), args.items_per_shard)):
        chunk = items[start : start + args.items_per_shard]
        sname = f"jlc_scale_{args.start_index + offset:02d}"
        sdir = SHARDS / sname
        if sdir.exists():
            shutil.rmtree(sdir)
        for sub in ("sch_images", "pcb_images", "facts"):
            (sdir / sub).mkdir(parents=True, exist_ok=True)
        m_items = []
        for it in chunk:
            iid = it["id"]
            sch_rel = f"sch_images/{iid}_sch.png"
            pcb_rel = f"pcb_images/{iid}.png"
            fact_rel = f"facts/{iid}.yaml"
            link_or_copy(it["sch_png"], sdir / sch_rel)
            link_or_copy(it["pcb_png"], sdir / pcb_rel)
            (sdir / fact_rel).write_text(yaml.safe_dump(it["fact_obj"], allow_unicode=True, sort_keys=False), encoding="utf-8")
            m_items.append({
                "id": iid, "family": it["domain"], "source_repo": it["repo"], "source_license": it["license"],
                "pcb_image": pcb_rel, "sch_image": sch_rel, "fact": fact_rel,
            })
        (sdir / "manifest.json").write_text(
            json.dumps({"shard": sname, "count": len(m_items), "source": "jlc_pro_native_v1", "items": m_items}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        pfile = PROMPTS / f"{sname}.md"
        pfile.write_text(
            PROMPT_TMPL.format(root=str(RAG_ROOT), ad_scale=str(AD_SCALE), shard=sname, count=len(m_items), l2_list=L2_LIST_STR),
            encoding="utf-8",
        )
        new_shards.append((sname, len(m_items)))
        print(f"CREATED_SHARD {sname}: {len(m_items)} items -> {pfile}", flush=True)

    idx_path = RAG_ROOT / "shards_index.json"
    old_idx = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.is_file() else {}
    new_names = {n for n, _ in new_shards}
    prev = [tuple(x) for x in old_idx.get("shards", []) if x[0] not in new_names]
    merged = prev + new_shards
    old_idx["shards"] = merged
    old_idx["total_items"] = sum(c for _, c in merged)
    idx_path.write_text(json.dumps(old_idx, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE in {time.time()-t0:.1f}s | SHARDS_READY={new_shards}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
