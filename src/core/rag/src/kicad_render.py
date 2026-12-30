"""KiCad 10 native headless PDF -> crisp local-crop PNG renderer for PCB & Schematic multimodal judging."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import pymupdf

KICAD_CLI = Path(r"C:\Program Files\KiCad\10.0\bin\kicad-cli.exe")
PT_PER_MM = 72.0 / 25.4


def strip_pcb_zones(pcb_text: str) -> str:
    """Strip top-level `(zone ...)` solid copper pour blocks from a temporary `.kicad_pcb` copy.

    Keeping traces (`segment`), vias, pads, silkscreen and fab outlines while hiding giant solid
    copper zones makes both top (`F.Cu`) and bottom (`B.Cu`) routing crystal clear for multimodal judges.
    """
    out = []
    i = 0
    n = len(pcb_text)
    while i < n:
        idx = pcb_text.find("(zone", i)
        if idx == -1:
            out.append(pcb_text[i:])
            break
        after = pcb_text[idx + 5 : idx + 6]
        if after not in (" ", "\t", "\r", "\n", "("):
            out.append(pcb_text[i : idx + 5])
            i = idx + 5
            continue
        out.append(pcb_text[i:idx])
        depth = 0
        j = idx
        in_str = False
        while j < n:
            ch = pcb_text[j]
            if ch == '"' and (j == 0 or pcb_text[j - 1] != "\\"):
                in_str = not in_str
            elif not in_str:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
            j += 1
        i = j
    return "".join(out)


def render_pcb_pdf(
    pcb_path: Path,
    pdf_out: Path,
    layers: str = "F.Cu,B.Cu,F.SilkS,F.Fab,Edge.Cuts",
    bg_color: str = "#12151a",
    hide_zones: bool = True,
    exclude_value: bool = True,
    timeout: int = 45,
) -> Path:
    """Export a single-page 1:1 scale native KiCad 10 vector PDF of a PCB."""
    pdf_out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pcb_render_") as td:
        src_pcb = pcb_path
        if hide_zones:
            raw = pcb_path.read_text(encoding="utf-8", errors="replace")
            cleaned = strip_pcb_zones(raw)
            src_pcb = Path(td) / pcb_path.name
            src_pcb.write_text(cleaned, encoding="utf-8")

        cmd = [
            str(KICAD_CLI),
            "pcb",
            "export",
            "pdf",
            "-o",
            str(pdf_out),
            "--layers",
            layers,
            "--mode-single",
            "--scale",
            "1",
            "--bg-color",
            bg_color,
            "--drill-shape-opt",
            "2",
        ]
        if exclude_value:
            cmd.append("--exclude-value")
        cmd.append(str(src_pcb))

        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if res.returncode != 0 or not pdf_out.exists() or pdf_out.stat().st_size == 0:
            raise RuntimeError(f"kicad-cli pcb pdf failed ({res.returncode}): {res.stderr[:300]}")
    return pdf_out


def crop_pcb_subcircuit_png(
    pdf_path: Path,
    png_out: Path,
    bbox_mm: Tuple[float, float, float, float],
    board_bbox_mm: Optional[Tuple[float, float, float, float]] = None,
    ic_ref: Optional[str] = None,
    ic_center_mm: Optional[Tuple[float, float]] = None,
    margin_mm: float = 2.5,
    target_px: int = 896,
) -> Dict[str, object]:
    """Crop an exact local subcircuit region from a 1:1 KiCad PCB PDF into a crisp PNG."""
    png_out.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(str(pdf_path))
    try:
        page = doc[0]
        pr = page.rect

        dx_pt = 0.0
        dy_pt = 0.0
        align_method = "direct_1to1"

        if ic_ref and ic_center_mm is not None:
            exp_x = ic_center_mm[0] * PT_PER_MM
            exp_y = ic_center_mm[1] * PT_PER_MM
            hits = page.search_for(ic_ref)
            best_hit = None
            best_dist = 1e18
            for r in hits:
                cx = 0.5 * (r.x0 + r.x1)
                cy = 0.5 * (r.y0 + r.y1)
                d = ((cx - exp_x) ** 2 + (cy - exp_y) ** 2) ** 0.5
                if d < best_dist:
                    best_dist = d
                    best_hit = (cx, cy, r)
            if best_hit is not None:
                if best_dist <= 35.0:
                    align_method = "direct_verified_by_ref"
                elif len(hits) == 1 and (exp_x < pr.x0 or exp_x > pr.x1 or exp_y < pr.y0 or exp_y > pr.y1):
                    dx_pt = best_hit[0] - exp_x
                    dy_pt = best_hit[1] - exp_y
                    align_method = "ref_recentered_oob"
                elif len(hits) == 1 and best_dist > 35.0:
                    dx_pt = best_hit[0] - exp_x
                    dy_pt = best_hit[1] - exp_y
                    align_method = "ref_recentered_shift"

        if align_method == "direct_1to1" and board_bbox_mm is not None:
            min_x, min_y, max_x, max_y = bbox_mm
            cx_exp = 0.5 * (min_x + max_x) * PT_PER_MM
            cy_exp = 0.5 * (min_y + max_y) * PT_PER_MM
            if cx_exp < pr.x0 or cx_exp > pr.x1 or cy_exp < pr.y0 or cy_exp > pr.y1:
                drawings = page.get_drawings()
                xs0, ys0, xs1, ys1 = [], [], [], []
                for d in drawings:
                    dr = d.get("rect")
                    if dr is None or dr.is_empty:
                        continue
                    if dr.width >= pr.width * 0.98 and dr.height >= pr.height * 0.98:
                        continue
                    xs0.append(dr.x0)
                    ys0.append(dr.y0)
                    xs1.append(dr.x1)
                    ys1.append(dr.y1)
                if xs0:
                    ink_cx = 0.5 * (min(xs0) + max(xs1))
                    ink_cy = 0.5 * (min(ys0) + max(ys1))
                    brd_cx = 0.5 * (board_bbox_mm[0] + board_bbox_mm[2]) * PT_PER_MM
                    brd_cy = 0.5 * (board_bbox_mm[1] + board_bbox_mm[3]) * PT_PER_MM
                    dx_pt = ink_cx - brd_cx
                    dy_pt = ink_cy - brd_cy
                    align_method = "board_ink_centered"

        min_x, min_y, max_x, max_y = bbox_mm
        x0 = (min_x - margin_mm) * PT_PER_MM + dx_pt
        y0 = (min_y - margin_mm) * PT_PER_MM + dy_pt
        x1 = (max_x + margin_mm) * PT_PER_MM + dx_pt
        y1 = (max_y + margin_mm) * PT_PER_MM + dy_pt

        w = max(x1 - x0, 12.0 * PT_PER_MM)
        h = max(y1 - y0, 12.0 * PT_PER_MM)
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        if w > h * 1.6:
            h = w / 1.6
        elif h > w * 1.6:
            w = h / 1.6
        clip = pymupdf.Rect(cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h) & pr
        if clip.is_empty or clip.width < 10 or clip.height < 10:
            clip = pr
            align_method += "_fallback_fullpage"

        max_side_pt = max(clip.width, clip.height)
        zoom = max(1.0, min(14.0, target_px / max_side_pt))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, alpha=False)
        pix.save(str(png_out))
        return {
            "width": pix.width,
            "height": pix.height,
            "align_method": align_method,
            "clip_pt": [round(clip.x0, 1), round(clip.y0, 1), round(clip.x1, 1), round(clip.y1, 1)],
            "zoom": round(zoom, 2),
        }
    finally:
        doc.close()


def render_schematic_png(
    sch_path: Path,
    png_out: Path,
    target_px: int = 1400,
    timeout: int = 45,
) -> Dict[str, object]:
    """Render a native KiCad 10 schematic sheet via headless PDF -> auto-trimmed crisp PNG."""
    png_out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sch_pdf_") as td:
        pdf_path = Path(td) / "sheet.pdf"
        cmd = [
            str(KICAD_CLI),
            "sch",
            "export",
            "pdf",
            "-o",
            str(pdf_path),
            "--exclude-drawing-sheet",
            "--exclude-pdf-property-popups",
            "--exclude-pdf-hierarchical-links",
            "--exclude-pdf-metadata",
            str(sch_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if res.returncode != 0 or not pdf_path.exists() or pdf_path.stat().st_size == 0:
            raise RuntimeError(f"kicad-cli sch pdf failed ({res.returncode}): {res.stderr[:300]}")

        doc = pymupdf.open(str(pdf_path))
        try:
            page = doc[0]
            pr = page.rect
            xs0, ys0, xs1, ys1 = [], [], [], []
            for d in page.get_drawings():
                r = d.get("rect")
                if r is None or r.is_empty:
                    continue
                if r.width >= pr.width * 0.96 and r.height >= pr.height * 0.96:
                    continue
                xs0.append(r.x0)
                ys0.append(r.y0)
                xs1.append(r.x1)
                ys1.append(r.y1)
            for b in page.get_text("blocks"):
                if len(b) >= 4:
                    xs0.append(float(b[0]))
                    ys0.append(float(b[1]))
                    xs1.append(float(b[2]))
                    ys1.append(float(b[3]))

            if xs0:
                pad = 16.0
                clip = pymupdf.Rect(
                    max(pr.x0, min(xs0) - pad),
                    max(pr.y0, min(ys0) - pad),
                    min(pr.x1, max(xs1) + pad),
                    min(pr.y1, max(ys1) + pad),
                )
            else:
                clip = pr

            max_side_pt = max(clip.width, clip.height, 1.0)
            zoom = max(1.0, min(6.0, target_px / max_side_pt))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, alpha=False)
            pix.save(str(png_out))
            return {
                "width": pix.width,
                "height": pix.height,
                "zoom": round(zoom, 2),
                "page_count": len(doc),
            }
        finally:
            doc.close()
