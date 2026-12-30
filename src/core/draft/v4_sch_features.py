# -*- coding: utf-8 -*-
"""Canonical Train-Serve Bit-Aligned Schematic Feature Library (`Draft v3.5` & `Draft-Judge v4`).

Directly resolves two root-cause engineering bottlenecks audited on 2026-12-25:
  1. **Draft-Judge Train-Serve Skew & CAD Probe Leakage**:
     - Previously, KiCad kept real hand-adjusted `ref_text_bbox`/`val_text_bbox`, AD26/JLC synthesized
       fixed offsets, and EasyEDA Pro serving (`schNeuralAdvisor.ts`) omitted component text bboxes
       entirely (`feats[27] == 0.0` permanently!).
     - Empirical 36-dim CAD Probe audit on `critic_3cad_val.pkl` (473 clean sheets) also identified
       the top 5 CAD-leaking inputs:
         [35] grid_res_1.27 (AUC 0.835: KiCad 0.065 vs AD26 0.275 / JLC 0.283)
         [23] wtb           (AUC 0.820: AD26 0.121 vs KiCad 0.001 — pin-entry false positives)
         [2,3] body_w/h     (AUC 0.760/0.782: AD26 1.65x larger absolute mm symbols)
         [11] inv_2pin_0    (AUC 0.664: JLC 0.183 horizontal flag convention mismatch)
         [27] txt_col       (AUC 0.637: KiCad 0.051 real vs AD26 0.092 / JLC 0.108 synthetic)
     - Fix: Unconditionally synthesize canonical text bboxes across ALL 3 CADs (`force_all_cads=True`)
       using the exact same deterministic formula implemented in TypeScript `schNeuralAdvisor.ts`,
       plus scale-normalized body dimensions, pin-endpoint-aware `wtb`, unified `inv_2pin_pwr`, and
       universal 10-mil (`0.254mm`) grid residual.

  2. **Draft (`SchLayoutGPS v3.5`) Attached Net-Label Width + Power/GND Flag Occupancy**:
     - Previously, component node `ci` had ZERO direct feature for the width of attached signal net
       labels (e.g., `VREF_1V0`, `H_SENSE_ISO_P` wider than a 0402 resistor body!) or attached
       power/GND flag clearance, causing `slot_prior` (`spacing_x`, `spacing_y`) to under-predict
       spacing and crowd components.
     - Additionally, `sch_dataset.py` expanded `c`'s bbox by KiCad-only `ref_text_bbox`/`val_text_bbox`
       (leaving `other` unexpanded and AD26/JLC unexpanded) when computing `slot_target[6..7]`, and
       clipped spacing at 8 grids (`20.32mm`).
     - Fix: Deterministic 8-dim netlist-only `compute_component_label_flag_occupancy()` (100% Train-Serve
       identical before placement!) + symmetric `compute_symmetric_slot_spacing_targets(max_grids=12.0)`.

Isolated under `E:\\oxme\\src\\core\\draft\\v4_sch_features.py` — does NOT mutate legacy `v3_src`
or production ONNX contracts until `Draft v3.5` and `Draft-Judge v4` are trained and verified.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Shared Train-Serve Constants (MUST stay bit-aligned with schNeuralAdvisor.ts)
# ---------------------------------------------------------------------------
SCH_GRID_MM = 2.54
UNIVERSAL_FINE_GRID_MM = 0.254  # 10 mil (shared by KiCad, AD26, and EasyEDA Pro)

CANON_REF_VAL_H_MM = 1.6
CANON_REF_VAL_CHAR_W_MM = 0.92
CANON_REF_VAL_MIN_W_MM = 2.5
CANON_VERT_2PIN_PAD_X_MM = 0.6
CANON_VERT_2PIN_HALF_DY_MM = 0.9
CANON_HORIZ_PAD_Y_MM = 0.5

CANON_SIG_LABEL_H_MM = 1.8
CANON_SIG_LABEL_CHAR_W_MM = 1.15
CANON_SIG_LABEL_BASE_W_MM = 2.5
CANON_SIG_LABEL_MIN_W_MM = 3.5

CANON_PWR_FLAG_OFFSET_MM = 2.4
CANON_PWR_FLAG_H_MM = 1.6
CANON_PWR_FLAG_CHAR_W_MM = 0.90
CANON_PWR_FLAG_MIN_W_MM = 2.5
CANON_PWR_SYMBOL_CLEARANCE_MM = 3.8
CANON_GND_SYMBOL_W_MM = 4.5
CANON_GND_SYMBOL_H_MM = 3.8

V4_OCCUPANCY_FEAT_DIM = 8
V4_SLOT_MAX_GRIDS = 12.0  # 12 * 2.54 = 30.48 mm (prevents clipping wide net-label corridors)

_AUTO_NET_RE = re.compile(
    r"^(?:Net-?\(|unconnected-|N\$\d+|_\d+|NET_?\d+|anon_?\d+|\$N\d+|UNNAMED)",
    re.IGNORECASE,
)


def clean_sch_net_name(name: str) -> str:
    """Strip KiCad hierarchical path prefixes / brackets to get human-visible label text."""
    s = str(name or "").strip()
    if "/" in s:
        s = s.rsplit("/", 1)[-1].strip()
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1].strip()
    return s


def is_explicit_signal_net_name(name: str) -> bool:
    """Return True if `name` is an explicit human-authored net name (not auto-generated)."""
    s = clean_sch_net_name(name)
    if not s or len(s) < 2:
        return False
    return _AUTO_NET_RE.match(s) is None


def estimate_signal_label_width_mm(net_name: str) -> float:
    """Canonical horizontal width (mm) of an explicit signal net label / netport flag."""
    s = clean_sch_net_name(net_name)
    if not s:
        return 0.0
    return round(max(CANON_SIG_LABEL_MIN_W_MM, len(s) * CANON_SIG_LABEL_CHAR_W_MM + CANON_SIG_LABEL_BASE_W_MM), 3)


def estimate_power_flag_width_mm(rail_name: str) -> float:
    """Canonical horizontal width (mm) of a power rail flag text."""
    s = clean_sch_net_name(rail_name) or "PWR"
    return round(max(CANON_PWR_FLAG_MIN_W_MM, len(s) * CANON_PWR_FLAG_CHAR_W_MM), 3)


# ---------------------------------------------------------------------------
# 1. Unified Canonical Text BBoxes (Draft-Judge v4 — ALL 3 CADs + EasyEDA Pro)
# ---------------------------------------------------------------------------
def canonical_component_text_bboxes(
    body_bbox: Tuple[float, float, float, float],
    ref: str,
    value: str,
    pins_xy: Sequence[Tuple[float, float]],
) -> Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float]]:
    """Deterministic Train-Serve bit-aligned `(ref_text_bbox, val_text_bbox)` in canonical Y-down mm."""
    bx0, by0, bx1, by1 = body_bbox
    cx = 0.5 * (bx0 + bx1)
    cy = 0.5 * (by0 + by1)
    is_2pin_vert = (
        len(pins_xy) == 2
        and abs(pins_xy[1][1] - pins_xy[0][1]) > abs(pins_xy[1][0] - pins_xy[0][0])
    )
    h = CANON_REF_VAL_H_MM
    r_txt = str(ref or "U1").strip() or "U1"
    v_txt = str(value or "VAL").strip() or "VAL"
    rw = max(CANON_REF_VAL_MIN_W_MM, len(r_txt) * CANON_REF_VAL_CHAR_W_MM)
    vw = max(CANON_REF_VAL_MIN_W_MM, len(v_txt) * CANON_REF_VAL_CHAR_W_MM)

    if is_2pin_vert:
        x0 = bx1 + CANON_VERT_2PIN_PAD_X_MM
        ryc = cy - CANON_VERT_2PIN_HALF_DY_MM
        vyc = cy + CANON_VERT_2PIN_HALF_DY_MM
        ref_box = (round(x0, 3), round(ryc - 0.5 * h, 3), round(x0 + rw, 3), round(ryc + 0.5 * h, 3))
        val_box = (round(x0, 3), round(vyc - 0.5 * h, 3), round(x0 + vw, 3), round(vyc + 0.5 * h, 3))
    else:
        ryc = by0 - 0.5 * h - CANON_HORIZ_PAD_Y_MM
        vyc = by1 + 0.5 * h + CANON_HORIZ_PAD_Y_MM
        ref_box = (round(cx - 0.5 * rw, 3), round(ryc - 0.5 * h, 3), round(cx + 0.5 * rw, 3), round(ryc + 0.5 * h, 3))
        val_box = (round(cx - 0.5 * vw, 3), round(vyc - 0.5 * h, 3), round(cx + 0.5 * vw, 3), round(vyc + 0.5 * h, 3))
    return ref_box, val_box


def synthesize_canonical_text_bboxes(sheet: Any, force_all_cads: bool = True) -> None:
    """Deterministically populate canonical text bboxes for components, power symbols & net labels.

    CRITICAL (`force_all_cads=True` by default for v4):
      Overwrites KiCad's hand-placed `ref_text_bbox`/`val_text_bbox` AND AD26/JLC's `None`
      boxes with the EXACT same canonical geometry, eliminating:
        (a) KiCad-vs-AD26/JLC CAD fingerprint on `feats[27]` (`txt_col`), and
        (b) Train-Serve skew against EasyEDA Pro (`schNeuralAdvisor.ts`).
    Must run BEFORE `extract_critic_graph()` and BEFORE `apply_defect_mode()`.
    """
    for c in getattr(sheet, "components", []) or []:
        pins_xy = [(float(p.x_mm), float(p.y_mm)) for p in (getattr(c, "pins", []) or [])]
        ref_b, val_b = canonical_component_text_bboxes(c.body_bbox, c.ref, c.value, pins_xy)
        if force_all_cads or c.ref_text_bbox is None:
            c.ref_text_bbox = ref_b
        if force_all_cads or c.val_text_bbox is None:
            c.val_text_bbox = val_b

    for pw in getattr(sheet, "power_symbols", []) or []:
        dx = float(getattr(pw, "dir_dx", 0.0) or 0.0)
        dy = float(getattr(pw, "dir_dy", 0.0) or 0.0)
        px = float(getattr(pw, "x_mm", 0.0) or 0.0)
        py = float(getattr(pw, "y_mm", 0.0) or 0.0)
        if force_all_cads or getattr(pw, "text_bbox", None) is None:
            if abs(dx) > 0.1 or abs(dy) > 0.1:
                tx = px + dx * CANON_PWR_FLAG_OFFSET_MM
                ty = py + dy * CANON_PWR_FLAG_OFFSET_MM
            else:
                tx, ty = px, py - CANON_PWR_FLAG_OFFSET_MM
            w = estimate_power_flag_width_mm(str(getattr(pw, "value", "PWR") or "PWR"))
            hh = 0.5 * CANON_PWR_FLAG_H_MM
            pw.text_bbox = (round(tx - 0.5 * w, 3), round(ty - hh, 3), round(tx + 0.5 * w, 3), round(ty + hh, 3))

    for lb in getattr(sheet, "labels", []) or []:
        if force_all_cads or getattr(lb, "text_bbox", None) is None:
            lx = float(getattr(lb, "x_mm", 0.0) or 0.0)
            ly = float(getattr(lb, "y_mm", 0.0) or 0.0)
            txt = str(getattr(lb, "text", "") or "")
            w = estimate_signal_label_width_mm(txt) if txt.strip() else CANON_SIG_LABEL_MIN_W_MM
            rot = float(getattr(lb, "rot_deg", 0.0) or 0.0) % 360.0
            hh = 0.5 * CANON_SIG_LABEL_H_MM
            if 135.0 <= rot < 225.0:
                lb.text_bbox = (round(lx - w, 3), round(ly - hh, 3), round(lx, 3), round(ly + hh, 3))
            elif 45.0 <= rot < 135.0:
                lb.text_bbox = (round(lx - hh, 3), round(ly - w, 3), round(lx + hh, 3), round(ly, 3))
            elif 225.0 <= rot < 315.0:
                lb.text_bbox = (round(lx - hh, 3), round(ly, 3), round(lx + hh, 3), round(ly + w, 3))
            else:
                lb.text_bbox = (round(lx, 3), round(ly - hh, 3), round(lx + w, 3), round(ly + hh, 3))


# ---------------------------------------------------------------------------
# 2. Draft v3.5 Attached Net-Label Width + Power/GND Flag Occupancy (8 dims)
# ---------------------------------------------------------------------------
def compute_component_label_flag_occupancy(
    comps: Sequence[Any],
    nets: Sequence[Any],
) -> np.ndarray:
    """Compute Train-Serve bit-aligned `[n_c, 8]` occupancy features purely from netlist + symbol geometry.

    ZERO placement coordinates used -> 100% identical between 3-CAD training and EasyEDA Pro serving!

    Columns (`V4_OCCUPANCY_FEAT_DIM = 8`):
      [0] label_w_L        : max explicit signal net-label width on `L` pins (mm / 25.4, clip 0..1.5)
      [1] label_w_R        : max explicit signal net-label width on `R` pins (mm / 25.4, clip 0..1.5)
      [2] label_w_T        : max explicit signal net-label width on `T` pins (mm / 25.4, clip 0..1.5)
      [3] label_w_B        : max explicit signal net-label width on `B` pins (mm / 25.4, clip 0..1.5)
      [4] max_sig_label_w  : max explicit signal net-label width across ALL pins (mm / 25.4, clip 0..1.5)
                             (crucial for 2-pin passives whose final orientation is still being predicted!)
      [5] pwr_flag_occ     : positive power-rail flag horizontal+vertical occupancy proxy (clip 0..1.5)
      [6] gnd_flag_occ     : GND / negative-rail flag footprint occupancy proxy (clip 0..1.0)
      [7] eff_bbox_expand  : `log1p(max(0, (eff_w * eff_h) / max(body_w * body_h, 2.0) - 1.0)) / 3.0`
                             (directly signals when attached labels/flags dwarf a small symbol body!)
    """
    n_c = len(comps)
    out = np.zeros((n_c, V4_OCCUPANCY_FEAT_DIM), dtype=np.float32)
    if n_c == 0:
        return out

    # Map (comp_idx, pin_num_upper) -> net object
    pin_to_net: Dict[Tuple[int, str], Any] = {}
    for net in nets:
        for ci, pnum in getattr(net, "pin_refs", []) or []:
            pin_to_net[(int(ci), str(pnum).upper())] = net

    side_to_idx = {"L": 0, "R": 1, "T": 2, "B": 3}

    for ci, c in enumerate(comps):
        side_sig_w = [0.0, 0.0, 0.0, 0.0]  # L, R, T, B in mm
        max_sig_w = 0.0
        max_pwr_w = 0.0
        pwr_pin_cnt = 0
        gnd_pin_cnt = 0

        pins = getattr(c, "pins", []) or []
        for sp in pins:
            net = pin_to_net.get((ci, str(getattr(sp, "number", "")).upper()))
            if net is None:
                continue
            n_name = str(getattr(net, "name", "") or "")
            is_pwr = bool(getattr(net, "is_power", False))
            is_gnd = bool(getattr(net, "is_gnd", False))
            is_neg = bool(getattr(net, "is_neg_rail", False))
            side = str(getattr(sp, "lib_side", "L") or "L").upper()
            s_idx = side_to_idx.get(side, 0)

            if is_gnd or is_neg:
                gnd_pin_cnt += 1
            elif is_pwr:
                pwr_pin_cnt += 1
                max_pwr_w = max(max_pwr_w, estimate_power_flag_width_mm(n_name))
            elif is_explicit_signal_net_name(n_name):
                lw = estimate_signal_label_width_mm(n_name)
                if lw > side_sig_w[s_idx]:
                    side_sig_w[s_idx] = lw
                if lw > max_sig_w:
                    max_sig_w = lw

        # [0..3]: side-specific explicit signal label width
        for si in range(4):
            out[ci, si] = float(min(1.5, side_sig_w[si] / 25.4))
        # [4]: overall max signal label width (orientation-invariant for 2-pin passives!)
        out[ci, 4] = float(min(1.5, max_sig_w / 25.4))

        # [5]: positive power flag occupancy (text width + vertical flag clearance)
        if pwr_pin_cnt > 0:
            pwr_occ_mm = max(CANON_PWR_FLAG_MIN_W_MM, max_pwr_w) + CANON_PWR_SYMBOL_CLEARANCE_MM
            out[ci, 5] = float(min(1.5, (pwr_occ_mm + min(pwr_pin_cnt - 1, 3) * 2.0) / 25.4))

        # [6]: GND / negative-rail flag footprint occupancy
        if gnd_pin_cnt > 0:
            out[ci, 6] = float(min(1.0, 0.28 + min(gnd_pin_cnt, 4) * 0.18))

        # [7]: Effective footprint expansion ratio vs bare library symbol body
        bw = max(2.54, float(getattr(c, "lib_body_w_mm", 0.0) or 0.0))
        bh = max(2.54, float(getattr(c, "lib_body_h_mm", 0.0) or 0.0))
        if len(pins) <= 2:
            # 2-pin passive: attached label can extend laterally; power/GND flags extend vertically
            eff_w = bw + max_sig_w + (max_pwr_w * 0.5 if pwr_pin_cnt > 0 else 0.0)
            eff_h = bh + (CANON_PWR_SYMBOL_CLEARANCE_MM if pwr_pin_cnt > 0 else 0.0) + (CANON_GND_SYMBOL_H_MM if gnd_pin_cnt > 0 else 0.0) + CANON_REF_VAL_H_MM
        else:
            eff_w = bw + side_sig_w[0] + side_sig_w[1] + (max_pwr_w * 0.4 if pwr_pin_cnt > 0 else 0.0)
            eff_h = bh + side_sig_w[2] * 0.5 + side_sig_w[3] * 0.5 + (CANON_PWR_SYMBOL_CLEARANCE_MM if pwr_pin_cnt > 0 else 0.0) + (CANON_GND_SYMBOL_H_MM if gnd_pin_cnt > 0 else 0.0) + 2.0 * CANON_REF_VAL_H_MM

        area_ratio = (eff_w * eff_h) / max(bw * bh, 2.0)
        out[ci, 7] = float(min(1.5, math.log1p(max(0.0, area_ratio - 1.0)) / 3.0))

    return out


# ---------------------------------------------------------------------------
# 3. Draft v3.5 Symmetric Slot Spacing Targets (Fixes KiCad-only bbox skew)
# ---------------------------------------------------------------------------
def compute_symmetric_slot_spacing_targets(
    comps: Sequence[Any],
    max_grids: float = V4_SLOT_MAX_GRIDS,
    grid_mm: float = SCH_GRID_MM,
    include_canonical_ref_val: bool = False,
) -> np.ndarray:
    """Compute CAD-symmetric `[n_c, 2]` `(spacing_x_norm, spacing_y_norm)` targets in `[0, 1]`.

    Fixes `sch_dataset.py:1009-1028` where KiCad expanded `c` by `ref_text_bbox`/`val_text_bbox`
    while leaving `other` and AD26/JLC unexpanded, and clipped at 8 grids (`20.32mm`).
    """
    n_c = len(comps)
    out = np.zeros((n_c, 2), dtype=np.float32)
    if n_c == 0:
        return out

    boxes: List[Tuple[float, float, float, float]] = []
    for c in comps:
        x0, y0, x1, y1 = c.full_bbox
        if include_canonical_ref_val:
            pins_xy = [(float(p.x_mm), float(p.y_mm)) for p in (getattr(c, "pins", []) or [])]
            rb, vb = canonical_component_text_bboxes(c.body_bbox, c.ref, c.value, pins_xy)
            x0 = min(x0, rb[0], vb[0])
            y0 = min(y0, rb[1], vb[1])
            x1 = max(x1, rb[2], vb[2])
            y1 = max(y1, rb[3], vb[3])
        boxes.append((float(x0), float(y0), float(x1), float(y1)))

    default_gap = max_grids * grid_mm
    for ci in range(n_c):
        ax0, ay0, ax1, ay1 = boxes[ci]
        min_gx, min_gy = default_gap, default_gap
        for cj in range(n_c):
            if cj == ci:
                continue
            bx0, by0, bx1, by1 = boxes[cj]
            gap_x = max(0.0, max(ax0 - bx1, bx0 - ax1))
            gap_y = max(0.0, max(ay0 - by1, by0 - ay1))
            if gap_y < 5.0:
                min_gx = min(min_gx, gap_x)
            if gap_x < 5.0:
                min_gy = min(min_gy, gap_y)
        out[ci, 0] = float(np.clip(min_gx / grid_mm, 0.5, max_grids) / max_grids)
        out[ci, 1] = float(np.clip(min_gy / grid_mm, 0.5, max_grids) / max_grids)
    return out


# ---------------------------------------------------------------------------
# 4. Draft-Judge v4 CAD-Invariant Feature Helpers (Fixes Top-5 Leaking Dims)
# ---------------------------------------------------------------------------
def estimate_sheet_pin_pitch_mm(comps: Sequence[Any], default_mm: float = 2.54) -> float:
    """Estimate median adjacent-pin spacing on a sheet to normalize symbol scale across CADs.

    Fixes `[2, 3]` (`body_w / body_h`, CAD Probe AUC 0.760/0.782) caused by AD26 schematic symbols
    being ~1.65x larger in physical mm than KiCad / EasyEDA Pro.
    """
    pitches: List[float] = []
    for c in comps:
        pins = getattr(c, "pins", []) or []
        if len(pins) < 3:
            continue
        pts = [(float(p.x_mm), float(p.y_mm)) for p in pins]
        for i in range(len(pts)):
            best = 1e9
            xi, yi = pts[i]
            for j in range(len(pts)):
                if i == j:
                    continue
                d = math.hypot(pts[j][0] - xi, pts[j][1] - yi)
                if 0.8 <= d <= 12.0 and d < best:
                    best = d
            if best < 12.0:
                pitches.append(best)
    if len(pitches) >= 4:
        return float(np.clip(float(np.median(pitches)), 1.27, 6.0))
    return default_mm


def universal_grid_residual_v4(x_mm: float, y_mm: float, fine_grid_mm: float = UNIVERSAL_FINE_GRID_MM) -> float:
    """CAD-invariant grid residual mod 10-mil (`0.254mm`)."""
    rx = abs(x_mm - round(x_mm / fine_grid_mm) * fine_grid_mm)
    ry = abs(y_mm - round(y_mm / fine_grid_mm) * fine_grid_mm)
    return float(min(1.0, (rx + ry) / fine_grid_mm))


def sheet_centered_pin_grid_residual_v4(comps: Sequence[Any], grid_mm: float = 1.27) -> np.ndarray:
    """Origin-invariant & CAD-invariant per-component excess grid residual `[n_c]`.

    Estimates the sheet's own dominant pin-grid phase `(ox, oy) mod grid_mm` via circular mean,
    computes each component's median pin residual, and subtracts the sheet median so native
    CAD origin/grid conventions cancel out across KiCad, AD26, JLC, and EasyEDA Pro while
    genuinely off-grid misaligned components still stand out cleanly.
    """
    n_c = len(comps)
    if n_c == 0:
        return np.zeros((0,), dtype=np.float32)
    pts = [(float(p.x_mm), float(p.y_mm)) for c in comps for p in (getattr(c, "pins", []) or [])]
    if not pts:
        pts = [(float(c.x_mm), float(c.y_mm)) for c in comps]
    two_pi = 2.0 * math.pi
    ax = [two_pi * (x % grid_mm) / grid_mm for x, _ in pts]
    ay = [two_pi * (y % grid_mm) / grid_mm for _, y in pts]
    ox = (math.atan2(sum(math.sin(a) for a in ax), sum(math.cos(a) for a in ax)) % two_pi) / two_pi * grid_mm
    oy = (math.atan2(sum(math.sin(a) for a in ay), sum(math.cos(a) for a in ay)) % two_pi) / two_pi * grid_mm

    raw = np.zeros((n_c,), dtype=np.float32)
    for ci, c in enumerate(comps):
        pins = getattr(c, "pins", []) or []
        cpts = [(float(p.x_mm), float(p.y_mm)) for p in pins] if pins else [(float(c.x_mm), float(c.y_mm))]
        errs = []
        for x, y in cpts:
            dx = (x - ox) / grid_mm
            dy = (y - oy) / grid_mm
            errs.append(min(1.0, abs(dx - round(dx)) + abs(dy - round(dy))))
        raw[ci] = float(np.median(errs))
    med = float(np.median(raw))
    return np.clip(raw - med, 0.0, 1.0).astype(np.float32)


def wire_segment_crosses_body_v4(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    body_bbox: Tuple[float, float, float, float],
    comp_pins_xy: Sequence[Tuple[float, float]],
    pin_tol_mm: float = 0.6,
) -> bool:
    """Pin-endpoint-aware wire-through-body check (fixes AD26 `wtb` AUC=0.820 false positives).

    Ignores legitimate wire segments whose endpoint terminates on one of the component's own pins,
    and shrinks the test box proportionally so AD26's slightly padded `body_bbox` does not trigger
    false positives when wires arrive cleanly at pin tips.
    """
    for px, py in comp_pins_xy:
        if (abs(x1 - px) <= pin_tol_mm and abs(y1 - py) <= pin_tol_mm) or (
            abs(x2 - px) <= pin_tol_mm and abs(y2 - py) <= pin_tol_mm
        ):
            return False

    bx0, by0, bx1, by1 = body_bbox
    bw = bx1 - bx0
    bh = by1 - by0
    if bw <= 1.2 or bh <= 1.2:
        return False
    sx = min(1.0, max(0.35, 0.20 * bw))
    sy = min(1.0, max(0.35, 0.20 * bh))
    ix0, iy0, ix1, iy1 = bx0 + sx, by0 + sy, bx1 - sx, by1 - sy
    if ix1 <= ix0 or iy1 <= iy0:
        return False

    # Fast Liang-Barsky / axis-aligned segment-box intersection
    if max(x1, x2) < ix0 or min(x1, x2) > ix1 or max(y1, y2) < iy0 or min(y1, y2) > iy1:
        return False
    t0, t1 = 0.0, 1.0
    dx, dy = x2 - x1, y2 - y1
    for p, q in ((-dx, x1 - ix0), (dx, ix1 - x1), (-dy, y1 - iy0), (dy, iy1 - y1)):
        if abs(p) < 1e-9:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def is_genuinely_inverted_2pin_power_v4(
    pins: Sequence[Any],
    net_lookup: Dict[str, Any],
) -> float:
    """Unified Train-Serve Mode 0 check (matches `schNeuralAdvisor.ts:3669`, fixes JLC `0.183` AUC=0.664 leak).

    Flags ONLY genuinely upside-down 2-pin parts where a positive power rail pin sits >1.0mm BELOW
    (larger Y in canonical Y-down mm) a GND pin. Never penalizes legal horizontal JLC/AD26 flags.
    """
    if len(pins) != 2:
        return 0.0
    p0, p1 = pins[0], pins[1]
    n0 = net_lookup.get(str(getattr(p0, "net_name", "") or ""))
    n1 = net_lookup.get(str(getattr(p1, "net_name", "") or ""))
    if n0 is None or n1 is None:
        return 0.0
    p0_pwr = bool(getattr(n0, "is_power", False)) and not bool(getattr(n0, "is_neg_rail", False))
    p1_pwr = bool(getattr(n1, "is_power", False)) and not bool(getattr(n1, "is_neg_rail", False))
    p0_gnd = bool(getattr(n0, "is_gnd", False))
    p1_gnd = bool(getattr(n1, "is_gnd", False))
    y0 = float(getattr(p0, "y_mm", 0.0))
    y1 = float(getattr(p1, "y_mm", 0.0))
    if (p0_pwr and p1_gnd and y0 > y1 + 1.0) or (p1_pwr and p0_gnd and y1 > y0 + 1.0):
        return 1.0
    return 0.0
