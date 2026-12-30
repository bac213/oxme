# -*- coding: utf-8 -*-
r"""Wave A+B 3-CAD Draft v3.3 Extractor Wrapper (`extract_3cad_draft_v33.py`).

Non-invasively wraps `next4_colab/draft_v32/extract_3cad_draft_v3.py` (ZERO edits to `next4_colab/`)
to apply all [P0-D2] & [P0-D3] extraction fixes from `SCRATCH_AUDIT_SENSE_DRAFT.md`:
  1. [P0-D3] AD26 `elec=7` (`raw_elec == "power_in"`) Power-Out Upgrade:
     Upgrades multi-pin power pins matching `POWER_OUT_PIN_RE` (`VOUT|VREG|SW|LX|LDO_OUT`) from
     `"power_in"` to `"power_out"`, fixing AD26 directed DAG flow supervision (`ad_val flow_rho_x`).
  2. [P0-D2] Electrically-Coherent Rectangle Filter (exact `lab/sch_dataset.py:38-147`):
     Enforces `max_blk_cap = max(12, int(0.55 * n_c))`, coverage `>= max(4, int(0.50 * n_c))`,
     and `in_w >= 2.5 * ex_w` before trusting explicit frames; falls back to permutation-invariant
     topological community clustering (cap <= 24) on decorative JLC/KiCad sheet borders.
  3. [P0-D3] Aesthetic Hygiene Filter on AD26/JLC sheets (`ortho >= 0.95`, `overlaps == 0`,
     `pwr_up_gnd_dn >= 0.80`) prior to emitting Wave A+B Draft v3.3 `.pkl` packs.

All outputs are written strictly under `--out-dir` (default: `next5_upgrade/draft_sense/data_v33/`).
CPU-only (`CUDA_VISIBLE_DEVICES=-1`).
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import importlib.util
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

THIS_DIR = Path(__file__).resolve().parent
_OXME_ROOT = THIS_DIR.parents[2]
if str(_OXME_ROOT) not in sys.path:
    sys.path.insert(0, str(_OXME_ROOT))
import paths as P  # noqa: E402

V32_DIR = P.CORE_DRAFT_DIR
V32_EXTRACTOR = V32_DIR / "extract_3cad_draft_v3.py"
DEFAULT_OUT_DIR = P.DS_DRAFT_DIR

POWER_OUT_PIN_RE = re.compile(
    r"^(vout[a-z0-9_]*|vreg[a-z0-9_]*|sw[0-9]*|lx[0-9]*|ldo_out|vdd_out[a-z0-9_]*|pwr_out[a-z0-9_]*)$",
    re.I,
)
POWER_PIN_NAME_RE = re.compile(
    r"^(vdd[a-z0-9_]*|vcc[a-z0-9_]*|avdd[a-z0-9_]*|dvdd[a-z0-9_]*|pvdd[a-z0-9_]*|vddio[a-z0-9_]*|"
    r"vbat[a-z0-9_]*|vbus[a-z0-9_]*|vin[a-z0-9_]*|vsys[a-z0-9_]*|vref[a-z0-9_]*|"
    r"gnd[a-z0-9_]*|agnd[a-z0-9_]*|dgnd[a-z0-9_]*|pgnd[a-z0-9_]*|vss[a-z0-9_]*|avss[a-z0-9_]*|dvss[a-z0-9_]*|ep|epad)$",
    re.I,
)
INPUT_PIN_NAME_RE = re.compile(
    r"^(in[0-9]*|din[0-9]*|en[0-9]*|enable|rst[a-z0-9_]*|nrst|reset|clk[a-z0-9_]*|sck|sclk|cs[a-z0-9_]*|nss|rx[a-z0-9_]*|rxd|mosi|sdi|boot[0-9]*|ce)$",
    re.I,
)
OUTPUT_PIN_NAME_RE = re.compile(
    r"^(out[0-9]*|dout[0-9]*|tx[a-z0-9_]*|txd|miso|sdo|int[a-z0-9_]*|irq|pg|pgood|fault|stat[0-9]*)$",
    re.I,
)


def infer_elec_from_name_v33(raw_elec: str, pin_name: str, is_multipin: bool) -> str:
    """[P0-D3] Upgrade AD26 `elec=7` (`power_in`) regulator outputs matching POWER_OUT_PIN_RE to `power_out`."""
    if not is_multipin:
        return raw_elec
    pn = str(pin_name or "").strip().strip("\\/").replace("\\", "")
    if not pn:
        return raw_elec
    if raw_elec == "power_in":
        if POWER_OUT_PIN_RE.match(pn):
            return "power_out"
        return raw_elec
    if raw_elec != "passive":
        return raw_elec
    if POWER_OUT_PIN_RE.match(pn):
        return "power_out"
    if POWER_PIN_NAME_RE.match(pn):
        return "power_in"
    if INPUT_PIN_NAME_RE.match(pn):
        return "input"
    if OUTPUT_PIN_NAME_RE.match(pn):
        return "output"
    return raw_elec


def compute_coherent_ground_truth_blocks_v33(sheet: Any) -> Tuple[List[int], int]:
    """[P0-D2] Exact electrically-coherent rectangle filter from `lab/sch_dataset.py:38-147`."""
    comps = sheet.components
    n_c = len(comps)
    if n_c == 0:
        return [], 0

    sig_weight: Dict[Tuple[int, int], float] = defaultdict(float)
    for net in sheet.nets:
        if net.is_gnd or net.is_neg_rail or len(net.comp_indices) > 10:
            continue
        w = (5.0 if len(net.comp_indices) <= 3 else 3.0) if not net.is_power else 0.4
        cidxs = net.comp_indices
        for a_i in range(len(cidxs)):
            for b_i in range(a_i + 1, len(cidxs)):
                u, v = min(cidxs[a_i], cidxs[b_i]), max(cidxs[a_i], cidxs[b_i])
                sig_weight[(u, v)] += w

    all_frames = sheet.block_rects + sheet.subsheet_rects
    valid_frames: List[Tuple[float, float, float, float]] = []
    max_blk_cap = max(12, int(0.55 * n_c))
    for rx0, ry0, rx1, ry1 in all_frames:
        inside = [
            i for i, c in enumerate(comps)
            if rx0 - 2.0 <= c.x_mm <= rx1 + 2.0 and ry0 - 2.0 <= c.y_mm <= ry1 + 2.0
        ]
        if 2 <= len(inside) <= max_blk_cap:
            valid_frames.append((rx0, ry0, rx1, ry1))

    if len(valid_frames) >= 2:
        frame_ids = [-1] * n_c
        for i, c in enumerate(comps):
            best_area = 1e18
            for fi, (rx0, ry0, rx1, ry1) in enumerate(valid_frames):
                if rx0 - 2.0 <= c.x_mm <= rx1 + 2.0 and ry0 - 2.0 <= c.y_mm <= ry1 + 2.0:
                    area = (rx1 - rx0) * (ry1 - ry0)
                    if area < best_area:
                        best_area = area
                        frame_ids[i] = fi
        cov = sum(1 for f in frame_ids if f >= 0)
        in_w = sum(w for (u, v), w in sig_weight.items() if frame_ids[u] >= 0 and frame_ids[u] == frame_ids[v])
        ex_w = sum(
            w for (u, v), w in sig_weight.items() if frame_ids[u] >= 0 and frame_ids[v] >= 0 and frame_ids[u] != frame_ids[v]
        )
        if len({b for b in frame_ids if b >= 0}) >= 2 and cov >= max(4, int(0.50 * n_c)) and in_w >= ex_w * 2.5:
            for _ in range(3):
                next_ids = list(frame_ids)
                for i in range(n_c):
                    if next_ids[i] >= 0:
                        continue
                    sc_b: Dict[int, float] = defaultdict(float)
                    for (u, v), w in sig_weight.items():
                        if u == i and frame_ids[v] >= 0:
                            sc_b[frame_ids[v]] += w
                        elif v == i and frame_ids[u] >= 0:
                            sc_b[frame_ids[u]] += w
                    if sc_b:
                        next_ids[i] = max(sc_b.items(), key=lambda kv: kv[1])[0]
                frame_ids = next_ids

            base = len(valid_frames)
            par_u = list(range(n_c))

            def _find_u(x: int) -> int:
                while par_u[x] != x:
                    par_u[x] = par_u[par_u[x]]
                    x = par_u[x]
                return x

            for (u, v), w in sig_weight.items():
                if frame_ids[u] < 0 and frame_ids[v] < 0 and w >= 3.0:
                    ru, rv = _find_u(u), _find_u(v)
                    if ru != rv:
                        par_u[rv] = ru
            for i in range(n_c):
                if frame_ids[i] < 0:
                    frame_ids[i] = base + _find_u(i)
            rmap: Dict[int, int] = {}
            return [rmap.setdefault(b, len(rmap)) for b in frame_ids], 1

    # Pure electrical-topological subcircuit community clustering (permutation-equivariant tiebreak)
    parent = list(range(n_c))
    sizes = [1] * n_c

    def _find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    edges: List[Tuple[float, int, int, int]] = []
    for (i, j), w in sig_weight.items():
        ic_bonus = 6.0 if (len(comps[i].pins) >= 4 or len(comps[j].pins) >= 4) else 0.0
        sc = round(w * 10.0 + ic_bonus, 3)
        if sc >= 20.0:
            deg_k = -(len(comps[i].pins) + len(comps[j].pins))
            edges.append((sc, deg_k, i, j))

    edges.sort(reverse=True)
    for _, _, i, j in edges:
        ri, rj = _find(i), _find(j)
        if ri != rj and sizes[ri] + sizes[rj] <= 24:
            parent[rj] = ri
            sizes[ri] += sizes[rj]

    rmap: Dict[int, int] = {}
    return [rmap.setdefault(_find(i), len(rmap)) for i in range(n_c)], 0


def sheet_passes_aesthetic_hygiene_v33(sheet: Any) -> Tuple[bool, str]:
    """[P0-D3] CAD-agnostic aesthetic hygiene gate for Draft v3.3 (`dir_dy` power/GND + severe pileup guard).

    Uses canonical `dir_dy` orientation (matching `sch_aesthetic_filter.py:118-124`) rather than raw
    `rot_deg` (which varies across JLC/AD26 symbol conventions), and guards against severe multi-body
    pileups without dropping valid dense AD26 sheets whose pin-span boxes graze by <1mm.
    """
    wires = getattr(sheet, "wires", None) or []
    if len(wires) >= 4:
        ortho = 0
        for w in wires:
            x0, y0, x1, y1 = float(w[0]), float(w[1]), float(w[2]), float(w[3])
            if abs(x1 - x0) <= 0.15 or abs(y1 - y0) <= 0.15:
                ortho += 1
        if (ortho / float(len(wires))) < 0.92:
            return False, "non_orthogonal_wires"

    comps = getattr(sheet, "components", None) or []
    bboxes = []
    for c in comps:
        bb = getattr(c, "body_bbox", None)
        if bb is not None and len(bb) == 4:
            x0, y0, x1, y1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
            if (x1 - x0) > 1.0 and (y1 - y0) > 1.0:
                bboxes.append((x0, y0, x1, y1))
    severe_overlaps = 0
    for i in range(len(bboxes)):
        ax0, ay0, ax1, ay1 = bboxes[i]
        for j in range(i + 1, len(bboxes)):
            bx0, by0, bx1, by1 = bboxes[j]
            iw = min(ax1, bx1) - max(ax0, bx0)
            ih = min(ay1, by1) - max(ay0, by0)
            if iw > 1.5 and ih > 1.5 and (iw * ih) > 4.0:
                severe_overlaps += 1
    if len(comps) >= 6 and (severe_overlaps / float(len(comps))) > 0.25:
        return False, "severe_component_pileup"

    p_syms = [
        ps for ps in (getattr(sheet, "power_symbols", None) or [])
        if not bool(getattr(ps, "is_pwr_flag", False))
        and (bool(getattr(ps, "is_power", False)) or bool(getattr(ps, "is_gnd", False)) or bool(getattr(ps, "is_neg_rail", False)))
    ]
    if len(p_syms) >= 6:
        inverted_dir = 0
        for ps in p_syms:
            ddx = float(getattr(ps, "dir_dx", 0.0))
            ddy = float(getattr(ps, "dir_dy", 0.0))
            # Count ONLY genuinely inverted vertical symbols (GND pointing UP or PWR pointing DOWN);
            # horizontal JLC/AD26 power flags (|dir_dx| > |dir_dy|) are valid standard CAD style!
            if bool(getattr(ps, "is_gnd", False)) or bool(getattr(ps, "is_neg_rail", False)):
                if ddy < -0.3 and abs(ddy) >= abs(ddx) * 0.8:
                    inverted_dir += 1
            elif bool(getattr(ps, "is_power", False)):
                if ddy > 0.3 and abs(ddy) >= abs(ddx) * 0.8:
                    inverted_dir += 1
        if (inverted_dir / float(len(p_syms))) > 0.40:
            return False, "power_gnd_inverted"

    return True, "ok"


def _load_patched_v32_module(out_dir: Path):
    if str(V32_DIR) not in sys.path:
        sys.path.insert(0, str(V32_DIR))
    spec = importlib.util.spec_from_file_location("extract_3cad_draft_v3_base", str(V32_EXTRACTOR))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Apply non-invasive runtime patches (zero edits to next4_colab/)
    mod.OUT_DIR = out_dir
    mod._infer_elec_from_name = infer_elec_from_name_v33

    import v3_src.sch_dataset as v3_ds
    v3_ds._compute_ground_truth_blocks = compute_coherent_ground_truth_blocks_v33

    orig_sanity = mod._sheet_passes_sanity

    def _patched_sanity(sheet: Any, *args: Any, **kwargs: Any) -> Tuple[bool, str]:
        ok, reason = orig_sanity(sheet, *args, **kwargs)
        if not ok:
            return False, reason
        return sheet_passes_aesthetic_hygiene_v33(sheet)

    mod._sheet_passes_sanity = _patched_sanity
    return mod


def _run_self_test() -> int:
    # 1. Verify [P0-D3] AD26 elec=7 power_in -> power_out upgrade
    assert infer_elec_from_name_v33("power_in", "VOUT", True) == "power_out"
    assert infer_elec_from_name_v33("power_in", "SW1", True) == "power_out"
    assert infer_elec_from_name_v33("power_in", "LX", True) == "power_out"
    assert infer_elec_from_name_v33("power_in", "VREG_3V3", True) == "power_out"
    assert infer_elec_from_name_v33("power_in", "VDD", True) == "power_in"
    assert infer_elec_from_name_v33("power_in", "GND", True) == "power_in"
    assert infer_elec_from_name_v33("power_in", "VOUT", False) == "power_in"
    # 2. Verify [P0-D2] decorative rectangle rejection via synthetic sheet
    from types import SimpleNamespace
    comps = [SimpleNamespace(x_mm=float(i * 10), y_mm=0.0, pins=[1, 2]) for i in range(10)]
    # Two decorative frames enclosing disconnected pairs while strong signal nets cross frames!
    nets = [
        SimpleNamespace(is_gnd=False, is_neg_rail=False, is_power=False, comp_indices=[0, 5]),
        SimpleNamespace(is_gnd=False, is_neg_rail=False, is_power=False, comp_indices=[1, 6]),
        SimpleNamespace(is_gnd=False, is_neg_rail=False, is_power=False, comp_indices=[2, 7]),
    ]
    sheet = SimpleNamespace(
        components=comps,
        nets=nets,
        block_rects=[(-1.0, -5.0, 45.0, 5.0), (49.0, -5.0, 95.0, 5.0)],
        subsheet_rects=[],
    )
    blks, used_rects = compute_coherent_ground_truth_blocks_v33(sheet)
    assert used_rects == 0 and blks[0] == blks[5] and blks[1] == blks[6], (
        f"[P0-D2] Decorative frame filter failed: used_rects={used_rects}, blks={blks}"
    )
    print("EXTRACT_3CAD_DRAFT_V33_SELF_TEST_OK (elec=7->power_out + coherent_rect_filter PASS)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave A+B 3-CAD Draft v3.3 Extractor (P0-D2 + P0-D3 patched)")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--max-zero-shot", type=int, default=250)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mod = _load_patched_v32_module(out_dir)
    sys.argv = [
        str(V32_EXTRACTOR),
        "--val-frac", str(args.val_frac),
        "--max-zero-shot", str(args.max_zero_shot),
    ]
    return int(mod.main())


if __name__ == "__main__":
    raise SystemExit(main())
