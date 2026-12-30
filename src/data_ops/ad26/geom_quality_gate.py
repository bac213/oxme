# -*- coding: utf-8 -*-
r"""Unified 5-Gate Geometric Quality Auditor for AD26 v2 & JLC Native PCB boards.

Gates:
  1. Routing Completeness : tracks > 0, tracks/pads >= 0.45, multi-pad routed_net_ratio >= 0.70
  2. Placement Integrity  : outside_outline_ratio <= 0.10, same-layer stacked_pairs <= 3 & stacked_ratio <= 0.04
  3. Routing/Layout Health: ortho45_ratio >= 0.55, detour_ratio in [0.35, 6.5], geom_quality_score >= 58
  4. Codex Visual Audit   : reject boards scored pcb_tier=='flawed' or mean pcb_grade < 3.0 in RAG v3
  5. Autorouter Blacklist : reject staircase autorouter signatures (tracks/pad > 5.5 & seg/net > 28 & med_seg < 0.55mm)

Outputs:
  E:\rwkk\tools\pcb-foundation\expansion\ad_scale\ad26_v21_quality_manifest.json
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

EXPORTS = Path(r"E:\rwkk\tools\pcb-rag-judge-lab\altium_flagships\exports")
AD_SCALE = Path(r"E:\rwkk\tools\pcb-foundation\expansion\ad_scale")
RAG_V3 = AD_SCALE / "rag" / "outputs" / "paired_submodule_rag_v3.jsonl"

MECH_REF_RE = re.compile(r"^(H|MH|FID|TP|LOGO|G|MP|NT|SH|M)\d*$", re.I)


def load_codex_board_grades() -> Dict[str, Dict[str, Any]]:
    """Aggregate Codex PCB visual grades per board_id from paired_submodule_rag_v3.jsonl."""
    grades: Dict[str, List[float]] = collections.defaultdict(list)
    tiers: Dict[str, List[str]] = collections.defaultdict(list)
    if not RAG_V3.is_file():
        return {}
    for line in RAG_V3.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        bid = str((r.get("source") or {}).get("board_id") or "").strip()
        if not bid:
            continue
        bid_key = bid.lower()
        if bid_key.startswith("ad_"):
            bid_key = bid_key[3:]
        g = r.get("pcb_grade")
        t = str(r.get("pcb_tier") or "").lower()
        if isinstance(g, (int, float)):
            grades[bid_key].append(float(g))
        if t:
            tiers[bid_key].append(t)
    out = {}
    for k in set(grades) | set(tiers):
        gs = grades.get(k, [])
        ts = tiers.get(k, [])
        mean_g = sum(gs) / len(gs) if gs else None
        out[k] = {
            "codex_pcb_mean": round(mean_g, 2) if mean_g is not None else None,
            "codex_tiers": ts,
            "codex_flawed": ("flawed" in ts) or (mean_g is not None and mean_g < 3.0),
            "codex_good": (mean_g is not None and mean_g >= 3.65),
        }
    return out


def _outline_bbox(outline: Any) -> Optional[Tuple[float, float, float, float]]:
    if not isinstance(outline, list) or len(outline) < 3:
        return None
    xs, ys = [], []
    for pt in outline:
        if isinstance(pt, dict):
            x = pt.get("x", pt.get("x_mm"))
            y = pt.get("y", pt.get("y_mm"))
        elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
            x, y = pt[0], pt[1]
        else:
            continue
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and math.isfinite(x) and math.isfinite(y):
            xs.append(float(x))
            ys.append(float(y))
    if len(xs) < 3:
        return None
    w = max(xs) - min(xs)
    h = max(ys) - min(ys)
    if w < 3.0 or h < 3.0:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _infer_copper_layers(tracks: List[Dict[str, Any]], vias: List[Dict[str, Any]], reported: int) -> int:
    cset = set()
    for t in tracks:
        ly = str(t.get("layer") or "").lower().replace("-", " ").strip()
        if ly:
            cset.add(ly)
    for v in vias:
        for k in ("l1", "l2"):
            ly = str(v.get(k) or "").lower().replace("-", " ").strip()
            if ly:
                cset.add(ly)
    return max(reported, len(cset)) if len(cset) >= 2 else reported


def evaluate_pcb_geometry(
    board_id: str,
    comps: List[Dict[str, Any]],
    pads: List[Dict[str, Any]],
    tracks: List[Dict[str, Any]],
    vias: List[Dict[str, Any]],
    outline: Any,
    reported_layers: int = 2,
    codex_info: Optional[Dict[str, Any]] = None,
    min_comps: int = 8,
    min_routed_net_ratio: float = 0.70,
    min_tracks_per_pad: float = 0.45,
    max_outside_ratio: float = 0.10,
    min_ortho45_ratio: float = 0.55,
) -> Dict[str, Any]:
    """Evaluate a single board against the 4 geometric quality gates.

    Expected normalized fields:
      comps  : [{ref, x_mm, y_mm, layer}]
      pads   : [{ref, x_mm, y_mm, net}]
      tracks : [{x1_mm, y1_mm, x2_mm, y2_mm, net, layer}]
      vias   : [{x_mm, y_mm, l1, l2}]
    """
    reasons: List[str] = []
    n_comp = len(comps)
    n_pad = len(pads)
    n_trk = len(tracks)
    n_via = len(vias)

    if n_comp < min_comps:
        reasons.append(f"too_few_comps({n_comp}<{min_comps})")
    if n_pad < min_comps * 2:
        reasons.append(f"too_few_pads({n_pad})")

    # --- Gate 1: Routing completeness (multi-pad nets only) ---
    net_pad_coords: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
    comp_pad_cnt: Dict[str, int] = collections.Counter()
    for pd in pads:
        ref = str(pd.get("ref") or "").strip()
        if ref:
            comp_pad_cnt[ref] += 1
        net = str(pd.get("net") or "").strip()
        if not net:
            continue
        px = pd.get("x_mm", pd.get("x"))
        py = pd.get("y_mm", pd.get("y"))
        if isinstance(px, (int, float)) and isinstance(py, (int, float)) and math.isfinite(px) and math.isfinite(py):
            net_pad_coords[net].append((float(px), float(py)))

    multi_pad_nets = {n for n, pts in net_pad_coords.items() if len(pts) >= 2}
    trk_len_by_net: Dict[str, float] = collections.defaultdict(float)
    ortho45_n = 0
    angle_eval_n = 0
    total_trk_len = 0.0
    seg_lens: List[float] = []

    for t in tracks:
        x1 = t.get("x1_mm", t.get("x1"))
        y1 = t.get("y1_mm", t.get("y1"))
        x2 = t.get("x2_mm", t.get("x2"))
        y2 = t.get("y2_mm", t.get("y2"))
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x1, y1, x2, y2)):
            continue
        dx = float(x2) - float(x1)
        dy = float(y2) - float(y1)
        seg_len = math.hypot(dx, dy)
        total_trk_len += seg_len
        if seg_len > 1e-4:
            seg_lens.append(seg_len)
        net = str(t.get("net") or "").strip()
        if net:
            trk_len_by_net[net] += seg_len
        if seg_len >= 0.20:
            angle_eval_n += 1
            ang = abs(math.degrees(math.atan2(dy, dx))) % 45.0
            if ang <= 4.0 or (45.0 - ang) <= 4.0:
                ortho45_n += 1

    trk_nets = set(trk_len_by_net.keys())
    routed_multi = multi_pad_nets & trk_nets
    routed_net_ratio = (len(routed_multi) / len(multi_pad_nets)) if multi_pad_nets else 0.0
    tracks_per_pad = n_trk / max(n_pad, 1)

    if n_trk == 0:
        reasons.append("unrouted_zero_tracks")
    else:
        if tracks_per_pad < min_tracks_per_pad:
            reasons.append(f"low_tracks_per_pad({tracks_per_pad:.2f}<{min_tracks_per_pad})")
        if len(multi_pad_nets) >= 3 and routed_net_ratio < min_routed_net_ratio:
            reasons.append(f"low_routed_net_ratio({routed_net_ratio:.2f}<{min_routed_net_ratio})")

    # --- Gate 2: Placement integrity (outside outline & stacked piles) ---
    bbox = _outline_bbox(outline)
    outside_cnt = 0
    eval_comps = []
    for c in comps:
        ref = str(c.get("ref") or "").strip()
        cx = c.get("x_mm", c.get("x"))
        cy = c.get("y_mm", c.get("y"))
        ly = str(c.get("layer") or "Top").strip().lower()
        if not (isinstance(cx, (int, float)) and isinstance(cy, (int, float)) and math.isfinite(cx) and math.isfinite(cy)):
            continue
        cx, cy = float(cx), float(cy)
        if bbox is not None:
            minx, miny, maxx, maxy = bbox
            if cx < minx - 3.0 or cx > maxx + 3.0 or cy < miny - 3.0 or cy > maxy + 3.0:
                outside_cnt += 1
        # Only check non-mechanical multi-pad components for stacked pile collisions
        if not MECH_REF_RE.match(ref) and comp_pad_cnt.get(ref, 0) >= 2:
            eval_comps.append((ly, cx, cy))

    outside_ratio = outside_cnt / max(n_comp, 1)
    if bbox is None:
        reasons.append("invalid_outline")
    elif outside_ratio > max_outside_ratio:
        reasons.append(f"outside_outline({outside_ratio:.2f}>{max_outside_ratio})")

    # Detect same-layer stacked components (< 0.15 mm center distance) using coarse grid hash
    grid: Dict[Tuple[str, int, int], List[Tuple[float, float]]] = collections.defaultdict(list)
    stacked_pairs = 0
    for ly, cx, cy in eval_comps:
        gx, gy = int(round(cx * 5)), int(round(cy * 5))
        for nx in (gx - 1, gx, gx + 1):
            for ny in (gy - 1, gy, gy + 1):
                for ox, oy in grid.get((ly, nx, ny), ()):
                    if math.hypot(cx - ox, cy - oy) < 0.15:
                        stacked_pairs += 1
        grid[(ly, gx, gy)].append((cx, cy))
    stacked_ratio = stacked_pairs / max(len(eval_comps), 1)
    if stacked_pairs > 3 and stacked_ratio > 0.04:
        reasons.append(f"stacked_components(pairs={stacked_pairs},ratio={stacked_ratio:.2f})")

    # --- Gate 3: Routing & Layout geometric health ---
    ortho45_ratio = (ortho45_n / angle_eval_n) if angle_eval_n >= 10 else 1.0
    if n_trk > 0 and angle_eval_n >= 15 and ortho45_ratio < min_ortho45_ratio:
        reasons.append(f"messy_non_ortho_tracks({ortho45_ratio:.2f}<{min_ortho45_ratio})")

    # Detour ratio across routed multi-pad nets (exclude huge GND/power planes by capping <= 12 pads)
    hpwl_sum = 0.0
    routed_len_sum = 0.0
    for net in routed_multi:
        pts = net_pad_coords[net]
        if len(pts) > 12:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        hpwl = (max(xs) - min(xs)) + (max(ys) - min(ys))
        if hpwl >= 1.5:
            hpwl_sum += hpwl
            routed_len_sum += trk_len_by_net[net]
    detour_ratio = (routed_len_sum / hpwl_sum) if hpwl_sum >= 5.0 else 1.3
    if n_trk > 0 and hpwl_sum >= 20.0 and (detour_ratio > 6.5 or detour_ratio < 0.30):
        reasons.append(f"abnormal_detour({detour_ratio:.2f})")

    # --- Gate 4: Codex visual audit blacklist ---
    codex_flawed = bool(codex_info and codex_info.get("codex_flawed"))
    codex_good = bool(codex_info and codex_info.get("codex_good"))
    if codex_flawed:
        reasons.append(f"codex_visual_flawed(mean={codex_info.get('codex_pcb_mean')})")

    # --- Gate 5: Autorouter staircase signature blacklist ---
    seg_per_net = n_trk / max(len(trk_nets), 1)
    med_seg_len = 0.0
    if seg_lens:
        seg_lens.sort()
        med_seg_len = seg_lens[len(seg_lens) // 2]
    autorouter_suspect = (
        n_trk >= 200
        and (
            (tracks_per_pad > 5.5 and seg_per_net > 28.0 and med_seg_len < 0.55)
            or (tracks_per_pad > 8.5 and med_seg_len < 0.70)
        )
    )
    if autorouter_suspect:
        reasons.append(
            f"autorouter_staircase_suspect(tp={tracks_per_pad:.1f},spn={seg_per_net:.1f},med={med_seg_len:.2f}mm)"
        )

    # --- Composite geometric quality score (0..100) ---
    s_route = max(0.0, min(40.0, 40.0 * min(1.0, routed_net_ratio / 0.95)))
    s_ortho = max(0.0, min(25.0, 25.0 * max(0.0, (ortho45_ratio - 0.50) / 0.45)))
    s_place = max(0.0, min(15.0, 15.0 * max(0.0, 1.0 - outside_ratio * 3.0 - stacked_ratio * 5.0)))
    layers = _infer_copper_layers(tracks, vias, reported_layers)
    s_cplx = (5.0 if layers >= 4 else (3.0 if layers >= 2 else 1.0)) + (5.0 if n_comp >= 25 and n_via >= 10 else 2.0)
    if 0.8 <= detour_ratio <= 2.8:
        s_detour = 10.0
    elif 0.5 <= detour_ratio <= 4.5:
        s_detour = 6.0
    else:
        s_detour = 2.0
    score = round(s_route + s_ortho + s_place + s_cplx + s_detour, 1)

    if reasons or score < 58.0:
        if score < 58.0 and not reasons:
            reasons.append(f"low_geom_score({score}<58)")
        tier = "REJECT"
    elif score >= 78.0 or codex_good:
        tier = "GOLD"
    else:
        tier = "SILVER"

    return {
        "board_id": board_id,
        "tier": tier,
        "accepted": tier in ("GOLD", "SILVER"),
        "geom_quality_score": score,
        "reasons": reasons,
        "metrics": {
            "n_comp": n_comp,
            "n_pad": n_pad,
            "n_trk": n_trk,
            "n_via": n_via,
            "layers": layers,
            "multi_pad_nets": len(multi_pad_nets),
            "routed_net_ratio": round(routed_net_ratio, 4),
            "tracks_per_pad": round(tracks_per_pad, 3),
            "outside_ratio": round(outside_ratio, 4),
            "stacked_pairs": stacked_pairs,
            "stacked_ratio": round(stacked_ratio, 4),
            "ortho45_ratio": round(ortho45_ratio, 4),
            "detour_ratio": round(detour_ratio, 3),
            "seg_per_net": round(seg_per_net, 2),
            "med_seg_len_mm": round(med_seg_len, 3),
            "autorouter_suspect": autorouter_suspect,
            "codex_pcb_mean": codex_info.get("codex_pcb_mean") if codex_info else None,
            "codex_good": codex_good,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(AD_SCALE / "ad26_v21_quality_manifest.json"))
    args = ap.parse_args()

    t0 = time.time()
    codex_map = load_codex_board_grades()
    boards: Dict[str, Dict[str, Any]] = {}
    tier_cnt = collections.Counter()
    reason_cnt = collections.Counter()
    v1_skipped = 0

    for d in sorted(EXPORTS.iterdir()):
        pf = d / "ad26_pcb_geometry.json"
        if not pf.is_file():
            continue
        try:
            p = json.loads(pf.read_text(encoding="utf-8-sig", errors="replace"))
        except Exception:
            continue
        if "AD26_PCBSERVER_NATIVE_V2" not in str(p.get("geometry_source", "")):
            v1_skipped += 1
            continue
        bid = d.name
        res = evaluate_pcb_geometry(
            board_id=bid,
            comps=p.get("components") or [],
            pads=p.get("pads") or [],
            tracks=p.get("tracks") or [],
            vias=p.get("vias") or [],
            outline=p.get("board_outline_mm"),
            reported_layers=int(p.get("copper_layer_count") or 0),
            codex_info=codex_map.get(bid.lower()),
        )
        boards[bid] = res
        tier_cnt[res["tier"]] += 1
        for r in res["reasons"]:
            reason_cnt[r.split("(")[0]] += 1

    scores_acc = [b["geom_quality_score"] for b in boards.values() if b["accepted"]]
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "v2_boards_audited": len(boards),
        "v1_boards_without_tracks": v1_skipped,
        "tier_counts": dict(tier_cnt),
        "accepted_total": tier_cnt["GOLD"] + tier_cnt["SILVER"],
        "rejected_total": tier_cnt["REJECT"],
        "accepted_score_mean": round(sum(scores_acc) / max(len(scores_acc), 1), 2),
        "reject_reason_counts": dict(reason_cnt.most_common()),
        "codex_audited_boards_loaded": len(codex_map),
    }
    payload = {"summary": summary, "boards": boards}
    out_p = Path(args.out)
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== AD26 V2.1 4-GATE QUALITY AUDIT SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
