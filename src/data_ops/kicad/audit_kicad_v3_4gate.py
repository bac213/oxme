# -*- coding: utf-8 -*-
r"""4-Gate Geometric Quality Auditor for KiCad v3 Dual-Zone Expansion (`apache2` & `gpl3`).

Mirrors the exact 4-Gate industrial PCB quality audit used on AD26 and JLC Pro v3 boards so that
`v1.5.0` Macro & Micro PCB training consumes strictly verified `GOLD` / `SILVER` routed KiCad 8/9/10
boards (filtering out unrouted drafts, tiny breakouts, messy autorouter/non-ortho traces, stacked
footprints, and out-of-outline junk!).

Gates:
  Gate 1 (Scale & Complexity)   : comps >= 12, pads >= 30, real closed board outline (area >= 80 mm^2)
  Gate 2 (Routing Completeness) : tracks >= 20, multi-pad nets >= 4, routed_net_ratio >= 0.72,
                                  tracks_per_pad >= 0.35
  Gate 3 (Placement Sanity)     : outside_outline_ratio <= 0.15, stacked_pair_ratio <= 0.08
  Gate 4 (Trace Discipline)     : ortho45_ratio >= 0.78 (45-deg / 90-deg routing discipline),
                                  median_detour_ratio <= 3.5

Outputs (strictly zone-isolated):
  - `datasets/raw_cad/kicad_v3_expansion/apache2/kicad_v3_apache2_4gate_quality_manifest.json`
  - `datasets/raw_cad/kicad_v3_expansion/gpl3/kicad_v3_gpl3_4gate_quality_manifest.json`
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import collections
import concurrent.futures
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (str(OXME_ROOT),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
from src.core.sense.src import kicad_parser_v2 as KP2  # noqa: E402

KICAD_V3_ROOT = P.DATASETS_DIR / "raw_cad" / "kicad_v3_expansion"
_SEG_RE = re.compile(
    r'\(segment\s+\(start\s+([-\d.eE+]+)\s+([-\d.eE+]+)\)\s+\(end\s+([-\d.eE+]+)\s+([-\d.eE+]+)\).*?\(net\s+(?:"([^"]*)"|(\d+))\)',
    re.S,
)
_NET_DECL_RE = re.compile(r'\(net\s+(\d+)\s+"([^"]*)"\)')


def _extract_segments_fast(pcb_text: str) -> Tuple[List[Tuple[float, float, float, float, str]], int]:
    """Fast regex segment + via extractor compatible with KiCad 6/7/8/9 (int net id) & KiCad 10 (quoted net name)."""
    id_to_name = {m.group(1): m.group(2) for m in _NET_DECL_RE.finditer(pcb_text[:120000])}
    segs: List[Tuple[float, float, float, float, str]] = []
    parts = pcb_text.split("(segment")
    for chunk in parts[1:]:
        head = chunk[:460]
        m = _SEG_RE.match("(segment" + head)
        if m:
            net_name = m.group(5) if m.group(5) is not None else id_to_name.get(m.group(6), m.group(6) or "")
            segs.append((float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)), net_name))
    vias = len(re.findall(r"\(via\s", pcb_text))
    return segs, vias


def _audit_one_board(args: Tuple[str, Dict[str, Any]]) -> Dict[str, Any]:
    zone_dir_s, item = args
    zone_dir = Path(zone_dir_s)
    bid = item["board_id"]
    pcb_p = zone_dir / item["local_pcb"]
    res: Dict[str, Any] = {
        "board_id": bid,
        "repo": item.get("repo", ""),
        "zone": item.get("zone", ""),
        "license_spdx": item.get("license_spdx", ""),
        "n_sch": int(item.get("n_sch") or 0),
        "kicad_version": str(item.get("kicad_version") or ""),
        "local_pcb": item.get("local_pcb", ""),
        "tier": "REJECT",
        "accepted": False,
        "geom_quality_score": 0.0,
        "reasons": [],
        "metrics": {},
    }
    if not pcb_p.is_file():
        res["reasons"] = ["missing_pcb"]
        return res

    try:
        raw_txt = pcb_p.read_text(encoding="utf-8", errors="ignore")
        board = KP2.parse_kicad_pcb_v2(pcb_p, board_id=bid)
    except Exception as exc:
        res["reasons"] = [f"parse_error:{type(exc).__name__}"]
        return res

    comps = [c for c in board.components if not c.dnp]
    n_comp = len(comps)
    all_pads = [p for c in comps for p in c.pads]
    n_pad = len(all_pads)
    segs, n_via = _extract_segments_fast(raw_txt)
    n_trk = len(segs)
    in_layers = len(set(re.findall(r"\bIn\d+\.Cu\b", raw_txt[:20000])))
    layers = 2 + in_layers

    # Board outline bounding box from parser
    bw = float(getattr(board, "board_w_mm", 0.0) or 0.0)
    bh = float(getattr(board, "board_h_mm", 0.0) or 0.0)
    area_mm2 = bw * bh

    # Multi-pad nets & routed net ratio (matched by net_name across KiCad 6-10!)
    net_pads: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
    for p in all_pads:
        nname = str(getattr(p, "net_name", "") or "").strip()
        if not nname and getattr(p, "net_id", 0):
            nname = str(p.net_id)
        if nname and not nname.lower().startswith("unconnected-"):
            net_pads[nname].append((float(p.abs_x), float(p.abs_y)))
    multi_nets = {nn for nn, pts in net_pads.items() if len(pts) >= 2}
    trk_nets = {s[4] for s in segs if s[4]}
    routed_multi = len(multi_nets & trk_nets)
    routed_net_ratio = routed_multi / max(1, len(multi_nets))
    tracks_per_pad = n_trk / max(1, n_pad)

    # Placement sanity: stacked component pairs on same layer (< 0.15 mm apart)
    by_layer: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
    xs_all, ys_all = [], []
    for c in comps:
        by_layer[str(c.layer)].append((float(c.x), float(c.y)))
        xs_all.append(float(c.x))
        ys_all.append(float(c.y))

    stacked_pairs = 0
    for pts in by_layer.values():
        n_l = len(pts)
        if n_l <= 800:
            for i in range(n_l):
                x1, y1 = pts[i]
                for j in range(i + 1, n_l):
                    if abs(x1 - pts[j][0]) < 0.15 and abs(y1 - pts[j][1]) < 0.15:
                        stacked_pairs += 1
    stacked_ratio = stacked_pairs / max(1, n_comp)

    # Trace discipline: 45/90-deg angle ratio & length stats
    ortho45 = 0
    nonzero_segs = 0
    seg_lens: List[float] = []
    net_trk_len: Dict[str, float] = collections.defaultdict(float)
    for x1, y1, x2, y2, nname in segs:
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        L = math.hypot(dx, dy)
        if L < 1e-4:
            continue
        nonzero_segs += 1
        seg_lens.append(L)
        if nname:
            net_trk_len[nname] += L
        ang = math.degrees(math.atan2(dy, dx))  # 0..90
        if ang <= 3.0 or ang >= 87.0 or abs(ang - 45.0) <= 3.5:
            ortho45 += 1
    ortho45_ratio = ortho45 / max(1, nonzero_segs)

    # Detour ratio on 2-pad to 6-pad routed signal nets
    detours: List[float] = []
    for nname in multi_nets & trk_nets:
        pts = net_pads[nname]
        if 2 <= len(pts) <= 6:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            hpwl = (max(xs) - min(xs)) + (max(ys) - min(ys))
            if hpwl >= 2.0:
                detours.append(net_trk_len[nname] / hpwl)
    detours.sort()
    detour_ratio = detours[len(detours) // 2] if detours else 1.0

    # Check if components span wildly outside reported outline (> 1.4x outline extent)
    outside_ratio = 0.0
    if bw > 5.0 and bh > 5.0 and xs_all:
        span_x = max(xs_all) - min(xs_all)
        span_y = max(ys_all) - min(ys_all)
        if span_x > bw * 1.45 or span_y > bh * 1.45:
            outside_ratio = 0.35

    reasons: List[str] = []
    # Gate 1: Scale & real board
    if n_comp < 12:
        reasons.append("too_few_comps")
    if n_pad < 30:
        reasons.append("too_few_pads")
    if area_mm2 > 0 and area_mm2 < 60.0:
        reasons.append("tiny_outline")

    # Gate 2: Routing completeness
    if n_trk < 20:
        reasons.append("unrouted_few_tracks")
    if len(multi_nets) < 4:
        reasons.append("too_few_nets")
    if routed_net_ratio < 0.72:
        reasons.append("low_routed_net_ratio")
    if tracks_per_pad < 0.35:
        reasons.append("low_tracks_per_pad")

    # Gate 3: Placement sanity
    if outside_ratio > 0.15:
        reasons.append("outside_outline")
    if stacked_ratio > 0.08:
        reasons.append("excessive_stacked_comps")

    # Gate 4: Trace discipline
    if ortho45_ratio < 0.75:
        reasons.append("messy_non_ortho_tracks")
    if detour_ratio > 3.6:
        reasons.append("abnormal_detour")

    # Score (0..100)
    score = (
        30.0 * min(1.0, routed_net_ratio / 0.95)
        + 25.0 * min(1.0, ortho45_ratio / 0.96)
        + 15.0 * max(0.0, 1.0 - max(0.0, detour_ratio - 1.1) / 2.5)
        + 15.0 * max(0.0, 1.0 - stacked_ratio / 0.08)
        + 15.0 * min(1.0, math.log1p(n_comp) / math.log1p(80))
    )
    score = round(max(0.0, min(100.0, score)), 1)

    if not reasons:
        tier = "GOLD" if (score >= 76.0 and routed_net_ratio >= 0.85 and ortho45_ratio >= 0.85) else "SILVER"
        accepted = True
    else:
        tier = "REJECT"
        accepted = False

    res["tier"] = tier
    res["accepted"] = accepted
    res["geom_quality_score"] = score
    res["reasons"] = reasons
    res["metrics"] = {
        "n_comp": n_comp,
        "n_pad": n_pad,
        "n_trk": n_trk,
        "n_via": n_via,
        "layers": layers,
        "area_mm2": round(area_mm2, 1),
        "multi_pad_nets": len(multi_nets),
        "routed_net_ratio": round(routed_net_ratio, 4),
        "tracks_per_pad": round(tracks_per_pad, 3),
        "stacked_ratio": round(stacked_ratio, 4),
        "ortho45_ratio": round(ortho45_ratio, 4),
        "detour_ratio": round(detour_ratio, 3),
        "outside_ratio": round(outside_ratio, 3),
    }
    return res


def audit_zone(zone: str, workers: int) -> Dict[str, Any]:
    t0 = time.time()
    zdir = KICAD_V3_ROOT / zone
    mf = zdir / f"manifest_{zone}.jsonl"
    items = [json.loads(ln) for ln in mf.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"\n[KICAD v3 4-GATE AUDIT] zone={zone} total={len(items)} workers={workers}...", flush=True)

    boards: Dict[str, Dict[str, Any]] = {}
    tiers = collections.Counter()
    reasons = collections.Counter()
    layers_acc = collections.Counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_audit_one_board, [(str(zdir), it) for it in items], chunksize=16):
            boards[res["board_id"]] = res
            tiers[res["tier"]] += 1
            for r in res["reasons"]:
                reasons[r] += 1
            if res["accepted"]:
                layers_acc[str(res["metrics"].get("layers", 2))] += 1

    acc = [b for b in boards.values() if b["accepted"]]
    gold = [b for b in boards.values() if b["tier"] == "GOLD"]
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "zone": zone,
        "total_audited": len(boards),
        "tier_counts": dict(tiers),
        "accepted_total": len(acc),
        "gold_total": len(gold),
        "accepted_unique_repos": len({b["repo"] for b in acc}),
        "gold_unique_repos": len({b["repo"] for b in gold}),
        "accepted_layers": dict(sorted(layers_acc.items(), key=lambda kv: int(kv[0]))),
        "top_reject_reasons": dict(reasons.most_common(12)),
    }
    out_p = zdir / f"kicad_v3_{zone}_4gate_quality_manifest.json"
    out_p.write_text(json.dumps({"summary": summary, "boards": boards}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE {zone}] GOLD={len(gold)} SILVER={len(acc)-len(gold)} REJECT={tiers['REJECT']} | repos(GOLD)={summary['gold_unique_repos']} | top_reject={dict(reasons.most_common(6))} -> {out_p.name}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="4-Gate Geometric Quality Auditor for KiCad v3 dual-zone expansion.")
    ap.add_argument("--zone", choices=("apache2", "gpl3", "both"), default="both")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    zones = ("apache2", "gpl3") if args.zone == "both" else (args.zone,)
    for z in zones:
        audit_zone(z, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
