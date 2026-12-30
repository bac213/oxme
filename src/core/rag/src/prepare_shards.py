"""Prepare stratified, zero-leakage KiCad 10 native PNG + compact YAML shards for parallel Codex GPT-6.3A judging."""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import math
import os
import random
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

REPO_ROOT = Path(r"e:\rwkk")
GNN_LAB = REPO_ROOT / "tools" / "pcb-gnn-lab"
SCH_LAB = REPO_ROOT / "tools" / "pcb-sch-lab"
RAG_LAB = REPO_ROOT / "tools" / "pcb-rag-judge-lab"

sys.path.insert(0, str(RAG_LAB / "src"))
sys.path.insert(0, str(GNN_LAB))

from kicad_render import crop_pcb_subcircuit_png, render_pcb_pdf, render_schematic_png  # noqa: E402
from src.kicad_parser import parse_kicad_pcb  # noqa: E402


def _safe_float(x: Any, digits: int = 2) -> float:
    try:
        return round(float(x), digits)
    except Exception:
        return 0.0


def _pick_pcb_templates(total_target: int = 400, seed: int = 42) -> List[Dict[str, Any]]:
    """Stratified selection across all 7 circuit families with repo diversity and high information value."""
    rng = random.Random(seed)
    tpl_path = GNN_LAB / "artifacts" / "v2" / "templates_v2.jsonl"
    splits = json.loads((GNN_LAB / "data" / "splits_v2.json").read_text(encoding="utf-8"))
    # Guard against any test board ever sneaking in
    test_boards = set()
    bs = splits.get("board_splits", {})
    if isinstance(bs, dict) and "test" in bs and isinstance(bs["test"], list):
        test_boards = set(bs["test"])
    elif isinstance(bs, dict):
        test_boards = {k for k, v in bs.items() if v == "test"}

    manifest = json.loads((GNN_LAB / "data" / "manifest_v2.json").read_text(encoding="utf-8"))["boards"]
    bmap = {b["board_id"]: b for b in manifest}

    by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for line in tpl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        bid = t.get("board_id", "")
        if bid in test_boards or bid not in bmap:
            continue
        local_pcb = GNN_LAB / bmap[bid]["local_file"]
        if not local_pcb.exists():
            continue
        t["_pcb_path"] = str(local_pcb)
        t["_stars"] = bmap[bid].get("stars", 0)
        by_family[t.get("family", "general")].append(t)

    families = sorted(by_family.keys())
    print(f"[pcb] available non-test templates across {len(families)} families: "
          f"{ {f: len(by_family[f]) for f in families} }", flush=True)

    # Sort each family: mix top-quality + medium-quality examples (70% high quality, 30% diverse mid quality)
    # while capping max 2 templates per repo for breadth!
    selected: List[Dict[str, Any]] = []
    repo_counts: Dict[str, int] = defaultdict(int)
    seen_ids = set()

    # Balanced family quotas
    per_fam_base = max(1, total_target // max(1, len(families)))
    for fam in families:
        pool = by_family[fam]
        # Score by quality + passive richness + stars, with tiny jitter
        pool.sort(
            key=lambda x: (
                float(x.get("quality_score", 0.0))
                + 0.15 * min(20, int(x.get("placement_stats", {}).get("total_owned_passives", 0)))
                + 0.05 * math.log1p(max(0, int(x.get("_stars", 0))))
            ),
            reverse=True,
        )
        # Interleave top tier (75%) and mid/lower tier (25%) so Critic preference pairs have clear grade contrast
        top_n = int(len(pool) * 0.65)
        ordered = pool[:top_n]
        tail = pool[top_n:]
        rng.shuffle(tail)
        # Mix 3 top : 1 mid/tail
        mixed = []
        ti, bi = 0, 0
        while ti < len(ordered) or bi < len(tail):
            for _ in range(3):
                if ti < len(ordered):
                    mixed.append(ordered[ti])
                    ti += 1
            if bi < len(tail):
                mixed.append(tail[bi])
                bi += 1

        picked_fam = 0
        for t in mixed:
            if picked_fam >= per_fam_base:
                break
            tid = t["template_id"]
            repo = t.get("source_repo", t["board_id"])
            if tid in seen_ids or repo_counts[repo] >= 2:
                continue
            seen_ids.add(tid)
            repo_counts[repo] += 1
            selected.append(t)
            picked_fam += 1

    # Fill remainder from remaining high-value items across all families (preferring underrepresented/rich ones)
    if len(selected) < total_target:
        leftover = []
        for fam in families:
            for t in by_family[fam]:
                if t["template_id"] not in seen_ids:
                    leftover.append(t)
        leftover.sort(key=lambda x: float(x.get("quality_score", 0.0)), reverse=True)
        for max_per_repo in (2, 3, 5):
            for t in leftover:
                if len(selected) >= total_target:
                    break
                tid = t["template_id"]
                repo = t.get("source_repo", t["board_id"])
                if tid in seen_ids or repo_counts[repo] >= max_per_repo:
                    continue
                seen_ids.add(tid)
                repo_counts[repo] += 1
                selected.append(t)

    rng.shuffle(selected)
    return selected[:total_target]


def _match_anchor_ic(parsed, ic_meta: Dict[str, Any]):
    target_val = (ic_meta.get("value") or "").strip().lower()
    target_pins = int(ic_meta.get("pin_count", 0))
    pkg = ic_meta.get("pkg_mm") or [0.0, 0.0]
    target_area = float(pkg[0]) * float(pkg[1]) if len(pkg) >= 2 else 0.0

    best = None
    best_score = -1e9
    for c in parsed.components:
        n_pads = len(c.pads)
        if n_pads < 3:
            continue
        score = 0.0
        val = (c.value or "").strip().lower()
        if target_val and val == target_val:
            score += 100.0
        elif target_val and (target_val in val or val in target_val):
            score += 45.0
        if target_pins > 0:
            diff = abs(n_pads - target_pins)
            score += max(0.0, 40.0 - 4.0 * diff)
        if c.ref.upper().startswith(("U", "IC", "Q")):
            score += 10.0
        if target_area > 0:
            xs = [p.abs_x for p in c.pads]
            ys = [p.abs_y for p in c.pads]
            area = (max(xs) - min(xs)) * (max(ys) - min(ys)) if xs else 0.0
            score -= 0.05 * abs(area - target_area)
        if score > best_score:
            best_score = score
            best = c
    return best


def _render_board_pcb_group(args: Tuple[str, List[Dict[str, Any]], Path]) -> List[Dict[str, Any]]:
    """Render one PCB board once via kicad-cli PDF, then crop all selected anchor ICs on that board."""
    pcb_path_str, templates, out_root = args
    pcb_path = Path(pcb_path_str)
    results: List[Dict[str, Any]] = []
    try:
        parsed = parse_kicad_pcb(pcb_path)
        if not parsed.components:
            return results
        brd_bbox = (
            min(c.x for c in parsed.components),
            min(c.y for c in parsed.components),
            max(c.x for c in parsed.components),
            max(c.y for c in parsed.components),
        )
        with tempfile.TemporaryDirectory(prefix="pcb_grp_") as td:
            pdf_out = Path(td) / "board.pdf"
            render_pcb_pdf(pcb_path, pdf_out, hide_zones=True, exclude_value=True, timeout=45)

            for t in templates:
                tid = t["template_id"]
                ic = _match_anchor_ic(parsed, t["ic"])
                if ic is None:
                    continue

                ic_nets = {p.net_name for p in ic.pads if p.net_name}
                ic_sig_nets = {
                    n for n in ic_nets
                    if n and not any(tok in n.upper() for tok in ("GND", "VSS", "AGND", "DGND", "PGND", "EARTH"))
                }

                xs = [p.abs_x for p in ic.pads] or [ic.x]
                ys = [p.abs_y for p in ic.pads] or [ic.y]
                ic_span = max(max(xs) - min(xs), max(ys) - min(ys), 4.0)
                radius_mm = max(14.0, min(28.0, ic_span * 1.15 + 10.0))

                local_passives = []
                for c in parsed.components:
                    if c.ref == ic.ref:
                        continue
                    d_center = ((c.x - ic.x) ** 2 + (c.y - ic.y) ** 2) ** 0.5
                    # Nearest pad distance to IC pads
                    cnets = [p.net_name for p in c.pads if p.net_name]
                    cnet_set = set(cnets)
                    shared = sorted(cnet_set & ic_nets)
                    if not shared or d_center > radius_mm:
                        continue
                    # Compute min pad-to-pad distance to IC
                    min_d = d_center
                    if ic.pads and c.pads:
                        min_d = min(
                            ((cp.abs_x - ip.abs_x) ** 2 + (cp.abs_y - ip.abs_y) ** 2) ** 0.5
                            for cp in c.pads[:4]
                            for ip in ic.pads
                        )
                    if min_d > 18.0:
                        continue
                    # Expand visual crop bbox for close owned passives (2-4 pin)
                    if len(c.pads) <= 4 and min_d <= 14.0:
                        xs.extend([p.abs_x for p in c.pads] or [c.x])
                        ys.extend([p.abs_y for p in c.pads] or [c.y])
                    local_passives.append({
                        "ref": c.ref,
                        "value": (c.value or "")[:32],
                        "footprint": (c.footprint or "").split(":")[-1][:36],
                        "pins": len(c.pads),
                        "layer": getattr(c, "layer", "F.Cu"),
                        "same_layer": getattr(c, "layer", "F.Cu") == getattr(ic, "layer", "F.Cu"),
                        "min_dist_mm": _safe_float(min_d, 2),
                        "center_rel_mm": [_safe_float(c.x - ic.x, 2), _safe_float(c.y - ic.y, 2)],
                        "rot_deg": _safe_float(getattr(c, "rotation", 0.0), 1),
                        "nets": sorted(cnet_set)[:6],
                        "shared_with_ic": shared[:4],
                    })

                local_passives.sort(key=lambda x: x["min_dist_mm"])
                bbox = (min(xs), min(ys), max(xs), max(ys))
                png_out = out_root / "pcb_images" / f"{tid}.png"
                meta = crop_pcb_subcircuit_png(
                    pdf_out,
                    png_out,
                    bbox_mm=bbox,
                    board_bbox_mm=brd_bbox,
                    ic_ref=ic.ref,
                    ic_center_mm=(ic.x, ic.y),
                    margin_mm=2.8,
                    target_px=896,
                )

                fact = {
                    "id": tid,
                    "kind": "pcb_subcircuit",
                    "family_auto": t.get("family"),
                    "board_id": t.get("board_id"),
                    "source_repo": t.get("source_repo"),
                    "license": t.get("license"),
                    "auto_quality_score": _safe_float(t.get("quality_score", 0.0), 2),
                    "image_file": f"images/{tid}.png",
                    "render_meta": {"w": meta["width"], "h": meta["height"], "align": meta["align_method"]},
                    "anchor_ic": {
                        "ref": ic.ref,
                        "value": ic.value,
                        "footprint": (ic.footprint or "").split(":")[-1][:48],
                        "pin_count": len(ic.pads),
                        "layer": getattr(ic, "layer", "F.Cu"),
                        "pkg_mm": t["ic"].get("pkg_mm"),
                    },
                    "auto_role_counts": t.get("role_counts", {}),
                    "placement_stats": {
                        k: v for k, v in (t.get("placement_stats") or {}).items()
                        if k != "per_role_placement"
                    },
                    "key_ic_nets": sorted(ic_sig_nets)[:28],
                    "nearby_connected_parts": local_passives[:28],
                    "canonical_auto_roles": t.get("canonical_passives", [])[:20],
                }
                results.append({"id": tid, "png": str(png_out), "fact": fact})
    except Exception as exc:
        print(f"[pcb-warn] {pcb_path.name}: {exc}", flush=True)
    return results


def _pick_schematic_sheets(total_target: int = 200, seed: int = 42) -> List[Dict[str, Any]]:
    """Select stratified train/val curated schematics (ZERO test/test_bench_50 leakage!)."""
    rng = random.Random(seed)
    cs = json.loads((SCH_LAB / "data" / "curated_sheets.json").read_text(encoding="utf-8"))
    bench_50 = {str(Path(p).resolve()).lower() for p in cs.get("test_bench_50", [])}
    kept = cs.get("kept_sheets", [])

    candidates = []
    for s in kept:
        if s.get("split") not in ("train", "val"):
            continue
        p = Path(s["path"])
        if not p.exists():
            continue
        if str(p.resolve()).lower() in bench_50:
            continue
        n_comp = int(s.get("n_components", 0))
        if not (10 <= n_comp <= 85):
            continue
        candidates.append(s)

    print(f"[sch] eligible train/val curated sheets (10..85 comps, zero test): {len(candidates)}", flush=True)

    # Stratify into 4 complexity/density buckets so we cover clean small blocks, medium MCU/power sheets, and rich multi-block sheets
    buckets = {
        "compact_10_22": [],
        "medium_23_40": [],
        "rich_41_60": [],
        "dense_61_85": [],
    }
    for s in candidates:
        nc = int(s.get("n_components", 0))
        if nc <= 22:
            buckets["compact_10_22"].append(s)
        elif nc <= 40:
            buckets["medium_23_40"].append(s)
        elif nc <= 60:
            buckets["rich_41_60"].append(s)
        else:
            buckets["dense_61_85"].append(s)

    selected: List[Dict[str, Any]] = []
    repo_counts: Dict[str, int] = defaultdict(int)
    seen_paths = set()

    quotas = {
        "compact_10_22": int(total_target * 0.25),
        "medium_23_40": int(total_target * 0.35),
        "rich_41_60": int(total_target * 0.25),
        "dense_61_85": total_target - int(total_target * 0.25) - int(total_target * 0.35) - int(total_target * 0.25),
    }

    for bname, q in quotas.items():
        pool = buckets[bname]
        # Sort to sample across full aesthetic spectrum (high + mid so GPT-6.3A sees both 5-star and 3-star examples)
        rng.shuffle(pool)
        picked = 0
        for max_repo in (1, 2):
            for s in pool:
                if picked >= q:
                    break
                key = s["path"].lower()
                repo = s.get("repo", s.get("board_id", key))
                if key in seen_paths or repo_counts[repo] >= max_repo:
                    continue
                seen_paths.add(key)
                repo_counts[repo] += 1
                s["_bucket"] = bname
                selected.append(s)
                picked += 1

    # Fill any shortfall
    if len(selected) < total_target:
        rng.shuffle(candidates)
        for s in candidates:
            if len(selected) >= total_target:
                break
            key = s["path"].lower()
            if key in seen_paths:
                continue
            seen_paths.add(key)
            s["_bucket"] = "extra"
            selected.append(s)

    rng.shuffle(selected)
    return selected[:total_target]


def _render_one_schematic(args: Tuple[int, Dict[str, Any], Path]) -> Optional[Dict[str, Any]]:
    idx, s, out_root = args
    sch_path = Path(s["path"])
    sid = f"sch_{idx:04d}_{s.get('sha256_short', 'x')[:8]}"
    png_out = out_root / "sch_images" / f"{sid}.png"
    try:
        meta = render_schematic_png(sch_path, png_out, target_px=1400, timeout=45)
        # Lightweight summary via sch_parser if available (read-only)
        key_ics = []
        top_nets = []
        passive_counts: Dict[str, int] = defaultdict(int)
        try:
            # Parse lightweight component/net facts directly from S-expr text without colliding with GNN `src`
            raw_sch = sch_path.read_text(encoding="utf-8", errors="replace")
            import re
            refs = re.findall(r'\(property\s+"Reference"\s+"([^"]+)"', raw_sch)
            vals = re.findall(r'\(property\s+"Value"\s+"([^"]+)"', raw_sch)
            for ref, val in zip(refs, vals):
                if ref.startswith("#"):
                    continue
                if ref.startswith(("U", "IC", "J", "Q", "Y", "M", "T", "D")):
                    if len(key_ics) < 20:
                        key_ics.append({"ref": ref, "value": val[:36]})
                else:
                    prefix = "".join(ch for ch in ref if ch.isalpha())[:2] or "X"
                    passive_counts[prefix] += 1
            labels = set(re.findall(r'\((?:global_label|hierarchical_label|label)\s+"([^"]+)"', raw_sch))
            top_nets = sorted(l for l in labels if l and len(l) <= 32)[:30]
        except Exception:
            pass

        fact = {
            "id": sid,
            "kind": "schematic_sheet",
            "sheet_name": sch_path.name,
            "board_id": s.get("board_id"),
            "source_repo": s.get("repo"),
            "split": s.get("split"),
            "complexity_bucket": s.get("_bucket"),
            "image_file": f"images/{sid}.png",
            "render_meta": meta,
            "aesthetic_stats": {
                k: v for k, v in s.items()
                if k not in ("path", "board_id", "repo", "split", "_bucket", "sha256_short", "struct_fp")
            },
            "key_ics_and_connectors": key_ics[:16],
            "passive_prefix_counts": dict(sorted(passive_counts.items())),
            "named_nets_sample": top_nets[:28],
        }
        return {"id": sid, "png": str(png_out), "fact": fact}
    except Exception as exc:
        print(f"[sch-warn] {sch_path.name}: {exc}", flush=True)
        return None


def _write_shards(
    items: List[Dict[str, Any]],
    prefix: str,
    num_shards: int,
    shards_root: Path,
) -> List[Dict[str, Any]]:
    """Split rendered items evenly into self-contained shard folders (images/ + facts/ + manifest.json)."""
    import shutil

    shard_summaries = []
    n = len(items)
    for s_idx in range(num_shards):
        start = (s_idx * n) // num_shards
        end = ((s_idx + 1) * n) // num_shards
        chunk = items[start:end]
        shard_name = f"{prefix}_{s_idx + 1:02d}"
        sdir = shards_root / shard_name
        img_dir = sdir / "images"
        fact_dir = sdir / "facts"
        if sdir.exists():
            shutil.rmtree(sdir)
        img_dir.mkdir(parents=True, exist_ok=True)
        fact_dir.mkdir(parents=True, exist_ok=True)

        manifest_entries = []
        for it in chunk:
            iid = it["id"]
            src_png = Path(it["png"])
            dst_png = img_dir / f"{iid}.png"
            shutil.copy2(src_png, dst_png)
            fact_path = fact_dir / f"{iid}.yaml"
            fact_path.write_text(
                yaml.safe_dump(it["fact"], allow_unicode=True, sort_keys=False, width=120),
                encoding="utf-8",
            )
            manifest_entries.append({
                "id": iid,
                "image": f"images/{iid}.png",
                "fact": f"facts/{iid}.yaml",
            })

        (sdir / "manifest.json").write_text(
            json.dumps({"shard": shard_name, "count": len(manifest_entries), "items": manifest_entries}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        shard_summaries.append({"shard": shard_name, "count": len(manifest_entries), "dir": str(sdir)})
    return shard_summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pcb-count", type=int, default=400)
    parser.add_argument("--sch-count", type=int, default=200)
    parser.add_argument("--pcb-shards", type=int, default=8)
    parser.add_argument("--sch-shards", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    renders_root = RAG_LAB / "renders"
    shards_root = RAG_LAB / "shards"
    outputs_root = RAG_LAB / "outputs"
    renders_root.mkdir(parents=True, exist_ok=True)
    shards_root.mkdir(parents=True, exist_ok=True)
    outputs_root.mkdir(parents=True, exist_ok=True)

    # 1. Select + render PCB subcircuits (over-sample slightly to compensate for rare render failures)
    pcb_cands = _pick_pcb_templates(total_target=int(args.pcb_count * 1.12))
    by_board: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in pcb_cands:
        by_board[t["_pcb_path"]].append(t)

    print(f"[pcb] rendering {len(pcb_cands)} templates across {len(by_board)} unique boards with {args.workers} workers...", flush=True)
    pcb_items: List[Dict[str, Any]] = []
    board_jobs = [(p, ts, renders_root) for p, ts in by_board.items()]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_render_board_pcb_group, board_jobs), 1):
            pcb_items.extend(res)
            if i % 40 == 0 or i == len(board_jobs):
                print(f"  [pcb] boards {i}/{len(board_jobs)} -> rendered {len(pcb_items)} subcircuits ({time.time()-t0:.1f}s)", flush=True)

    pcb_items = pcb_items[: args.pcb_count]
    pcb_shards = _write_shards(pcb_items, "pcb_rag", args.pcb_shards, shards_root)

    # 2. Select + render curated schematics
    t1 = time.time()
    sch_cands = _pick_schematic_sheets(total_target=int(args.sch_count * 1.15))
    print(f"[sch] rendering {len(sch_cands)} curated schematics with {args.workers} workers...", flush=True)
    sch_items: List[Dict[str, Any]] = []
    sch_jobs = [(idx, s, renders_root) for idx, s in enumerate(sch_cands)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_render_one_schematic, sch_jobs), 1):
            if res is not None:
                sch_items.append(res)
            if i % 40 == 0 or i == len(sch_jobs):
                print(f"  [sch] sheets {i}/{len(sch_jobs)} -> rendered {len(sch_items)} schematics ({time.time()-t1:.1f}s)", flush=True)

    sch_items = sch_items[: args.sch_count]
    sch_shards = _write_shards(sch_items, "sch_rag", args.sch_shards, shards_root)

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "pcb_rendered": len(pcb_items),
        "sch_rendered": len(sch_items),
        "pcb_shards": pcb_shards,
        "sch_shards": sch_shards,
    }
    (shards_root / "fleet_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
