"""Prepare 500 paired (Same-IC Schematic Sheet + Local PCB Crop) shards + 3 shared calibration anchors."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import re
import shutil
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


def _find_matching_sch_sheet(
    sch_files: List[Path],
    curated_map: Dict[str, Dict[str, Any]],
    ic_ref: str,
    ic_val: str,
) -> Optional[Tuple[Path, bool, Dict[str, Any]]]:
    """Locate the exact `.kicad_sch` sheet on the same board that actually contains the anchor IC."""
    if not sch_files:
        return None
    ref_pat = re.compile(rf'\(property\s+"Reference"\s+"{re.escape(ic_ref)}"')
    val_clean = (ic_val or "").strip()
    val_pat = re.compile(rf'\(property\s+"Value"\s+"[^"]*{re.escape(val_clean)}[^"]*"', re.I) if len(val_clean) >= 3 else None

    scored = []
    for sp in sch_files:
        try:
            txt = sp.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        ref_hit = bool(ref_pat.search(txt))
        val_hit = bool(val_pat.search(txt)) if val_pat else False
        if not ref_hit and not val_hit:
            continue
        key = str(sp.resolve()).lower()
        is_curated = key in curated_map
        c_meta = curated_map.get(key, {})
        # Prefer exact ref+val match AND aesthetic-curated sheet AND reasonable component count (8..95)
        n_comp = int(c_meta.get("n_components", 0))
        score = (100 if ref_hit else 0) + (50 if val_hit else 0) + (40 if is_curated else 0)
        if 8 <= n_comp <= 95:
            score += 15
        scored.append((score, sp, is_curated, c_meta))

    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    _, best_sp, is_cur, c_meta = scored[0]
    return best_sp, is_cur, c_meta


def _extract_sch_summary(sch_path: Path, c_meta: Dict[str, Any]) -> Dict[str, Any]:
    raw_sch = sch_path.read_text(encoding="utf-8", errors="replace")
    refs = re.findall(r'\(property\s+"Reference"\s+"([^"]+)"', raw_sch)
    vals = re.findall(r'\(property\s+"Value"\s+"([^"]+)"', raw_sch)
    key_ics = []
    passive_counts: Dict[str, int] = defaultdict(int)
    seen_ic = set()
    for ref, val in zip(refs, vals):
        if ref.startswith("#"):
            continue
        if ref.startswith(("U", "IC", "J", "Q", "Y", "M", "T", "D")):
            if ref not in seen_ic and len(key_ics) < 22:
                seen_ic.add(ref)
                key_ics.append({"ref": ref, "value": val[:40]})
        else:
            prefix = "".join(ch for ch in ref if ch.isalpha())[:2] or "X"
            passive_counts[prefix] += 1
    labels = sorted(set(re.findall(r'\((?:global_label|hierarchical_label|label)\s+"([^"]+)"', raw_sch)))
    top_nets = [l for l in labels if l and len(l) <= 32][:32]
    aesthetic = {
        k: v for k, v in c_meta.items()
        if k not in ("path", "board_id", "repo", "split", "_bucket", "sha256_short", "struct_fp")
    }
    return {
        "sheet_name": sch_path.name,
        "passed_aesthetic_filter": bool(c_meta),
        "aesthetic_stats": aesthetic,
        "key_ics_and_connectors": key_ics,
        "passive_prefix_counts": dict(sorted(passive_counts.items())),
        "named_nets_sample": top_nets,
    }


def _select_paired_candidates(target_count: int = 503, seed: int = 42) -> List[Dict[str, Any]]:
    """Stratified selection of non-test templates that have matching `.kicad_sch` on the same board."""
    rng = random.Random(seed)
    splits = json.loads((GNN_LAB / "data" / "splits_v2.json").read_text(encoding="utf-8"))
    bs = splits.get("board_splits", {})
    test_boards = set(bs["test"]) if "test" in bs and isinstance(bs["test"], list) else {k for k, v in bs.items() if v == "test"}

    manifest = json.loads((GNN_LAB / "data" / "manifest_v2.json").read_text(encoding="utf-8"))["boards"]
    bmap = {b["board_id"]: b for b in manifest}

    curated = json.loads((SCH_LAB / "data" / "curated_sheets.json").read_text(encoding="utf-8"))
    bench_50 = {str(Path(p).resolve()).lower() for p in curated.get("test_bench_50", [])}
    curated_by_board = set()
    for s in curated.get("kept_sheets", []):
        if s.get("split") in ("train", "val") and str(Path(s["path"]).resolve()).lower() not in bench_50:
            curated_by_board.add(s.get("board_id", ""))

    sch_root = GNN_LAB / "data" / "raw_v2_sch"
    tpl_path = GNN_LAB / "artifacts" / "v2" / "templates_v2.jsonl"

    by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for line in tpl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        bid = t.get("board_id", "")
        if bid in test_boards or bid not in bmap:
            continue
        local_pcb = GNN_LAB / bmap[bid]["local_file"]
        sch_dir = sch_root / bid
        if not local_pcb.exists() or not sch_dir.exists():
            continue
        sch_files = [p for p in sch_dir.glob("*.kicad_sch") if str(p.resolve()).lower() not in bench_50]
        if not sch_files:
            continue
        t["_pcb_path"] = str(local_pcb)
        t["_sch_files"] = [str(p) for p in sch_files]
        t["_has_curated_sch"] = bid in curated_by_board
        t["_stars"] = bmap[bid].get("stars", 0)
        by_family[t.get("family", "general")].append(t)

    families = sorted(by_family.keys())
    print(f"[paired] eligible paired templates across {len(families)} families: "
          f"{ {f: len(by_family[f]) for f in families} }", flush=True)

    selected: List[Dict[str, Any]] = []
    seen_ids = set()
    repo_counts: Dict[str, int] = defaultdict(int)
    per_fam_quota = max(1, target_count // max(1, len(families)))

    for fam in families:
        pool = by_family[fam]
        # Prefer aesthetic-curated schematics + rich subcircuits, while preserving top/mid quality spread
        pool.sort(
            key=lambda x: (
                (20.0 if x["_has_curated_sch"] else 0.0)
                + float(x.get("quality_score", 0.0))
                + 0.15 * min(20, int(x.get("placement_stats", {}).get("total_owned_passives", 0)))
                + 0.08 * math.log1p(max(0, int(x.get("_stars", 0))))
            ),
            reverse=True,
        )
        # Keep 70% upper tier + 30% diverse mid/lower tier so we get clear masterpiece vs mediocre contrast!
        split_pt = int(len(pool) * 0.65)
        upper = pool[:split_pt]
        lower = pool[split_pt:]
        rng.shuffle(lower)
        mixed = []
        ui, li = 0, 0
        while ui < len(upper) or li < len(lower):
            for _ in range(3):
                if ui < len(upper):
                    mixed.append(upper[ui])
                    ui += 1
            if li < len(lower):
                mixed.append(lower[li])
                li += 1

        picked = 0
        for max_repo in (2, 3):
            for t in mixed:
                if picked >= per_fam_quota:
                    break
                tid = t["template_id"]
                repo = t.get("source_repo", t["board_id"])
                if tid in seen_ids or repo_counts[repo] >= max_repo:
                    continue
                seen_ids.add(tid)
                repo_counts[repo] += 1
                selected.append(t)
                picked += 1

    # Fill remaining quota up to target_count
    if len(selected) < target_count:
        leftover = [t for fam in families for t in by_family[fam] if t["template_id"] not in seen_ids]
        leftover.sort(
            key=lambda x: ((20.0 if x["_has_curated_sch"] else 0.0) + float(x.get("quality_score", 0.0))),
            reverse=True,
        )
        for max_repo in (2, 4, 8):
            for t in leftover:
                if len(selected) >= target_count:
                    break
                tid = t["template_id"]
                repo = t.get("source_repo", t["board_id"])
                if tid in seen_ids or repo_counts[repo] >= max_repo:
                    continue
                seen_ids.add(tid)
                repo_counts[repo] += 1
                selected.append(t)

    rng.shuffle(selected)
    return selected[:target_count]


def _render_paired_board_group(args: Tuple[str, List[Dict[str, Any]], Path, Dict[str, Dict[str, Any]]]) -> List[Dict[str, Any]]:
    pcb_path_str, templates, renders_root, curated_map = args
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

        # First match anchor ICs and their exact schematic sheets BEFORE running kicad-cli
        matched_jobs = []
        for t in templates:
            ic = _match_anchor_ic(parsed, t["ic"])
            if ic is None:
                continue
            sch_files = [Path(p) for p in t["_sch_files"]]
            m_sch = _find_matching_sch_sheet(sch_files, curated_map, ic.ref, ic.value or t["ic"].get("value", ""))
            if m_sch is None:
                continue
            matched_jobs.append((t, ic, m_sch))

        if not matched_jobs:
            return results

        # Render board PCB PDF once only if any template lacks a cached PNG
        need_pcb_pdf = any(not (renders_root / "pcb_images" / f"{t['template_id']}.png").exists() for t, _, _ in matched_jobs)
        with tempfile.TemporaryDirectory(prefix="pair_grp_") as td:
            pdf_out = Path(td) / "board.pdf"
            if need_pcb_pdf:
                render_pcb_pdf(pcb_path, pdf_out, hide_zones=True, exclude_value=True, timeout=45)

            # Cache schematic sheet PNG by sheet path so shared sheets render only once per board
            sch_png_cache: Dict[str, Tuple[Path, Dict[str, Any]]] = {}

            for t, ic, (sch_path, is_curated, c_meta) in matched_jobs:
                tid = t["template_id"]
                pcb_png = renders_root / "pcb_images" / f"{tid}.png"
                sch_key = str(sch_path.resolve()).lower()
                sch_png = renders_root / "paired_sch_images" / f"{tid}_sch.png"

                try:
                    if sch_key in sch_png_cache:
                        cached_src, sch_meta = sch_png_cache[sch_key]
                        sch_png.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(cached_src, sch_png)
                    else:
                        sch_meta = render_schematic_png(sch_path, sch_png, target_px=1400, timeout=45)
                        sch_png_cache[sch_key] = (sch_png, sch_meta)
                except Exception:
                    continue

                # Build local passive facts + PCB crop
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
                    cnet_set = {p.net_name for p in c.pads if p.net_name}
                    shared = sorted(cnet_set & ic_nets)
                    if not shared or d_center > radius_mm:
                        continue
                    min_d = d_center
                    if ic.pads and c.pads:
                        min_d = min(
                            ((cp.abs_x - ip.abs_x) ** 2 + (cp.abs_y - ip.abs_y) ** 2) ** 0.5
                            for cp in c.pads[:4]
                            for ip in ic.pads
                        )
                    if min_d > 18.0:
                        continue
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
                if not pcb_png.exists():
                    bbox = (min(xs), min(ys), max(xs), max(ys))
                    pcb_meta = crop_pcb_subcircuit_png(
                        pdf_out,
                        pcb_png,
                        bbox_mm=bbox,
                        board_bbox_mm=brd_bbox,
                        ic_ref=ic.ref,
                        ic_center_mm=(ic.x, ic.y),
                        margin_mm=2.8,
                        target_px=896,
                    )
                else:
                    pcb_meta = {"cached": True}

                sch_summary = _extract_sch_summary(sch_path, c_meta)

                fact = {
                    "id": tid,
                    "kind": "paired_sch_pcb",
                    "family_auto": t.get("family"),
                    "board_id": t.get("board_id"),
                    "source_repo": t.get("source_repo"),
                    "license": t.get("license"),
                    "auto_quality_score": _safe_float(t.get("quality_score", 0.0), 2),
                    "pcb_image_file": f"pcb_images/{tid}.png",
                    "sch_image_file": f"sch_images/{tid}_sch.png",
                    "anchor_ic": {
                        "ref": ic.ref,
                        "value": ic.value,
                        "footprint": (ic.footprint or "").split(":")[-1][:48],
                        "pin_count": len(ic.pads),
                        "layer": getattr(ic, "layer", "F.Cu"),
                        "pkg_mm": t["ic"].get("pkg_mm"),
                    },
                    "pcb_context": {
                        "auto_role_counts": t.get("role_counts", {}),
                        "placement_stats": {
                            k: v for k, v in (t.get("placement_stats") or {}).items()
                            if k != "per_role_placement"
                        },
                        "key_ic_nets": sorted(ic_sig_nets)[:28],
                        "nearby_connected_parts": local_passives[:26],
                        "canonical_auto_roles": t.get("canonical_passives", [])[:18],
                        "render_meta": pcb_meta,
                    },
                    "schematic_context": {
                        **sch_summary,
                        "render_meta": sch_meta,
                    },
                }
                results.append({
                    "id": tid,
                    "family": t.get("family"),
                    "auto_quality_score": float(t.get("quality_score", 0.0)),
                    "is_curated_sch": is_curated,
                    "pcb_png": str(pcb_png),
                    "sch_png": str(sch_png),
                    "fact": fact,
                })
    except Exception as exc:
        print(f"[pair-warn] {pcb_path.name}: {exc}", flush=True)
    return results


def _copy_items_to_dir(items: List[Dict[str, Any]], target_dir: Path, name: str) -> Dict[str, Any]:
    if target_dir.exists():
        shutil.rmtree(target_dir)
    pcb_dir = target_dir / "pcb_images"
    sch_dir = target_dir / "sch_images"
    fact_dir = target_dir / "facts"
    pcb_dir.mkdir(parents=True, exist_ok=True)
    sch_dir.mkdir(parents=True, exist_ok=True)
    fact_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries = []
    for it in items:
        iid = it["id"]
        shutil.copy2(Path(it["pcb_png"]), pcb_dir / f"{iid}.png")
        shutil.copy2(Path(it["sch_png"]), sch_dir / f"{iid}_sch.png")
        (fact_dir / f"{iid}.yaml").write_text(
            yaml.safe_dump(it["fact"], allow_unicode=True, sort_keys=False, width=120),
            encoding="utf-8",
        )
        manifest_entries.append({
            "id": iid,
            "family": it["family"],
            "pcb_image": f"pcb_images/{iid}.png",
            "sch_image": f"sch_images/{iid}_sch.png",
            "fact": f"facts/{iid}.yaml",
        })

    (target_dir / "manifest.json").write_text(
        json.dumps({"shard": name, "count": len(manifest_entries), "items": manifest_entries}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"shard": name, "count": len(manifest_entries), "dir": str(target_dir)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--shards", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    renders_root = RAG_LAB / "renders"
    shards_root = RAG_LAB / "shards"
    outputs_root = RAG_LAB / "outputs"
    renders_root.mkdir(parents=True, exist_ok=True)
    shards_root.mkdir(parents=True, exist_ok=True)
    outputs_root.mkdir(parents=True, exist_ok=True)

    # Clean old un-paired pcb_rag_* / sch_rag_* shards so directory stays crystal clean
    for old in list(shards_root.glob("pcb_rag_*")) + list(shards_root.glob("sch_rag_*")):
        if old.is_dir():
            shutil.rmtree(old)

    curated = json.loads((SCH_LAB / "data" / "curated_sheets.json").read_text(encoding="utf-8"))
    curated_map = {str(Path(s["path"]).resolve()).lower(): s for s in curated.get("kept_sheets", [])}

    # Oversample slightly because some boards may have IC ref mismatch in multi-sheet schematics
    cands = _select_paired_candidates(target_count=int((args.count + 3) * 1.45))
    by_board: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in cands:
        by_board[t["_pcb_path"]].append(t)

    print(f"[paired] rendering up to {len(cands)} paired Sch+PCB templates across {len(by_board)} boards...", flush=True)
    jobs = [(p, ts, renders_root, curated_map) for p, ts in by_board.items()]
    paired_items: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_render_paired_board_group, jobs), 1):
            paired_items.extend(res)
            if i % 50 == 0 or i == len(jobs):
                print(f"  [paired] boards {i}/{len(jobs)} -> matched & rendered {len(paired_items)} pairs ({time.time()-t0:.1f}s)", flush=True)

    # Sort to pick 3 diverse shared calibration anchors (1 high, 1 mid, 1 lower auto quality from different families)
    curated_only = [it for it in paired_items if it["is_curated_sch"]]
    curated_only.sort(key=lambda x: x["auto_quality_score"], reverse=True)
    anchor_items = []
    used_anchor_fams = set()
    if len(curated_only) >= 10:
        pick_indices = [0, len(curated_only) // 2, len(curated_only) - 1]
        for idx in pick_indices:
            cand = curated_only[idx]
            if cand["family"] in used_anchor_fams:
                # Find nearest different family
                for alt in curated_only[max(0, idx - 15) : min(len(curated_only), idx + 15)]:
                    if alt["family"] not in used_anchor_fams and alt not in anchor_items:
                        cand = alt
                        break
            anchor_items.append(cand)
            used_anchor_fams.add(cand["family"])

    anchor_ids = {it["id"] for it in anchor_items}
    main_pool = [it for it in paired_items if it["id"] not in anchor_ids]
    rng = random.Random(42)
    rng.shuffle(main_pool)
    main_items = main_pool[: args.count]

    anchor_summary = _copy_items_to_dir(anchor_items, shards_root / "_calibration_anchors", "_calibration_anchors")

    shard_summaries = []
    n = len(main_items)
    for s_idx in range(args.shards):
        start = (s_idx * n) // args.shards
        end = ((s_idx + 1) * n) // args.shards
        chunk = main_items[start:end]
        sname = f"paired_{s_idx + 1:02d}"
        shard_summaries.append(_copy_items_to_dir(chunk, shards_root / sname, sname))

    fam_dist = defaultdict(int)
    curated_cnt = 0
    for it in main_items:
        fam_dist[it["family"]] += 1
        if it["is_curated_sch"]:
            curated_cnt += 1

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "total_paired_rendered": len(paired_items),
        "selected_main_pairs": len(main_items),
        "curated_aesthetic_sch_pairs": curated_cnt,
        "family_distribution": dict(sorted(fam_dist.items())),
        "calibration_anchors": anchor_summary,
        "paired_shards": shard_summaries,
    }
    (shards_root / "fleet_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
