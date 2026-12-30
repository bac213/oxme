"""Merge Wave 1 + Wave 2 calibrated Paired Sch+PCB outputs -> Enriched Dual RAG + L2 Taxonomy + Structured BOM + Preferences."""

from __future__ import annotations

import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import yaml

RAG_LAB = Path(r"e:\rwkk\tools\pcb-rag-judge-lab")
sys.path.insert(0, str(RAG_LAB / "src"))
from taxonomy_l2 import normalize_l2_category  # noqa: E402


def _collect_all_shards() -> List[Dict[str, Any]]:
    shards: List[Dict[str, Any]] = []
    for fname in ("fleet_manifest.json", "wave2_manifest.json"):
        mp = RAG_LAB / "shards" / fname
        if not mp.exists():
            continue
        data = json.loads(mp.read_text(encoding="utf-8"))
        for key in ("paired_shards", "wave2_shards"):
            if key in data:
                shards.extend(data[key])

    # Auto-discover Wave 3 thin-L2 shards, Altium flagship shards, and curated LCEDA shards
    out_dir = RAG_LAB / "outputs"
    for sdir in sorted((RAG_LAB / "shards").iterdir()):
        if not sdir.is_dir():
            continue
        name = sdir.name
        if not name.startswith(("wave3_thin_", "altium_flagship_", "lceda_curated_")):
            continue
        # Skip superseded un-resliced wave3_thin_03 / 04 if no output exists for them
        if name in ("wave3_thin_03", "wave3_thin_04") and not (out_dir / f"{name}.jsonl").exists():
            continue
        mp = sdir / "manifest.json"
        if not mp.exists():
            continue
        mdata = json.loads(mp.read_text(encoding="utf-8"))
        shards.append({
            "shard": name,
            "dir": str(sdir),
            "count": int(mdata.get("count", len(mdata.get("items") or []))),
        })

    # Deduplicate by shard name
    seen = set()
    uniq = []
    for sh in shards:
        if sh["shard"] not in seen:
            seen.add(sh["shard"])
            uniq.append(sh)
    return uniq


def analyze_cross_worker_calibration(shards: List[Dict[str, Any]]) -> Dict[str, Any]:
    out_dir = RAG_LAB / "outputs"
    per_anchor_pcb: Dict[str, List[float]] = defaultdict(list)
    per_anchor_sch: Dict[str, List[float]] = defaultdict(list)
    worker_cals: Dict[str, Dict[str, Any]] = {}

    for sh in shards:
        name = sh["shard"]
        cp = out_dir / f"{name}_calibration.json"
        if not cp.exists():
            continue
        try:
            data = json.loads(cp.read_text(encoding="utf-8"))
            anchors = data.get("anchors") if isinstance(data, dict) else data
            if not isinstance(anchors, list):
                continue
            worker_cals[name] = {a["id"]: a for a in anchors if isinstance(a, dict) and "id" in a}
            for a in anchors:
                aid = a["id"]
                per_anchor_pcb[aid].append(float(a["pcb_grade_overall"]))
                per_anchor_sch[aid].append(float(a["sch_grade_overall"]))
        except Exception:
            continue

    consensus_pcb = {aid: round(statistics.mean(vs), 3) for aid, vs in per_anchor_pcb.items() if vs}
    consensus_sch = {aid: round(statistics.mean(vs), 3) for aid, vs in per_anchor_sch.items() if vs}
    stdev_pcb = {aid: round(statistics.stdev(vs), 3) if len(vs) > 1 else 0.0 for aid, vs in per_anchor_pcb.items()}
    stdev_sch = {aid: round(statistics.stdev(vs), 3) if len(vs) > 1 else 0.0 for aid, vs in per_anchor_sch.items()}

    worker_bias = {}
    for w, amap in worker_cals.items():
        p_diffs = [float(a["pcb_grade_overall"]) - consensus_pcb[aid] for aid, a in amap.items() if aid in consensus_pcb]
        s_diffs = [float(a["sch_grade_overall"]) - consensus_sch[aid] for aid, a in amap.items() if aid in consensus_sch]
        worker_bias[w] = {
            "pcb_bias": round(statistics.mean(p_diffs), 3) if p_diffs else 0.0,
            "sch_bias": round(statistics.mean(s_diffs), 3) if s_diffs else 0.0,
            "anchors_scored": len(amap),
        }

    return {
        "workers_calibrated": len(worker_cals),
        "consensus_pcb": consensus_pcb,
        "consensus_sch": consensus_sch,
        "inter_rater_stdev_pcb": stdev_pcb,
        "inter_rater_stdev_sch": stdev_sch,
        "worker_bias": worker_bias,
    }


def _extract_ground_truth_topology(fact: Dict[str, Any]) -> Dict[str, Any]:
    """Zero-hallucination deterministic enrichment from the paired YAML fact card (supports standard & Altium AD26 IR)."""
    if fact.get("source_cad") == "altium_native_ad26":
        key_ics = fact.get("key_ics") or []
        comps = fact.get("sample_components") or []
        anchor = key_ics[0] if key_ics else (comps[0] if comps else None)
        structured_bom = [
            {
                "ref": c.get("ref"),
                "value": c.get("value") or c.get("mpn"),
                "mpn": c.get("mpn"),
                "footprint": c.get("footprint"),
                "pins": c.get("pin_count"),
                "nets": (c.get("nets") or [])[:12],
            }
            for c in comps[:25]
        ]
        return {
            "anchor_ic": anchor,
            "key_ic_nets": (anchor.get("nets") if isinstance(anchor, dict) else [])[:20],
            "placement_stats": fact.get("stats") or {},
            "structured_bom": structured_bom,
            "sch_sheet_name": fact.get("sheet_file"),
            "sch_key_ics": [
                {"ref": ic.get("ref"), "value": ic.get("value") or ic.get("mpn"), "footprint": ic.get("footprint")}
                for ic in key_ics[:12]
            ],
            "sch_named_nets": (fact.get("top_named_nets") or [])[:25],
        }

    pcb_ctx = fact.get("pcb_context") or {}
    sch_ctx = fact.get("schematic_context") or {}
    parts = pcb_ctx.get("nearby_connected_parts") or []
    structured_bom = [
        {
            "ref": p.get("ref"),
            "value": p.get("value"),
            "footprint": p.get("footprint"),
            "pins": p.get("pins"),
            "min_dist_mm": p.get("min_dist_mm"),
            "same_layer": p.get("same_layer"),
            "shared_with_ic": p.get("shared_with_ic", []),
        }
        for p in parts[:20]
    ]
    return {
        "anchor_ic": fact.get("anchor_ic"),
        "key_ic_nets": pcb_ctx.get("key_ic_nets", [])[:20],
        "placement_stats": pcb_ctx.get("placement_stats", {}),
        "structured_bom": structured_bom,
        "sch_sheet_name": sch_ctx.get("sheet_name"),
        "sch_key_ics": sch_ctx.get("key_ics_and_connectors", [])[:12],
        "sch_named_nets": sch_ctx.get("named_nets_sample", [])[:20],
    }


def main() -> None:
    shards = _collect_all_shards()
    out_dir = RAG_LAB / "outputs"
    cal_report = analyze_cross_worker_calibration(shards)
    worker_bias = cal_report["worker_bias"]

    paired_records: List[Dict[str, Any]] = []
    submodule_rag: List[Dict[str, Any]] = []
    design_scheme_rag: List[Dict[str, Any]] = []
    seen = set()
    shard_stats = []

    for sh in shards:
        name = sh["shard"]
        sdir = Path(sh["dir"])
        p = out_dir / f"{name}.jsonl"
        if not p.exists():
            shard_stats.append({"shard": name, "expected": sh["count"], "done": 0, "status": "pending"})
            continue
        pbias = float((worker_bias.get(name) or {}).get("pcb_bias", 0.0))
        sbias = float((worker_bias.get(name) or {}).get("sch_bias", 0.0))
        cnt = 0
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            rid = str(rec.get("id", ""))
            if not rid or rid in seen:
                continue
            seen.add(rid)

            fact_path = sdir / "facts" / f"{rid}.yaml"
            source_meta = {}
            gt_topo = {}
            if fact_path.exists():
                fact = yaml.safe_load(fact_path.read_text(encoding="utf-8"))
                gt_topo = _extract_ground_truth_topology(fact)
                source_meta = {
                    "board_id": fact.get("board_id") or fact.get("id"),
                    "source_cad": fact.get("source_cad") or "open_eda_paired",
                    "source_repo": fact.get("source_repo") or rec.get("source_repo"),
                    "license": fact.get("license") or fact.get("source_license") or rec.get("source_license"),
                    "anchor_ic": fact.get("anchor_ic") or gt_topo.get("anchor_ic"),
                    "sheet_name": (fact.get("schematic_context") or {}).get("sheet_name") or fact.get("sheet_file"),
                    "pcb_image_abs": str((sdir / "pcb_images" / f"{rid}.png").resolve()),
                    "sch_image_abs": str((sdir / "sch_images" / f"{rid}_sch.png").resolve()),
                }

            l2_cat = normalize_l2_category(rec)
            rec["topology_category_l2"] = l2_cat
            rec["_shard"] = name
            rec["_wave"] = 3 if name.startswith(("wave3_", "altium_", "lceda_")) else (2 if name.startswith("wave2_") else 1)
            rec["_source_meta"] = source_meta
            rec["_gt_topology"] = gt_topo
            rec["pcb_grade_calibrated"] = round(max(1.0, min(5.0, float(rec["pcb_grade_overall"]) - pbias)), 2)
            rec["sch_grade_calibrated"] = round(max(1.0, min(5.0, float(rec["sch_grade_overall"]) - sbias)), 2)
            paired_records.append(rec)

            submodule_rag.append({
                "id": rid,
                "wave": rec["_wave"],
                "family_auto": rec.get("family_auto"),
                "topology_category_l2": l2_cat,
                "fine_topology_type": rec.get("fine_topology_type"),
                "subcircuit_title": rec.get("subcircuit_title"),
                "pcb_grade": rec["pcb_grade_calibrated"],
                "pcb_tier": rec.get("pcb_tier"),
                "sch_grade": rec["sch_grade_calibrated"],
                "sch_tier": rec.get("sch_tier"),
                "pcb_subscores": rec.get("pcb_subscores"),
                "sch_subscores": rec.get("sch_subscores"),
                **(rec.get("submodule_rag") or {}),
                "visual_critique_pcb": rec.get("visual_critique_pcb"),
                "visual_critique_sch": rec.get("visual_critique_sch"),
                "label_audit_flags": rec.get("label_audit_flags", []),
                "gt_topology": {
                    "anchor_ic": gt_topo.get("anchor_ic"),
                    "key_ic_nets": gt_topo.get("key_ic_nets", []),
                    "placement_stats": gt_topo.get("placement_stats", {}),
                    "structured_bom": gt_topo.get("structured_bom", []),
                },
                "source": source_meta,
            })

            design_scheme_rag.append({
                "id": rid,
                "wave": rec["_wave"],
                "family_auto": rec.get("family_auto"),
                "topology_category_l2": l2_cat,
                "fine_topology_type": rec.get("fine_topology_type"),
                "subcircuit_title": rec.get("subcircuit_title"),
                "scheme_engineering_grade": rec.get("scheme_engineering_grade"),
                "pcb_grade": rec["pcb_grade_calibrated"],
                "sch_grade": rec["sch_grade_calibrated"],
                **(rec.get("design_scheme_rag") or {}),
                "gt_bom_and_nets": {
                    "anchor_ic": gt_topo.get("anchor_ic"),
                    "structured_bom": gt_topo.get("structured_bom", []),
                    "sch_key_ics": gt_topo.get("sch_key_ics", []),
                    "sch_named_nets": gt_topo.get("sch_named_nets", []),
                },
                "source": source_meta,
            })
            cnt += 1

        shard_stats.append({
            "shard": name,
            "expected": sh["count"],
            "done": cnt,
            "pcb_bias": pbias,
            "sch_bias": sbias,
            "status": "complete" if cnt >= sh["count"] else "in_progress",
        })

    def _dump_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _dump_jsonl(out_dir / "paired_master_records.jsonl", paired_records)
    _dump_jsonl(out_dir / "paired_submodule_rag.jsonl", submodule_rag)
    _dump_jsonl(out_dir / "design_scheme_rag.jsonl", design_scheme_rag)

    # Generate calibrated preference pairs:
    # 1) Legacy family-grouped pairs (kept for backwards compatibility)
    # 2) Strict same-L2 pairs (V3 Constitution: never compare across distinct L2 circuit types!)
    by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in paired_records:
        by_fam[str(r.get("family_auto", "general"))].append(r)

    pcb_prefs, sch_prefs = [], []
    pcb_prefs_same_l2, sch_prefs_same_l2 = [], []
    for fam, recs in by_fam.items():
        for kind, gkey, img_key, bucket, strict_bucket in (
            ("pcb", "pcb_grade_calibrated", "pcb_image_abs", pcb_prefs, pcb_prefs_same_l2),
            ("sch", "sch_grade_calibrated", "sch_image_abs", sch_prefs, sch_prefs_same_l2),
        ):
            highs = [r for r in recs if float(r[gkey]) >= 4.20]
            lows = [r for r in recs if float(r[gkey]) <= 3.40]
            for hi in highs:
                for lo in lows:
                    margin = round(float(hi[gkey]) - float(lo[gkey]), 2)
                    if margin >= 0.80:
                        pair = {
                            "kind": kind,
                            "family": fam,
                            "winner_l2": hi["topology_category_l2"],
                            "loser_l2": lo["topology_category_l2"],
                            "same_l2": hi["topology_category_l2"] == lo["topology_category_l2"],
                            "winner_id": hi["id"],
                            "loser_id": lo["id"],
                            "winner_grade": hi[gkey],
                            "loser_grade": lo[gkey],
                            "margin": margin,
                            "winner_board": (hi.get("_source_meta") or {}).get("board_id"),
                            "loser_board": (lo.get("_source_meta") or {}).get("board_id"),
                            "winner_image": (hi.get("_source_meta") or {}).get(img_key),
                            "loser_image": (lo.get("_source_meta") or {}).get(img_key),
                        }
                        bucket.append(pair)
                        if pair["same_l2"]:
                            strict_bucket.append(pair)

    _dump_jsonl(out_dir / "pcb_judge_preferences.jsonl", pcb_prefs)
    _dump_jsonl(out_dir / "sch_judge_preferences.jsonl", sch_prefs)
    _dump_jsonl(out_dir / "pcb_judge_preferences_same_l2.jsonl", pcb_prefs_same_l2)
    _dump_jsonl(out_dir / "sch_judge_preferences_same_l2.jsonl", sch_prefs_same_l2)

    pcb_pair_keys = {(p["winner_id"], p["loser_id"]) for p in pcb_prefs}
    sch_pair_keys = {(p["winner_id"], p["loser_id"]) for p in sch_prefs}
    pcb_same_l2_keys = {(p["winner_id"], p["loser_id"]) for p in pcb_prefs_same_l2}
    sch_same_l2_keys = {(p["winner_id"], p["loser_id"]) for p in sch_prefs_same_l2}
    opposite_all = len(pcb_pair_keys & {(b, a) for a, b in sch_pair_keys})
    opposite_same_l2 = len(pcb_same_l2_keys & {(b, a) for a, b in sch_same_l2_keys})

    summary = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_paired_records": len(paired_records),
        "wave_counts": dict(Counter(r["_wave"] for r in paired_records)),
        "l2_distribution": dict(Counter(r["topology_category_l2"] for r in paired_records).most_common()),
        "pcb_mean_raw": round(statistics.mean([float(r["pcb_grade_overall"]) for r in paired_records]), 3) if paired_records else 0.0,
        "sch_mean_raw": round(statistics.mean([float(r["sch_grade_overall"]) for r in paired_records]), 3) if paired_records else 0.0,
        "scheme_mean": round(statistics.mean([float(r["scheme_engineering_grade"]) for r in paired_records]), 3) if paired_records else 0.0,
        "pcb_tiers": dict(Counter(r.get("pcb_tier") for r in paired_records)),
        "sch_tiers": dict(Counter(r.get("sch_tier") for r in paired_records)),
        "pcb_preference_pairs": len(pcb_prefs),
        "sch_preference_pairs": len(sch_prefs),
        "pcb_preference_pairs_same_l2": len(pcb_prefs_same_l2),
        "sch_preference_pairs_same_l2": len(sch_prefs_same_l2),
        "pcb_sch_opposite_direction_pairs": {
            "all_family_grouped": opposite_all,
            "strict_same_l2": opposite_same_l2,
        },
        "cross_worker_calibration": cal_report,
        "shards": shard_stats,
    }
    (out_dir / "cross_worker_calibration_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
