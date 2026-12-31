# -*- coding: utf-8 -*-
r"""Stage & Verify Production Pure-Permissive (`Apache-2.0`) RAG Packs into `E:\oxme\apache2\rag\`.

Produces BOTH:
  - **Production Lite Curated Packs (`~5 MB`)**:
      * `apache2/rag/distilled-rag-pack.v4.lite.json`  (`max_per_l2=20` schemes + submodules + top-250 balanced project_schemes)
      * `apache2/rag/seed-modules.v4.lite.json`        (`board_proven` gold blueprint modules only)
      * `apache2/rag/recurring_pitfalls_v4.lite.json`  (top-1500 highest-support pitfalls)
  - **Full Pure-Permissive Packs**:
      * `apache2/rag/distilled-rag-pack.v4.json`       (`max_per_l2=54`, full 1,158-board library)
      * `apache2/rag/seed-modules.v4.json`             (all 3,361 deterministic blueprint modules)
      * `apache2/rag/pgix_v3_labels.jsonl`             (all 9,123 verified PGIX + Sense role labels)
      * `apache2/rag/recurring_pitfalls_v4.json`       (all 35,647 pitfalls)
  - **Unified Contract Manifest**:
      * `apache2/rag/manifest.json` (`oxme.rag-manifest.v1`, `suite_version=4.0.0`, SHA-256 + counts + zero-leak proof)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (str(OXME_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
import export_v4_rag_packs as EXP  # noqa: E402
from distill_pitfalls import select_balanced_lite_pitfalls  # noqa: E402

APACHE2_RAG_DIR = OXME_ROOT / "apache2" / "rag"
SUITE_VERSION = "1.1.0"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(p: Path, txt: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(txt, encoding="utf-8")
    os.replace(tmp, p)


def _select_top_per_l2(rows: List[Dict[str, Any]], max_per_l2: int) -> List[Dict[str, Any]]:
    by_l2: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_l2[str(r.get("l2_category") or "unknown")].append(r)
    out: List[Dict[str, Any]] = []
    for l2 in sorted(by_l2):
        grp = sorted(
            by_l2[l2],
            key=lambda x: (-float((x.get("scores") or {}).get("composite") or 0.0), str(x.get("id") or "")),
        )
        out.extend(grp[:max_per_l2])
    out.sort(key=lambda x: (-float((x.get("scores") or {}).get("composite") or 0.0), str(x.get("id") or "")))
    return out


def _select_balanced_projects(rows: List[Dict[str, Any]], max_total: int = 250) -> List[Dict[str, Any]]:
    """Domain-balanced top composite whole-board project schemes for Lite pack."""
    by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        dom = str(r.get("application_domain") or "general").split("_")[0]
        by_dom[dom].append(r)
    for dom in by_dom:
        by_dom[dom].sort(
            key=lambda x: (-float((x.get("scores") or {}).get("composite") or 0.0), str(x.get("id") or ""))
        )
    # Round-robin top boards across domain buckets sorted by best score
    dom_order = sorted(
        by_dom.keys(),
        key=lambda d: -float((by_dom[d][0].get("scores") or {}).get("composite") or 0.0),
    )
    picked: List[Dict[str, Any]] = []
    idx = 0
    while len(picked) < max_total:
        added_any = False
        for d in dom_order:
            if idx < len(by_dom[d]):
                picked.append(by_dom[d][idx])
                added_any = True
                if len(picked) >= max_total:
                    break
        if not added_any:
            break
        idx += 1
    picked.sort(key=lambda x: (-float((x.get("scores") or {}).get("composite") or 0.0), str(x.get("id") or "")))
    return picked


def stage_all(
    max_per_l2_lite: int = 20,
    max_projects_lite: int = 250,
    max_pitfalls_lite: int = 240,
    min_pitfall_support_lite: int = 3,
    suite_version: str = SUITE_VERSION,
) -> Dict[str, Any]:
    APACHE2_RAG_DIR.mkdir(parents=True, exist_ok=True)
    exp_root = P.V4_EXPORTS_DIR
    full_rag_src = exp_root / "rag_v4" / "distilled-rag-pack.v4.json"
    full_seed_src = exp_root / "seed_modules_v4" / "seed-modules.v4.candidate.json"
    full_pgix_src = exp_root / "pgix_v3" / "pgix_v3_labels.jsonl"
    full_pit_src = exp_root / "lessons_candidates" / "recurring_pitfalls_v4.json"
    sum_src = exp_root / "export_summary.json"

    for p in (full_rag_src, full_seed_src, full_pgix_src, full_pit_src):
        if not p.is_file():
            raise FileNotFoundError(f"Missing export artifact: {p}; run export_v4_rag_packs.py first.")

    export_sum = json.loads(sum_src.read_text(encoding="utf-8")) if sum_src.is_file() else {}
    assert export_sum.get("permissive_only_verified") is True, "Refusing to stage non-permissive RAG export into apache2/rag!"
    assert export_sum.get("zero_competitor_verified") is True, "Refusing to stage un-sanitized RAG export!"

    # 1. Load full distilled pack & build Lite (~5 MB, max_per_l2=20, top-250 balanced project_schemes)
    full_pack = json.loads(full_rag_src.read_text(encoding="utf-8"))
    lite_schemes = _select_top_per_l2(full_pack["schemes"], max_per_l2=max_per_l2_lite)
    lite_submods = _select_top_per_l2(full_pack["submodules"], max_per_l2=max_per_l2_lite)
    lite_projs = _select_balanced_projects(full_pack["project_schemes"], max_total=max_projects_lite)

    lite_pack = {
        "meta": {
            "schema_version": "4.1.0",
            "suite_version": suite_version,
            "pack_id": f"oxme-v{suite_version}-distilled-sch-pcb-rag-lite-l2x{max_per_l2_lite}",
            "license": "Apache-2.0",
            "pure_permissive_verified": True,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "generator": "src/data_ops/v4_project_annot/stage_apache2_rag.py",
            "sources": full_pack["meta"]["sources"],
            "quality_gates": {
                **full_pack["meta"]["quality_gates"],
                "max_per_l2": max_per_l2_lite,
                "max_project_schemes": max_projects_lite,
            },
            "stats": {
                "schemes_retained": len(lite_schemes),
                "submodules_retained": len(lite_submods),
                "project_schemes_retained": len(lite_projs),
                "l2_categories_schemes": len({r["l2_category"] for r in lite_schemes}),
                "l2_categories_submodules": len({r["l2_category"] for r in lite_submods}),
                "domain_counts_schemes": dict(Counter(r["domain"] for r in lite_schemes)),
                "domain_counts_submodules": dict(Counter(r["domain"] for r in lite_submods)),
            },
            "sanitization": {"verified_zero_competitor": True, "competitor_hits": 0, "local_path_hits": 0},
        },
        "schemes": lite_schemes,
        "submodules": lite_submods,
        "project_schemes": lite_projs,
    }
    lite_pack_txt = json.dumps(lite_pack, ensure_ascii=False)
    EXP._assert_zero_leak(lite_pack_txt, "distilled-rag-pack.lite.json")
    lite_rag_dst = APACHE2_RAG_DIR / "distilled-rag-pack.lite.json"
    _atomic_write_text(lite_rag_dst, lite_pack_txt)

    # 2. Copy full distilled pack (verify zero-leak)
    full_rag_txt = full_rag_src.read_text(encoding="utf-8")
    EXP._assert_zero_leak(full_rag_txt, "distilled-rag-pack.json")
    full_rag_dst = APACHE2_RAG_DIR / "distilled-rag-pack.json"
    _atomic_write_text(full_rag_dst, full_rag_txt)

    # 3. Seed modules (Full + Lite board_proven gold)
    full_seeds = json.loads(full_seed_src.read_text(encoding="utf-8"))
    lite_seeds = [m for m in full_seeds if m.get("trust_level") == "board_proven"]
    lite_seed_txt = json.dumps(lite_seeds, ensure_ascii=False)
    EXP._assert_zero_leak(lite_seed_txt, "seed-modules.lite.json")
    lite_seed_dst = APACHE2_RAG_DIR / "seed-modules.lite.json"
    _atomic_write_text(lite_seed_dst, lite_seed_txt)

    full_seed_dst = APACHE2_RAG_DIR / "seed-modules.json"
    shutil.copy2(full_seed_src, full_seed_dst)

    # 4. PGIX labels
    full_pgix_dst = APACHE2_RAG_DIR / "pgix_labels.jsonl"
    shutil.copy2(full_pgix_src, full_pgix_dst)

    # 5. Recurring pitfalls (Full clustered + Lite high-density balanced cards, strictly support >= min_pitfall_support_lite)
    full_pits = json.loads(full_pit_src.read_text(encoding="utf-8"))
    lite_pits = select_balanced_lite_pitfalls(
        full_pits, max_total=max_pitfalls_lite, min_support=min_pitfall_support_lite
    )
    lite_pit_txt = json.dumps(lite_pits, indent=2, ensure_ascii=False)
    EXP._assert_zero_leak(lite_pit_txt, "recurring-pitfalls.lite.json")
    lite_pit_dst = APACHE2_RAG_DIR / "recurring-pitfalls.lite.json"
    _atomic_write_text(lite_pit_dst, lite_pit_txt)

    full_pit_dst = APACHE2_RAG_DIR / "recurring-pitfalls.json"
    shutil.copy2(full_pit_src, full_pit_dst)

    # Remove legacy .v4. filenames from apache2/rag/ so only version-free canonical artifacts remain
    for stale in (
        "distilled-rag-pack.v4.lite.json",
        "distilled-rag-pack.v4.json",
        "seed-modules.v4.lite.json",
        "seed-modules.v4.json",
        "recurring_pitfalls_v4.lite.json",
        "recurring_pitfalls_v4.json",
        "pgix_v3_labels.jsonl",
    ):
        sp = APACHE2_RAG_DIR / stale
        if sp.is_file():
            sp.unlink()

    # 6. Build unified manifest.json
    def _entry(p: Path, role: str, counts: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "file": p.name,
            "role": role,
            "bytes": p.stat().st_size,
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
            "sha256": _sha256(p),
            "counts": counts,
        }

    manifest = {
        "contract": "oxme.rag-manifest.v1",
        "suite_version": suite_version,
        "license_zone": "apache2",
        "license": "Apache-2.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pure_permissive_verified": True,
        "zero_competitor_verified": True,
        "source_valid_projects": int(export_sum.get("annotations_valid_v41") or len(full_pack["project_schemes"])),
        "source_subcircuits_total": int(export_sum.get("subcircuits_total") or 0),
        "recommended_production_lite": [
            "distilled-rag-pack.lite.json",
            "seed-modules.lite.json",
            "recurring-pitfalls.lite.json",
        ],
        "artifacts": [
            _entry(
                lite_rag_dst,
                "distilled_rag_lite",
                {
                    "schemes": len(lite_schemes),
                    "submodules": len(lite_submods),
                    "project_schemes": len(lite_projs),
                    "l2_categories": len({r["l2_category"] for r in lite_schemes}),
                    "max_per_l2": max_per_l2_lite,
                },
            ),
            _entry(
                full_rag_dst,
                "distilled_rag_full",
                {
                    "schemes": len(full_pack["schemes"]),
                    "submodules": len(full_pack["submodules"]),
                    "project_schemes": len(full_pack["project_schemes"]),
                    "l2_categories": len({r["l2_category"] for r in full_pack["schemes"]}),
                    "max_per_l2": full_pack["meta"]["quality_gates"].get("max_per_l2", 54),
                },
            ),
            _entry(lite_seed_dst, "seed_modules_lite", {"modules": len(lite_seeds), "trust_level": "board_proven"}),
            _entry(full_seed_dst, "seed_modules_full", {"modules": len(full_seeds)}),
            _entry(full_pgix_dst, "pgix_v3_labels", {"subcircuits": sum(1 for _ in full_pgix_dst.open(encoding="utf-8"))}),
            _entry(
                lite_pit_dst,
                "recurring_pitfalls_lite",
                {
                    "pitfalls": len(lite_pits),
                    "by_kind": dict(Counter(p.get("kind", "") for p in lite_pits)),
                    "min_project_support": min((int(p.get("project_support", 0)) for p in lite_pits), default=0),
                    "max_project_support": max((int(p.get("project_support", 0)) for p in lite_pits), default=0),
                },
            ),
            _entry(
                full_pit_dst,
                "recurring_pitfalls_full",
                {
                    "pitfalls": len(full_pits),
                    "by_kind": dict(Counter(p.get("kind", "") for p in full_pits)),
                },
            ),
        ],
    }
    man_p = APACHE2_RAG_DIR / "manifest.json"
    _atomic_write_text(man_p, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"[STAGED APACHE2 RAG v{suite_version}] -> {APACHE2_RAG_DIR}")
    for a in manifest["artifacts"]:
        print(f"  {a['file']:36s} | {a['size_mb']:6.2f} MB | {a['counts']} | sha256={a['sha256'][:12]}...")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage pure-permissive Full + Lite RAG packs into apache2/rag/.")
    ap.add_argument("--max-per-l2-lite", type=int, default=20)
    ap.add_argument("--max-projects-lite", type=int, default=250)
    ap.add_argument("--max-pitfalls-lite", type=int, default=240)
    ap.add_argument("--min-pitfall-support-lite", type=int, default=3)
    ap.add_argument("--suite-version", type=str, default=SUITE_VERSION)
    args = ap.parse_args()
    stage_all(
        max_per_l2_lite=args.max_per_l2_lite,
        max_projects_lite=args.max_projects_lite,
        max_pitfalls_lite=args.max_pitfalls_lite,
        min_pitfall_support_lite=args.min_pitfall_support_lite,
        suite_version=args.suite_version,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
