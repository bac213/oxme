# -*- coding: utf-8 -*-
r"""Build two 100%-disjoint pure-permissive (Apache-2.0 Zone 1) flagship annotation manifests:
  1. `v2_flagship_codex_manifest.json`      -> Codex (`gpt-6.3-astra`): heavy AD26 + ultra-large KiCad flagships
  2. `v2_flagship_gemini_web_manifest.json` -> Free Gemini Web (Tasks Neon High): disjoint medium/large flagships

Enforces:
  - Strict Zone 1 permissive SPDX whitelist (ZERO GPL/LGPL/SA/NC/OHL-S/W)
  - Strict exclusion of all v1.0.0 `annotations/` and all existing `annotations_v2_expansion/`
  - Suspicious fixture / library-showcase filter
  - Near-duplicate revision collapsing & per-repo diversity caps
  - Mathematical disjointness assertions & workspace file verification
"""
from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(r"E:\oxme\datasets\v4_project_corpus")
SRC_ANNOT = Path(r"E:\oxme\src\data_ops\v4_project_annot")
if str(SRC_ANNOT) not in sys.path:
    sys.path.insert(0, str(SRC_ANNOT))

ALLOWED_SPDX = {
    "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "BSD-3-Clause-Clear",
    "ISC", "CC-BY-4.0", "CC0-1.0", "Unlicense", "WTFPL", "0BSD", "Zlib",
    "BSL-1.0", "CERN-OHL-P-2.0", "MIT-0", "BlueOak-1.0.0", "NCSA",
}

SUSP_RE = re.compile(
    r"(better_erc|master[-_]?lib|library|template|crossformat|demo[-_]?lib|"
    r"footprint|symbol[-_]?lib|tutorial|loetuebung|boardwright|heibench|"
    r"example[-_]?proj|test[-_]?board[-_]?dummy)",
    re.I,
)


def is_suspicious(p: Dict[str, Any]) -> str | None:
    pid = p["project_id"]
    repo = str(p.get("repo") or "")
    n_ics = int(p.get("n_ics") or 0)
    n_comps = int(p.get("n_comps") or 0)
    # IC-only array / footprint showcase with almost no passives
    if n_ics >= 8 and (n_comps - n_ics) < 5:
        return "no_passives_ic_array"
    # Tiny-component huge-sheet ERC test
    if int(p.get("n_sch_imgs") or 0) >= 8 and n_comps < 30:
        return "erc_or_empty_sheets"
    if SUSP_RE.search(repo) or SUSP_RE.search(pid):
        if "worthleychristopher" in repo.lower():
            return None
        return "suspicious_name"
    return None


def is_flagship(p: Dict[str, Any]) -> bool:
    return (
        int(p.get("copper_layers") or 2) >= 4
        or int(p.get("n_ics") or 0) >= 3
        or int(p.get("n_sch_imgs") or 0) >= 2
        or int(p.get("n_comps") or 0) >= 60
    )


def complexity_score(p: Dict[str, Any]) -> float:
    return (
        int(p.get("copper_layers") or 2) * 35.0
        + int(p.get("n_ics") or 0) * 18.0
        + int(p.get("n_sch_imgs") or 0) * 24.0
        + min(int(p.get("n_comps") or 0), 600) * 0.65
    )


def family_key(p: Dict[str, Any]) -> str:
    """Normalize board name to collapse minor hardware revisions (2v0..2v5, 1v0..1v4, Issue-2/3B/4B, etc.)."""
    pid = p["project_id"]
    repo = str(p.get("repo") or "").lower()
    cad = str(p.get("cad_source") or "").lower()

    # Cross-repo identical retro clones by same owner
    if "zx-spectrum-48k" in repo or "zx_spectrum" in pid.lower():
        return f"{cad}::{repo.split('/')[0]}::zx_spectrum_48k"

    body = pid.split("__", 1)[-1].lower()
    # Strip trailing 8-char or 4-char hex disambiguators
    body = re.sub(r"__[0-9a-f]{8}$", "", body)
    body = re.sub(r"_[0-9a-f]{4}$", "", body)
    # Strip trailing revision tokens: _2v5, _1v4, _v2, _r1_2, _r2_1, _rev1, _00, _01, _g1/_g2, _g/_s
    body = re.sub(r"[_-](\d+v\d+|v\d+(\.\d+)?|r\d+[_.]\d+([_-][a-z]\d?)?|rev[_-]?\d+[a-z]?)$", "", body)
    body = re.sub(r"[_-](0\d|g\d|s\d|[gs])$", "", body)
    # InertialSense IG_r3_0_G / IG_r1_2_G2 -> collapse IG revisions
    if "inertialsense" in repo and "_ig_" in body:
        body = body.split("_ig_")[0] + "_ig"
    return f"{cad}::{repo}::{body}"


def dedup_and_cap(items: List[Dict[str, Any]], max_per_repo: int) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    stats = Counter()
    # 1) Collapse identical revision families: keep highest complexity (tiebreak: lexicographically latest project_id so 2v5 beats 2v4!)
    by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in items:
        by_fam[family_key(p)].append(p)

    fam_winners: List[Dict[str, Any]] = []
    for fam, grp in by_fam.items():
        grp_sorted = sorted(grp, key=lambda x: (complexity_score(x), x["project_id"]), reverse=True)
        fam_winners.append(grp_sorted[0])
        if len(grp_sorted) > 1:
            stats["rev_dedup_dropped"] += len(grp_sorted) - 1

    # 2) Cap per repo (keep highest complexity distinct boards)
    by_repo: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in fam_winners:
        by_repo[str(p.get("repo") or p["project_id"])].append(p)

    kept: List[Dict[str, Any]] = []
    for repo, grp in by_repo.items():
        grp_sorted = sorted(grp, key=lambda x: (complexity_score(x), x["project_id"]), reverse=True)
        kept.extend(grp_sorted[:max_per_repo])
        if len(grp_sorted) > max_per_repo:
            stats["repo_cap_dropped"] += len(grp_sorted) - max_per_repo

    kept.sort(key=lambda x: (complexity_score(x), x["project_id"]), reverse=True)
    return kept, dict(stats)


def interleave_cad(ad26_list: List[Dict[str, Any]], kicad_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    i, j = 0, 0
    while i < len(ad26_list) or j < len(kicad_list):
        if i < len(ad26_list):
            out.append(ad26_list[i])
            i += 1
        if j < len(kicad_list):
            out.append(kicad_list[j])
            j += 1
    return out


def verify_workspace(pid: str) -> bool:
    ws = ROOT / "workspaces" / pid
    imgs = list((ws / "images").glob("*.png")) if (ws / "images").is_dir() else []
    return (ws / "TASK.md").is_file() and (ws / "ground_truth.json").is_file() and len(imgs) >= 2


def main() -> int:
    v1_done = {p.stem for p in (ROOT / "annotations").glob("*.json")}
    v2_done = {p.stem for p in (ROOT / "annotations_v2_expansion").rglob("*.json")}
    already = v1_done | v2_done

    ad26_m = json.loads((ROOT / "v2_expansion_ad26_manifest.json").read_text(encoding="utf-8"))
    kicad_m = json.loads((ROOT / "v2_expansion_kicad_manifest.json").read_text(encoding="utf-8"))

    drop_reasons = Counter()

    def filter_pool(raw_list: List[Dict[str, Any]], cad: str) -> List[Dict[str, Any]]:
        out = []
        for p in raw_list:
            pid = p["project_id"]
            if pid in already:
                drop_reasons[f"{cad}:already_annotated"] += 1
                continue
            spdx = str(p.get("license_spdx") or "")
            if spdx not in ALLOWED_SPDX:
                drop_reasons[f"{cad}:spdx_excluded({spdx})"] += 1
                continue
            susp = is_suspicious(p)
            if susp:
                drop_reasons[f"{cad}:{susp}"] += 1
                continue
            if not is_flagship(p):
                drop_reasons[f"{cad}:small_board"] += 1
                continue
            if not verify_workspace(pid):
                drop_reasons[f"{cad}:workspace_missing"] += 1
                continue
            p_copy = dict(p)
            p_copy["complexity_score"] = round(complexity_score(p_copy), 1)
            out.append(p_copy)
        return out

    ad26_elig = filter_pool(ad26_m.get("projects", []), "ad26")
    kicad_elig = filter_pool(kicad_m.get("projects", []), "kicad")

    ad26_dedup, ad26_dstats = dedup_and_cap(ad26_elig, max_per_repo=4)
    kicad_dedup, kicad_dstats = dedup_and_cap(kicad_elig, max_per_repo=2)

    print(f"[AD26]  elig={len(ad26_elig)} -> dedup={len(ad26_dedup)} ({ad26_dstats})")
    print(f"[KiCad] elig={len(kicad_elig)} -> dedup={len(kicad_dedup)} ({kicad_dstats})")
    print("[DROPPED]", dict(drop_reasons))

    # Split cleanly by engine strength (100% disjoint!):
    # - Codex (`gpt-6.3-astra`): heavy AD26 flagships + ultra-large KiCad flagships
    # - Free Gemini Web (Tasks Neon High): remaining medium/large AD26 + medium/large KiCad (1-5 sheets sweet spot)
    codex_ad26, gemini_ad26 = [], []
    for p in ad26_dedup:
        if (
            int(p.get("n_sch_imgs") or 0) >= 2
            or int(p.get("n_ics") or 0) >= 6
            or int(p.get("copper_layers") or 2) >= 4
            or int(p.get("n_comps") or 0) >= 100
        ):
            codex_ad26.append(p)
        else:
            gemini_ad26.append(p)

    codex_kicad, gemini_kicad = [], []
    for p in kicad_dedup:
        if (
            int(p.get("copper_layers") or 2) >= 6
            or int(p.get("n_ics") or 0) >= 8
            or int(p.get("n_sch_imgs") or 0) >= 5
            or int(p.get("n_comps") or 0) >= 180
        ):
            codex_kicad.append(p)
        else:
            gemini_kicad.append(p)

    codex_list = interleave_cad(codex_ad26, codex_kicad)
    gemini_list = interleave_cad(gemini_ad26, gemini_kicad)

    # Hard mathematical safety assertions
    c_ids = [p["project_id"] for p in codex_list]
    g_ids = [p["project_id"] for p in gemini_list]
    assert len(c_ids) == len(set(c_ids)), "Duplicate in Codex queue!"
    assert len(g_ids) == len(set(g_ids)), "Duplicate in Gemini Web queue!"
    assert set(c_ids).isdisjoint(set(g_ids)), "Overlap between Codex and Gemini Web!"
    assert (set(c_ids) | set(g_ids)).isdisjoint(already), "Overlap with already-annotated boards!"
    for p in codex_list + gemini_list:
        assert p["license_spdx"] in ALLOWED_SPDX, f"SPDX violation: {p}"

    codex_doc = {
        "schema": "oxme.v2_flagship_manifest.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "license_zone": "apache2_permissive_only",
        "assigned_engine": "codex_gpt_6_3_astra_v42",
        "task_label": "V2_FLAGSHIP_CODEX",
        "count": len(codex_list),
        "by_cad": dict(Counter(p["cad_source"] for p in codex_list)),
        "by_spdx": dict(Counter(p["license_spdx"] for p in codex_list)),
        "projects": codex_list,
    }
    gemini_doc = {
        "schema": "oxme.v2_flagship_manifest.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "license_zone": "apache2_permissive_only",
        "assigned_engine": "gemini_web_tasks_neon_v42",
        "task_label": "V2_FLAGSHIP_GEMINI_WEB",
        "count": len(gemini_list),
        "by_cad": dict(Counter(p["cad_source"] for p in gemini_list)),
        "by_spdx": dict(Counter(p["license_spdx"] for p in gemini_list)),
        "projects": gemini_list,
    }

    codex_path = ROOT / "v2_flagship_codex_manifest.json"
    gemini_path = ROOT / "v2_flagship_gemini_web_manifest.json"
    codex_path.write_text(json.dumps(codex_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    gemini_path.write_text(json.dumps(gemini_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[SAVED] Codex queue      : {len(codex_list):3d} boards | {codex_doc['by_cad']} -> {codex_path.name}")
    print(f"        SPDX             : {codex_doc['by_spdx']}")
    print("        Top 10 Codex:")
    for i, p in enumerate(codex_list[:10], 1):
        print(f"          {i:2d}. [{p['cad_source']:5s}] L{p.get('copper_layers',2):2d} S{p.get('n_sch_imgs',0):2d} IC{p.get('n_ics',0):2d} C{p.get('n_comps',0):4d} | {p['project_id'][:52]} ({p['license_spdx']})")

    print(f"\n[SAVED] Gemini Web queue : {len(gemini_list):3d} boards | {gemini_doc['by_cad']} -> {gemini_path.name}")
    print(f"        SPDX             : {gemini_doc['by_spdx']}")
    print("        Top 10 Gemini Web:")
    for i, p in enumerate(gemini_list[:10], 1):
        print(f"          {i:2d}. [{p['cad_source']:5s}] L{p.get('copper_layers',2):2d} S{p.get('n_sch_imgs',0):2d} IC{p.get('n_ics',0):2d} C{p.get('n_comps',0):4d} | {p['project_id'][:52]} ({p['license_spdx']})")

    # Smoke test gemini_web_bridge.build_packet on first 3 Gemini Web boards
    import gemini_web_bridge as gwb
    print("\n[SMOKE TEST] gemini_web_bridge.build_packet on top 3 Gemini Web boards:")
    for p in gemini_list[:3]:
        pkt = gwb.build_packet(p)
        print(f"  OK {p['project_id'][:46]:46s} | pages={pkt['pdf_pages']} pdf={pkt['pdf_kb']:.0f}KB gt={pkt['gt_txt_kb']:.1f}KB")

    print("\n[ALL ASSERTIONS PASSED] 100% pure-permissive, 0 overlap with v1/v2, 0 overlap between Codex and Gemini Web!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
