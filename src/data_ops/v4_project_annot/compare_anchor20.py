# -*- coding: utf-8 -*-
r"""Anchor-20 Multi-Engine Calibration, Admission Gate & Ruler v2.0 Registry Builder.

Evaluates any completed engine folder under `datasets/v4_project_corpus/annotations_anchor20/<engine_tag>/`
against the frozen reference ruler (default: `agy_gemini_neon_high_v42` — flagship `Gemini Neon (High)` under
official renders + Rubric v4.2!), AND chain-links historical v4.1 engines (`codex_astra`, `agy_v41`,
`codex_62sol`, `gemini_web_v41`) onto `Ruler v2.0` via non-trap AD26/KiCad real-wired Anchor-20 boards.

Writes `E:\oxme\apache2\datasets\engine_calibration_registry.json` (`oxme.calib-registry.v2`).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (str(OXME_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
import run_cross_audit as CA  # noqa: E402

ANCHOR20_MANIFEST = OXME_ROOT / "apache2" / "datasets" / "calibration_anchor_20.json"
BENCH40_MANIFEST = OXME_ROOT / "apache2" / "benchmarks" / "oxme_eda_bench_40.json"
ANCHOR20_OUT_ROOT = P.V4_CORPUS_DIR / "annotations_anchor20"
REGISTRY_OUT = OXME_ROOT / "apache2" / "datasets" / "engine_calibration_registry.json"


def _load_json(p: Path) -> Optional[Dict[str, Any]]:
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _avg_sch(doc: Dict[str, Any]) -> Optional[float]:
    shs = doc.get("schematic_sheets") or []
    gs = [float(s["sch_grade"]) for s in shs if isinstance(s, dict) and s.get("sch_grade") is not None]
    return round(sum(gs) / len(gs), 3) if gs else None


def _pcb_grade(doc: Dict[str, Any]) -> Optional[float]:
    pb = doc.get("pcb_board_audit") or {}
    return float(pb["pcb_grade"]) if pb.get("pcb_grade") is not None else None


def _ic_maps(doc: Dict[str, Any]) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, float]]:
    l2, pgix, schm = {}, {}, {}
    for s in doc.get("anchor_subcircuits") or []:
        if not isinstance(s, dict):
            continue
        ref = str(s.get("anchor_ic_ref") or "").upper()
        if not ref:
            continue
        if s.get("topology_l2"):
            l2[ref] = str(s["topology_l2"])
        if s.get("pgix_family"):
            pgix[ref] = str(s["pgix_family"])
        if s.get("scheme_engineering_grade") is not None:
            schm[ref] = float(s["scheme_engineering_grade"])
    return l2, pgix, schm


def _eval_pair(
    cand_docs: Dict[str, Dict[str, Any]],
    ref_docs: Dict[str, Dict[str, Any]],
    anchor_items: List[Dict[str, Any]],
    skip_traps_for_sch: bool = False,
    skip_jlc: bool = False,
) -> Dict[str, Any]:
    pcb_x, pcb_y = [], []
    sch_x, sch_y = [], []
    scheme_x, scheme_y = [], []
    l2_ok = l2_tot = 0
    pg_ok = pg_tot = 0
    ic_cov_got = ic_cov_gt = 0
    trap_results = []
    fp_results = []
    per_board = []

    for item in anchor_items:
        pid = item["project_id"]
        if skip_jlc and item["cad_source"] == "jlc":
            continue
        cd = cand_docs.get(pid)
        rd = ref_docs.get(pid)
        if cd:
            gt_ics = int(item.get("active_ics") or 0)
            if gt_ics > 0:
                ic_cov_got += min(gt_ics, len(cd.get("anchor_subcircuits") or []))
                ic_cov_gt += gt_ics
        if not cd or not rd:
            continue

        cp, rp = _pcb_grade(cd), _pcb_grade(rd)
        cs, rs = _avg_sch(cd), _avg_sch(rd)
        if cp is not None and rp is not None:
            pcb_x.append(cp)
            pcb_y.append(rp)
        if cs is not None and rs is not None and not (skip_traps_for_sch and item.get("is_net_port_trap")):
            sch_x.append(cs)
            sch_y.append(rs)

        cl2, cpg, csc = _ic_maps(cd)
        rl2, rpg, rsc = _ic_maps(rd)
        for ref in sorted(set(cl2) & set(rl2)):
            l2_tot += 1
            if cl2[ref] == rl2[ref]:
                l2_ok += 1
        for ref in sorted(set(cpg) & set(rpg)):
            pg_tot += 1
            if cpg[ref] == rpg[ref]:
                pg_ok += 1
        for ref in sorted(set(csc) & set(rsc)):
            scheme_x.append(csc[ref])
            scheme_y.append(rsc[ref])

        if item.get("is_net_port_trap"):
            shs = cd.get("schematic_sheets") or []
            min_sf = min((s["sch_rubric"]["signal_flow_clarity"] for s in shs), default=2)
            has_tag = any(
                "net_port_explosion" in str(d).lower() or "unwired" in str(d).lower()
                for s in shs for d in (s.get("sch_defects") or [])
            )
            trap_results.append({
                "project_id": pid,
                "cand_sch": cs,
                "ref_sch": rs,
                "min_signal_flow_clarity": min_sf,
                "tagged_net_port": has_tag,
                "passed": bool(cs is not None and cs < 3.30 and min_sf == 0),
            })

        if item.get("is_fp_resistance_test"):
            shs = cd.get("schematic_sheets") or []
            has_tag = any(
                "net_port_explosion" in str(d).lower()
                for s in shs for d in (s.get("sch_defects") or [])
            )
            fp_results.append({
                "project_id": pid,
                "cand_sch": cs,
                "ref_sch": rs,
                "tagged_net_port": has_tag,
                "passed": bool((not has_tag) and (cs is not None and cs >= 3.30)),
            })

        per_board.append({
            "slot": item["slot"],
            "project_id": pid,
            "cad": item["cad_source"],
            "role": item["calib_role"],
            "cand_pcb": cp,
            "ref_pcb": rp,
            "cand_sch": cs,
            "ref_sch": rs,
        })

    pcb_fit = CA._fit_equating(pcb_x, pcb_y)
    sch_fit = CA._fit_equating(sch_x, sch_y)
    scheme_fit = CA._fit_equating(scheme_x, scheme_y)
    l2_acc = round(l2_ok / l2_tot, 4) if l2_tot else None
    pg_acc = round(pg_ok / pg_tot, 4) if pg_tot else None
    ic_cov_rate = round(ic_cov_got / ic_cov_gt, 4) if ic_cov_gt else None

    gates = {
        "pcb_rho_ok": bool((pcb_fit.get("spearman_rho") or 0) >= 0.75) if pcb_fit.get("n", 0) >= 5 else None,
        "sch_rho_ok": bool((sch_fit.get("spearman_rho") or 0) >= 0.75) if sch_fit.get("n", 0) >= 5 else None,
        "l2_ok": bool((l2_acc or 0) >= 0.80) if l2_tot >= 10 else None,
        "pgix_ok": bool((pg_acc or 0) >= 0.85) if pg_tot >= 10 else None,
        "ic_cov_ok": bool((ic_cov_rate or 0) >= 0.85) if ic_cov_gt >= 20 else None,
        "traps_ok": all(t["passed"] for t in trap_results) if trap_results else None,
        "fp_ok": all(t["passed"] for t in fp_results) if fp_results else None,
    }
    admitted = all(v is True for v in gates.values() if v is not None) if any(v is not None for v in gates.values()) else False

    return {
        "n_boards": len(per_board),
        "n_completed_cand": len(cand_docs),
        "ic_coverage": {"covered": ic_cov_got, "gt_total": ic_cov_gt, "rate": ic_cov_rate},
        "pcb": pcb_fit,
        "sch": sch_fit,
        "scheme": scheme_fit,
        "l2_agreement": {"matched": l2_ok, "total": l2_tot, "rate": l2_acc},
        "pgix_agreement": {"matched": pg_ok, "total": pg_tot, "rate": pg_acc},
        "anti_net_port_traps": trap_results,
        "fp_resistance_tests": fp_results,
        "gates": gates,
        "admitted": admitted,
        "per_board": per_board,
    }


def _collect_historical_v41_docs(anchor_ids: List[str]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Gather existing v4.1 primary + cross-audit annotations by historical engine family."""
    by_fam: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    audit_dir = P.V4_CORPUS_DIR / "annotations_cross_audit"
    for pid in anchor_ids:
        # Primary annotation
        p = P.V4_ANNOTATIONS_DIR / f"{pid}.json"
        doc = _load_json(p)
        if doc:
            fam = CA._engine_family(doc.get("annotator_engine", ""))
            by_fam[f"hist_v41_{fam}"][pid] = doc
        # Cross-audit annotations
        for suf, fam in [
            (".astra_audit.json", "codex_astra"),
            (".agy_audit.json", "agy"),
            (".sol_audit.json", "codex_62sol"),
            (".gweb_audit.json", "gemini_web"),
        ]:
            ap = audit_dir / f"{pid}{suf}"
            adoc = _load_json(ap)
            if adoc:
                by_fam[f"hist_v41_{fam}"].setdefault(pid, adoc)
    return by_fam


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare Anchor-20 / OXME-EDA-Bench-40 engines against Ruler v2.0.")
    ap.add_argument("--suite", choices=("anchor20", "bench40", "hard20"), default="anchor20")
    ap.add_argument("--ref-engine", type=str, default="agy_gemini_neon_high_v42")
    ap.add_argument("--write-registry", action="store_true")
    args = ap.parse_args()

    manifest_p = BENCH40_MANIFEST if (args.suite in ("bench40", "hard20") and BENCH40_MANIFEST.is_file()) else ANCHOR20_MANIFEST
    anchor_doc = json.loads(manifest_p.read_text(encoding="utf-8"))
    anchor_items = anchor_doc["projects"]
    if args.suite == "hard20":
        anchor_items = [x for x in anchor_items if x.get("tier") == "hard_20"]
    anchor_ids = [x["project_id"] for x in anchor_items]

    # Load all v4.2 Anchor-20 engine folders
    v42_engines: Dict[str, Dict[str, Dict[str, Any]]] = {}
    if ANCHOR20_OUT_ROOT.is_dir():
        for d in sorted(ANCHOR20_OUT_ROOT.iterdir()):
            if not d.is_dir():
                continue
            docs = {}
            for pid in anchor_ids:
                obj = _load_json(d / f"{pid}.json")
                if obj:
                    docs[pid] = obj
            if docs:
                v42_engines[d.name] = docs

    ref_name = args.ref_engine
    if ref_name not in v42_engines:
        # Fallback to first available v4.2 engine if ref not finished yet
        if not v42_engines:
            print("No Anchor-20 engine outputs found yet.")
            return 1
        ref_name = next(iter(v42_engines))
        print(f"[INFO] Reference `{args.ref_engine}` not ready yet; temporarily comparing against `{ref_name}` ({len(v42_engines[ref_name])}/20).")

    n_tot = len(anchor_items)
    ref_docs = v42_engines[ref_name]
    print(f"=== OXME-{args.suite.upper()} CALIBRATION & BENCHMARK REPORT (Reference: {ref_name}, {len(ref_docs)}/{n_tot} boards) ===")

    # Print Reference own trap + IC coverage check
    ref_self = _eval_pair(ref_docs, ref_docs, anchor_items)
    print(
        f"\n[REFERENCE `{ref_name}`] boards={len(ref_docs)}/{n_tot} | ic_cov={ref_self['ic_coverage']} | "
        f"traps={[(t['project_id'][:24], t['cand_sch'], t['passed']) for t in ref_self['anti_net_port_traps']]} | "
        f"fp={[(t['project_id'][:24], t['cand_sch'], t['passed']) for t in ref_self['fp_resistance_tests']]}"
    )

    registry: Dict[str, Any] = {
        "contract": "oxme.calib-registry.v2",
        "suite": args.suite,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "anchor_manifest": str(manifest_p.relative_to(OXME_ROOT)).replace("\\", "/"),
        "reference_ruler": {
            "engine_tag": ref_name,
            "boards_completed": len(ref_docs),
            "ic_coverage": ref_self["ic_coverage"],
            "anti_net_port_traps": ref_self["anti_net_port_traps"],
            "fp_resistance_tests": ref_self["fp_resistance_tests"],
        },
        "v42_engines": {},
        "historical_v41_chain_link": {},
    }

    # 1. Evaluate all v4.2 engines against Reference
    for eng, docs in sorted(v42_engines.items()):
        if eng == ref_name:
            continue
        res = _eval_pair(docs, ref_docs, anchor_items, skip_traps_for_sch=False, skip_jlc=False)
        registry["v42_engines"][eng] = {k: v for k, v in res.items() if k != "per_board"}
        print(f"\n--- v4.2 ENGINE: `{eng}` (done={len(docs)}/{n_tot}, overlap={res['n_boards']}/{n_tot}) | ADMITTED={res['admitted']} ---")
        print(f"  IC_Cov: {res['ic_coverage']}")
        print(f"  PCB   : n={res['pcb'].get('n')} r={res['pcb'].get('pearson_r')} rho={res['pcb'].get('spearman_rho')} bias={res['pcb'].get('mean_bias_raw_minus_astra')} mae={res['pcb'].get('mae')} eq={res['pcb'].get('equating_linear')}")
        print(f"  SCH   : n={res['sch'].get('n')} r={res['sch'].get('pearson_r')} rho={res['sch'].get('spearman_rho')} bias={res['sch'].get('mean_bias_raw_minus_astra')} mae={res['sch'].get('mae')} eq={res['sch'].get('equating_linear')}")
        print(f"  Scheme: n={res['scheme'].get('n')} r={res['scheme'].get('pearson_r')} rho={res['scheme'].get('spearman_rho')} bias={res['scheme'].get('mean_bias_raw_minus_astra')} eq={res['scheme'].get('equating_linear')}")
        print(f"  L2={res['l2_agreement']} | PGIX={res['pgix_agreement']}")
        print(f"  Traps={res['anti_net_port_traps']} | FP={res['fp_resistance_tests']}")
        print(f"  Gates={res['gates']}")
        for row in res["per_board"]:
            print(f"    #{row['slot']:02d} [{row['cad']:5s}|{row['role']:24s}] PCB {row['cand_pcb']} vs {row['ref_pcb']} | SCH {row['cand_sch']} vs {row['ref_sch']} | {row['project_id'][:34]}")

    # 2. Chain-link historical v4.1 engines (AD26+KiCad non-trap real-wired boards ONLY!)
    hist = _collect_historical_v41_docs(anchor_ids)
    print("\n--- HISTORICAL v4.1 CHAIN-LINK TO RULER v2.0 (AD26+KiCad non-trap real-wired boards) ---")
    for hfam, hdocs in sorted(hist.items()):
        res = _eval_pair(hdocs, ref_docs, anchor_items, skip_traps_for_sch=True, skip_jlc=True)
        if res["n_boards"] == 0:
            continue
        registry["historical_v41_chain_link"][hfam] = {k: v for k, v in res.items() if k != "per_board"}
        print(
            f"  {hfam:22s} | overlap={res['n_boards']:2d} | "
            f"PCB r={res['pcb'].get('pearson_r')} rho={res['pcb'].get('spearman_rho')} bias={res['pcb'].get('mean_bias_raw_minus_astra')} | "
            f"SCH r={res['sch'].get('pearson_r')} rho={res['sch'].get('spearman_rho')} bias={res['sch'].get('mean_bias_raw_minus_astra')} | "
            f"L2={res['l2_agreement']['rate']} PGIX={res['pgix_agreement']['rate']}"
        )

    if args.write_registry:
        REGISTRY_OUT.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[WROTE REGISTRY] {REGISTRY_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
