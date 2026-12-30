"""Strict schema, weighted-rubric formula, tier-threshold & calibration validator for Wave 1 & Wave 2 Paired Sch+PCB outputs."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

RAG_LAB = Path(r"e:\rwkk\tools\pcb-rag-judge-lab")
sys.path.insert(0, str(RAG_LAB / "src"))
from taxonomy_l2 import L2_SET  # noqa: E402

PCB_WEIGHTS = {
    "compactness": 0.25,
    "current_flow_si_pi": 0.35,
    "symmetry_alignment": 0.20,
    "routability_fanout": 0.20,
}
SCH_WEIGHTS = {
    "signal_flow_clarity": 0.30,
    "power_gnd_discipline": 0.25,
    "whitespace_text_hygiene": 0.25,
    "wire_vs_label_balance": 0.20,
}

REQUIRED_KEYS = [
    "id",
    "family_auto",
    "fine_topology_type",
    "subcircuit_title",
    "pcb_subscores",
    "pcb_grade_overall",
    "pcb_tier",
    "sch_subscores",
    "sch_grade_overall",
    "sch_tier",
    "scheme_engineering_grade",
    "submodule_rag",
    "design_scheme_rag",
    "visual_critique_pcb",
    "visual_critique_sch",
    "label_audit_flags",
]

SUBMODULE_RAG_KEYS = [
    "sch_drawing_rules",
    "pcb_layout_rules",
    "sch_to_pcb_mapping",
    "review_pitfalls",
    "rag_summary_zh",
    "rag_summary_en",
]

DESIGN_SCHEME_RAG_KEYS = [
    "core_ic_role",
    "power_rails_and_strategy",
    "key_peripheral_bom_pattern",
    "protection_and_filtering",
    "applicable_scenarios",
    "scheme_summary_zh",
    "scheme_summary_en",
]

ELECTRICAL_SPECS_KEYS = [
    "vin_v",
    "vout_v",
    "current_or_power",
    "clock_or_freq",
    "protocol_or_interface",
    "key_ic_mpn",
]

REF_PAT = re.compile(r"(?<![A-Za-z0-9])[UCRLYJQDFMTP]\d+(?![A-Za-z0-9])")


def _expected_tier(grade: float) -> str:
    if grade >= 4.45:
        return "masterpiece"
    if grade >= 3.65:
        return "solid"
    if grade >= 2.65:
        return "mediocre"
    return "flawed"


def _is_half_step(val: float) -> bool:
    return 1.0 <= val <= 5.0 and abs(val * 2.0 - round(val * 2.0)) < 1e-6


def _check_score_block(
    rid: str,
    prefix: str,
    subscores: Any,
    overall: Any,
    tier: Any,
    weights: Dict[str, float],
    errors: List[str],
) -> float:
    if not isinstance(subscores, dict):
        errors.append(f"{rid}: {prefix}_subscores must be an object")
        return 0.0
    calc = 0.0
    ok_subs = True
    for k, w in weights.items():
        try:
            v = float(subscores[k])
        except Exception:
            errors.append(f"{rid}: missing/non-numeric {prefix}_subscores.{k}")
            ok_subs = False
            continue
        if not _is_half_step(v):
            errors.append(f"{rid}: {prefix}_subscores.{k}={v} must be in [1.0, 5.0] with 0.5 step")
            ok_subs = False
        calc += v * w

    try:
        g = float(overall)
    except Exception:
        errors.append(f"{rid}: {prefix}_grade_overall not numeric")
        return 0.0

    if not (1.0 <= g <= 5.0):
        errors.append(f"{rid}: {prefix}_grade_overall={g} out of [1.0, 5.0]")
    elif ok_subs and abs(g - calc) > 0.06:
        errors.append(f"{rid}: {prefix}_grade_overall={g:.2f} != weighted formula {calc:.2f}")

    exp_t = _expected_tier(g)
    got_t = str(tier or "").lower()
    if got_t != exp_t:
        errors.append(f"{rid}: {prefix}_tier='{got_t}' mismatches grade {g:.2f} (expected '{exp_t}')")
    return g


def _validate_calibration(shard: str, errors: List[str]) -> int:
    anchor_manifest = RAG_LAB / "shards" / "_calibration_anchors" / "manifest.json"
    cal_path = RAG_LAB / "outputs" / f"{shard}_calibration.json"
    if not anchor_manifest.exists():
        return 0
    expected = [it["id"] for it in json.loads(anchor_manifest.read_text(encoding="utf-8"))["items"]]
    if not cal_path.exists():
        errors.append(f"MISSING calibration file: {cal_path}")
        return 0
    try:
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"Invalid calibration JSON {cal_path}: {exc}")
        return 0
    recs = cal.get("anchors") if isinstance(cal, dict) else cal
    if not isinstance(recs, list):
        errors.append("Calibration file must contain list under 'anchors'")
        return 0
    by_id = {str(r.get("id", "")): r for r in recs if isinstance(r, dict)}
    ok = 0
    for aid in expected:
        if aid not in by_id:
            errors.append(f"Calibration missing anchor '{aid}'")
            continue
        r = by_id[aid]
        _check_score_block(f"cal:{aid}", "pcb", r.get("pcb_subscores"), r.get("pcb_grade_overall"), r.get("pcb_tier"), PCB_WEIGHTS, errors)
        _check_score_block(f"cal:{aid}", "sch", r.get("sch_subscores"), r.get("sch_grade_overall"), r.get("sch_tier"), SCH_WEIGHTS, errors)
        ok += 1
    return ok


def validate_shard(shard: str, wave: int = 1) -> int:
    manifest_path = RAG_LAB / "shards" / shard / "manifest.json"
    out_path = RAG_LAB / "outputs" / f"{shard}.jsonl"
    if not manifest_path.exists():
        print(f"FAIL: missing manifest {manifest_path}")
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_ids = [it["id"] for it in manifest["items"]]
    expected_set = set(expected_ids)

    is_w2 = wave >= 2 or shard.startswith("wave2_")
    errors: List[str] = []
    cal_ok = _validate_calibration(shard, errors)

    if not out_path.exists():
        errors.append(f"MISSING shard output: {out_path}")
        print(f"FAIL [{shard}] 0/{len(expected_ids)} | {len(errors)} errors:")
        for e in errors[:20]:
            print("  -", e)
        return 2

    seen: Dict[str, int] = {}
    pcb_grades, sch_grades, scheme_grades = [], [], []
    pcb_tiers: Dict[str, int] = {}
    sch_tiers: Dict[str, int] = {}
    sch_ref_hits = 0
    pcb_ref_hits = 0

    for lineno, line in enumerate(out_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception as exc:
            errors.append(f"L{lineno}: invalid JSON ({exc})")
            continue
        if not isinstance(rec, dict):
            errors.append(f"L{lineno}: not an object")
            continue
        rid = str(rec.get("id", ""))
        if rid not in expected_set:
            errors.append(f"L{lineno}: unknown id '{rid}'")
            continue
        if rid in seen:
            errors.append(f"L{lineno}: duplicate id '{rid}' (first at L{seen[rid]})")
            continue
        seen[rid] = lineno

        for k in REQUIRED_KEYS:
            if k not in rec:
                errors.append(f"{rid}: missing key '{k}'")

        if is_w2:
            l2 = str(rec.get("topology_category_l2", "")).strip().lower()
            if l2 not in L2_SET:
                errors.append(f"{rid}: topology_category_l2='{l2}' not in 28-class taxonomy")

        pg = _check_score_block(rid, "pcb", rec.get("pcb_subscores"), rec.get("pcb_grade_overall"), rec.get("pcb_tier"), PCB_WEIGHTS, errors)
        sg = _check_score_block(rid, "sch", rec.get("sch_subscores"), rec.get("sch_grade_overall"), rec.get("sch_tier"), SCH_WEIGHTS, errors)
        if pg > 0:
            pcb_grades.append(pg)
            t = str(rec.get("pcb_tier", "")).lower()
            pcb_tiers[t] = pcb_tiers.get(t, 0) + 1
        if sg > 0:
            sch_grades.append(sg)
            t = str(rec.get("sch_tier", "")).lower()
            sch_tiers[t] = sch_tiers.get(t, 0) + 1

        try:
            eg = float(rec.get("scheme_engineering_grade", -1))
            if not _is_half_step(eg):
                errors.append(f"{rid}: scheme_engineering_grade={eg} must be in [1.0, 5.0] with 0.5 step")
            else:
                scheme_grades.append(eg)
        except Exception:
            errors.append(f"{rid}: scheme_engineering_grade not numeric")

        sub_rag = rec.get("submodule_rag")
        if not isinstance(sub_rag, dict):
            errors.append(f"{rid}: submodule_rag must be object")
        else:
            for k in SUBMODULE_RAG_KEYS:
                if k not in sub_rag:
                    errors.append(f"{rid}: submodule_rag missing '{k}'")
            for lk in ("sch_drawing_rules", "pcb_layout_rules", "review_pitfalls"):
                val = sub_rag.get(lk)
                min_items = 3 if (is_w2 and lk == "pcb_layout_rules") else 2
                if not isinstance(val, list) or len(val) < min_items:
                    errors.append(f"{rid}: submodule_rag.{lk} needs >= {min_items} items")
                elif is_w2 and lk in ("sch_drawing_rules", "pcb_layout_rules"):
                    short_rules = [x for x in val if len(str(x).strip()) < 16]
                    if short_rules:
                        errors.append(f"{rid}: submodule_rag.{lk} has overly terse rule (<16 chars): {short_rules[0]!r}")
            if len(str(sub_rag.get("rag_summary_zh", "")).strip()) < 30:
                errors.append(f"{rid}: submodule_rag.rag_summary_zh too short (<30 chars)")

        sch_rag = rec.get("design_scheme_rag")
        if not isinstance(sch_rag, dict):
            errors.append(f"{rid}: design_scheme_rag must be object")
        else:
            for k in DESIGN_SCHEME_RAG_KEYS:
                if k not in sch_rag:
                    errors.append(f"{rid}: design_scheme_rag missing '{k}'")
            if is_w2:
                es = sch_rag.get("electrical_specs")
                if not isinstance(es, dict):
                    errors.append(f"{rid}: design_scheme_rag.electrical_specs must be object")
                else:
                    for ek in ELECTRICAL_SPECS_KEYS:
                        if ek not in es:
                            errors.append(f"{rid}: electrical_specs missing '{ek}'")
            if len(str(sch_rag.get("scheme_summary_zh", "")).strip()) < 30:
                errors.append(f"{rid}: design_scheme_rag.scheme_summary_zh too short (<30 chars)")

        min_crit = 40 if is_w2 else 25
        cpcb = str(rec.get("visual_critique_pcb", "")).strip()
        csch = str(rec.get("visual_critique_sch", "")).strip()
        if len(cpcb) < min_crit:
            errors.append(f"{rid}: visual_critique_pcb too short (<{min_crit} chars)")
        if len(csch) < min_crit:
            errors.append(f"{rid}: visual_critique_sch too short (<{min_crit} chars)")
        if REF_PAT.search(cpcb):
            pcb_ref_hits += 1
        if REF_PAT.search(csch):
            sch_ref_hits += 1

    missing = [iid for iid in expected_ids if iid not in seen]
    if missing:
        errors.append(f"MISSING {len(missing)}/{len(expected_ids)} items: {missing[:8]}")

    if is_w2 and seen and sch_ref_hits < int(len(seen) * 0.70):
        errors.append(f"Low schematic refDes grounding: only {sch_ref_hits}/{len(seen)} visual_critique_sch cite specific refDes (need >=70%)")

    if errors:
        print(f"FAIL [{shard}] {len(seen)}/{len(expected_ids)} items | cal={cal_ok}/3 | {len(errors)} errors:")
        for e in errors[:25]:
            print("  -", e)
        return 1

    pm = sum(pcb_grades) / max(1, len(pcb_grades))
    sm = sum(sch_grades) / max(1, len(sch_grades))
    em = sum(scheme_grades) / max(1, len(scheme_grades))
    print(
        f"PASS [{shard}] {len(seen)}/{len(expected_ids)} pairs | cal={cal_ok}/3 | "
        f"pcb_mean={pm:.2f} {pcb_tiers} | sch_mean={sm:.2f} {sch_tiers} | scheme_mean={em:.2f} | "
        f"refs(pcb={pcb_ref_hits},sch={sch_ref_hits})"
    )
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--wave", type=int, default=1)
    args = ap.parse_args()
    sys.exit(validate_shard(args.shard, wave=args.wave))


if __name__ == "__main__":
    main()
