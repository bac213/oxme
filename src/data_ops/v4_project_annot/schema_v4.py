# -*- coding: utf-8 -*-
r"""Golden `eda_project_v4.1` Schema & Strict Anti-Hallucination CAD Ground-Truth Validator.

One validated JSON file per EDA project (`E:\oxme\datasets\v4_project_corpus\annotations\<project_id>.json`)
cleanly feeds ALL 5 downstream neural training lines AND ALL 4 product RAG libraries in ONE Codex pass:
  Models:
    1. Draft-Judge v4   (anchored 6-item 0/1/2 sch_rubric -> deterministic 1.0-5.0 sch_grade + defects)
    2. Draft v3.5       (per-sheet semantic_blocks + verified signal_flow_direction)
    3. Sense / PGIX v3  (verified anchor_ic_ref + true 8-class pgix_family + 10-role passive audit)
    4. Macro v2.6       (board-level functional_modules + sch_to_pcb_alignment_notes)
    5. Micro-Judge/Flow (real whole-board PCB routing/decoupling audit + observability flags)
  Product RAG Libraries (zero second pass, 100% zero-competitor sanitized):
    A. Distilled Dual RAG (`schemes[]` + `submodules[]` + NEW whole-board `project_schemes[]`)
    B. PGIX v3 GNN Subcircuit Template Index (true `pgix_family` + verified passives + `pcb_grade`)
    C. Seed Modules v4 Blueprint Candidates (deterministic L1+L2+L3 synthesis with `ground_truth.json` pads/coords)
    D. Cross-Project Recurring Pitfalls & Guidelines Candidates (`lessons_candidates`)
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

SCHEMA_VERSION = "eda_project_v4.1"
SUPPORTED_SCHEMA_VERSIONS = frozenset({SCHEMA_VERSION})

# Canonical 28-class L2 topology taxonomy (mirrors `src/core/rag/src/taxonomy_l2.py`)
L2_TAXONOMY: Tuple[str, ...] = (
    # Power (6)
    "sync_buck_converter",
    "async_buck_converter",
    "boost_or_buck_boost",
    "ldo_linear_regulator",
    "power_mux_or_ideal_diode",
    "battery_charger_or_bms",
    # Audio & Analog (5)
    "audio_codec_or_dac_adc",
    "class_d_or_audio_amp",
    "opamp_filter_or_gain",
    "precision_adc_frontend",
    "analog_mux_or_reference",
    # Digital / MCU / Clock (4)
    "mcu_core_decoupling_xtal",
    "mcu_flash_or_memory_bus",
    "fpga_or_soc_power_io",
    "clock_gen_or_pll",
    # Interfaces & Protection (6)
    "usb_c_pd_or_esd",
    "usb_uart_or_hub_bridge",
    "ethernet_phy_or_poe",
    "can_rs485_fieldbus",
    "lvds_or_highspeed_diff",
    "i2c_spi_level_shift_io",
    # RF & Wireless (3)
    "rf_transceiver_matching",
    "rf_switch_or_lna_pa",
    "gnss_or_antenna_frontend",
    # Sensors & Actuators (4)
    "imu_or_mems_sensor",
    "env_temp_current_sensor",
    "motor_or_hbridge_driver",
    "led_or_relay_driver",
)
L2_SET = frozenset(L2_TAXONOMY)

# Canonical 7 PGIX families (plus "other_general" for ICs outside the 7 families so Codex NEVER mislabels!)
PGIX_FAMILIES: Tuple[str, ...] = (
    "audio_codec",
    "dcdc_buck_boost",
    "mcu_xtal_decoupling",
    "usb_esd_interface",
    "opamp_adc_frontend",
    "rf_matching_filter",
    "sensor_imu_power_mux",
    "other_general",
)
PGIX_SET = frozenset(PGIX_FAMILIES)

# Canonical 10 Sense passive role classes (exact `src/core/sense/src/schema.py` contract)
SENSE_ROLE_CLASSES: Tuple[str, ...] = (
    "hf_decoupling",
    "bulk_decoupling",
    "xtal_load_cap",
    "rc_lc_filter_feed",
    "diff_pair_leg",
    "diff_bridge_cap",
    "dcdc_power_loop",
    "esd_protection",
    "pull_bias_series",
    "other",
)
SENSE_ROLE_SET = frozenset(SENSE_ROLE_CLASSES)

SCH_RUBRIC_KEYS: Tuple[str, ...] = (
    "signal_flow_clarity",
    "block_grouping_cohesion",
    "power_gnd_symbol_hygiene",
    "label_net_readability",
    "wire_crossing_and_routing_cleanliness",
    "annotation_completeness",
)

PCB_RUBRIC_KEYS: Tuple[str, ...] = (
    "power_loop_and_decoupling",
    "ground_return_and_planes",
    "high_speed_or_analog_isolation",
    "routing_neatness_and_via_discipline",
    "thermal_and_mechanical_ergonomics",
    "silkscreen_and_dfm_hygiene",
)

SCHEME_RUBRIC_KEYS: Tuple[str, ...] = (
    "topology_soundness",
    "protection_and_margin",
    "peripheral_bom_completeness",
    "reusability_and_clarity",
)

ELECTRICAL_SPEC_KEYS: Tuple[str, ...] = (
    "vin_v",
    "vout_v",
    "current_or_power",
    "clock_or_freq",
    "protocol_or_interface",
    "key_ic_mpn",
)

TIERS = frozenset({"exemplar", "solid", "mediocre", "flawed"})
SIGNAL_FLOWS = frozenset({"left_to_right", "top_to_bottom", "radial", "mixed"})

# Keep ALL distilled prose 100% clean of CAD brand strings & file extensions (strict competition compliance)
_FORBIDDEN_BRAND_RE = re.compile(
    r"\b(kicad|altium|easyeda|lceda|ngspice|jlceda|eagle|orcad|allegro|protel|schdoc|pcbdoc)\b",
    re.IGNORECASE,
)


def rubric_to_grade(rubric: Dict[str, Any], keys: Tuple[str, ...]) -> float:
    """Deterministic anchored grade in [1.0, 5.0] from discrete 0/1/2 objective checks."""
    total = sum(int(rubric[k]) for k in keys)
    return round(1.0 + 4.0 * (float(total) / float(2 * len(keys))), 2)


def grade_to_tier(grade: float) -> str:
    if grade >= 4.20:
        return "exemplar"
    if grade >= 3.30:
        return "solid"
    if grade >= 2.30:
        return "mediocre"
    return "flawed"


def _check_rubric(
    rubric: Any,
    keys: Tuple[str, ...],
    grade: Any,
    tier: Any,
    ctx: str,
    errors: List[str],
    require_tier: bool = True,
) -> None:
    if not isinstance(rubric, dict):
        errors.append(f"{ctx}: rubric must be a dict with keys {list(keys)}")
        return
    missing = [k for k in keys if k not in rubric]
    if missing:
        errors.append(f"{ctx}: missing rubric keys {missing}")
        return
    for k in keys:
        v = rubric[k]
        if not isinstance(v, int) or isinstance(v, bool) or v not in (0, 1, 2):
            errors.append(f"{ctx}.rubric.{k}: must be integer in {{0, 1, 2}}, got {v!r}")
    if any(not isinstance(rubric[k], int) or isinstance(rubric[k], bool) or rubric[k] not in (0, 1, 2) for k in keys):
        return
    expected_g = rubric_to_grade(rubric, keys)
    try:
        g_val = float(grade)
    except Exception:
        errors.append(f"{ctx}: grade must be numeric, got {grade!r}")
        return
    denom = 2 * len(keys)
    if abs(g_val - expected_g) > 0.06:
        errors.append(
            f"{ctx}: grade={g_val:.2f} mismatches deterministic rubric formula {expected_g:.2f} "
            f"(1.0 + 4.0 * sum(rubric)/{denom})"
        )
    if require_tier:
        exp_tier = grade_to_tier(expected_g)
        if str(tier) not in TIERS:
            errors.append(f"{ctx}: tier={tier!r} not in {sorted(TIERS)}")
        elif str(tier) != exp_tier:
            errors.append(f"{ctx}: tier={tier!r} mismatches grade {expected_g:.2f} (expected {exp_tier!r})")


def _check_prose_field(val: Any, ctx: str, min_len: int, errors: List[str]) -> None:
    s = str(val or "").strip()
    if len(s) < min_len:
        errors.append(f"{ctx} is missing or too short (need >= {min_len} chars).")
    elif _FORBIDDEN_BRAND_RE.search(s):
        errors.append(f"{ctx} contains forbidden CAD brand term: {_FORBIDDEN_BRAND_RE.findall(s)}")


def _check_string_list_field(
    val: Any,
    ctx: str,
    min_items: int,
    max_items: int,
    errors: List[str],
) -> None:
    if not isinstance(val, list):
        errors.append(f"{ctx} must be a list of strings.")
        return
    cleaned = [str(x).strip() for x in val if str(x or "").strip()]
    if len(cleaned) < min_items:
        errors.append(f"{ctx} must contain at least {min_items} non-empty item(s), got {len(cleaned)}.")
    if len(cleaned) > max_items:
        errors.append(f"{ctx} should contain at most {max_items} item(s), got {len(cleaned)}.")
    for idx, s in enumerate(cleaned):
        if _FORBIDDEN_BRAND_RE.search(s):
            errors.append(f"{ctx}[{idx}] contains forbidden CAD brand term: {_FORBIDDEN_BRAND_RE.findall(s)}")


def validate_v4_annotation(
    annot: Dict[str, Any],
    ground_truth: Dict[str, Any],
) -> Tuple[bool, List[str], List[str]]:
    """Strictly validate a Codex `eda_project_v4.1` annotation against parsed CAD `ground_truth.json`.

    Returns `(ok, errors, warnings)`. Any hallucinated ref/sheet, rubric mismatch, missing RAG field,
    or CAD brand leak fails hard!
    """
    errors: List[str] = []
    warnings: List[str] = []

    if not isinstance(annot, dict):
        return False, ["Top-level JSON must be an object."], []

    if annot.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}, got {annot.get('schema_version')!r}")
    if annot.get("project_id") != ground_truth.get("project_id"):
        errors.append(f"project_id mismatch: got {annot.get('project_id')!r}, expected {ground_truth.get('project_id')!r}")

    # Authoritative ground-truth lookup sets
    gt_refs: Set[str] = {str(c["ref"]).strip() for c in ground_truth.get("components", []) if c.get("ref")}
    gt_nets: Set[str] = {str(n).strip() for n in ground_truth.get("nets", []) if n}
    gt_ic_refs: Set[str] = {str(ic["ref"]).strip() for ic in ground_truth.get("active_ics", []) if ic.get("ref")}
    gt_sheets: List[str] = [str(s["sheet_name"]).strip() for s in ground_truth.get("sheets", []) if s.get("sheet_name")]
    gt_sheet_set: Set[str] = set(gt_sheets)
    gt_sheet_stems: Set[str] = {Path(s).stem for s in gt_sheets}

    def _valid_ref(r: str) -> bool:
        return str(r).strip() in gt_refs

    def _valid_sheet(sn: str) -> bool:
        s = str(sn).strip()
        return (s in gt_sheet_set) or (Path(s).stem in gt_sheet_stems)

    # 1. project_architecture
    arch = annot.get("project_architecture")
    if not isinstance(arch, dict):
        errors.append("Missing or invalid `project_architecture` object.")
    else:
        _check_prose_field(arch.get("application_domain"), "project_architecture.application_domain", 4, errors)
        _check_prose_field(arch.get("system_summary_zh"), "project_architecture.system_summary_zh", 16, errors)
        _check_prose_field(arch.get("system_summary_en"), "project_architecture.system_summary_en", 16, errors)

        ptree = arch.get("power_tree")
        if not isinstance(ptree, list):
            errors.append("project_architecture.power_tree must be a list.")
        else:
            for i, node in enumerate(ptree):
                if not isinstance(node, dict):
                    errors.append(f"power_tree[{i}] must be a dict.")
                    continue
                src_ic = str(node.get("source_ic_ref") or "").strip()
                if src_ic and src_ic.upper() not in ("EXT", "CONN", "USB", "VIN", "BAT", "NONE") and not _valid_ref(src_ic):
                    errors.append(f"power_tree[{i}].source_ic_ref={src_ic!r} does NOT exist in ground_truth components!")
                for lr in node.get("loads_refs", []) or []:
                    if not _valid_ref(str(lr)):
                        errors.append(f"power_tree[{i}].loads_refs contains unknown ref {lr!r}!")

        fmods = arch.get("functional_modules")
        if not isinstance(fmods, list) or len(fmods) == 0:
            errors.append("project_architecture.functional_modules must be a non-empty list.")
        else:
            covered_refs: Set[str] = set()
            for i, fm in enumerate(fmods):
                if not isinstance(fm, dict):
                    errors.append(f"functional_modules[{i}] must be a dict.")
                    continue
                if not str(fm.get("module_name", "")).strip():
                    errors.append(f"functional_modules[{i}].module_name missing.")
                crefs = fm.get("component_refs", [])
                if not isinstance(crefs, list) or not crefs:
                    errors.append(f"functional_modules[{i}].component_refs must be a non-empty list.")
                else:
                    bad = [r for r in crefs if not _valid_ref(str(r))]
                    if bad:
                        errors.append(f"functional_modules[{i}].component_refs has hallucinated refs: {bad[:8]}")
                    covered_refs.update(str(r).strip() for r in crefs)
                for sn in fm.get("sheet_names", []) or []:
                    if gt_sheet_set and not _valid_sheet(str(sn)):
                        errors.append(f"functional_modules[{i}].sheet_names has unknown sheet {sn!r} (valid: {gt_sheets[:8]})")
            if gt_ic_refs:
                missed_ics = sorted(gt_ic_refs - covered_refs)
                if len(missed_ics) > max(2, int(0.35 * len(gt_ic_refs))):
                    warnings.append(f"functional_modules missed {len(missed_ics)}/{len(gt_ic_refs)} active ICs: {missed_ics[:6]}")

        buses = arch.get("cross_sheet_buses", [])
        if isinstance(buses, list):
            for i, b in enumerate(buses):
                if not isinstance(b, dict):
                    continue
                if gt_nets:
                    bad_nets = [n for n in (b.get("net_names") or []) if str(n).strip() not in gt_nets]
                    if bad_nets:
                        warnings.append(f"cross_sheet_buses[{i}] net names not exact match in PCB nets: {bad_nets[:5]}")

    # 2. schematic_sheets (MUST cover ALL rendered non-empty schematic sheets!)
    sch_list = annot.get("schematic_sheets")
    if not isinstance(sch_list, list) or len(sch_list) == 0:
        errors.append("schematic_sheets must be a non-empty list covering every schematic sheet in the project.")
    else:
        seen_sheets: Set[str] = set()
        for i, sh in enumerate(sch_list):
            if not isinstance(sh, dict):
                errors.append(f"schematic_sheets[{i}] must be a dict.")
                continue
            sn = str(sh.get("sheet_name", "")).strip()
            if not sn:
                errors.append(f"schematic_sheets[{i}].sheet_name is empty.")
            elif gt_sheet_set and not _valid_sheet(sn):
                errors.append(f"schematic_sheets[{i}].sheet_name={sn!r} not in project sheets {gt_sheets}")
            seen_sheets.add(sn)
            seen_sheets.add(Path(sn).stem)

            sflow = str(sh.get("signal_flow_direction", "")).strip()
            if sflow not in SIGNAL_FLOWS:
                errors.append(f"schematic_sheets[{i}].signal_flow_direction={sflow!r} not in {sorted(SIGNAL_FLOWS)}")

            _check_rubric(
                sh.get("sch_rubric"), SCH_RUBRIC_KEYS, sh.get("sch_grade"), sh.get("sch_tier"),
                f"schematic_sheets[{i}]({sn})", errors,
            )
            _check_prose_field(sh.get("visual_critique_sch"), f"schematic_sheets[{i}].visual_critique_sch", 12, errors)

            if "sch_defects" in sh and sh["sch_defects"] is not None:
                _check_string_list_field(sh["sch_defects"], f"schematic_sheets[{i}].sch_defects", 0, 12, errors)

            sblks = sh.get("semantic_blocks", [])
            if not isinstance(sblks, list):
                errors.append(f"schematic_sheets[{i}].semantic_blocks must be a list.")
            else:
                for bi, blk in enumerate(sblks):
                    if not isinstance(blk, dict):
                        errors.append(f"schematic_sheets[{i}].semantic_blocks[{bi}] must be a dict.")
                        continue
                    bad = [r for r in (blk.get("component_refs") or []) if not _valid_ref(str(r))]
                    if bad:
                        errors.append(f"schematic_sheets[{i}].semantic_blocks[{bi}] hallucinated refs: {bad[:8]}")

        req_sheets = [
            str(s["sheet_name"]).strip()
            for s in ground_truth.get("sheets", [])
            if not bool(s.get("is_cover_or_empty", False))
        ]
        missing_sh = [s for s in req_sheets if (s not in seen_sheets and Path(s).stem not in seen_sheets)]
        if missing_sh:
            errors.append(f"Zero-chunking violation: missed {len(missing_sh)} schematic sheet(s): {missing_sh}")

    # 3. pcb_board_audit
    pcb_a = annot.get("pcb_board_audit")
    if not isinstance(pcb_a, dict):
        errors.append("Missing or invalid `pcb_board_audit` object.")
    else:
        _check_rubric(
            pcb_a.get("pcb_rubric"), PCB_RUBRIC_KEYS, pcb_a.get("pcb_grade"), pcb_a.get("pcb_tier"),
            "pcb_board_audit", errors,
        )
        _check_prose_field(pcb_a.get("visual_critique_pcb"), "pcb_board_audit.visual_critique_pcb", 12, errors)
        _check_prose_field(pcb_a.get("sch_to_pcb_alignment_notes"), "pcb_board_audit.sch_to_pcb_alignment_notes", 12, errors)
        if "pcb_defects" in pcb_a and pcb_a["pcb_defects"] is not None:
            _check_string_list_field(pcb_a["pcb_defects"], "pcb_board_audit.pcb_defects", 0, 16, errors)
        obs_flags = pcb_a.get("pcb_observability_flags", [])
        if obs_flags is not None and not isinstance(obs_flags, list):
            errors.append("pcb_board_audit.pcb_observability_flags must be a list of strings.")

    # 4. anchor_subcircuits (real anchor_ic_ref + FULL RAG v4 scheme & submodule fields!)
    subs = annot.get("anchor_subcircuits")
    if not isinstance(subs, list):
        errors.append("anchor_subcircuits must be a list.")
    else:
        if len(gt_ic_refs) >= 1 and len(subs) == 0:
            errors.append(f"Project has {len(gt_ic_refs)} active ICs ({sorted(gt_ic_refs)[:5]}) but anchor_subcircuits is empty!")
        seen_anchor_refs: Set[str] = set()
        for i, sc in enumerate(subs):
            ctx = f"anchor_subcircuits[{i}]"
            if not isinstance(sc, dict):
                errors.append(f"{ctx} must be a dict.")
                continue
            aref = str(sc.get("anchor_ic_ref") or "").strip()
            if not aref or not _valid_ref(aref):
                errors.append(f"{ctx}.anchor_ic_ref={aref!r} is missing or not in ground_truth!")
            elif aref in seen_anchor_refs:
                errors.append(f"{ctx}: duplicate anchor_ic_ref={aref!r}")
            seen_anchor_refs.add(aref)

            l2 = str(sc.get("topology_l2", "")).strip()
            if l2 not in L2_SET:
                errors.append(f"{ctx}.topology_l2={l2!r} not in canonical 28 L2_TAXONOMY!")
            _check_prose_field(sc.get("fine_topology"), f"{ctx}.fine_topology", 4, errors)

            pfam = str(sc.get("pgix_family", "")).strip()
            if pfam not in PGIX_SET:
                errors.append(f"{ctx}.pgix_family={pfam!r} not in {list(PGIX_FAMILIES)}!")

            sn = str(sc.get("sheet_name", "")).strip()
            if sn and gt_sheet_set and not _valid_sheet(sn):
                errors.append(f"{ctx}.sheet_name={sn!r} not in project sheets {gt_sheets}")

            _check_rubric(
                sc.get("scheme_rubric"), SCHEME_RUBRIC_KEYS, sc.get("scheme_engineering_grade"), None,
                f"{ctx}({aref})", errors, require_tier=False,
            )

            kps = sc.get("key_passive_refs", [])
            if not isinstance(kps, list):
                errors.append(f"{ctx}.key_passive_refs must be a list.")
            else:
                for pi, kp in enumerate(kps):
                    if not isinstance(kp, dict):
                        errors.append(f"{ctx}.key_passive_refs[{pi}] must be {{ref, verified_role}}.")
                        continue
                    pref = str(kp.get("ref", "")).strip()
                    prole = str(kp.get("verified_role", "")).strip()
                    if not _valid_ref(pref):
                        errors.append(f"{ctx}.key_passive_refs[{pi}].ref={pref!r} hallucinated!")
                    if prole not in SENSE_ROLE_SET:
                        errors.append(f"{ctx}.key_passive_refs[{pi}].verified_role={prole!r} not in {list(SENSE_ROLE_CLASSES)}")

            # Full RAG `schemes[]` prose & electrical spec fields
            _check_prose_field(sc.get("subcircuit_title"), f"{ctx}.subcircuit_title", 6, errors)
            _check_prose_field(sc.get("core_ic_role"), f"{ctx}.core_ic_role", 8, errors)
            _check_prose_field(sc.get("power_rails_and_strategy"), f"{ctx}.power_rails_and_strategy", 8, errors)
            _check_prose_field(sc.get("key_peripheral_bom_pattern"), f"{ctx}.key_peripheral_bom_pattern", 8, errors)
            _check_prose_field(sc.get("protection_and_filtering"), f"{ctx}.protection_and_filtering", 6, errors)
            _check_prose_field(sc.get("applicable_scenarios"), f"{ctx}.applicable_scenarios", 6, errors)

            especs = sc.get("electrical_specs")
            if not isinstance(especs, dict):
                errors.append(f"{ctx}.electrical_specs must be a dict (keys from {list(ELECTRICAL_SPEC_KEYS)}; nulls allowed).")
            else:
                for ek, ev in especs.items():
                    if ev is not None and _FORBIDDEN_BRAND_RE.search(str(ev)):
                        errors.append(f"{ctx}.electrical_specs.{ek} contains forbidden CAD brand term.")

            # Full RAG `submodules[]` paired Sch+PCB rule fields
            _check_string_list_field(sc.get("sch_drawing_rules"), f"{ctx}.sch_drawing_rules", 1, 6, errors)
            _check_string_list_field(sc.get("pcb_layout_rules"), f"{ctx}.pcb_layout_rules", 1, 6, errors)
            _check_prose_field(sc.get("sch_to_pcb_mapping"), f"{ctx}.sch_to_pcb_mapping", 10, errors)
            _check_string_list_field(sc.get("review_pitfalls"), f"{ctx}.review_pitfalls", 1, 6, errors)

            _check_prose_field(sc.get("summary_zh"), f"{ctx}.summary_zh", 12, errors)
            _check_prose_field(sc.get("summary_en"), f"{ctx}.summary_en", 12, errors)

    return (len(errors) == 0), errors, warnings


def validate_files(annot_path: Path, gt_path: Path) -> Tuple[bool, List[str], List[str]]:
    annot_path = Path(annot_path)
    gt_path = Path(gt_path)
    try:
        annot = json.loads(annot_path.read_text(encoding="utf-8"))
    except Exception as e:
        return False, [f"Failed parsing JSON {annot_path}: {e}"], []
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    return validate_v4_annotation(annot, gt)
