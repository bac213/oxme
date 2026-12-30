# -*- coding: utf-8 -*-
r"""Unified Zero-Competitor Exporter for `v4_project_corpus` (`eda_project_v4.1`).

Deterministically synthesizes ALL isolated RAG libraries & downstream training indices from
validated `E:\oxme\datasets\v4_project_corpus\annotations\*.json` + `workspaces\*\ground_truth.json`
into `E:\oxme\datasets\v4_project_corpus\exports\` (NEVER touching `E:\rwkk` or legacy datasets):

  1. `rag_v4/design_scheme_rag_v4.jsonl`        (exact upstream format for `build-distilled-subcircuit-pack.mjs`)
  2. `rag_v4/paired_submodule_rag_v4.jsonl`     (exact upstream format for `build-distilled-subcircuit-pack.mjs`)
  3. `rag_v4/project_scheme_rag_v4.jsonl`       (NEW whole-board system architecture + power tree + cross-sheet buses)
  4. `rag_v4/distilled-rag-pack.v4.json`        (drop-in compatible `schema_version: 4.1.0` pack with hard zero-competitor assertion)
  5. `pgix_v3/pgix_v3_labels.jsonl`             (true Codex-verified `pgix_family` + `verified_role` + `pcb_grade` — zero regex pollution!)
  6. `seed_modules_v4/seed-modules.v4.candidate.json`
                                                (100% deterministic L1+L2+L3 templated blueprints `U$1/R$1/C$1` built directly from
                                                 `ground_truth.json` real pins, nets, passive values & relative (dx, dy, rot) geometry!)
  7. `lessons_candidates/recurring_pitfalls_v4.json`
                                                (cross-project deduplicated recurring schematic/PCB defects & pitfalls)
  8. `export_summary.json`                      (full quality, L2 coverage, CAD balance & zero-competitor audit receipt)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (str(OXME_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
import schema_v4 as S4  # noqa: E402
from distill_pitfalls import distill_recurring_pitfalls  # noqa: E402

# Unified Bench-40 (AGY Neon Ruler v2.0) linear equating for fair cross-engine RAG ranking
_CODEX_ASTRA_TO_NEON_RAG = {
    "pcb": (1.2174, -0.7676),
    "sch": (1.1746, -0.8291),
    "scheme": (1.3233, -1.0170),
}
_REG_KEY_BY_FAM_RAG = {
    "agy_helium": "agy_gemini_helium_high",
    "gemini_web": "gemini_web_tasks_neon_v42",
    "mistral_5_flash": "vibe_mistral_5_flash_max_v42",
}


def _rag_engine_family(eng: str) -> str:
    e = str(eng or "").lower()
    if "mistral_5_flash" in e or "mistral-5-flash" in e:
        return "mistral_5_flash"
    if e.startswith("gemini_web"):
        return "gemini_web"
    if e.startswith("agy"):
        return "agy_helium" if "helium" in e else "agy_neon"
    if "6_2_sol" in e or "6.2-sol" in e:
        return "codex_62sol"
    return "codex_astra"


def _load_rag_calibrator() -> Dict[str, Dict[str, Tuple[float, float]]]:
    cal: Dict[str, Dict[str, Tuple[float, float]]] = {
        "agy_neon": {"pcb": (1.0, 0.0), "sch": (1.0, 0.0), "scheme": (1.0, 0.0)},
        "codex_astra": dict(_CODEX_ASTRA_TO_NEON_RAG),
    }
    reg_p = P.RELEASE_APACHE2_DIR / "datasets" / "engine_calibration_registry.json"
    if reg_p.is_file():
        reg = json.loads(reg_p.read_text(encoding="utf-8")).get("v42_engines") or {}
        for fam, rkey in _REG_KEY_BY_FAM_RAG.items():
            robj = reg.get(rkey) or {}
            cal[fam] = {}
            for m in ("pcb", "sch", "scheme"):
                eq = (robj.get(m) or {}).get("equating_linear") or {}
                if "a" in eq and "b" in eq:
                    cal[fam][m] = (float(eq["a"]), float(eq["b"]))
                else:
                    cal[fam][m] = (1.0, 0.0)
    return cal


def _cal_grade(val: float, fam: str, metric: str, cal: Dict[str, Dict[str, Tuple[float, float]]]) -> float:
    a, b = cal.get(fam, {}).get(metric, (1.0, 0.0))
    return round(max(1.0, min(5.0, a * float(val) + b)), 2)

L2_TO_DOMAIN: Dict[str, str] = {
    "sync_buck_converter": "power",
    "async_buck_converter": "power",
    "boost_or_buck_boost": "power",
    "ldo_linear_regulator": "power",
    "battery_charger_or_bms": "power",
    "power_mux_or_ideal_diode": "power",
    "mcu_core_decoupling_xtal": "mcu_min",
    "mcu_flash_or_memory_bus": "mcu_min",
    "clock_gen_or_pll": "mcu_min",
    "fpga_or_soc_power_io": "mcu_min",
    "usb_c_pd_or_esd": "interface",
    "usb_uart_or_hub_bridge": "interface",
    "ethernet_phy_or_poe": "interface",
    "can_rs485_fieldbus": "interface",
    "lvds_or_highspeed_diff": "interface",
    "i2c_spi_level_shift_io": "interface",
    "opamp_filter_or_gain": "analog",
    "precision_adc_frontend": "analog",
    "analog_mux_or_reference": "analog",
    "audio_codec_or_dac_adc": "analog",
    "class_d_or_audio_amp": "analog",
    "rf_transceiver_matching": "rf",
    "rf_switch_or_lna_pa": "rf",
    "gnss_or_antenna_frontend": "rf",
    "env_temp_current_sensor": "sensor",
    "imu_or_mems_sensor": "sensor",
    "motor_or_hbridge_driver": "driver",
    "led_or_relay_driver": "driver",
}

_COMPETITOR_EXT_RE = re.compile(r"[A-Za-z0-9_.\-/\\]*\.(?:kicad_[a-z0-9_]+|schdoc|pcbdoc|prjpcb|epro2?)", re.IGNORECASE)
_COMPETITOR_WORD_RE = re.compile(
    r"\b(?:kicad|altium|easyeda|lceda|jlceda|ngspice|eagle|orcad|allegro|protel|schdoc|pcbdoc)\b",
    re.IGNORECASE,
)
_COMPETITOR_ANY_RE = re.compile(r"(?:kicad|altium|easyeda|lceda|jlceda|schdoc|pcbdoc)", re.IGNORECASE)
_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"',;)\]}>]+")
_POSIX_PATH_RE = re.compile(r"/(?:home|Users|mnt|var|tmp|opt|root)/[^\s\"',;)\]}>]+")
_URL_RE = re.compile(r"https?://[^\s\"',;)\]}>]+", re.IGNORECASE)
_SMD_PKG_RE = re.compile(r"^(?:[RCLDF]|LED|CP|FB|Fuse|Ferrite)[_-](\d{4})(?:_\d{4}Metric)?$", re.IGNORECASE)
_PWR_NET_RE = re.compile(r"^(GND|AGND|DGND|PGND|VSS|VEE|EARTH|0V|VCC|VDD|VBUS|VBAT|VIN|\+?\d+V\d*|\d+V\d*|3V3|5V|12V|24V|1V8|1V2|1V1)", re.IGNORECASE)


def sanitize_text(raw: Any) -> str:
    if raw is None:
        return ""
    s = str(raw)
    s = _COMPETITOR_EXT_RE.sub("[schematic]", s)
    s = _WIN_PATH_RE.sub("", s)
    s = _POSIX_PATH_RE.sub("", s)
    s = _URL_RE.sub("", s)
    s = _COMPETITOR_WORD_RE.sub("", s)
    s = _COMPETITOR_ANY_RE.sub("", s)
    s = re.sub(r"[ \t]{2,}", " ", s).strip()
    return s


def deep_sanitize(obj: Any) -> Any:
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, list):
        return [deep_sanitize(x) for x in obj]
    if isinstance(obj, dict):
        return {k: deep_sanitize(v) for k, v in obj.items() if v is not None}
    return obj


def normalize_pkg(raw: Any) -> str:
    s = sanitize_text(raw)
    if not s:
        return ""
    m = _SMD_PKG_RE.match(s)
    if m:
        return m.group(1)
    m2 = re.match(r"^(.+?)_\d{4}Metric$", s, re.IGNORECASE)
    if m2:
        return re.sub(r"^[RCLD]_", "", m2.group(1))
    return s[:48]


def clean_net_name(raw: Any) -> str:
    s = sanitize_text(raw)
    if not s or re.match(r"^unconnected-\(", s, re.IGNORECASE):
        return ""
    m = re.match(r"^Net-\(([^)]+)\)$", s, re.IGNORECASE)
    if m:
        return re.sub(r"[^A-Za-z0-9_+-]+", "_", m.group(1)).strip("_")
    if "/" in s:
        parts = [p for p in s.split("/") if p]
        return parts[-1].strip() if parts else ""
    return s


def _norm_hash(s: str) -> str:
    return re.sub(r"[\s\-_.,:;()\[\]{}，。、；：（）【】]+", "", str(s or "").lower()).strip()


def _stable_id(prefix: str, project_id: str, extra: str = "") -> str:
    """Opaque zero-competitor ID derived via SHA-1 (zero CAD prefix or repo leakage)."""
    raw = f"{project_id}|{extra}"
    h = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{h}" + (f"_{re.sub(r'[^A-Za-z0-9]+', '', extra)[:12]}" if extra else "")


def _parse_passive_spec(ref: str, value: str, pkg: str) -> Optional[Dict[str, Any]]:
    r_up = ref.upper()
    if r_up.startswith("C"):
        kind = "capacitor"
    elif r_up.startswith("R") and not r_up.startswith("RN"):
        kind = "resistor"
    elif r_up.startswith("L") or r_up.startswith("FB"):
        kind = "inductor"
    else:
        return None
    val = sanitize_text(value)
    if not val:
        return None
    spec: Dict[str, Any] = {"kind": kind, "value": val}
    if pkg:
        spec["package"] = pkg
    v_m = re.search(r"(\d+(?:\.\d+)?\s*[kM]?V)\b", val, re.IGNORECASE)
    if v_m and kind == "capacitor":
        spec["voltage_min"] = v_m.group(1).replace(" ", "")
    d_m = re.search(r"\b(X7R|X5R|C0G|NP0|Y5V)\b", val, re.IGNORECASE)
    if d_m and kind == "capacitor":
        spec["dielectric"] = d_m.group(1).upper()
    t_m = re.search(r"(\d+(?:\.\d+)?%)", val)
    if t_m:
        spec["tolerance"] = t_m.group(1)
    return spec


def _synthesize_seed_module(
    proj_id: str,
    annot: Dict[str, Any],
    gt: Dict[str, Any],
    sc: Dict[str, Any],
    ic_gt: Dict[str, Any],
    sch_grade: float,
    pcb_grade: float,
) -> Optional[Dict[str, Any]]:
    """Deterministically synthesize a zero-hallucination L1+L2+L3 blueprint module from `ground_truth.json`."""
    scheme_g = float(sc.get("scheme_engineering_grade", 0.0))
    if pcb_grade < 3.6 or sch_grade < 3.6 or scheme_g < 4.0:
        return None
    comp_map = {str(c["ref"]).strip(): c for c in gt.get("components", []) if c.get("ref")}
    aref = str(sc["anchor_ic_ref"]).strip()
    ic_comp = comp_map.get(aref)
    if not ic_comp or not ic_comp.get("pads"):
        return None

    # Select anchor IC + verified key passives (up to 16 tightest peripherals)
    kp_refs = [str(kp["ref"]).strip() for kp in sc.get("key_passive_refs", []) if str(kp.get("ref", "")).strip() in comp_map]
    kp_refs = list(dict.fromkeys(r for r in kp_refs if r != aref))[:16]
    if len(kp_refs) < 2:
        return None

    # Map real refs -> canonical templated refs (U$1, C$1.., R$1.., L$1.., D$1..)
    ref_map: Dict[str, str] = {aref: "U$1"}
    prefix_counters: Counter[str] = Counter()
    for r in kp_refs:
        m = re.match(r"^([A-Za-z]+)", r)
        pfx = (m.group(1).upper() if m else "X")[:3]
        if pfx in ("U", "IC"):
            pfx = "U"
        prefix_counters[pfx] += 1
        ref_map[r] = f"{pfx}${prefix_counters[pfx]}"

    ic_x = float(ic_comp.get("x_mm") or 0.0)
    ic_y = float(ic_comp.get("y_mm") or 0.0)
    ic_layer = str(ic_comp.get("layer", "")).lower()
    ic_bot = ("bot" in ic_layer) or ("b.cu" in ic_layer)

    bp_comps: List[Dict[str, Any]] = []
    layout_hints: List[Dict[str, Any]] = []
    net_pins: Dict[str, List[str]] = defaultdict(list)
    role_map = {str(kp["ref"]).strip(): str(kp["verified_role"]) for kp in sc.get("key_passive_refs", [])}

    for orig_ref in [aref] + kp_refs:
        c = comp_map[orig_ref]
        tref = ref_map[orig_ref]
        pkg = normalize_pkg(c.get("footprint", ""))
        val = sanitize_text(c.get("value", ""))
        entry: Dict[str, Any] = {
            "ref": tref,
            "value": val,
            "pkg": pkg,
            "is_core": (orig_ref == aref),
        }
        if orig_ref == aref:
            entry["part"] = sanitize_text(sc.get("ic_part_number") or val)
        else:
            pspec = _parse_passive_spec(orig_ref, val, pkg)
            if pspec:
                entry["passive_spec"] = pspec
            if orig_ref in role_map:
                entry["note"] = role_map[orig_ref]
        bp_comps.append(entry)

        # L3 relative placement skeleton `(dx, dy, rotation, mirror)`
        cx = float(c.get("x_mm") or ic_x)
        cy = float(c.get("y_mm") or ic_y)
        c_layer = str(c.get("layer", "")).lower()
        c_bot = ("bot" in c_layer) or ("b.cu" in c_layer)
        layout_hints.append({
            "ref": tref,
            "dx": round(cx - ic_x, 2),
            "dy": round(cy - ic_y, 2),
            "rotation": round(float(c.get("rotation_deg") or 0.0), 1),
            "mirror": bool(c_bot != ic_bot),
        })

        for pd in c.get("pads") or []:
            n_clean = clean_net_name(pd.get("net", ""))
            pin = str(pd.get("pin", "")).strip()
            if n_clean and pin:
                net_pins[n_clean].append(f"{tref}.{pin}")

    # Keep nets with >= 2 endpoints inside the module OR named power/signal ports on the IC
    final_nets: Dict[str, List[str]] = {}
    ports: List[Dict[str, Any]] = []
    seen_ports: Set[str] = set()
    for net, eps in sorted(net_pins.items()):
        uniq_eps = list(dict.fromkeys(eps))
        if len(uniq_eps) >= 2:
            final_nets[net] = uniq_eps
        if _PWR_NET_RE.match(net) or (len(uniq_eps) == 1 and uniq_eps[0].startswith("U$1.") and not re.match(r"^N\d+$", net)):
            if net not in seen_ports and len(ports) < 12:
                seen_ports.add(net)
                ports.append({
                    "name": net,
                    "dir": "power" if _PWR_NET_RE.match(net) else "bidir",
                })
    if len(final_nets) < 2:
        return None

    l2 = str(sc["topology_l2"])
    dom = L2_TO_DOMAIN.get(l2, "other")
    especs = sc.get("electrical_specs") or {}
    in_rails = [sanitize_text(especs["vin_v"])] if especs.get("vin_v") else []
    out_rails = [sanitize_text(especs["vout_v"])] if especs.get("vout_v") else []
    ifaces = [x.strip() for x in re.split(r"[/,;|]+", sanitize_text(especs.get("protocol_or_interface", ""))) if x.strip()][:6]

    trust = "board_proven" if (pcb_grade >= 4.0 and sch_grade >= 4.0 and scheme_g >= 4.2) else "community_verified"
    mod_id = _stable_id(f"v4mod-{dom}", proj_id, aref)
    return deep_sanitize({
        "module_id": mod_id,
        "title": sc["subcircuit_title"],
        "domain": dom,
        "l2_category": l2,
        "fine_topology": sc["fine_topology"],
        "summary": sc["summary_zh"],
        "key_tradeoffs": "；".join(sc.get("review_pitfalls", [])[:3]),
        "input_rails": in_rails,
        "output_rails": out_rails,
        "interfaces": ifaces,
        "trust_level": trust,
        "source_type": "github_open_eda",
        "scores": {
            "scheme": scheme_g,
            "pcb": pcb_grade,
            "sch": sch_grade,
        },
        "blueprint": {
            "ports": ports,
            "components": bp_comps,
            "nets": final_nets,
            "design_notes": (sc.get("sch_drawing_rules", [])[:2] + sc.get("pcb_layout_rules", [])[:2]),
        },
        "layout_hints": layout_hints,
    })


def _build_tags(rec: Dict[str, Any]) -> List[str]:
    tags: List[str] = []
    seen: Set[str] = set()

    def add(t: str) -> None:
        c = re.sub(r"[^a-z0-9-]+", "", str(t or "").lower())
        if len(c) >= 2 and c not in ("or", "and", "the") and c not in seen:
            seen.add(c)
            tags.append(c)

    add(rec.get("domain", ""))
    for field in ("l2_category", "family", "fine_topology"):
        val = str(rec.get(field, ""))
        if val:
            if field == "l2_category":
                add(val.replace("_", "-"))
            for part in re.split(r"[_\s\-/]+", val):
                add(part)
    anc = rec.get("anchor_ic") or {}
    aval = str(anc.get("value", ""))
    if aval:
        norm = re.sub(r"[^a-z0-9]+", "", aval.lower())
        if len(norm) >= 3:
            add(norm)
        m = re.match(r"^([a-z]{2,6}\d{2,4})", norm)
        if m:
            add(m.group(1))
    es = rec.get("electrical_specs") or {}
    for tok in re.split(r"[\s/,;|]+", str(es.get("protocol_or_interface", ""))):
        add(tok)
    return tags[:18]


def _balance_and_dedup(records: List[Dict[str, Any]], max_per_l2: int) -> Tuple[List[Dict[str, Any]], int, int]:
    # Sort descending by composite score
    ordered = sorted(records, key=lambda r: (-float(r["scores"]["composite"]), str(r["id"])))
    seen_struct: Set[str] = set()
    seen_text: Set[str] = set()
    deduped: List[Dict[str, Any]] = []
    dropped_dup = 0

    for r in ordered:
        bom_sig = ",".join(sorted(str(b.get("value", "")).upper().replace(" ", "") for b in (r.get("bom_compact") or [])[:8] if b.get("value")))
        anc_v = _norm_hash((r.get("anchor_ic") or {}).get("value", ""))
        sfp = hashlib.sha1(f"{r['l2_category']}|{r.get('fine_topology','')}|{anc_v}|{bom_sig}".encode()).hexdigest()[:16]
        tfp = hashlib.sha1(f"{r['l2_category']}|{_norm_hash(r.get('title',''))}|{anc_v}".encode()).hexdigest()[:16]
        if sfp in seen_struct or tfp in seen_text:
            dropped_dup += 1
            continue
        seen_struct.add(sfp)
        seen_text.add(tfp)
        deduped.append(r)

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in deduped:
        groups[str(r.get("l2_category", "other"))].append(r)

    kept: List[Dict[str, Any]] = []
    dropped_cap = 0
    for l2, lst in groups.items():
        if len(lst) <= max_per_l2:
            kept.extend(lst)
            continue
        seen_div: Set[str] = set()
        primary, overflow = [], []
        for item in lst:
            dk = f"{item.get('fine_topology','')}|{_norm_hash((item.get('anchor_ic') or {}).get('value',''))}"
            if dk not in seen_div:
                seen_div.add(dk)
                primary.append(item)
            else:
                overflow.append(item)
        chosen = primary[:max_per_l2]
        if len(chosen) < max_per_l2:
            chosen.extend(overflow[: max_per_l2 - len(chosen)])
        dropped_cap += len(lst) - len(chosen)
        kept.extend(chosen)

    kept.sort(key=lambda r: (-float(r["scores"]["composite"]), str(r["id"])))
    return kept, dropped_dup, dropped_cap


def _assert_zero_leak(text: str, label: str) -> None:
    comp_hits = _COMPETITOR_ANY_RE.findall(text)
    path_hits = re.findall(r"(?:[A-Za-z]:\\|/home/|/Users/|/mnt/)", text)
    if comp_hits:
        raise RuntimeError(f"Zero-competitor assertion FAILED in {label}: {comp_hits[:10]}")
    if path_hits:
        raise RuntimeError(f"Zero-local-path assertion FAILED in {label}: {path_hits[:10]}")


def export_all(
    min_scheme_grade: float = 3.5,
    min_pcb_grade: float = 3.0,
    min_sch_grade: float = 3.0,
    max_per_l2: int = 54,
    permissive_only: bool = True,
) -> Dict[str, Any]:
    ann_dir = P.V4_ANNOTATIONS_DIR
    ws_dir = P.V4_WORKSPACES_DIR
    out_root = P.V4_EXPORTS_DIR
    rag_dir = out_root / "rag_v4"
    pgix_dir = out_root / "pgix_v3"
    seed_dir = out_root / "seed_modules_v4"
    less_dir = out_root / "lessons_candidates"
    for d in (rag_dir, pgix_dir, seed_dir, less_dir):
        d.mkdir(parents=True, exist_ok=True)

    lic_map: Dict[str, Dict[str, Any]] = {}
    lic_audit_p = P.V4_CORPUS_DIR / "license_audit_v4.json"
    if lic_audit_p.is_file():
        lic_map = json.loads(lic_audit_p.read_text(encoding="utf-8")).get("projects", {})
    elif permissive_only:
        raise FileNotFoundError(f"Missing {lic_audit_p}; run audit_and_filter_licenses.py before permissive-only export.")

    scheme_jsonl_rows: List[Dict[str, Any]] = []
    paired_jsonl_rows: List[Dict[str, Any]] = []
    project_scheme_rows: List[Dict[str, Any]] = []
    pgix_rows: List[Dict[str, Any]] = []
    seed_modules: List[Dict[str, Any]] = []
    raw_pitfall_events: List[Dict[str, Any]] = []
    rag_cal = _load_rag_calibrator()

    distilled_schemes_cand: List[Dict[str, Any]] = []
    distilled_submodules_cand: List[Dict[str, Any]] = []

    stats = {
        "annotations_scanned": 0,
        "annotations_valid_v41": 0,
        "annotations_skipped_invalid": 0,
        "annotations_skipped_non_permissive": 0,
        "cad_counts": Counter(),
        "subcircuits_total": 0,
        "l2_raw_counts": Counter(),
        "pgix_family_counts": Counter(),
    }

    for ann_p in sorted(ann_dir.glob("*.json")):
        stats["annotations_scanned"] += 1
        pid = ann_p.stem
        if permissive_only:
            lic_info = lic_map.get(pid)
            if not (lic_info and lic_info.get("is_permissive") is True):
                stats["annotations_skipped_non_permissive"] += 1
                continue
        gt_p = ws_dir / pid / "ground_truth.json"
        if not gt_p.is_file():
            stats["annotations_skipped_invalid"] += 1
            continue
        ok, errs, _ = S4.validate_files(ann_p, gt_p)
        if not ok:
            stats["annotations_skipped_invalid"] += 1
            continue

        annot = json.loads(ann_p.read_text(encoding="utf-8"))
        gt = json.loads(gt_p.read_text(encoding="utf-8"))
        stats["annotations_valid_v41"] += 1
        stats["cad_counts"][str(gt.get("cad_source", "unknown"))] += 1

        # Build fast GT lookup maps & Bench-40 calibrated scores (Ruler v2.0)
        eng_fam = _rag_engine_family(annot.get("annotator_engine", ""))
        ic_gt_map = {str(ic["ref"]).strip(): ic for ic in gt.get("active_ics", []) if ic.get("ref")}
        comp_gt_map = {str(c["ref"]).strip(): c for c in gt.get("components", []) if c.get("ref")}
        sheet_grade_map: Dict[str, Tuple[float, str]] = {}
        cal_sheet_grades: List[float] = []
        for sh in annot.get("schematic_sheets", []):
            sn = str(sh.get("sheet_name", "")).strip()
            cg = _cal_grade(float(sh["sch_grade"]), eng_fam, "sch", rag_cal)
            ct = str(sh["sch_tier"])
            if cg < 2.6:
                ct = "flawed"
            elif ct == "exemplar" and cg < 4.0:
                ct = "solid"
            pair = (cg, ct)
            cal_sheet_grades.append(cg)
            sheet_grade_map[sn] = pair
            sheet_grade_map[Path(sn).stem] = pair
        mean_sch_grade = round(sum(cal_sheet_grades) / max(1, len(cal_sheet_grades)), 2)
        mean_sch_tier = S4.grade_to_tier(mean_sch_grade)

        pcb_audit = annot["pcb_board_audit"]
        pcb_grade = _cal_grade(float(pcb_audit["pcb_grade"]), eng_fam, "pcb", rag_cal)
        pcb_tier = str(pcb_audit["pcb_tier"])
        if pcb_grade < 2.6:
            pcb_tier = "flawed"
        elif pcb_tier == "exemplar" and pcb_grade < 4.0:
            pcb_tier = "solid"

        # 1. Whole-Project System Scheme RAG record (NEW in v4!)
        arch = annot["project_architecture"]
        proj_rec_id = _stable_id("proj_v4", pid)
        proj_scheme_rec = deep_sanitize({
            "id": proj_rec_id,
            "application_domain": arch["application_domain"],
            "copper_layers": int(gt.get("copper_layers") or 2),
            "component_count": len(gt.get("components", [])),
            "active_ic_count": len(gt.get("active_ics", [])),
            "sheet_count": len(annot.get("schematic_sheets", [])),
            "scores": {
                "pcb": pcb_grade,
                "sch_mean": mean_sch_grade,
                "pcb_tier": pcb_tier,
                "sch_tier": mean_sch_tier,
                "composite": round(0.55 * pcb_grade + 0.45 * mean_sch_grade, 2),
            },
            "system_summary_zh": arch["system_summary_zh"],
            "system_summary_en": arch["system_summary_en"],
            "power_tree": arch.get("power_tree", []),
            "functional_modules": [
                {
                    "module_name": fm.get("module_name", ""),
                    "domain_type": fm.get("domain_type", ""),
                    "component_count": len(fm.get("component_refs", [])),
                    "placement_intent": fm.get("placement_intent", ""),
                }
                for fm in arch.get("functional_modules", [])
            ],
            "cross_sheet_buses": [
                {
                    "bus_name": b.get("bus_name", ""),
                    "signal_class": b.get("signal_class", ""),
                    "net_names": [clean_net_name(n) for n in (b.get("net_names") or []) if clean_net_name(n)][:12],
                }
                for b in arch.get("cross_sheet_buses", [])
            ],
            "sch_to_pcb_alignment_notes": pcb_audit["sch_to_pcb_alignment_notes"],
            "key_ics": [
                {"ref": ic["ref"], "value": sanitize_text(ic.get("value", "")), "pins": ic.get("pin_count", 0)}
                for ic in gt.get("active_ics", [])[:12]
            ],
        })
        project_scheme_rows.append(proj_scheme_rec)

        # Collect board-level defects for semantic cross-project lessons distiller
        for d in (pcb_audit.get("pcb_defects") or []):
            sd = sanitize_text(d)
            if len(sd) >= 10:
                raw_pitfall_events.append({"pid": pid, "kind": "pcb_defect", "l2": "", "text": sd})
        for sh in annot.get("schematic_sheets", []):
            for d in (sh.get("sch_defects") or []):
                sd = sanitize_text(d)
                if len(sd) >= 10:
                    raw_pitfall_events.append({"pid": pid, "kind": "sch_defect", "l2": "", "text": sd})

        # 2. Per-IC anchor_subcircuits -> schemes[] + submodules[] + PGIX v3 + Seed Modules v4
        for sc in annot.get("anchor_subcircuits", []):
            stats["subcircuits_total"] += 1
            aref = str(sc["anchor_ic_ref"]).strip()
            l2 = str(sc["topology_l2"]).strip()
            pfam = str(sc["pgix_family"]).strip()
            dom = L2_TO_DOMAIN.get(l2, "other")
            stats["l2_raw_counts"][l2] += 1
            stats["pgix_family_counts"][pfam] += 1

            sn = str(sc.get("sheet_name", "")).strip()
            sch_g, sch_t = sheet_grade_map.get(sn, sheet_grade_map.get(Path(sn).stem, (mean_sch_grade, mean_sch_tier)))
            eng_g = _cal_grade(float(sc["scheme_engineering_grade"]), eng_fam, "scheme", rag_cal)

            ic_gt = ic_gt_map.get(aref) or {}
            comp_gt = comp_gt_map.get(aref) or {}
            bb = comp_gt.get("bbox_mm")
            pkg_mm = [round(abs(bb[2] - bb[0]), 2), round(abs(bb[3] - bb[1]), 2)] if (isinstance(bb, list) and len(bb) == 4) else None
            anchor_ic_obj = deep_sanitize({
                "ref": aref,
                "value": sc.get("ic_part_number") or comp_gt.get("value", ""),
                "package": normalize_pkg(comp_gt.get("footprint", "")),
                "pin_count": int(ic_gt.get("pin_count") or comp_gt.get("pin_count") or 0),
                **({"pkg_mm": pkg_mm} if pkg_mm else {}),
            })

            # Ground-truth structured BOM around this IC
            gt_peers = ic_gt.get("connected_components") or []
            bom_compact = []
            for nb in gt_peers[:8]:
                item = {
                    "ref": nb.get("ref", ""),
                    "value": sanitize_text(nb.get("value", "")),
                    "pkg": normalize_pkg(nb.get("footprint", "")),
                }
                if nb.get("min_dist_mm") is not None:
                    item["dist_mm"] = round(float(nb["min_dist_mm"]), 2)
                if isinstance(nb.get("same_layer"), bool):
                    item["same_layer"] = nb["same_layer"]
                bom_compact.append(deep_sanitize(item))
            key_nets = [clean_net_name(n) for n in (ic_gt.get("all_nets") or []) if clean_net_name(n)][:12]
            pstats = ic_gt.get("placement_stats") or {}

            rec_id = _stable_id("v4", pid, aref)
            especs_clean = {
                k: sanitize_text(v)
                for k, v in (sc.get("electrical_specs") or {}).items()
                if v is not None and str(v).strip() and str(v).strip().lower() not in ("null", "none")
            }

            # Upstream JSONL rows (exact `build-distilled-subcircuit-pack.mjs` input contract!)
            scheme_jsonl_rows.append(deep_sanitize({
                "id": rec_id,
                "wave": 4,
                "family_auto": pfam,
                "topology_category_l2": l2,
                "fine_topology_type": sc["fine_topology"],
                "subcircuit_title": sc["subcircuit_title"],
                "scheme_engineering_grade": eng_g,
                "pcb_grade": pcb_grade,
                "sch_grade": sch_g,
                "core_ic_role": sc["core_ic_role"],
                "power_rails_and_strategy": sc["power_rails_and_strategy"],
                "key_peripheral_bom_pattern": sc["key_peripheral_bom_pattern"],
                "protection_and_filtering": sc["protection_and_filtering"],
                "applicable_scenarios": sc["applicable_scenarios"],
                "scheme_summary_zh": sc["summary_zh"],
                "scheme_summary_en": sc["summary_en"],
                "electrical_specs": especs_clean,
                "gt_bom_and_nets": {
                    "anchor_ic": anchor_ic_obj,
                    "structured_bom": bom_compact,
                    "sch_key_ics": [anchor_ic_obj.get("value", "")],
                    "sch_named_nets": key_nets,
                },
            }))

            paired_jsonl_rows.append(deep_sanitize({
                "id": rec_id,
                "wave": 4,
                "family_auto": pfam,
                "topology_category_l2": l2,
                "fine_topology_type": sc["fine_topology"],
                "subcircuit_title": sc["subcircuit_title"],
                "pcb_grade": pcb_grade,
                "pcb_tier": pcb_tier,
                "sch_grade": sch_g,
                "sch_tier": sch_t,
                "sch_drawing_rules": sc["sch_drawing_rules"],
                "pcb_layout_rules": sc["pcb_layout_rules"],
                "sch_to_pcb_mapping": sc["sch_to_pcb_mapping"],
                "review_pitfalls": sc["review_pitfalls"],
                "rag_summary_zh": sc["summary_zh"],
                "rag_summary_en": sc["summary_en"],
                "label_audit_flags": annot.get("label_audit_flags", []),
                "gt_topology": {
                    "anchor_ic": anchor_ic_obj,
                    "structured_bom": bom_compact,
                    "key_ic_nets": key_nets,
                    "placement_stats": pstats,
                },
            }))

            # Distilled pack candidates (with quality gates matching `build-distilled-subcircuit-pack.mjs`)
            if eng_g >= min_scheme_grade:
                comp_s = round(eng_g * 0.55 + sch_g * 0.25 + pcb_grade * 0.20, 2)
                srec = deep_sanitize({
                    "id": rec_id,
                    "domain": dom,
                    "family": pfam,
                    "l2_category": l2,
                    "fine_topology": sc["fine_topology"],
                    "title": sc["subcircuit_title"],
                    "scores": {"engineering": eng_g, "pcb": pcb_grade, "sch": sch_g, "composite": comp_s},
                    "anchor_ic": anchor_ic_obj,
                    "core_ic_role": sc["core_ic_role"],
                    "power_rails_and_strategy": sc["power_rails_and_strategy"],
                    "key_peripheral_bom_pattern": sc["key_peripheral_bom_pattern"],
                    "protection_and_filtering": sc["protection_and_filtering"],
                    "applicable_scenarios": sc["applicable_scenarios"],
                    "summary_zh": sc["summary_zh"],
                    "summary_en": sc["summary_en"],
                    **({"electrical_specs": especs_clean} if especs_clean else {}),
                    "bom_compact": bom_compact[:5],
                    "key_ics": [anchor_ic_obj["value"]] if anchor_ic_obj.get("value") else [],
                    "key_nets": key_nets[:8],
                })
                srec["tags"] = _build_tags(srec)
                distilled_schemes_cand.append(srec)

            if pcb_tier != "flawed" and sch_t != "flawed" and pcb_grade >= min_pcb_grade and sch_g >= min_sch_grade:
                tier_bonus = (0.25 if pcb_tier == "exemplar" else 0.0) + (0.15 if sch_t == "exemplar" else 0.0)
                comp_p = round(pcb_grade * 0.55 + sch_g * 0.45 + tier_bonus, 2)
                prec = deep_sanitize({
                    "id": rec_id,
                    "domain": dom,
                    "family": pfam,
                    "l2_category": l2,
                    "fine_topology": sc["fine_topology"],
                    "title": sc["subcircuit_title"],
                    "scores": {
                        "pcb": pcb_grade,
                        "sch": sch_g,
                        "composite": comp_p,
                        "pcb_tier": pcb_tier,
                        "sch_tier": sch_t,
                    },
                    "anchor_ic": anchor_ic_obj,
                    "sch_drawing_rules": sc["sch_drawing_rules"][:4],
                    "pcb_layout_rules": sc["pcb_layout_rules"][:5],
                    "sch_to_pcb_mapping": sc["sch_to_pcb_mapping"],
                    "review_pitfalls": sc["review_pitfalls"][:3],
                    "summary_zh": sc["summary_zh"],
                    "summary_en": sc["summary_en"],
                    "placement_stats": {
                        "owned_passives": int(pstats.get("total_owned_passives", 0)),
                        "same_layer_ratio": round(float(pstats.get("same_layer_ratio", 1.0)), 2),
                    },
                    "bom_compact": bom_compact[:5],
                    "key_nets": key_nets[:8],
                })
                prec["tags"] = _build_tags(prec)
                distilled_submodules_cand.append(prec)

            # 3. PGIX v3 verified label row (note: keeps real `project_id`/`raw_id` for internal training & index build!)
            pgix_rows.append({
                "project_id": pid,
                "raw_id": gt.get("raw_id", pid),
                "cad_source": gt.get("cad_source", ""),
                "anchor_ic_ref": aref,
                "ic_part_number": sc.get("ic_part_number", ""),
                "topology_l2": l2,
                "pgix_family": pfam,
                "pcb_grade": pcb_grade,
                "sch_grade": sch_g,
                "scheme_engineering_grade": eng_g,
                "verified_passives": sc.get("key_passive_refs", []),
                "placement_stats": pstats,
            })

            # 4. Deterministic Seed Module v4 blueprint candidate
            smod = _synthesize_seed_module(pid, annot, gt, sc, ic_gt, sch_g, pcb_grade)
            if smod is not None:
                seed_modules.append(smod)

            # 5. Collect review pitfalls for semantic distiller
            for pf in sc.get("review_pitfalls", []):
                spf = sanitize_text(pf)
                if len(spf) >= 10:
                    raw_pitfall_events.append({"pid": pid, "kind": "review_pitfall", "l2": l2, "text": spf})

    # Dedup & balance distilled pack
    kept_schemes, dup_s, cap_s = _balance_and_dedup(distilled_schemes_cand, max_per_l2)
    kept_submods, dup_p, cap_p = _balance_and_dedup(distilled_submodules_cand, max_per_l2)
    project_scheme_rows.sort(key=lambda r: (-float(r["scores"]["composite"]), str(r["id"])))

    distilled_pack = {
        "meta": {
            "schema_version": "4.1.0",
            "pack_id": "v4.1-whole-project-distilled-sch-pcb-rag",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "generator": "src/data_ops/v4_project_annot/export_v4_rag_packs.py",
            "sources": {
                "valid_projects": stats["annotations_valid_v41"],
                "subcircuits_input_count": stats["subcircuits_total"],
            },
            "quality_gates": {
                "min_scheme_grade": min_scheme_grade,
                "min_pcb_grade": min_pcb_grade,
                "min_sch_grade": min_sch_grade,
                "exclude_flawed_tier": True,
                "max_per_l2": max_per_l2,
            },
            "stats": {
                "schemes_retained": len(kept_schemes),
                "schemes_dropped_dup": dup_s,
                "schemes_dropped_cap": cap_s,
                "submodules_retained": len(kept_submods),
                "submodules_dropped_dup": dup_p,
                "submodules_dropped_cap": cap_p,
                "project_schemes_retained": len(project_scheme_rows),
                "l2_categories_schemes": len({r["l2_category"] for r in kept_schemes}),
                "l2_categories_submodules": len({r["l2_category"] for r in kept_submods}),
                "domain_counts_schemes": dict(Counter(r["domain"] for r in kept_schemes)),
                "domain_counts_submodules": dict(Counter(r["domain"] for r in kept_submods)),
            },
            "sanitization": {"verified_zero_competitor": True, "competitor_hits": 0, "local_path_hits": 0},
        },
        "schemes": kept_schemes,
        "submodules": kept_submods,
        "project_schemes": project_scheme_rows,
    }

    # Write ALL exports cleanly with hard zero-competitor assertions on every product-facing RAG file!
    def _atomic_write(path: Path, txt: str) -> None:
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(txt, encoding="utf-8")
        try:
            os.replace(tmp, path)
        except PermissionError:
            # Brief retry in case another concurrent supervisor is replacing the same export file
            time.sleep(0.4)
            os.replace(tmp, path)

    def _write_jsonl(path: Path, rows: List[Dict[str, Any]], check_leak: bool = True) -> None:
        txt = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
        if check_leak:
            _assert_zero_leak(txt, path.name)
        _atomic_write(path, txt)

    _write_jsonl(rag_dir / "design_scheme_rag_v4.jsonl", scheme_jsonl_rows, check_leak=True)
    _write_jsonl(rag_dir / "paired_submodule_rag_v4.jsonl", paired_jsonl_rows, check_leak=True)
    _write_jsonl(rag_dir / "project_scheme_rag_v4.jsonl", project_scheme_rows, check_leak=True)

    pack_txt = json.dumps(distilled_pack, ensure_ascii=False)
    _assert_zero_leak(pack_txt, "distilled-rag-pack.v4.json")
    _atomic_write(rag_dir / "distilled-rag-pack.v4.json", pack_txt)

    _write_jsonl(pgix_dir / "pgix_v3_labels.jsonl", pgix_rows, check_leak=False)

    seed_txt = json.dumps(seed_modules, indent=2, ensure_ascii=False)
    _assert_zero_leak(seed_txt, "seed-modules.v4.candidate.json")
    _atomic_write(seed_dir / "seed-modules.v4.candidate.json", seed_txt)

    # Semantically clustered & de-designatorized recurring pitfall cards (zero support=1 raw spam!)
    lessons_out, pitfall_stats = distill_recurring_pitfalls(
        raw_pitfall_events, min_l2_card_support=5, min_residual_support=3
    )
    lessons_out = deep_sanitize(lessons_out)
    less_txt = json.dumps(lessons_out, indent=2, ensure_ascii=False)
    _assert_zero_leak(less_txt, "recurring_pitfalls_v4.json")
    _atomic_write(less_dir / "recurring_pitfalls_v4.json", less_txt)

    summary = {
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "permissive_only_verified": bool(permissive_only),
        "bench40_score_calibrated": True,
        "annotations_valid_v41": stats["annotations_valid_v41"],
        "annotations_skipped_invalid": stats["annotations_skipped_invalid"],
        "annotations_skipped_non_permissive": stats["annotations_skipped_non_permissive"],
        "cad_counts": dict(stats["cad_counts"]),
        "subcircuits_total": stats["subcircuits_total"],
        "rag_pack_size_kb": round(len(pack_txt.encode("utf-8")) / 1024.0, 1),
        "schemes_retained": len(kept_schemes),
        "submodules_retained": len(kept_submods),
        "project_schemes_retained": len(project_scheme_rows),
        "l2_categories_covered": len(stats["l2_raw_counts"]),
        "pgix_family_counts": dict(stats["pgix_family_counts"]),
        "seed_modules_synthesized": len(seed_modules),
        "lessons_candidates_total": len(lessons_out),
        "pitfall_distill_stats": pitfall_stats,
        "zero_competitor_verified": True,
        "outputs": {
            "design_scheme_rag_v4": str(rag_dir / "design_scheme_rag_v4.jsonl"),
            "paired_submodule_rag_v4": str(rag_dir / "paired_submodule_rag_v4.jsonl"),
            "project_scheme_rag_v4": str(rag_dir / "project_scheme_rag_v4.jsonl"),
            "distilled_rag_pack_v4": str(rag_dir / "distilled-rag-pack.v4.json"),
            "pgix_v3_labels": str(pgix_dir / "pgix_v3_labels.jsonl"),
            "seed_modules_v4": str(seed_dir / "seed-modules.v4.candidate.json"),
            "lessons_candidates": str(less_dir / "recurring_pitfalls_v4.json"),
        },
    }
    _atomic_write(out_root / "export_summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Export validated v4.1 annotations into isolated RAG, PGIX & Seed-Module packs.")
    ap.add_argument("--min-scheme-grade", type=float, default=3.5)
    ap.add_argument("--min-pcb-grade", type=float, default=3.0)
    ap.add_argument("--min-sch-grade", type=float, default=3.0)
    ap.add_argument("--max-per-l2", type=int, default=54)
    ap.add_argument("--include-copyleft", action="store_true", help="Disable default permissive-only license filter")
    args = ap.parse_args()
    export_all(
        min_scheme_grade=args.min_scheme_grade,
        min_pcb_grade=args.min_pcb_grade,
        min_sch_grade=args.min_sch_grade,
        max_per_l2=args.max_per_l2,
        permissive_only=(not args.include_copyleft),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
