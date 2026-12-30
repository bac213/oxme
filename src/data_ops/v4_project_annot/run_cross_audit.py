# -*- coding: utf-8 -*-
"""Blind 3-Engine x 3-CAD Cross-Audit & Score Equating Calibrator (`gpt-6.3-astra high`).

Independently re-annotates a stratified permissive-only anchor sample (default 20 per engine:
`agy_gemini_4_neon_high`, `gemini_web_tasks_neon`, and `codex_gpt_6_2_sol` -> 60 boards total)
using `gpt-6.3-astra` (`high`) via `run-harness.ps1` WITHOUT overwriting `annotations/<pid>.json`.

Outputs:
  - Blind audit JSONs : `E:\\oxme\\datasets\\v4_project_corpus\\annotations_cross_audit\\<pid>.astra_audit.json`
  - Resumable manifest: `E:\\oxme\\datasets\\v4_project_corpus\\annotations_cross_audit\\cross_audit_manifest.json`
  - Calibration report: `E:\\oxme\\datasets\\v4_project_corpus\\exports\\cross_audit_calibration.json`
    (exact per-engine bias Δ, MAE, Spearman ρ, linear equating `(a, b)`, L2/PGIX agreement,
     and dual-model consensus gold holdout board list for Draft-Judge v4 & Micro-Judge v4!)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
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
import schema_v4 as S4  # noqa: E402
import dispatch_codex_pilot as DP  # noqa: E402

AUDIT_DIR = P.V4_CORPUS_DIR / "annotations_cross_audit"
MANIFEST_PATH = AUDIT_DIR / "cross_audit_manifest.json"
CALIB_OUT_PATH = P.V4_EXPORTS_DIR / "cross_audit_calibration.json"
STATE_PATH = P.V4_CORPUS_DIR / "scale_run_state_cross_audit.json"

TARGET_ENGINES = ("agy", "gemini_web", "codex_62sol")
REVERSE_SUFFIX_TO_FAM = {
    ".sol_audit.json": "codex_62sol",
    ".gweb_audit.json": "gemini_web",
    ".agy_audit.json": "agy",
}
FAM_TO_REVERSE_SUFFIX = {v: k for k, v in REVERSE_SUFFIX_TO_FAM.items()}


def _engine_family(eng: str) -> str:
    e = str(eng or "").lower()
    if e.startswith("agy"):
        return "agy"
    if e.startswith("gemini_web"):
        return "gemini_web"
    if "6_2_sol" in e or "6.2-sol" in e or "sol_audit" in e:
        return "codex_62sol"
    if e.startswith("codex"):
        return "codex_astra"
    return "other"


def _audit_json_path(pid: str, suffix: str = ".astra_audit.json") -> Path:
    return AUDIT_DIR / f"{pid}{suffix}"


def _is_audit_valid(pid: str, suffix: str = ".astra_audit.json") -> Tuple[bool, str]:
    ap = _audit_json_path(pid, suffix=suffix)
    gp = P.V4_WORKSPACES_DIR / pid / "ground_truth.json"
    if not ap.is_file() or not gp.is_file():
        return False, "missing"
    ok, errs, warns = S4.validate_files(ap, gp)
    if not ok:
        return False, f"invalid:{errs[0][:80] if errs else 'err'}"
    raw = json.loads(ap.read_text(encoding="utf-8"))
    pcb_g = raw["pcb_board_audit"]["pcb_grade"]
    sch_gs = [s["sch_grade"] for s in raw["schematic_sheets"]]
    return True, f"pcb={pcb_g:.2f} sch={sch_gs} subs={len(raw['anchor_subcircuits'])} warns={len(warns)}"


def _select_stratified_for_engine(
    engine_fam: str,
    target_n: int,
    existing_pids: set[str],
    lic_map: Dict[str, Dict[str, Any]],
    seed: int = 20261226,
) -> List[Dict[str, Any]]:
    """Pick up to `target_n` 3-CAD balanced (7 KiCad / 7 AD26 / 6 JLC) permissive boards for `engine_fam`."""
    cands_by_cad: Dict[str, List[Dict[str, Any]]] = {"kicad": [], "ad26": [], "jlc": []}
    for ann_p in sorted(P.V4_ANNOTATIONS_DIR.glob("*.json")):
        pid = ann_p.stem
        if pid in existing_pids:
            continue
        linfo = lic_map.get(pid)
        if not (linfo and linfo.get("is_permissive") is True):
            continue
        if not (P.V4_WORKSPACES_DIR / pid / "ground_truth.json").is_file():
            continue
        try:
            j = json.loads(ann_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if j.get("schema_version") != S4.SCHEMA_VERSION:
            continue
        if _engine_family(j.get("annotator_engine", "")) != engine_fam:
            continue
        cad = str(linfo.get("cad_source") or pid.split("__")[0]).lower()
        if cad not in cands_by_cad:
            continue
        cands_by_cad[cad].append({
            "project_id": pid,
            "cad_source": cad,
            "repo": str(linfo.get("repo") or pid),
            "source_engine_family": engine_fam,
            "source_engine_raw": str(j.get("annotator_engine", "")),
            "license_spdx": str(linfo.get("license_spdx", "")),
        })

    rng = random.Random(f"{seed}:{engine_fam}")
    picked: List[Dict[str, Any]] = []
    used_repos: set[str] = set()

    # Target ~equal CAD split (e.g., 7/7/6 for 20)
    base_q = target_n // 3
    rem = target_n - 3 * base_q
    quotas = {"kicad": base_q + (1 if rem >= 1 else 0), "ad26": base_q + (1 if rem >= 2 else 0), "jlc": base_q}

    for cad in ("kicad", "ad26", "jlc"):
        pool = cands_by_cad[cad]
        rng.shuffle(pool)
        # Prefer unique repos first
        uniq, dup = [], []
        for item in pool:
            if item["repo"] not in used_repos:
                uniq.append(item)
            else:
                dup.append(item)
        got = 0
        for item in uniq + dup:
            if got >= quotas[cad]:
                break
            picked.append(item)
            used_repos.add(item["repo"])
            got += 1

    # Top up from any CAD with surplus if one CAD had fewer than quota
    if len(picked) < target_n:
        picked_ids = {x["project_id"] for x in picked}
        leftovers = [x for c in ("kicad", "ad26", "jlc") for x in cands_by_cad[c] if x["project_id"] not in picked_ids]
        rng.shuffle(leftovers)
        for item in leftovers:
            if len(picked) >= target_n:
                break
            picked.append(item)
    return picked


def _load_or_expand_manifest(per_engine: int, seed: int) -> List[Dict[str, Any]]:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    lic_p = P.V4_CORPUS_DIR / "license_audit_v4.json"
    lic_map = json.loads(lic_p.read_text(encoding="utf-8")).get("projects", {})

    items: List[Dict[str, Any]] = []
    if MANIFEST_PATH.is_file():
        items = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("items", [])

    by_fam = Counter(x["source_engine_family"] for x in items)
    existing_ids = {x["project_id"] for x in items}
    changed = False

    for fam in TARGET_ENGINES:
        need = per_engine - by_fam.get(fam, 0)
        if need <= 0:
            continue
        # For codex_62sol, wait until at least `need` candidates exist before locking the slice (or take what's ready)
        added = _select_stratified_for_engine(fam, need, existing_ids, lic_map, seed=seed)
        if fam == "codex_62sol" and len(added) < min(need, 6):
            continue
        if added:
            items.extend(added)
            existing_ids.update(x["project_id"] for x in added)
            changed = True
            print(f"[CROSS-AUDIT SELECT] +{len(added)} anchors for `{fam}` (cads={dict(Counter(x['cad_source'] for x in added))})", flush=True)

    if changed or not MANIFEST_PATH.is_file():
        payload = {
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "per_engine_target": per_engine,
            "counts_by_engine": dict(Counter(x["source_engine_family"] for x in items)),
            "counts_by_cad": dict(Counter(x["cad_source"] for x in items)),
            "items": items,
        }
        tmp = MANIFEST_PATH.with_name(f"{MANIFEST_PATH.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, MANIFEST_PATH)
    return items


def _select_astra_anchors_for_reverse(
    reverse_fam: str,
    target_n: int,
    max_comps: int = 160,
    seed: int = 20261226,
) -> List[Dict[str, Any]]:
    """Select 3-CAD balanced permissive boards ALREADY annotated by `codex_astra` for zero-cost/low-cost reverse blind audit."""
    lic_p = P.V4_CORPUS_DIR / "license_audit_v4.json"
    lic_map = json.loads(lic_p.read_text(encoding="utf-8")).get("projects", {})
    q_p = P.V4_CORPUS_DIR / "scale_queue.json"
    q_map = {x["project_id"]: x for x in json.loads(q_p.read_text(encoding="utf-8")).get("projects", [])}
    cands_by_cad: Dict[str, List[Dict[str, Any]]] = {"kicad": [], "ad26": [], "jlc": []}
    for ann_p in sorted(P.V4_ANNOTATIONS_DIR.glob("*.json")):
        pid = ann_p.stem
        linfo = lic_map.get(pid)
        if not (linfo and linfo.get("is_permissive") is True):
            continue
        qinfo = q_map.get(pid)
        if not qinfo or int(qinfo.get("comp_count") or 9999) > max_comps:
            continue
        if not (P.V4_WORKSPACES_DIR / pid / "ground_truth.json").is_file():
            continue
        try:
            j = json.loads(ann_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if j.get("schema_version") != S4.SCHEMA_VERSION:
            continue
        if _engine_family(j.get("annotator_engine", "")) != "codex_astra":
            continue
        cad = str(linfo.get("cad_source") or pid.split("__")[0]).lower()
        if cad not in cands_by_cad:
            continue
        cands_by_cad[cad].append({
            "project_id": pid,
            "cad_source": cad,
            "repo": str(linfo.get("repo") or pid),
            "comp_count": int(qinfo.get("comp_count") or 0),
            "source_engine_family": "codex_astra",
            "reverse_auditor_family": reverse_fam,
            "license_spdx": str(linfo.get("license_spdx", "")),
        })
    rng = random.Random(f"reverse:{seed}:{reverse_fam}")
    base_q = target_n // 3
    rem = target_n - 3 * base_q
    quotas = {"kicad": base_q + (1 if rem >= 1 else 0), "ad26": base_q + (1 if rem >= 2 else 0), "jlc": base_q}
    picked: List[Dict[str, Any]] = []
    used_repos: set[str] = set()
    for cad in ("kicad", "ad26", "jlc"):
        pool = sorted(cands_by_cad[cad], key=lambda x: (x["comp_count"], rng.random()))
        got = 0
        for item in pool:
            if got >= quotas[cad]:
                break
            if item["repo"] in used_repos:
                continue
            picked.append(item)
            used_repos.add(item["repo"])
            got += 1
        for item in pool:
            if got >= quotas[cad]:
                break
            if item["project_id"] not in {x["project_id"] for x in picked}:
                picked.append(item)
                got += 1
    if len(picked) < target_n:
        picked_ids = {x["project_id"] for x in picked}
        rest = [x for c in ("kicad", "ad26", "jlc") for x in cands_by_cad[c] if x["project_id"] not in picked_ids]
        rng.shuffle(rest)
        picked.extend(rest[: max(0, target_n - len(picked))])
    return picked


def _dispatch_blind_audit(
    pid: str,
    model: str,
    effort: str,
    attempt: int,
    harness: str = "codex",
    suffix: str = ".astra_audit.json",
    engine_tag: str = "codex_gpt_6_3_astra_audit",
    compact_turns: bool = False,
) -> Tuple[int, Path, str]:
    ws = P.V4_WORKSPACES_DIR / pid
    out_p = _audit_json_path(pid, suffix=suffix)
    eff_note = ""
    if compact_turns:
        eff_note = (
            "\nEFFICIENCY PROTOCOL:\n"
            "1. Do NOT inspect `schema_v4.py` or `validate_me.py` — all required keys and enum values are in `TASK.md`.\n"
            "2. Turn 1: Run ONE shell command to list `images/` and read `TASK.md` + `ground_truth.json` together.\n"
            "3. Turn 2: Inspect every rendered image under `images/`.\n"
            "4. Turn 3: Write the JSON to the target path and validate it in the SAME command (~3-5 turns total).\n"
        )
    prompt_txt = (
        f"BLIND CROSS-AUDIT TASK (Independent Re-Evaluation — STRICTLY ZERO PEEKING!):\n"
        f"Do NOT open, read, or inspect `E:\\oxme\\datasets\\v4_project_corpus\\annotations\\{pid}.json`.\n"
        f"Read `TASK.md` and `ground_truth.json` in the current directory, inspect EVERY rendered schematic and PCB "
        f"image under `images/` (optionally run `E:\\oxme\\.venv\\Scripts\\python.exe crop_ic.py <REF>` for dense ICs), "
        f"and write your completely independent `{S4.SCHEMA_VERSION}` JSON annotation to:\n"
        f"  `{out_p}`\n"
        f'Include `"annotator_engine": "{engine_tag}"` at top-level of the JSON.\n'
        f"Validate your output by running:\n"
        f'  `E:\\oxme\\.venv\\Scripts\\python.exe -c "import sys; sys.path.insert(0, r\'E:\\oxme\\src\\data_ops\\v4_project_annot\'); import schema_v4 as S; ok,e,w=S.validate_files(r\'{out_p}\', \'ground_truth.json\'); print(\'VALIDATION_PASSED\' if ok else e); sys.exit(0 if ok else 1)"`\n'
        f"Fix EVERY error until it prints `VALIDATION_PASSED` with exit code 0.\n"
        f"{eff_note}"
    )
    tag_stem = suffix.replace(".json", "").lstrip(".")
    prompt_file = ws / f"_{tag_stem}_prompt.txt"
    prompt_file.write_text(prompt_txt, encoding="utf-8")

    P.V4_VAL_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts_tag = time.strftime("%H%M%S")
    log_file = P.V4_VAL_LOGS_DIR / f"{pid}.{tag_stem}.try{attempt}_{ts_tag}.log"

    cmd = [
        "pwsh", "-ExecutionPolicy", "Bypass", "-File", DP.RUN_HARNESS_PS1,
        "-Harness", harness, "-Mode", "stream", "-AutoClose",
        "-WorkDir", str(ws), "-PromptFile", str(prompt_file), "-LogFile", str(log_file),
        "-Model", model,
    ]
    if effort:
        cmd.extend(["-Effort", effort])
    print(f"[DISPATCH BLIND-AUDIT] {pid} | harness={harness} model={model} effort={effort} -> {out_p.name}", flush=True)
    cp = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    out_txt = (cp.stdout or "").strip()
    if out_txt:
        print(out_txt, flush=True)
    runner_name = ""
    m_run = re.search(r"Runner:\s*([^\s]+\.ps1)", out_txt, re.IGNORECASE)
    if m_run:
        runner_name = Path(m_run.group(1)).name
    return int(cp.returncode), log_file, runner_name


def _rankdata(xs: List[float]) -> List[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def _pearson(xs: List[float], ys: List[float]) -> Optional[float]:
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return round(cov / math.sqrt(vx * vy), 4)


def _fit_equating(raw_xs: List[float], ref_ys: List[float]) -> Dict[str, Any]:
    n = len(raw_xs)
    if n == 0:
        return {"n": 0}
    mx = sum(raw_xs) / n
    my = sum(ref_ys) / n
    bias = mx - my
    mae = sum(abs(x - y) for x, y in zip(raw_xs, ref_ys)) / n
    vx = sum((x - mx) ** 2 for x in raw_xs)
    vy = sum((y - my) ** 2 for y in ref_ys)
    # SD-equating (robust when n=15..25 and preserves variance without OLS attenuation!)
    sx = math.sqrt(vx / max(1, n - 1)) if n > 1 else 0.0
    sy = math.sqrt(vy / max(1, n - 1)) if n > 1 else 0.0
    a = round(min(1.5, max(0.5, sy / sx)) if sx > 1e-4 else 1.0, 4)
    b = round(my - a * mx, 4)
    return {
        "n": n,
        "raw_mean": round(mx, 3),
        "astra_mean": round(my, 3),
        "mean_bias_raw_minus_astra": round(bias, 3),
        "mae": round(mae, 3),
        "pearson_r": _pearson(raw_xs, ref_ys),
        "spearman_rho": _pearson(_rankdata(raw_xs), _rankdata(ref_ys)),
        "equating_linear": {"a": a, "b": b, "formula": "clip(a * y_raw + b, 1.0, 5.0)"},
    }


def compute_calibration_report() -> Dict[str, Any]:
    """Compare ALL completed blind audits (both forward `*.astra_audit.json` AND symmetric reverse
    `*.sol_audit.json` / `*.gweb_audit.json` / `*.agy_audit.json`) on unified `(y_engine, y_astra)` scale."""
    pairs_by_fam: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    agree_by_fam: Dict[str, Counter] = defaultdict(Counter)
    consensus_gold_pids: List[str] = []
    board_rows: List[Dict[str, Any]] = []
    seen_pairs: set[Tuple[str, str]] = set()

    # Collect (pid, fam, direction, eng_json, astra_json) symmetrically
    audit_entries: List[Tuple[str, str, str, Dict[str, Any], Dict[str, Any]]] = []

    # 1. Forward audits: orig=engine, aud=astra
    for aud_p in sorted(AUDIT_DIR.glob("*.astra_audit.json")):
        pid = aud_p.name[: -len(".astra_audit.json")]
        orig_p = P.V4_ANNOTATIONS_DIR / f"{pid}.json"
        if not orig_p.is_file():
            continue
        ok, _ = _is_audit_valid(pid, suffix=".astra_audit.json")
        if not ok:
            continue
        orig = json.loads(orig_p.read_text(encoding="utf-8"))
        aud = json.loads(aud_p.read_text(encoding="utf-8"))
        fam = _engine_family(orig.get("annotator_engine", ""))
        if fam == "codex_astra" or (pid, fam) in seen_pairs:
            continue
        seen_pairs.add((pid, fam))
        audit_entries.append((pid, fam, "forward", orig, aud))

    # 2. Symmetric reverse audits: orig=astra, aud=engine (sol / gemini_web / agy)
    for suf, fam in REVERSE_SUFFIX_TO_FAM.items():
        for aud_p in sorted(AUDIT_DIR.glob(f"*{suf}")):
            pid = aud_p.name[: -len(suf)]
            orig_p = P.V4_ANNOTATIONS_DIR / f"{pid}.json"
            if not orig_p.is_file():
                continue
            ok, _ = _is_audit_valid(pid, suffix=suf)
            if not ok:
                continue
            orig = json.loads(orig_p.read_text(encoding="utf-8"))
            if _engine_family(orig.get("annotator_engine", "")) != "codex_astra":
                continue
            if (pid, fam) in seen_pairs:
                continue
            aud = json.loads(aud_p.read_text(encoding="utf-8"))
            seen_pairs.add((pid, fam))
            audit_entries.append((pid, fam, "reverse", aud, orig))

    for pid, fam, direction, eng_j, astra_j in audit_entries:
        opcb = float(eng_j["pcb_board_audit"]["pcb_grade"])
        apcb = float(astra_j["pcb_board_audit"]["pcb_grade"])
        pairs_by_fam[fam]["pcb_raw"].append(opcb)
        pairs_by_fam[fam]["pcb_ref"].append(apcb)

        osch_map = {str(s["sheet_name"]).strip(): float(s["sch_grade"]) for s in eng_j.get("schematic_sheets", [])}
        asch_map = {str(s["sheet_name"]).strip(): float(s["sch_grade"]) for s in astra_j.get("schematic_sheets", [])}
        sch_diffs = []
        for sn, ov in osch_map.items():
            if sn in asch_map:
                av = asch_map[sn]
                pairs_by_fam[fam]["sch_raw"].append(ov)
                pairs_by_fam[fam]["sch_ref"].append(av)
                sch_diffs.append(abs(ov - av))

        osub_map = {str(s["anchor_ic_ref"]).strip(): s for s in eng_j.get("anchor_subcircuits", [])}
        asub_map = {str(s["anchor_ic_ref"]).strip(): s for s in astra_j.get("anchor_subcircuits", [])}
        l2_m = l2_t = pg_m = pg_t = 0
        for ref, osc in osub_map.items():
            if ref in asub_map:
                asc = asub_map[ref]
                pairs_by_fam[fam]["scheme_raw"].append(float(osc["scheme_engineering_grade"]))
                pairs_by_fam[fam]["scheme_ref"].append(float(asc["scheme_engineering_grade"]))
                l2_t += 1
                pg_t += 1
                if osc["topology_l2"] == asc["topology_l2"]:
                    l2_m += 1
                if osc["pgix_family"] == asc["pgix_family"]:
                    pg_m += 1
        agree_by_fam[fam]["l2_match"] += l2_m
        agree_by_fam[fam]["l2_total"] += l2_t
        agree_by_fam[fam]["pgix_match"] += pg_m
        agree_by_fam[fam]["pgix_total"] += pg_t

        pcb_diff = abs(opcb - apcb)
        mean_sch_diff = sum(sch_diffs) / len(sch_diffs) if sch_diffs else 0.0
        is_consensus = (pcb_diff <= 0.67 and mean_sch_diff <= 0.67)
        if is_consensus and pid not in consensus_gold_pids:
            consensus_gold_pids.append(pid)
        board_rows.append({
            "project_id": pid,
            "source_engine": fam,
            "direction": direction,
            "pcb_orig": opcb,
            "pcb_astra": apcb,
            "mean_sch_diff": round(mean_sch_diff, 3),
            "l2_match": f"{l2_m}/{l2_t}",
            "pgix_match": f"{pg_m}/{pg_t}",
            "consensus_gold": is_consensus,
        })

    engines_summary: Dict[str, Any] = {}
    for fam in sorted(pairs_by_fam.keys()):
        d = pairs_by_fam[fam]
        ag = agree_by_fam[fam]
        engines_summary[fam] = {
            "boards_audited": len(d["pcb_raw"]),
            "pcb_grade": _fit_equating(d["pcb_raw"], d["pcb_ref"]),
            "sch_grade": _fit_equating(d["sch_raw"], d["sch_ref"]),
            "scheme_grade": _fit_equating(d["scheme_raw"], d["scheme_ref"]),
            "l2_exact_match_rate": round(ag["l2_match"] / max(1, ag["l2_total"]), 4),
            "pgix_exact_match_rate": round(ag["pgix_match"] / max(1, ag["pgix_total"]), 4),
            "matched_ics_total": ag["l2_total"],
        }

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "reference_auditor": "codex_gpt_6_3_astra_audit",
        "total_completed_audits": len(board_rows),
        "consensus_gold_count": len(consensus_gold_pids),
        "engines": engines_summary,
        "consensus_gold_pids": consensus_gold_pids,
        "boards": board_rows,
    }
    P.V4_EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CALIB_OUT_PATH.with_name(f"{CALIB_OUT_PATH.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, CALIB_OUT_PATH)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Symmetric blind 3-Engine x 3-CAD cross-audit & score equating calibrator.")
    ap.add_argument("--per-engine", type=int, default=20, help="Anchor boards per engine (agy, gemini_web, codex_62sol)")
    ap.add_argument("--reverse-engine", type=str, default="", choices=("", "codex_62sol", "agy"), help="Run cheap/free REVERSE blind audit on boards already annotated by gpt-6.3-astra!")
    ap.add_argument("--max-comps", type=int, default=160, help="Max comp_count for reverse audit anchors (keeps size matched to medium boards)")
    ap.add_argument("--compact-turns", action="store_true", help="Enable 3-5 turn compact prompt for reverse audit")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--model", type=str, default="gpt-6.3-astra")
    ap.add_argument("--effort", type=str, default="high")
    ap.add_argument("--poll-sec", type=float, default=20.0)
    ap.add_argument("--timeout-sec", type=float, default=1800.0)
    ap.add_argument("--max-retries", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    if args.report_only:
        rep = compute_calibration_report()
        print(json.dumps({k: v for k, v in rep.items() if k != "boards"}, indent=2, ensure_ascii=False), flush=True)
        return 0

    is_reverse = bool(args.reverse_engine)
    audit_suffix = FAM_TO_REVERSE_SUFFIX[args.reverse_engine] if is_reverse else ".astra_audit.json"
    audit_harness = "agy" if args.reverse_engine == "agy" else "codex"
    engine_tag = f"{args.reverse_engine}_reverse_audit" if is_reverse else "codex_gpt_6_3_astra_audit"
    target_total = args.per_engine if is_reverse else (args.per_engine * len(TARGET_ENGINES))
    rev_manifest_path = AUDIT_DIR / f"reverse_manifest_{args.reverse_engine}.json" if is_reverse else MANIFEST_PATH
    state_out_path = P.V4_CORPUS_DIR / (f"scale_run_state_reverse_audit_{args.reverse_engine}.json" if is_reverse else "scale_run_state_cross_audit.json")

    t0 = time.time()
    active: Dict[str, Dict[str, Any]] = {}
    attempts: Dict[str, int] = {}
    failed: Dict[str, str] = {}
    quota_exhausted = False
    stop_reason = "COMPLETED"
    quota_evidence = ""
    wait_62sol_since: Optional[float] = None

    def _save_state(items: List[Dict[str, Any]], done_n: int) -> None:
        st = {
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "mode": f"reverse:{args.reverse_engine}" if is_reverse else "forward:astra",
            "status": "STOPPED" if quota_exhausted else ("RUNNING" if (active or done_n < target_total) else "DONE"),
            "stop_reason": stop_reason,
            "quota_evidence": quota_evidence,
            "target_total": target_total,
            "selected_total": len(items),
            "completed_audits": done_n,
            "active_count": len(active),
            "failed_count": len(failed),
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        }
        tmp = state_out_path.with_name(f"{state_out_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, state_out_path)

    rev_items_cache: Optional[List[Dict[str, Any]]] = None
    while True:
        if is_reverse:
            if rev_items_cache is None:
                AUDIT_DIR.mkdir(parents=True, exist_ok=True)
                if rev_manifest_path.is_file():
                    rev_items_cache = json.loads(rev_manifest_path.read_text(encoding="utf-8")).get("items", [])
                else:
                    rev_items_cache = _select_astra_anchors_for_reverse(args.reverse_engine, args.per_engine, max_comps=args.max_comps, seed=args.seed)
                    rev_manifest_path.write_text(json.dumps({"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "reverse_engine": args.reverse_engine, "max_comps": args.max_comps, "items": rev_items_cache}, indent=2, ensure_ascii=False), encoding="utf-8")
                    print(f"[REVERSE-AUDIT SELECT] {len(rev_items_cache)} astra boards (<= {args.max_comps} comps) for `{args.reverse_engine}` (cads={dict(Counter(x['cad_source'] for x in rev_items_cache))})", flush=True)
            items = rev_items_cache
        else:
            items = _load_or_expand_manifest(per_engine=args.per_engine, seed=args.seed)

        done_ids = {x["project_id"] for x in items if _is_audit_valid(x["project_id"], suffix=audit_suffix)[0]}
        pending = [
            x["project_id"] for x in items
            if x["project_id"] not in done_ids and x["project_id"] not in active and x["project_id"] not in failed
        ]

        # Fill slots up to concurrency
        while pending and not quota_exhausted and len(active) < args.concurrency:
            pid = pending.pop(0)
            if DP._claim_lock_path(pid).is_file():
                continue  # Don't touch any workspace currently in active use
            attempts[pid] = attempts.get(pid, 0) + 1
            rc, log_p, rname = _dispatch_blind_audit(
                pid, args.model, args.effort, attempts[pid],
                harness=audit_harness, suffix=audit_suffix, engine_tag=engine_tag, compact_turns=args.compact_turns,
            )
            now_t = time.time()
            active[pid] = {"started": now_t, "log_path": log_p, "runner_name": rname, "last_size": 0, "last_activity": now_t, "rc": rc}
            if pending and len(active) < args.concurrency:
                time.sleep(3.5)

        _save_state(items, len(done_ids))

        if not active:
            if not is_reverse:
                # Check if we are still waiting for codex_62sol to accumulate 20 completed boards
                need_62sol = sum(1 for x in items if x["source_engine_family"] == "codex_62sol") < args.per_engine
                if need_62sol and not quota_exhausted:
                    if wait_62sol_since is None:
                        wait_62sol_since = time.time()
                        print("[CROSS-AUDIT WAIT] Waiting for `codex_gpt_6_2_sol` to finish >=20 boards for Phase-2 anchors...", flush=True)
                    if time.time() - wait_62sol_since < 3600.0:
                        time.sleep(30.0)
                        continue
            break

        time.sleep(args.poll_sec)
        now = time.time()
        live_procs = DP._scan_live_harness_cmdlines()
        fin: List[str] = []
        for pid, info in list(active.items()):
            ok_a, det_a = _is_audit_valid(pid, suffix=audit_suffix)
            if ok_a:
                fin.append(pid)
                done_ids.add(pid)
                print(f"[AUDIT PASS #{len(done_ids)}/{target_total}] {pid} ({now - info['started']:.0f}s) | {det_a}", flush=True)
                continue
            lp: Path = info["log_path"]
            sz = lp.stat().st_size if lp.is_file() else 0
            if sz != info["last_size"]:
                info["last_size"] = sz
                info["last_activity"] = now
            os_alive = DP._is_worker_os_alive(pid, str(info.get("runner_name", "")), live_procs, harness=audit_harness)
            health, reason = DP._inspect_log_health(lp, now - info["started"], now - info["last_activity"], harness=audit_harness, os_alive=os_alive)
            if health == "HARD_QUOTA":
                quota_exhausted = True
                stop_reason = f"{audit_harness.upper()}_AUDIT_QUOTA_REACHED"
                quota_evidence = f"{pid}: {reason}"
                fin.append(pid)
                print(f"\n[AUDIT QUOTA STOP] {quota_evidence} -> draining active audits!", flush=True)
            elif health == "TERMINATED" or (now - info["started"]) >= args.timeout_sec:
                why = f"timeout_{int(now - info['started'])}s" if (now - info["started"]) >= args.timeout_sec else reason
                fin.append(pid)
                if not quota_exhausted and attempts.get(pid, 1) <= args.max_retries:
                    print(f"[AUDIT RETRY] {pid} ({why}) -> will requeue", flush=True)
                else:
                    failed[pid] = f"{why} | {det_a}"
                    print(f"[AUDIT FAILED] {pid} -> {failed[pid]}", flush=True)
        for pid in fin:
            active.pop(pid, None)

        if fin:
            rep = compute_calibration_report()
            print(f"[AUDIT CALIB UPDATED] completed={rep['total_completed_audits']} consensus={rep['consensus_gold_count']}", flush=True)
        if active:
            s_act = ", ".join(f"{p[:18]}({int(now - i['started'])}s,{i['last_size']//1024}KB)" for p, i in active.items())
            print(f"[AUDIT HB {(now-t0)/60:.1f}m] done={len(done_ids)}/{target_total} active={len(active)} fail={len(failed)} | {s_act}", flush=True)

    rep = compute_calibration_report()
    _save_state(items, rep["total_completed_audits"])
    print("\n=== CROSS-AUDIT CALIBRATION SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("boards", "consensus_gold_pids")}, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
