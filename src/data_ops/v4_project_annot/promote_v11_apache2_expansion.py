# -*- coding: utf-8 -*-
r"""Promote verified pure-permissive (Zone 1 Apache-2.0) v2 expansion annotations into v1.1.0 corpus.

Operations (atomic, reversible backups created before mutation):
  1. Validates every candidate JSON in `annotations_v2_expansion/*` against workspace `ground_truth.json`
     and strict Zone 1 permissive SPDX whitelist (ZERO copyleft/NC/CC-BY-3.0).
  2. Caps university classroom homework clones (`KiCad_24S_Counter_demo`) to max 2 clean copies.
  3. Promotes clean new annotations to `datasets/v4_project_corpus/annotations/` (never overwrites v1.0.0).
  4. Registers every promoted project in `license_audit_v4.json` and `prescreen_manifest.jsonl`
     with exact verified raw 3-CAD source paths (`source_dir`, `pcb_path`, `sch_dir`, `jlc_source_files`).
  5. Registers `vibe_mistral_5_flash_max_v42_nopersona` Bench-40 calibration in
     `apache2/datasets/engine_calibration_registry.json` (measured strictly on `OXME-EDA-Bench-40` vs `agy_gemini_neon_high_v42`).
"""
from __future__ import annotations

import collections
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (str(OXME_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
import schema_v4 as S4  # noqa: E402
import pack_v2_expansion_workspaces as PV2  # noqa: E402

STRICT_APACHE2_SPDX = {
    "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "BSD-3-Clause-Clear",
    "0BSD", "ISC", "CC0-1.0", "Unlicense", "CERN-OHL-P-2.0",
    "CC-BY-4.0", "Zlib", "BSL-1.0", "WTFPL", "BlueOak-1.0.0", "NCSA",
}

MAX_24S_CLONES = 2


def _build_raw_source_lookup() -> Dict[str, Dict[str, Any]]:
    """Build exact `project_id -> prescreen_entry` for all 3 v2 expansion CAD sources (Zone 1 apache2 ONLY)."""
    out: Dict[str, Dict[str, Any]] = {}

    # 1. JLC v3 real hardware
    jlc_dir = P.DATASETS_DIR / "raw_cad" / "jlc_raw" / "v3_deep_scan"
    qm = json.loads((jlc_dir / "jlc_v3_real_hw_quality_manifest.json").read_text(encoding="utf-8"))
    clone_by_sbid = {}
    for ln in (jlc_dir / "clone_v3_real_hw_results.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            clone_by_sbid[r["board_id"]] = r
    for bid, b in (qm.get("boards") or {}).items():
        if not b.get("accepted"):
            continue
        spdx = str(b.get("license") or "").strip()
        if spdx not in STRICT_APACHE2_SPDX:
            continue
        src_dir = jlc_dir / "exports" / bid
        crec = clone_by_sbid.get(b.get("source_board_id", ""), {})
        fmt, src_files = PV2._resolve_jlc_source_files(crec)
        pid = f"jlc__{bid}"
        m = b.get("metrics") or {}
        out[pid] = {
            "project_id": pid,
            "raw_id": bid,
            "cad_source": "jlc",
            "repo": b["repo"],
            "license": spdx,
            "license_spdx": spdx,
            "license_tier": "permissive",
            "is_permissive": True,
            "copper_layers": int(m.get("layers") or 2),
            "comp_count": int(m.get("comps") or m.get("n_comps") or 0),
            "sheet_count": int(b.get("sch_sheets") or 1),
            "source_dir": str(src_dir),
            "jlc_source_format": fmt,
            "jlc_source_files": src_files,
            "struct_fp": str(b.get("struct_fp") or ""),
            "expansion_wave": "v2_jlc_pro_v3",
        }

    # 2. AD26 apache2 expansion
    ad_dir = P.DATASETS_DIR / "raw_cad" / "ad26_expansion" / "apache2"
    ad_qm = json.loads((ad_dir / "ad26_apache2_4gate_quality_manifest.json").read_text(encoding="utf-8"))
    for bid, b in (ad_qm.get("boards") or {}).items():
        if not b.get("accepted"):
            continue
        spdx = str(b.get("license") or "").strip()
        if spdx not in STRICT_APACHE2_SPDX:
            continue
        src_dir = ad_dir / "exports" / bid
        # Workspace project_id built by pack_v2_expansion_workspaces strips leading `apache2_`
        clean_bid = bid[len("apache2_"):] if bid.startswith("apache2_") else bid
        pid = f"ad26__{clean_bid}"
        m = b.get("metrics") or {}
        entry = {
            "project_id": pid,
            "raw_id": clean_bid,
            "cad_source": "ad26",
            "repo": b["repo"],
            "license": spdx,
            "license_spdx": spdx,
            "license_tier": "permissive",
            "is_permissive": True,
            "copper_layers": int(m.get("layers") or 2),
            "comp_count": int(m.get("n_comp") or m.get("comps") or 0),
            "sheet_count": int(b.get("sch_sheets") or 1),
            "source_dir": str(src_dir),
            "struct_fp": str(b.get("struct_fp") or ""),
            "expansion_wave": "v2_ad26_apache2",
        }
        out[pid] = entry
        out[f"ad26__{bid}"] = dict(entry, project_id=f"ad26__{bid}", raw_id=bid)

    # 3. KiCad v3 apache2 expansion
    kc_dir = P.DATASETS_DIR / "raw_cad" / "kicad_v3_expansion" / "apache2"
    kc_stage = kc_dir / "_sch_stage_per_board"
    for ln in (kc_dir / "manifest_apache2.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        it = json.loads(ln)
        spdx = str(it.get("license_spdx") or "").strip()
        if spdx not in STRICT_APACHE2_SPDX:
            continue
        bid = it["board_id"]
        pid = f"kicad__{bid}"
        pcb_p = kc_dir / it["local_pcb"]
        sch_dir = kc_stage / bid
        out[pid] = {
            "project_id": pid,
            "raw_id": bid,
            "cad_source": "kicad",
            "repo": it["repo"],
            "license": spdx,
            "license_spdx": spdx,
            "license_tier": "permissive",
            "is_permissive": True,
            "comp_count": int(it.get("num_footprints") or 0),
            "track_count": int(it.get("num_segments") or 0),
            "via_count": int(it.get("num_vias") or 0),
            "net_count": int(it.get("num_nets") or 0),
            "sheet_count": int(it.get("n_sch") or 1),
            "pcb_path": str(pcb_p),
            "sch_dir": str(sch_dir),
            "expansion_wave": "v2_kicad_v3_apache2",
        }

    return out


def _pearson(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return round(num / (dx * dy), 4) if dx > 1e-9 and dy > 1e-9 else 0.0


def _spearman(xs: List[float], ys: List[float]) -> float:
    def _ranks(vals: List[float]) -> List[float]:
        idx = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        i = 0
        while i < len(vals):
            j = i
            while j + 1 < len(vals) and vals[idx[j + 1]] == vals[idx[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                r[idx[k]] = avg
            i = j + 1
        return r
    return _pearson(_ranks(xs), _ranks(ys))


def _fit_metric(cand_vals: List[float], ref_vals: List[float]) -> Dict[str, Any]:
    n = len(cand_vals)
    mx = sum(cand_vals) / max(1, n)
    my = sum(ref_vals) / max(1, n)
    vx = sum((x - mx) ** 2 for x in cand_vals) / max(1, n - 1)
    vy = sum((y - my) ** 2 for y in ref_vals) / max(1, n - 1)
    sx, sy = max(0.15, math.sqrt(vx)), max(0.15, math.sqrt(vy))
    # SD-equating matching existing calibration registry convention
    a = round(sy / sx, 4)
    b = round(my - a * mx, 4)
    mae = round(sum(abs(x - y) for x, y in zip(cand_vals, ref_vals)) / max(1, n), 3)
    return {
        "n": n,
        "raw_mean": round(mx, 3),
        "astra_mean": round(my, 3),
        "mean_bias_raw_minus_astra": round(mx - my, 3),
        "mae": mae,
        "pearson_r": _pearson(cand_vals, ref_vals),
        "spearman_rho": _spearman(cand_vals, ref_vals),
        "equating_linear": {
            "a": a,
            "b": b,
            "formula": "clip(a * y_raw + b, 1.0, 5.0)",
        },
    }


def update_nopersona_calibration_registry() -> None:
    """Compute & insert `vibe_mistral_5_flash_max_v42_nopersona` Bench-40 entry into engine_calibration_registry.json."""
    reg_p = P.RELEASE_APACHE2_DIR / "datasets" / "engine_calibration_registry.json"
    reg = json.loads(reg_p.read_text(encoding="utf-8"))
    ref_dir = P.V4_CORPUS_DIR / "annotations_anchor20" / "agy_gemini_neon_high_v42"
    cand_tag = "vibe_mistral_5_flash_max_v42_nopersona"
    cand_dir = P.V4_CORPUS_DIR / "annotations_anchor20" / cand_tag
    if not (ref_dir.is_dir() and cand_dir.is_dir()):
        print("[CALIB WARN] Missing bench40 dir for nopersona Vibe; skipping registry update.")
        return

    pcb_c, pcb_r = [], []
    sch_c, sch_r = [], []
    scm_c, scm_r = [], []
    l2_m, l2_t, pg_m = 0, 0, 0
    ic_cov, ic_gt = 0, 0
    n_boards = 0

    for rf in sorted(ref_dir.glob("*.json")):
        cf = cand_dir / rf.name
        if not cf.is_file():
            continue
        r = json.loads(rf.read_text(encoding="utf-8"))
        c = json.loads(cf.read_text(encoding="utf-8"))
        n_boards += 1
        pcb_c.append(float(c["pcb_board_audit"]["pcb_grade"]))
        pcb_r.append(float(r["pcb_board_audit"]["pcb_grade"]))
        cshs = [float(s["sch_grade"]) for s in (c.get("schematic_sheets") or [])]
        rshs = [float(s["sch_grade"]) for s in (r.get("schematic_sheets") or [])]
        if cshs and rshs:
            sch_c.append(sum(cshs) / len(cshs))
            sch_r.append(sum(rshs) / len(rshs))
        # Match anchor subcircuits by anchor_ref
        rmap = {str(s.get("anchor_ref") or "").upper(): s for s in (r.get("anchor_subcircuits") or [])}
        cmap = {str(s.get("anchor_ref") or "").upper(): s for s in (c.get("anchor_subcircuits") or [])}
        gt_p = P.V4_WORKSPACES_DIR / rf.stem / "ground_truth.json"
        if gt_p.is_file():
            gt = json.loads(gt_p.read_text(encoding="utf-8"))
            gt_refs = {str(ic.get("ref") or "").upper() for ic in (gt.get("active_ics") or [])}
            ic_gt += len(gt_refs)
            ic_cov += len(gt_refs & set(cmap.keys()))
        for k, rs in rmap.items():
            if k in cmap:
                cs = cmap[k]
                scm_c.append(float(cs["scheme_engineering_grade"]))
                scm_r.append(float(rs["scheme_engineering_grade"]))
                l2_t += 1
                if str(cs.get("topology_l2", "")).strip() == str(rs.get("topology_l2", "")).strip():
                    l2_m += 1
                if str(cs.get("pgix_family", "")).strip() == str(rs.get("pgix_family", "")).strip():
                    pg_m += 1

    entry = {
        "n_boards": n_boards,
        "n_completed_cand": n_boards,
        "ic_coverage": {"covered": ic_cov, "gt_total": ic_gt, "rate": round(ic_cov / max(1, ic_gt), 4)},
        "pcb": _fit_metric(pcb_c, pcb_r),
        "sch": _fit_metric(sch_c, sch_r),
        "scheme": _fit_metric(scm_c, scm_r),
        "l2_agreement": {"matched": l2_m, "total": l2_t, "rate": round(l2_m / max(1, l2_t), 4)},
        "pgix_agreement": {"matched": pg_m, "total": l2_t, "rate": round(pg_m / max(1, l2_t), 4)},
    }
    reg["v42_engines"][cand_tag] = entry
    reg["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    reg_p.write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[CALIB REGISTRY UPDATED] {cand_tag}: n={n_boards} | "
        f"PCB a={entry['pcb']['equating_linear']['a']} b={entry['pcb']['equating_linear']['b']} (r={entry['pcb']['pearson_r']}) | "
        f"SCH a={entry['sch']['equating_linear']['a']} b={entry['sch']['equating_linear']['b']} (r={entry['sch']['pearson_r']})"
    )


def main() -> int:
    t0 = time.time()
    src_lookup = _build_raw_source_lookup()
    print(f"[RAW LOOKUP] indexed {len(src_lookup)} pure-permissive v2 expansion boards", flush=True)

    # 1. Update Bench-40 calibration registry with vanilla Vibe (no-persona)
    update_nopersona_calibration_registry()

    # 2. Load existing v1.0.0 annotations, license_audit_v4.json, and prescreen_manifest.jsonl
    ann_root = P.V4_ANNOTATIONS_DIR
    existing_v1 = {p.stem for p in ann_root.glob("*.json")}
    lic_p = P.V4_CORPUS_DIR / "license_audit_v4.json"
    pre_p = P.V4_CORPUS_DIR / "prescreen_manifest.jsonl"

    # One-time v1.0.0 backups (never overwrite backup if already saved!)
    lic_bak = P.V4_CORPUS_DIR / "license_audit_v4.v100.bak.json"
    pre_bak = P.V4_CORPUS_DIR / "prescreen_manifest.v100.bak.jsonl"
    if not lic_bak.is_file():
        shutil.copy2(lic_p, lic_bak)
    if not pre_bak.is_file():
        shutil.copy2(pre_p, pre_bak)

    lic_doc = json.loads(lic_p.read_text(encoding="utf-8"))
    lic_projects: Dict[str, Any] = lic_doc.get("projects") or {}

    pre_lines = [json.loads(ln) for ln in pre_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pre_by_pid = {r["project_id"]: r for r in pre_lines}

    # 3. Gather & validate all annotations_v2_expansion/* candidates
    exp_dir = P.V4_CORPUS_DIR / "annotations_v2_expansion"
    engine_order = [
        "codex_gpt_6_3_astra_v42",
        "agy_gemini_helium_high_v42",
        "gemini_web_tasks_neon_v42",
        "vibe_mistral_5_flash_max_v42_nopersona",
    ]
    seen_24s = 0
    promoted: List[Tuple[str, Path, Dict[str, Any], str]] = []
    skipped = collections.Counter()

    for eng in engine_order:
        edir = exp_dir / eng
        if not edir.is_dir():
            continue
        for fp in sorted(edir.glob("*.json")):
            pid = fp.stem
            if pid in existing_v1:
                skipped["already_in_v1"] += 1
                continue
            if "kicad_24s_counter_demo" in pid.lower():
                seen_24s += 1
                if seen_24s > MAX_24S_CLONES:
                    skipped["capped_24s_classroom_clone"] += 1
                    continue
            meta = src_lookup.get(pid)
            if meta is None:
                skipped["missing_raw_source"] += 1
                continue
            spdx = meta["license_spdx"]
            assert spdx in STRICT_APACHE2_SPDX, f"Forbidden SPDX blocked: {pid} ({spdx})"

            # Verify raw source files exist on disk
            cad = meta["cad_source"]
            if cad == "kicad":
                if not (Path(meta["pcb_path"]).is_file() and Path(meta["sch_dir"]).is_dir()):
                    skipped["missing_kicad_files"] += 1
                    continue
            elif cad == "ad26":
                sdir = Path(meta["source_dir"])
                if not ((sdir / "ad26_sch_geometry.json").is_file() and (sdir / "ad26_compiled_ir.json").is_file()):
                    skipped["missing_ad26_files"] += 1
                    continue
            elif cad == "jlc":
                if not (Path(meta["source_dir"]).is_dir() and meta.get("jlc_source_files")):
                    skipped["missing_jlc_files"] += 1
                    continue

            # Schema validate against workspace ground_truth.json
            gt_p = P.V4_WORKSPACES_DIR / pid / "ground_truth.json"
            if not gt_p.is_file():
                skipped["missing_gt"] += 1
                continue
            ok, errs, _ = S4.validate_files(str(fp), str(gt_p))
            if not ok:
                skipped["schema_invalid"] += 1
                print(f"  [INVALID] {pid}: {errs[:2]}", flush=True)
                continue

            promoted.append((pid, fp, meta, eng))

    print(
        f"[PROMOTE READY] verified={len(promoted)} | skipped={dict(skipped)} | "
        f"by_cad={dict(collections.Counter(m['cad_source'] for _, _, m, _ in promoted))} | "
        f"by_eng={dict(collections.Counter(e for _, _, _, e in promoted))}",
        flush=True,
    )

    # 4. Copy into annotations/ + update license_audit_v4.json + append prescreen_manifest.jsonl
    for pid, fp, meta, eng in promoted:
        dst = ann_root / f"{pid}.json"
        if not dst.is_file():
            ann_obj = json.loads(fp.read_text(encoding="utf-8"))
            if not ann_obj.get("annotator_engine"):
                ann_obj["annotator_engine"] = eng
            dst.write_text(json.dumps(ann_obj, indent=2, ensure_ascii=False), encoding="utf-8")

        lic_projects[pid] = {
            "cad_source": meta["cad_source"],
            "repo": meta["repo"],
            "license_spdx": meta["license_spdx"],
            "license_tier": "permissive",
            "is_permissive": True,
            "expansion_wave": meta.get("expansion_wave", "v2"),
        }
        pre_by_pid[pid] = meta

    # Recompute license_audit_v4 summary cleanly
    by_cad_tier: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    perm_tot = 0
    non_perm_tot = 0
    for pid, info in lic_projects.items():
        c = str(info.get("cad_source") or pid.split("__")[0])
        tier = str(info.get("license_tier") or ("permissive" if info.get("is_permissive") else "copyleft_sa"))
        by_cad_tier[c][tier] += 1
        if info.get("is_permissive") is True:
            perm_tot += 1
        else:
            non_perm_tot += 1

    lic_doc["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    lic_doc["total_projects"] = len(lic_projects)
    lic_doc["permissive_total"] = perm_tot
    lic_doc["non_permissive_total"] = non_perm_tot
    lic_doc["by_cad_tier"] = {k: dict(v) for k, v in by_cad_tier.items()}
    lic_doc["projects"] = lic_projects

    tmp_lic = lic_p.with_suffix(".json.tmp")
    tmp_lic.write_text(json.dumps(lic_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_lic, lic_p)

    tmp_pre = pre_p.with_suffix(".jsonl.tmp")
    with tmp_pre.open("w", encoding="utf-8") as fh:
        for pid in sorted(pre_by_pid.keys()):
            fh.write(json.dumps(pre_by_pid[pid], ensure_ascii=False) + "\n")
    os.replace(tmp_pre, pre_p)

    final_total = len(list(ann_root.glob("*.json")))
    print(
        f"[PROMOTED OK in {time.time() - t0:.1f}s] annotations/ total={final_total} "
        f"(was {len(existing_v1)}, +{final_total - len(existing_v1)} clean pure-permissive!) | "
        f"license_audit_v4 permissive={perm_tot} | prescreen_manifest={len(pre_by_pid)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
