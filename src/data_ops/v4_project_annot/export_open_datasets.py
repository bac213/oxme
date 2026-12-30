# -*- coding: utf-8 -*-
r"""Export Dual-License Open-Source Labeled Datasets (`apache2/datasets/` & `gpl3/datasets/`).

Splits the audited OXME V4 project-level multimodal annotations (`eda_project_v4.1`) cleanly by SPDX:
  1. `apache2/datasets/` (`Apache-2.0`, 100% permissive ONLY):
       - `v4_project_annotations_apache2.jsonl.gz` (all verified permissive project annotations)
       - `v4_cross_audit_apache2.jsonl.gz`         (verified permissive multi-model blind cross-audit set)
       - `cross_audit_calibration.json`            (multi-engine calibration parameters)
       - `manifest.json` & `README.md`
  2. `gpl3/datasets/` (`GPL-3.0-only`, strictly GPL-3.0-compatible extra projects ONLY):
       - `v4_project_annotations_gpl3_extra.jsonl.gz` (`GPL-3.0 / LGPL-3.0 / LGPL-2.1 / CC-BY-SA-4.0` ONLY!)
       - `manifest.json` & `README.md`
       - Regenerates `gpl3/THIRD_PARTY_NOTICES.md` with exact upstream attribution table!
  3. Incompatible licenses (`CERN-OHL-S-2.0`, `CERN-OHL-W-2.0`, `CERN-OHL-1.2`, `CC-BY-SA-3.0`,
     `CC-BY-NC-*`, `AGPL-3.0`, `UNKNOWN`) are STRICTLY EXCLUDED from BOTH zones.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (str(OXME_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
from build_permissive_pcb_packs import PERM_SPDX  # noqa: E402

SUITE_VERSION = "1.0.0"
DATASET_SCHEMA = "oxme.dataset-manifest.v1"

GPL3_COMPAT_EXTRA_SPDX: Set[str] = {
    "GPL-3.0",
    "GPL-3.0-only",
    "GPL-3.0-or-later",
    "LGPL-3.0",
    "LGPL-3.0-only",
    "LGPL-3.0-or-later",
    "LGPL-2.1",
    "LGPL-2.1-only",
    "LGPL-2.1-or-later",
    "CC-BY-SA-4.0",
    "CC BY-SA 4.0",
}

LOCAL_PATH_RE = re.compile(r"(?:[A-Za-z]:\\(?:oxme|rwkk|Users\\)|/Users/|/home/admin)", re.I)
SECRET_RE = re.compile(r"(?:ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|Bearer\s+[A-Za-z0-9._-]{20,})")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _check_clean_text(raw_json_line: str, label: str) -> None:
    if LOCAL_PATH_RE.search(raw_json_line):
        raise AssertionError(f"Local machine path leaked in {label}!")
    if SECRET_RE.search(raw_json_line):
        raise AssertionError(f"Possible credential string leaked in {label}!")


def _write_deterministic_jsonl_gz(out_path: Path, records: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".gz.tmp")
    raw_bytes = 0
    with tmp.open("wb") as raw_f:
        with gzip.GzipFile(filename=out_path.stem, mode="wb", fileobj=raw_f, compresslevel=9, mtime=0) as gz:
            for idx, rec in enumerate(records):
                line = json.dumps(rec, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
                _check_clean_text(line, f"{label}[{idx}]")
                b = line.encode("utf-8")
                raw_bytes += len(b)
                gz.write(b)
    os.replace(tmp, out_path)
    return {
        "path": out_path.name,
        "records": len(records),
        "raw_bytes": raw_bytes,
        "bytes": out_path.stat().st_size,
        "sha256": _sha256(out_path),
    }


def _resolve_pid(f: Path, obj: Dict[str, Any], projs: Dict[str, Any]) -> str:
    pid = str(obj.get("project_id") or "").strip()
    if pid and pid in projs:
        return pid
    stem = f.stem
    if stem in projs:
        return stem
    for suf in ("_annot", "__codex_62sol", "__codex_63a", "__agy", "__gemini_web"):
        if stem.endswith(suf) and stem[: -len(suf)] in projs:
            return stem[: -len(suf)]
    return pid or stem


def _enrich_record(
    obj: Dict[str, Any],
    pid: str,
    info: Dict[str, Any],
    zone: str,
    dataset_license: str,
    suite_version: str = SUITE_VERSION,
    extra_meta: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    rec = dict(obj)
    rec["project_id"] = pid
    rec["source_repo"] = str(info.get("repo") or rec.get("source_repo") or "")
    rec["source_license_spdx"] = str(info.get("license_spdx") or "").strip()
    rec["license_zone"] = zone
    rec["dataset_license"] = dataset_license
    rec["suite_version"] = suite_version
    if extra_meta:
        rec.update(extra_meta)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description="Export Dual-License Open-Source Labeled Datasets.")
    ap.add_argument("--suite-version", type=str, default=SUITE_VERSION)
    args = ap.parse_args()
    suite_ver = str(args.suite_version).strip() or SUITE_VERSION

    vc = P.V4_CORPUS_DIR
    projs = json.loads((vc / "license_audit_v4.json").read_text(encoding="utf-8"))["projects"]
    built_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # ------------------------------------------------------------------
    # 1. Zone 1 (`apache2/datasets/`) — Strictly 100% Permissive ONLY
    # ------------------------------------------------------------------
    ap_ds_dir = P.RELEASE_APACHE2_DIR / "datasets"
    ap_ds_dir.mkdir(parents=True, exist_ok=True)

    ap_main_recs: List[Dict[str, Any]] = []
    ap_spdx = collections.Counter()
    ap_cad = collections.Counter()
    for f in sorted((vc / "annotations").glob("*.json")):
        obj = json.loads(f.read_text(encoding="utf-8"))
        pid = _resolve_pid(f, obj, projs)
        info = projs.get(pid)
        assert info is not None, f"Unlisted project in annotations/: {f.name} (pid={pid})"
        sp = str(info.get("license_spdx") or "").strip()
        assert sp in PERM_SPDX, f"FIREWALL: Non-permissive {sp!r} in annotations/: {pid}"
        rec = _enrich_record(obj, pid, info, zone="apache2", dataset_license="Apache-2.0", suite_version=suite_ver)
        ap_main_recs.append(rec)
        ap_spdx[sp] += 1
        ap_cad[str(rec.get("cad_source") or info.get("cad") or "unknown").lower()] += 1

    ap_cross_recs: List[Dict[str, Any]] = []
    ap_cross_spdx = collections.Counter()
    for f in sorted((vc / "annotations_cross_audit").glob("*.json")):
        if not any(f.name.startswith(pref) for pref in ("kicad__", "ad26__", "jlc__")):
            continue
        obj = json.loads(f.read_text(encoding="utf-8"))
        pid = _resolve_pid(f, obj, projs)
        info = projs.get(pid)
        assert info is not None, f"Unlisted cross-audit project: {f.name} (pid={pid})"
        sp = str(info.get("license_spdx") or "").strip()
        assert sp in PERM_SPDX, f"FIREWALL: Non-permissive {sp!r} in annotations_cross_audit/: {pid}"
        rec = _enrich_record(
            obj, pid, info, zone="apache2", dataset_license="Apache-2.0",
            suite_version=suite_ver,
            extra_meta={"cross_audit_file": f.name},
        )
        ap_cross_recs.append(rec)
        ap_cross_spdx[sp] += 1

    st_ap_main = _write_deterministic_jsonl_gz(
        ap_ds_dir / "v4_project_annotations_apache2.jsonl.gz", ap_main_recs, "apache2_main"
    )
    st_ap_cross = _write_deterministic_jsonl_gz(
        ap_ds_dir / "v4_cross_audit_apache2.jsonl.gz", ap_cross_recs, "apache2_cross_audit"
    )

    cal_src = vc / "exports" / "cross_audit_calibration.json"
    cal_dst = ap_ds_dir / "cross_audit_calibration.json"
    cal_obj = json.loads(cal_src.read_text(encoding="utf-8"))
    cal_txt = json.dumps(cal_obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    _check_clean_text(cal_txt, "cross_audit_calibration.json")
    cal_dst.write_text(cal_txt, encoding="utf-8")
    st_cal = {
        "path": cal_dst.name,
        "bytes": cal_dst.stat().st_size,
        "sha256": _sha256(cal_dst),
    }

    ap_manifest = {
        "schema": DATASET_SCHEMA,
        "suite_version": suite_ver,
        "zone": "apache2",
        "license_spdx": "Apache-2.0",
        "permissive_only": True,
        "generated_at": built_at,
        "annotation_schema": "eda_project_v4.1",
        "summary": {
            "primary_projects": len(ap_main_recs),
            "cross_audit_records": len(ap_cross_recs),
            "cad_breakdown": dict(sorted(ap_cad.items())),
            "spdx_breakdown": dict(sorted(ap_spdx.items())),
        },
        "files": {
            "primary_annotations": st_ap_main,
            "cross_audit_annotations": st_ap_cross,
            "cross_audit_calibration": st_cal,
        },
    }
    (ap_ds_dir / "manifest.json").write_text(json.dumps(ap_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    (ap_ds_dir / "README.md").write_text(
        f"""# OXME `v{suite_ver}-apache2` Open Labeled Dataset (`apache2/datasets/`)

- **License**: `Apache-2.0` (`permissive_only: true`, zero copyleft / ShareAlike / NC records)
- **Schema**: `eda_project_v4.1` (bilingual `zh`/`en` project architecture, power tree, functional modules, cross-sheet buses, per-sheet schematic rubric & defects, PCB layout audit, and anchor subcircuits)
- **Attribution**: Full upstream open-hardware repository attribution ledger in [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)

## Included Files

| File | Records | Raw Size | Compressed Size | Description |
|---|---:|---:|---:|---|
| `v4_project_annotations_apache2.jsonl.gz` | **{len(ap_main_recs)}** | {st_ap_main['raw_bytes']/(1024*1024):.2f} MB | **{st_ap_main['bytes']/(1024*1024):.2f} MB** | Pure-permissive 3-CAD (`ad26`/`jlc`/`kicad`) project-level annotations |
| `v4_cross_audit_apache2.jsonl.gz` | **{len(ap_cross_recs)}** | {st_ap_cross['raw_bytes']/(1024*1024):.2f} MB | **{st_ap_cross['bytes']/(1024*1024):.2f} MB** | Multi-engine blind cross-audit calibration annotations |
| `cross_audit_calibration.json` | — | — | {st_cal['bytes']/1024:.1f} KB | Cross-engine score calibration parameters |
| `manifest.json` | — | — | — | Machine-verifiable SPDX breakdown & SHA-256 checksums |

- **CAD Breakdown**: `{dict(sorted(ap_cad.items()))}`
- **SPDX Breakdown**: `{dict(sorted(ap_spdx.items()))}`

## Quick Python Loader

```python
import gzip, json
with gzip.open("apache2/datasets/v4_project_annotations_apache2.jsonl.gz", "rt", encoding="utf-8") as f:
    records = [json.loads(line) for line in f]
print(len(records), records[0]["project_id"], records[0]["source_license_spdx"])
```
""",
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # 2. Zone 2 (`gpl3/datasets/`) — Strictly GPL-3.0-Compatible Extra ONLY
    # ------------------------------------------------------------------
    gpl_ds_dir = P.RELEASE_GPL3_DIR / "datasets"
    gpl_ds_dir.mkdir(parents=True, exist_ok=True)

    gpl_recs: List[Dict[str, Any]] = []
    gpl_spdx = collections.Counter()
    gpl_cad = collections.Counter()
    excluded_incompat = collections.Counter()

    gpl_src_dir = vc / "annotations_gpl3_compat"
    if not gpl_src_dir.is_dir():
        gpl_src_dir = vc / "annotations_excluded_copyleft"
    for f in sorted(gpl_src_dir.glob("*.json")) if gpl_src_dir.is_dir() else []:
        obj = json.loads(f.read_text(encoding="utf-8"))
        pid = _resolve_pid(f, obj, projs)
        info = projs.get(pid)
        if info is None:
            excluded_incompat["UNLISTED"] += 1
            continue
        sp = str(info.get("license_spdx") or "").strip()
        if sp in GPL3_COMPAT_EXTRA_SPDX:
            rec = _enrich_record(obj, pid, info, zone="gpl3", dataset_license="GPL-3.0-only", suite_version=suite_ver)
            gpl_recs.append(rec)
            gpl_spdx[sp] += 1
            gpl_cad[str(rec.get("cad_source") or info.get("cad") or "unknown").lower()] += 1
        else:
            # Strictly exclude CERN-OHL-S/W/1.2, CC-BY-SA-3.0, NC, etc.!
            excluded_incompat[sp or "UNKNOWN"] += 1

    st_gpl_extra = _write_deterministic_jsonl_gz(
        gpl_ds_dir / "v4_project_annotations_gpl3_extra.jsonl.gz", gpl_recs, "gpl3_extra"
    )

    gpl_manifest = {
        "schema": DATASET_SCHEMA,
        "suite_version": suite_ver,
        "zone": "gpl3",
        "license_spdx": "GPL-3.0-only",
        "permissive_only": False,
        "generated_at": built_at,
        "annotation_schema": "eda_project_v4.1",
        "allowed_extra_spdx": sorted(GPL3_COMPAT_EXTRA_SPDX),
        "excluded_incompatible_counts": dict(sorted(excluded_incompat.items())),
        "summary": {
            "extra_gpl3_compatible_projects": len(gpl_recs),
            "cad_breakdown": dict(sorted(gpl_cad.items())),
            "spdx_breakdown": dict(sorted(gpl_spdx.items())),
        },
        "files": {
            "extra_annotations": st_gpl_extra,
        },
    }
    (gpl_ds_dir / "manifest.json").write_text(json.dumps(gpl_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    (gpl_ds_dir / "README.md").write_text(
        f"""# OXME `v{suite_ver}-gpl3` Extra Labeled Dataset (`gpl3/datasets/`)

- **License**: `GPL-3.0-only` (see [`../LICENSE`](../LICENSE))
- **Scope**: Additional project-level annotations (`eda_project_v4.1`) derived strictly from **GPL-3.0-compatible** open-hardware repositories (`GPL-3.0`, `LGPL-3.0`, `LGPL-2.1`, and one-way compatible **`CC-BY-SA-4.0`**) that cannot be included in `apache2/datasets/`.
- **Excluded Incompatible Licenses**: `{dict(sorted(excluded_incompat.items()))}` (strictly excluded from BOTH `apache2/` and `gpl3/`).
- **Attribution**: Complete per-repository attribution table in [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

## Included Files

| File | Records | Raw Size | Compressed Size | SPDX Breakdown |
|---|---:|---:|---:|---|
| `v4_project_annotations_gpl3_extra.jsonl.gz` | **{len(gpl_recs)}** | {st_gpl_extra['raw_bytes']/(1024*1024):.2f} MB | **{st_gpl_extra['bytes']/1024:.1f} KB** | `{dict(sorted(gpl_spdx.items()))}` |
| `manifest.json` | — | — | — | Machine-verifiable SPDX breakdown & SHA-256 checksums |

> **Combined Training Usage (GPL-3.0 Downstream Only)**: Load [`../../apache2/datasets/v4_project_annotations_apache2.jsonl.gz`](../../apache2/datasets/v4_project_annotations_apache2.jsonl.gz) together with `gpl3/datasets/v4_project_annotations_gpl3_extra.jsonl.gz`; the combined derivative work must be distributed under **`GPL-3.0-only`**.
""",
        encoding="utf-8",
    )

    # Regenerate gpl3/THIRD_PARTY_NOTICES.md with exact audited attribution table!
    gpl_notice_lines = [
        f"# Third-Party Open-Hardware Attribution Notices (`OXME v{suite_ver}-gpl3`, `gpl3/`)",
        "",
        f"- **Generated At**: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        "- **Zone License**: `GPL-3.0-only` (via one-way compatibility with `CC-BY-SA-4.0` per Creative Commons official GPLv3 compatibility designation)",
        f"- **Extra GPL-3.0-Compatible Projects Included**: `{len(gpl_recs)}` (`{dict(sorted(gpl_spdx.items()))}`)",
        f"- **Incompatible Projects Strictly Excluded**: `{sum(excluded_incompat.values())}` (`{dict(sorted(excluded_incompat.items()))}`)",
        "",
        "When combined with `apache2/`, all attribution notices from `apache2/THIRD_PARTY_NOTICES.md` also apply.",
        "",
        "| Repository | CAD | Upstream SPDX | Project ID |",
        "| :--- | :---: | :--- | :--- |",
    ]
    for rec in sorted(gpl_recs, key=lambda r: (str(r.get("cad_source", "")), str(r.get("source_repo", "")), r["project_id"])):
        gpl_notice_lines.append(
            f"| `{rec['source_repo']}` | {str(rec.get('cad_source', '')).lower()} | `{rec['source_license_spdx']}` | `{rec['project_id']}` |"
        )
    (P.RELEASE_GPL3_DIR / "THIRD_PARTY_NOTICES.md").write_text("\n".join(gpl_notice_lines) + "\n", encoding="utf-8")

    print(
        f"[OPEN DATASETS OK]\n"
        f"  apache2/datasets/: primary={len(ap_main_recs)} ({st_ap_main['bytes']/(1024*1024):.2f} MB gz), "
        f"cross_audit={len(ap_cross_recs)} ({st_ap_cross['bytes']/1024:.1f} KB gz)\n"
        f"  gpl3/datasets/   : extra={len(gpl_recs)} ({st_gpl_extra['bytes']/1024:.1f} KB gz) | "
        f"excluded_incompat={dict(sorted(excluded_incompat.items()))}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
