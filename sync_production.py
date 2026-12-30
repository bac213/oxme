# -*- coding: utf-8 -*-
"""Verify OXME v1.0.0 release packs (`oxme.model-manifest.v2`) and optional legacy production mirrors.

Usage:
  python sync_production.py                     # Verify dual-license zones (apache2/ & gpl3/) + v1.0.0 ONNX contracts
  python sync_production.py --legacy-mirror     # Verify legacy pre-1.0.0 E:\\rwkk mirror against legacy_weights/production/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from paths import APP_MODELS_DIR, APP_RAG_PACK, DS_RAG_DIR, OXME_ROOT, PROD_MODELS_MIRROR, V4_PIPELINES_DIR

LEGACY_TRACKED_ASSETS = {
    "sense": (APP_MODELS_DIR / "pcb-gnn" / "subcircuit_gnn.onnx", PROD_MODELS_MIRROR / "pcb-gnn" / "subcircuit_gnn.onnx"),
    "sense_pgix_bin": (APP_MODELS_DIR / "pcb-gnn" / "template_index.bin", PROD_MODELS_MIRROR / "pcb-gnn" / "template_index.bin"),
    "sense_pgix_jsonl": (APP_MODELS_DIR / "pcb-gnn" / "templates.jsonl", PROD_MODELS_MIRROR / "pcb-gnn" / "templates.jsonl"),
    "draft": (APP_MODELS_DIR / "sch" / "sch_layout_gps_v3.onnx", PROD_MODELS_MIRROR / "sch" / "sch_layout_gps_v3.onnx"),
    "draft_judge": (APP_MODELS_DIR / "sch" / "sch_critic_gnn_v3.onnx", PROD_MODELS_MIRROR / "sch" / "sch_critic_gnn_v3.onnx"),
    "macro": (APP_MODELS_DIR / "macro" / "boardflow_hg_v21_sch_compact.onnx", PROD_MODELS_MIRROR / "macro" / "boardflow_hg_v21_sch_compact.onnx"),
    "micro_unified": (APP_MODELS_DIR / "micro" / "flow_v40_3cad_scratch.onnx", PROD_MODELS_MIRROR / "micro" / "flow_v40_3cad_scratch.onnx"),
    "micro_judge_bal": (APP_MODELS_DIR / "micro" / "critic_v31_verihgn_bal.onnx", PROD_MODELS_MIRROR / "micro" / "critic_v31_verihgn_bal.onnx"),
    "micro_judge_cu": (APP_MODELS_DIR / "micro" / "critic_v31_verihgn_cu.onnx", PROD_MODELS_MIRROR / "micro" / "critic_v31_verihgn_cu.onnx"),
    "manifest": (APP_MODELS_DIR / "manifest.json", PROD_MODELS_MIRROR / "manifest.json"),
    "distilled_rag_pack": (APP_RAG_PACK, DS_RAG_DIR / "distilled-rag-pack.prod.json"),
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_v4_releases(zone: str) -> int:
    if zone == "both":
        chk = V4_PIPELINES_DIR / "check_license_zones.py"
        cp = subprocess.run([sys.executable, "-u", str(chk)], cwd=str(OXME_ROOT))
        return int(cp.returncode)
    pkg = V4_PIPELINES_DIR / "package_release.py"
    cp = subprocess.run([sys.executable, "-u", str(pkg), "--verify-only", "--zone", zone], cwd=str(OXME_ROOT))
    return int(cp.returncode)


def verify_legacy_mirror(pull: bool) -> int:
    results = {}
    all_ok = True
    for name, (app_p, oxme_p) in LEGACY_TRACKED_ASSETS.items():
        if not app_p.is_file():
            results[name] = {"ok": False, "error": f"missing app file: {app_p}"}
            all_ok = False
            continue
        if pull:
            oxme_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(app_p, oxme_p)
        if not oxme_p.is_file():
            results[name] = {"ok": False, "error": f"missing mirror: {oxme_p}"}
            all_ok = False
            continue
        h_app = sha256(app_p)
        h_oxme = sha256(oxme_p)
        ok = h_app == h_oxme
        if not ok:
            all_ok = False
        results[name] = {"ok": ok, "bytes": app_p.stat().st_size, "sha256": h_app[:16]}

    print(json.dumps({"ok": all_ok, "assets": results}, indent=2, ensure_ascii=False))
    return 0 if all_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="OXME v1.0.0 release verifier & legacy mirror utility.")
    ap.add_argument("--zone", type=str, choices=("apache2", "gpl3", "both"), default="both")
    ap.add_argument("--legacy-mirror", action="store_true", help="Verify pre-4.0.0 E:\\rwkk mirror against models/production/")
    ap.add_argument("--pull", action="store_true", help="With --legacy-mirror, refresh models/production/ from E:\\rwkk")
    args = ap.parse_args()

    if args.legacy_mirror:
        return verify_legacy_mirror(pull=bool(args.pull))
    return verify_v4_releases(zone=args.zone)


if __name__ == "__main__":
    raise SystemExit(main())
