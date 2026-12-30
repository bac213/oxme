# -*- coding: utf-8 -*-
r"""Automated OXME Dual-License Zone Boundary & Compliance Auditor.

Enforces hard legal separation between:
  - Zone 1 (`/` source code + `apache2/`): strictly `Apache-2.0`, 100% permissive clean-room.
  - Zone 2 (`gpl3/`): strictly `GPL-3.0-only`, optional extended pack (zero `CERN-OHL-S/W/1.2`, zero `CC-BY-SA-3.0`).

Checks:
  1. Verbatim official Apache-2.0 (`LICENSE`, `LICENSES/Apache-2.0.txt`, `apache2/LICENSE`) & NOTICE files exist.
  2. Verbatim official FSF GPL-3.0 (`LICENSES/GPL-3.0-only.txt`, `gpl3/LICENSE`) exists (no stubs!).
  3. `REUSE.toml` is valid TOML and unambiguously assigns `apache2/**` -> `Apache-2.0` and `gpl3/**` -> `GPL-3.0-only`.
  4. `apache2/manifest.json` enforces `license_spdx="Apache-2.0"`, `permissive_only=true`, `training_lineage="from_scratch_clean_room"`,
     and ZERO forbidden copyleft/SA SPDX entries or `gpl3` references.
  5. `apache2/THIRD_PARTY_NOTICES.md` contains ZERO non-permissive SPDX licenses in its attribution table.
  6. `gpl3/manifest.json` enforces `license_spdx="GPL-3.0-only"` and explicitly forbids `CERN-OHL-S/W/1.2` & `CC-BY-SA-3.0`.
  7. Runs `package_release.py --verify-only --zone both` to verify ONNX Opset-17, tensor ABI, SHA-256 & embedded `metadata_props`.
  8. Scans EVERY record inside `apache2/datasets/*.jsonl.gz` & `gpl3/datasets/*.jsonl.gz` to verify SHA-256 and strict SPDX separation!
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
if str(OXME_ROOT) not in sys.path:
    sys.path.insert(0, str(OXME_ROOT))
import paths as P  # noqa: E402

FORBIDDEN_IN_APACHE2_SPDX = {
    "GPL-2.0", "GPL-3.0", "GPL-3.0-only", "GPL-3.0-or-later",
    "AGPL-3.0", "LGPL-2.1", "LGPL-3.0",
    "CC-BY-SA-4.0", "CC-BY-SA-3.0", "CC-BY-SA-2.0",
    "CC-BY-NC-4.0", "CC-BY-NC-SA-4.0",
    "CERN-OHL-S-2.0", "CERN-OHL-W-2.0", "CERN-OHL-1.2",
}

FORBIDDEN_IN_GPL3_SPDX = {
    "CERN-OHL-S-2.0", "CERN-OHL-W-2.0", "CERN-OHL-1.2",
    "CC-BY-SA-3.0", "CC-BY-SA-2.0",
    "CC-BY-NC-4.0", "CC-BY-NC-SA-4.0",
    "AGPL-3.0", "GPL-2.0-only", "UNKNOWN", "",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _check_verbatim_apache2(path: Path) -> None:
    assert path.is_file(), f"Missing Apache-2.0 license file: {path}"
    txt = path.read_text(encoding="utf-8")
    assert len(txt) >= 10000, f"Truncated Apache-2.0 license ({len(txt)} bytes): {path}"
    assert "Apache License" in txt and "Version 2.0, January 2004" in txt and "APPENDIX:" in txt, f"Non-verbatim Apache-2.0: {path}"


def _check_verbatim_gpl3(path: Path) -> None:
    assert path.is_file(), f"Missing GPL-3.0 license file: {path}"
    txt = path.read_text(encoding="utf-8")
    assert len(txt) >= 34000, f"Stub/truncated GPL-3.0 license ({len(txt)} bytes): {path}"
    assert "GNU GENERAL PUBLIC LICENSE" in txt and "Version 3, 29 June 2007" in txt and "END OF TERMS AND CONDITIONS" in txt, (
        f"Non-verbatim GPL-3.0: {path}"
    )


def main() -> int:
    # 1. Verbatim license texts & NOTICE files
    for p in (OXME_ROOT / "LICENSE", OXME_ROOT / "LICENSES" / "Apache-2.0.txt", P.RELEASE_APACHE2_DIR / "LICENSE"):
        _check_verbatim_apache2(p)
    for p in (OXME_ROOT / "LICENSES" / "GPL-3.0-only.txt", P.RELEASE_GPL3_DIR / "LICENSE"):
        _check_verbatim_gpl3(p)
    for p in (OXME_ROOT / "NOTICE", P.RELEASE_APACHE2_DIR / "NOTICE"):
        assert p.is_file() and p.stat().st_size > 100, f"Missing NOTICE file: {p}"
    print("[CHECK 1/8 OK] Full verbatim Apache-2.0 & GPL-3.0-only texts + NOTICE files verified.")

    # 2. REUSE.toml machine-readable zone rules
    reuse_p = OXME_ROOT / "REUSE.toml"
    assert reuse_p.is_file(), "Missing REUSE.toml"
    reuse = tomllib.loads(reuse_p.read_text(encoding="utf-8"))
    by_path = {a["path"]: a["SPDX-License-Identifier"] for a in reuse.get("annotations", [])}
    assert by_path.get("**") == "Apache-2.0", f"REUSE.toml default must be Apache-2.0, got {by_path.get('**')}"
    assert by_path.get("apache2/**") == "Apache-2.0", "REUSE.toml must map apache2/** -> Apache-2.0"
    assert by_path.get("gpl3/**") == "GPL-3.0-only", "REUSE.toml must map gpl3/** -> GPL-3.0-only"
    print("[CHECK 2/8 OK] REUSE.toml path-to-SPDX boundary rules verified (apache2/** vs gpl3/**).")

    # 3. Verify legacy releases/ directory is gone (single unambiguous top-level dual-zone layout)
    assert not (OXME_ROOT / "releases").exists(), "Stale `releases/` directory still exists; use top-level `apache2/` and `gpl3/`!"
    print("[CHECK 3/8 OK] Top-level dual-zone layout verified (`apache2/` & `gpl3/`, zero stale `releases/`).")

    # 4. Apache-2.0 manifest firewall
    ap_man = json.loads((P.RELEASE_APACHE2_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert ap_man["zone"] == "apache2", f"Unexpected apache2 zone: {ap_man['zone']}"
    assert ap_man["license_spdx"] == "Apache-2.0"
    assert ap_man["permissive_only"] is True
    assert ap_man["training_lineage"] == "from_scratch_clean_room"
    for sp in ap_man.get("allowed_upstream_spdx", []):
        assert sp not in FORBIDDEN_IN_APACHE2_SPDX, f"Forbidden SPDX {sp!r} in apache2 allowed list!"
    for m in ap_man.get("models", []):
        assert m["license_spdx"] == "Apache-2.0"
        assert m["edition"] == "apache2-permissive"
        assert m["training_lineage"] == "from_scratch_clean_room"
        assert "gpl" not in json.dumps(m).lower(), f"GPL string leaked into apache2 model entry {m['id']}!"
    print(f"[CHECK 4/8 OK] apache2/manifest.json clean-room firewall verified ({len(ap_man['models'])} models, 0 copyleft).")

    # 5. Apache-2.0 THIRD_PARTY_NOTICES.md table SPDX scan
    notices_p = P.RELEASE_APACHE2_DIR / "THIRD_PARTY_NOTICES.md"
    assert notices_p.is_file(), "Missing apache2/THIRD_PARTY_NOTICES.md"
    row_re = re.compile(r"^\|\s*`[^`]+`\s*\|\s*[a-z0-9_]+\s*\|\s*`([^`]+)`\s*\|")
    scanned = 0
    for ln in notices_p.read_text(encoding="utf-8").splitlines():
        mo = row_re.match(ln)
        if mo:
            sp = mo.group(1).strip()
            assert sp not in FORBIDDEN_IN_APACHE2_SPDX, f"Non-permissive SPDX {sp!r} found in apache2/THIRD_PARTY_NOTICES.md!"
            scanned += 1
    assert scanned > 0, "No attribution rows found in apache2/THIRD_PARTY_NOTICES.md!"
    print(f"[CHECK 5/8 OK] apache2/THIRD_PARTY_NOTICES.md scanned ({scanned} repos, 0 forbidden SPDX).")

    # 6. GPL-3.0 manifest firewall (zero CERN-OHL-S/W/1.2 or CC-BY-SA-3.0)
    gpl_man = json.loads((P.RELEASE_GPL3_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert gpl_man["zone"] == "gpl3", f"Unexpected gpl3 zone: {gpl_man['zone']}"
    assert gpl_man["license_spdx"] == "GPL-3.0-only"
    assert gpl_man["edition"] == "gpl3-extended"
    for bad in ("CERN-OHL-S-2.0", "CERN-OHL-W-2.0", "CERN-OHL-1.2", "CC-BY-SA-3.0", "CC-BY-NC-4.0"):
        assert bad in gpl_man["forbidden_upstream_spdx"], f"Missing {bad} from gpl3 forbidden list!"
        assert bad not in gpl_man["allowed_upstream_spdx"], f"Incompatible {bad} present in gpl3 allowed list!"
    print(f"[CHECK 6/8 OK] gpl3/manifest.json firewall verified ({len(gpl_man['models'])} models, incompatible OHL-S/W/SA-3.0 blocked).")

    # 7. Full ONNX contract, opset-17, SHA-256 & embedded metadata_props verification
    pkg = P.V4_PIPELINES_DIR / "package_release.py"
    cp = subprocess.run([sys.executable, "-u", str(pkg), "--verify-only", "--zone", "both"], cwd=str(OXME_ROOT))
    assert cp.returncode == 0, "package_release.py --verify-only failed!"
    print("[CHECK 7/8 OK] All ONNX contracts, metadata_props & SHA-256 checks passed 100%!")

    # 8. Open Labeled Datasets per-record SPDX & SHA-256 audit
    ap_ds_man = json.loads((P.RELEASE_APACHE2_DIR / "datasets" / "manifest.json").read_text(encoding="utf-8"))
    assert ap_ds_man["zone"] == "apache2" and ap_ds_man["license_spdx"] == "Apache-2.0" and ap_ds_man["permissive_only"] is True
    ap_ds_rows = 0
    for key, finfo in ap_ds_man["files"].items():
        fp = P.RELEASE_APACHE2_DIR / "datasets" / finfo["path"]
        assert fp.is_file() and fp.stat().st_size == finfo["bytes"] and _sha256(fp) == finfo["sha256"], f"apache2 dataset hash mismatch: {fp}"
        if fp.name.endswith(".jsonl.gz"):
            with gzip.open(fp, "rt", encoding="utf-8") as gz:
                for ln in gz:
                    rec = json.loads(ln)
                    sp = str(rec.get("source_license_spdx") or "").strip()
                    assert sp and sp not in FORBIDDEN_IN_APACHE2_SPDX, f"Forbidden SPDX {sp!r} in {fp.name} ({rec.get('project_id')})"
                    assert rec.get("license_zone") == "apache2" and rec.get("dataset_license") == "Apache-2.0"
                    ap_ds_rows += 1

    gpl_ds_man = json.loads((P.RELEASE_GPL3_DIR / "datasets" / "manifest.json").read_text(encoding="utf-8"))
    assert gpl_ds_man["zone"] == "gpl3" and gpl_ds_man["license_spdx"] == "GPL-3.0-only"
    gpl_ds_rows = 0
    for key, finfo in gpl_ds_man["files"].items():
        fp = P.RELEASE_GPL3_DIR / "datasets" / finfo["path"]
        assert fp.is_file() and fp.stat().st_size == finfo["bytes"] and _sha256(fp) == finfo["sha256"], f"gpl3 dataset hash mismatch: {fp}"
        if fp.name.endswith(".jsonl.gz"):
            with gzip.open(fp, "rt", encoding="utf-8") as gz:
                for ln in gz:
                    rec = json.loads(ln)
                    sp = str(rec.get("source_license_spdx") or "").strip()
                    assert sp not in FORBIDDEN_IN_GPL3_SPDX, f"Incompatible SPDX {sp!r} in {fp.name} ({rec.get('project_id')})"
                    assert rec.get("license_zone") == "gpl3" and rec.get("dataset_license") == "GPL-3.0-only"
                    gpl_ds_rows += 1

    print(f"[CHECK 8/8 OK] Open datasets per-record SPDX & SHA-256 verified (apache2={ap_ds_rows} records, gpl3_extra={gpl_ds_rows} records, 0 leaks)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
