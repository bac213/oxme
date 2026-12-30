# Dual-License Zone Architecture (`OXME`)

> **Machine-Readable Boundary Map**: [REUSE.toml](./REUSE.toml) (FSFE REUSE 3.3 / SPDX compliant)  
> **Verbatim License Texts**: [LICENSES/Apache-2.0.txt](./LICENSES/Apache-2.0.txt) · [LICENSES/GPL-3.0-only.txt](./LICENSES/GPL-3.0-only.txt)  
> **Automated Boundary Auditor**: `python src/pipelines/v4/check_license_zones.py`

This repository is strictly partitioned at the **top level** into **two unambiguous license zones**:

---

## 1. Two-Zone Boundary Table

| Zone | Top-Level Path | License (SPDX) | Verbatim License File | Allowed Upstream Hardware Corpus | Distribution Target |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Zone 1 — Apache-2.0 (Default)** | `/`, `src/`, `schemas/`, `research/`, **`apache2/`** | **`Apache-2.0`** | [LICENSE](./LICENSE)<br>[apache2/LICENSE](./apache2/LICENSE) | **Permissive ONLY**: `MIT`, `MIT-0`, `Apache-2.0`, `BSD-2/3-Clause`, `0BSD`, `ISC`, `CC0-1.0`, `Unlicense`, `Public Domain`, `CERN-OHL-P-2.0`, `CC-BY-4.0`, `CC-BY-3.0`, `Zlib`, `BSL-1.0`, `WTFPL` | Default bundled/fallback weights & code for Apache-2.0 host apps (`v1.0.0-apache2`) |
| **Zone 2 — GPL-3.0 (Isolated Optional)** | **`gpl3/`** | **`GPL-3.0-only`** | [gpl3/LICENSE](./gpl3/LICENSE) | **Permissive + GPL-3.0-compatible ONLY**: permissive SPDX above + `GPL-3.0`, `LGPL-3.0`, `LGPL-2.1`, and one-way compatible `CC-BY-SA-4.0` (with attribution preserved) | Optional community-extended pack downloaded explicitly by end users (`v1.0.0-gpl3`); NEVER bundled inside `apache2/` |

---

## 2. Four Hard Isolation Rules (Machine-Enforced)

1. **Strict One-Way Data & Weight Flow (`apache2/` → `gpl3/` ONLY)**:
   - Zero weights, manifests, annotations, or RAG records from `gpl3/` may ever enter `apache2/` or any `Apache-2.0` host release.
   - Every model in `apache2/` MUST satisfy `training_lineage == "from_scratch_clean_room"` (zero legacy copyleft weight initialization or rollouts).
2. **Incompatible Licenses Excluded from BOTH Zones**:
   - `CERN-OHL-S-2.0`, `CERN-OHL-W-2.0`, `CERN-OHL-1.2` (not GPL-3.0 compatible)
   - `CC-BY-SA-3.0` / `2.0` (not GPL-3.0 compatible)
   - `CC-BY-NC-*` / `CC-BY-NC-SA-*` (non-commercial restriction incompatible with both Apache-2.0 and GPL-3.0)
   - `AGPL-3.0` and unlicensed / `NOASSERTION` / unknown provenance projects
3. **Identical ONNX Tensor ABI (`oxme.model-manifest.v2`)**:
   - `apache2/models/` and `gpl3/models/` share the **exact same canonical filenames and tensor contracts** ([CONTRACTS.md](./CONTRACTS.md)) so any `Apache-2.0` host runtime acts strictly as a generic contract-verified model loader with zero code coupling to `gpl3/`.
4. **Automated Pre-Push Verification**:
   - Run `python src/pipelines/v4/check_license_zones.py` (or `python sync_production.py`) before any commit or remote release; it fails closed if any license text is truncated, `REUSE.toml` drifts, a forbidden SPDX slips into either zone, or any ONNX `metadata_props` disagrees with its zone manifest.
