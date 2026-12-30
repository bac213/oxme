# OXME Zone 2 — GPL-3.0 Extended Zone (`gpl3/`, `v1.0.0-gpl3`)

> **License**: **`GPL-3.0-only`** (complete verbatim FSF GNU General Public License v3.0 in [LICENSE](./LICENSE))  
> **Suite Version**: `1.0.0` (`status: partial_staging` — extra GPL-3.0-compatible labeled dataset published; optional model weights deferred while `v1.0.0-apache2` covers 99%+ of the corpus)  
> **Manifest**: [manifest.json](./manifest.json) (`oxme.model-manifest.v2`, see [CONTRACTS.md](../CONTRACTS.md))  
> **Attribution Ledger**: [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)

---

## Strict GPL-3.0 Boundary Policy

- **Allowed Upstream Corpora**: Permissive open-hardware corpora **plus** strictly GPL-3.0-compatible designs ONLY (`GPL-3.0`, `LGPL-3.0`, `LGPL-2.1`, and one-way compatible **`CC-BY-SA-4.0`** with attribution preserved).
- **Explicitly Excluded**: `CERN-OHL-S-2.0`, `CERN-OHL-W-2.0`, `CERN-OHL-1.2`, `CC-BY-SA-3.0`, `CC-BY-NC-*`, `AGPL-3.0`, and unlicensed/unknown provenance projects.
- **Zero-Code Hot-Swap**: Shares the **exact same `suite_version`, canonical paths, and ONNX tensor contracts** as [`apache2/`](../apache2/) so an `Apache-2.0` host runtime can optionally load user-downloaded `gpl3` weights if trained later, without bundling any GPL-3.0 artifact into the `Apache-2.0` distribution.
- **Open Extra Labeled Dataset (`datasets/`)**:
  - `datasets/v4_project_annotations_gpl3_extra.jsonl.gz` (`11` verified `CC-BY-SA-4.0` extra project annotations; zero `CERN-OHL-S/W/1.2` or `CC-BY-SA-3.0`)
  - `datasets/manifest.json` (see [datasets/README.md](./datasets/README.md))
- **Hard Isolation**: Nothing in `gpl3/` may ever be copied or merged back into [`apache2/`](../apache2/) or `src/`.
