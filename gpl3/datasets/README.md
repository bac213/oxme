# OXME `v1.0.0-gpl3` Extra Labeled Dataset (`gpl3/datasets/`)

- **License**: `GPL-3.0-only` (see [`../LICENSE`](../LICENSE))
- **Scope**: Additional project-level annotations (`eda_project_v4.1`) derived strictly from **GPL-3.0-compatible** open-hardware repositories (`GPL-3.0`, `LGPL-3.0`, `LGPL-2.1`, and one-way compatible **`CC-BY-SA-4.0`**) that cannot be included in `apache2/datasets/`.
- **Excluded Incompatible Licenses**: `{}` (strictly excluded from BOTH `apache2/` and `gpl3/`).
- **Attribution**: Complete per-repository attribution table in [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

## Included Files

| File | Records | Raw Size | Compressed Size | SPDX Breakdown |
|---|---:|---:|---:|---|
| `v4_project_annotations_gpl3_extra.jsonl.gz` | **11** | 0.48 MB | **151.6 KB** | `{'CC-BY-SA-4.0': 11}` |
| `manifest.json` | — | — | — | Machine-verifiable SPDX breakdown & SHA-256 checksums |

> **Combined Training Usage (GPL-3.0 Downstream Only)**: Load [`../../apache2/datasets/v4_project_annotations_apache2.jsonl.gz`](../../apache2/datasets/v4_project_annotations_apache2.jsonl.gz) together with `gpl3/datasets/v4_project_annotations_gpl3_extra.jsonl.gz`; the combined derivative work must be distributed under **`GPL-3.0-only`**.
