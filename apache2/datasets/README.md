# OXME `v1.0.0-apache2` Open Labeled Dataset (`apache2/datasets/`)

- **License**: `Apache-2.0` (`permissive_only: true`, zero copyleft / ShareAlike / NC records)
- **Schema**: `eda_project_v4.1` (bilingual `zh`/`en` project architecture, power tree, functional modules, cross-sheet buses, per-sheet schematic rubric & defects, PCB layout audit, and anchor subcircuits)
- **Attribution**: Full upstream open-hardware repository attribution ledger in [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)

## Included Files

| File | Records | Raw Size | Compressed Size | Description |
|---|---:|---:|---:|---|
| `v4_project_annotations_apache2.jsonl.gz` | **1163** | 51.78 MB | **14.97 MB** | Pure-permissive 3-CAD (`ad26`/`jlc`/`kicad`) project-level annotations |
| `v4_cross_audit_apache2.jsonl.gz` | **45** | 1.81 MB | **0.45 MB** | Multi-engine blind cross-audit calibration annotations |
| `cross_audit_calibration.json` | — | — | 20.5 KB | Cross-engine score calibration parameters |
| `manifest.json` | — | — | — | Machine-verifiable SPDX breakdown & SHA-256 checksums |

- **CAD Breakdown**: `{'ad26': 515, 'jlc': 166, 'kicad': 482}`
- **SPDX Breakdown**: `{'Apache-2.0': 164, 'BSD-2-Clause': 12, 'BSD-3-Clause': 45, 'CC-BY-3.0': 1, 'CC-BY-4.0': 19, 'CC0-1.0': 41, 'CERN-OHL-P-2.0': 62, 'ISC': 3, 'MIT': 780, 'MIT License': 13, 'MIT-0': 1, 'Public Domain': 3, 'Unlicense': 19}`

## Quick Python Loader

```python
import gzip, json
with gzip.open("apache2/datasets/v4_project_annotations_apache2.jsonl.gz", "rt", encoding="utf-8") as f:
    records = [json.loads(line) for line in f]
print(len(records), records[0]["project_id"], records[0]["source_license_spdx"])
```
