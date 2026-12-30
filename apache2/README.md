# OXME Zone 1 — Apache-2.0 Permissive Release (`apache2/`, `v1.0.0-apache2`)

> **License**: **`Apache-2.0`** (complete verbatim text in [LICENSE](./LICENSE); attribution notice in [NOTICE](./NOTICE))  
> **Suite Version**: `1.0.0` (`status: complete`, **`7/7`** verified ONNX models, **`42.76 MB`**)  
> **Model Manifest**: [manifest.json](./manifest.json) (`oxme.model-manifest.v2`, see [CONTRACTS.md](../CONTRACTS.md))  
> **RAG Manifest**: [rag/manifest.json](./rag/manifest.json) (`oxme.rag-manifest.v1`, `1,163` boards / `9,050` subcircuits)  
> **Third-Party Attribution Ledger**: [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) (`3,682` verified permissive open-hardware repositories)

---

## 1. Clean-Room Guarantees

- **100% From-Scratch (`from_scratch_clean_room`)**: Every neural weight in this directory was trained strictly from random initialization exclusively on permissive open-source hardware designs (`MIT`, `MIT-0`, `Apache-2.0`, `BSD-*`, `0BSD`, `ISC`, `CC0-1.0`, `Unlicense`, `Public Domain`, `CERN-OHL-P-2.0`, `CC-BY-4.0`, `CC-BY-3.0`, `Zlib`, `BSL-1.0`, `WTFPL`).
- **Zero Copyleft / ShareAlike / NC**: Strictly `0` GPL, LGPL, AGPL, CC-BY-SA, CERN-OHL-S/W/1.2, or NC boards and `0` legacy copyleft weight initializations or rollouts.

---

## 2. Canonical Version-Free ONNX Models (`models/`)

### Schematic & Recognition (`SCH` + Shared `Sense`)
- `models/sense/sense.onnx` — `oxme.sense.v1` (`6.36 MB`, `sha256:fe3d05e8d1d2...`) — Subcircuit recognition & RAG embedding (Rust zero-dep)
- `models/draft/draft.onnx` — `oxme.draft.v2` (`7.08 MB`, `sha256:24846129edd9...`) — Schematic layout generation (52-dim Train-Serve aligned)
- `models/draft/draft_judge.onnx` — `oxme.draft_judge.v1` (`4.10 MB`, `sha256:466560c49343...`) — Schematic readability & 6-mode defect critic (CAD Probe AUC `0.5178`, Engine Probe AUC `0.5080`)

### PCB Placement & Routability Critics (`PCB`)
- `models/macro/macro.onnx` — `oxme.macro.v1` (`6.54 MB`, `sha256:34bb670e8b1f...`) — Whole-board macro floorplanning
- `models/micro/micro.onnx` — `oxme.micro.v1` (`8.44 MB`, `sha256:1e00b7642596...`) — Subcircuit fine placement RL (`fast`/`turbo` unified tiers)
- `models/micro/micro_judge_balanced.onnx` — `oxme.micro_judge.v1` (`5.12 MB`, `sha256:7502ef1f70d5...`) — Routability critic (Balanced)
- `models/micro/micro_judge_copper.onnx` — `oxme.micro_judge.v1` (`5.12 MB`, `sha256:25e0c1bca349...`) — Routability critic (Copper-First)

---

## 3. Distilled Production RAG Packs (`rag/`)

Recommended lightweight production trio (**`8.20 MB`** combined, version-free canonical names):
- `rag/distilled-rag-pack.lite.json` (`4.82 MB`): `555` schemes, `560` submodules, `250` project schemes across `28` L2 categories
- `rag/seed-modules.lite.json` (`3.04 MB`): `696` `board_proven` subcircuit blueprints
- `rag/recurring-pitfalls.lite.json` (`0.34 MB`): **`240`** semantically distilled bilingual lesson cards (`min_project_support=3`, `max=717`, `0` single-board clutter)

Full editions (`distilled-rag-pack.json`, `seed-modules.json`, `recurring-pitfalls.json`) and `pgix_labels.jsonl` (`9,050` subcircuits) are also generated alongside `rag/manifest.json` (gitignored large assets; distributed via Release artifacts).

---

## 4. Open Labeled Dataset & Bench-40 Calibration (`datasets/`)

- `datasets/v4_project_annotations_apache2.jsonl.gz` (**`1,163`** pure-permissive 3-CAD project annotations: `515` AD26, `166` official-rendered JLC, `482` KiCad; `14.97 MB`)
- `datasets/v4_cross_audit_apache2.jsonl.gz` (`45` multi-engine blind cross-audit calibration annotations; `0.45 MB`)
- `datasets/engine_calibration_registry.json`, `datasets/calibration_anchor_20.json`, `datasets/cross_audit_calibration.json`, and `datasets/manifest.json` (see [datasets/README.md](./datasets/README.md))
