# OXME Zone 1 — Apache-2.0 Permissive Release (`apache2/`, `v1.1.0-apache2`)

> **License**: **`Apache-2.0`** (complete verbatim text in [LICENSE](./LICENSE); attribution notice in [NOTICE](./NOTICE))  
> **Suite Version**: `1.1.0` (`status: complete`, **`7/7`** verified ONNX models, **`42.76 MB`**, Champion-Gated zero-regression)  
> **Model Manifest**: [manifest.json](./manifest.json) (`oxme.model-manifest.v2`, see [CONTRACTS.md](../CONTRACTS.md))  
> **RAG Manifest**: [rag/manifest.json](./rag/manifest.json) (`oxme.rag-manifest.v1`, `1,690` boards / `12,403` subcircuits)  
> **Third-Party Attribution Ledger**: [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) (`3,983` verified permissive open-hardware repositories, `6,430` boards)

---

## 1. Clean-Room Guarantees

- **100% From-Scratch (`from_scratch_clean_room`)**: Every neural weight in this directory was trained strictly from random initialization exclusively on permissive open-source hardware designs (`MIT`, `MIT-0`, `Apache-2.0`, `BSD-*`, `0BSD`, `ISC`, `CC0-1.0`, `Unlicense`, `Public Domain`, `CERN-OHL-P-2.0`, `CC-BY-4.0`, `CC-BY-3.0`, `Zlib`, `BSL-1.0`, `WTFPL`).
- **Zero Copyleft / ShareAlike / NC**: Strictly `0` GPL, LGPL, AGPL, CC-BY-SA, CERN-OHL-S/W/1.2, or NC boards and `0` legacy copyleft weight initializations or rollouts.

---

## 2. Canonical Version-Free ONNX Models (`models/`)

### Schematic & Recognition (`SCH` + Shared `Sense`)
- `models/sense/sense.onnx` — `oxme.sense.v1` (`6.36 MB`, `sha256:bf4db51d9958...`) — Subcircuit recognition & RAG embedding (Rust zero-dep; `v1.0.0` champion retained)
- `models/draft/draft.onnx` — `oxme.draft.v2` (`7.08 MB`, `sha256:869071c295cc...`) — Schematic layout generation (`v1.1.0` upgraded: `pin_axis=83.56% (+2.87%)`, `val netF1=91.37%`)
- `models/draft/draft_judge.onnx` — `oxme.draft_judge.v1` (`4.10 MB`, `sha256:ad418eb31552...`) — Schematic readability & 6-mode defect critic (`v1.1.0` upgraded: `sameL2_wacc=61.20% (+2.25%)`, `val_defAUC=0.9942`, `test_defAUC=0.9923`)

### PCB Placement & Routability Critics (`PCB`)
- `models/macro/macro.onnx` — `oxme.macro.v1` (`6.54 MB`, `sha256:7a47ec99387b...`) — Whole-board macro floorplanning (`v1.0.0` champion retained)
- `models/micro/micro.onnx` — `oxme.micro.v1` (`8.44 MB`, `sha256:58aaca1d692f...`) — Subcircuit fine placement RL (`fast`/`turbo` unified tiers; `v1.0.0` champion retained)
- `models/micro/micro_judge_balanced.onnx` — `oxme.micro_judge.v1` (`5.12 MB`, `sha256:ba514753e44b...`) — Routability critic Balanced (`v1.1.0` upgraded: `R5 S=+0.5668`, `Top1Hit=96.35%`, `Test AUC=0.9446`, `JLC AUC=0.9413`)
- `models/micro/micro_judge_copper.onnx` — `oxme.micro_judge.v1` (`5.12 MB`, `sha256:fda4f31708ca...`) — Routability critic Copper-First (`v1.1.0` upgraded: `R5 S=+0.7138 (+0.102)`, `CuR1=0.0029 (-66%)`, `K296 S=+0.5545`, `Test AUC=0.9563`)

---

## 3. Distilled Production RAG Packs (`rag/`)

Recommended lightweight production trio (**`8.28 MB`** combined, version-free canonical names):
- `rag/distilled-rag-pack.lite.json` (`4.72 MB`): `560` schemes, `560` submodules, `250` project schemes across `28` L2 categories
- `rag/seed-modules.lite.json` (`3.22 MB`): `741` `board_proven` subcircuit blueprints
- `rag/recurring-pitfalls.lite.json` (`0.34 MB`): **`240`** semantically distilled bilingual lesson cards (`min_project_support=3`, `max=998`, `0` single-board clutter)

Full editions (`distilled-rag-pack.json` `18.40 MB`, `seed-modules.json` `15.21 MB` / `2,280` modules, `recurring-pitfalls.json` `0.87 MB` / `740` canonical cards) and `pgix_labels.jsonl` (`12,403` subcircuits) are also generated alongside `rag/manifest.json` (gitignored large assets; distributed via Release artifacts).

---

## 4. Open Labeled Dataset & Bench-40 Calibration (`datasets/`)

- `datasets/v4_project_annotations_apache2.jsonl.gz` (**`1,690`** pure-permissive 3-CAD project annotations: `561` AD26, `206` official-rendered JLC, `923` KiCad; `20.62 MB`)
- `datasets/v4_cross_audit_apache2.jsonl.gz` (`45` multi-engine blind cross-audit calibration annotations; `0.45 MB`)
- `datasets/engine_calibration_registry.json`, `datasets/calibration_anchor_20.json`, `datasets/cross_audit_calibration.json`, and `datasets/manifest.json` (see [datasets/README.md](./datasets/README.md))
