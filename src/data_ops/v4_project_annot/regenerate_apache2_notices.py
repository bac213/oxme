# -*- coding: utf-8 -*-
r"""Regenerate complete, audited `apache2/THIRD_PARTY_NOTICES.md`
covering ALL 100% pure-permissive repositories across SCH, Sense, Macro, and Micro (`v4.0.0-apache2`).
"""
from __future__ import annotations

import collections
import gzip
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, Set, Tuple

import torch

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (str(OXME_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
from build_permissive_pcb_packs import PERM_SPDX, build_strict_license_index, is_permissive_spdx, resolve_spdx  # noqa: E402


def main() -> int:
    by_bid, by_repo = build_strict_license_index()
    # (repo_lower, cad) -> {"repo": display, "cad": cad, "spdx": spdx, "boards": set[board_id], "modalities": set[str]}
    ledger: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _add(repo: str, cad: str, spdx: str, bid: str, mod: str) -> None:
        r_disp = str(repo or bid or "").strip()
        if not r_disp:
            return
        sp = str(spdx or "").strip()
        if not is_permissive_spdx(sp):
            raise AssertionError(f"Non-permissive SPDX leaked into Apache-2.0 ledger: repo={r_disp!r} cad={cad} spdx={sp!r} mod={mod}")
        key = (r_disp.lower(), cad.lower())
        ent = ledger.setdefault(key, {"repo": r_disp, "cad": cad.lower(), "spdx": sp, "boards": set(), "modalities": set()})
        ent["boards"].add(str(bid or r_disp))
        ent["modalities"].add(mod)

    # 1. V4 SCH / Sense / Draft-Judge corpus (license_audit_v4.json)
    lic_v4 = P.V4_CORPUS_DIR / "license_audit_v4.json"
    if lic_v4.is_file():
        lv = json.loads(lic_v4.read_text(encoding="utf-8")).get("projects") or {}
        for pid, info in lv.items():
            if info.get("zone") != "apache2_permissive":
                continue
            sp = str(info.get("license_spdx") or "").strip()
            if not is_permissive_spdx(sp):
                continue
            cad = str(info.get("cad") or ("ad26" if pid.startswith("ad26__") else ("jlc" if pid.startswith("jlc__") else "kicad"))).lower()
            _add(str(info.get("repo") or pid), cad, sp, pid, "SCH/Sense")

    # 2. Pure-permissive KiCad Sense manifest_v2.json
    man_p = P.DS_SENSE_DIR / "manifest_v2.json"
    if man_p.is_file():
        for b in (json.loads(man_p.read_text(encoding="utf-8")).get("boards") or []):
            sp = str(b.get("license_spdx") or "").strip()
            if is_permissive_spdx(sp):
                _add(str(b.get("repo") or b.get("board_id")), "kicad", sp, str(b.get("board_id") or ""), "Sense")

    # 3. Clean-room pure-permissive Macro train bundles
    perm_root = P.V4_EXPORTS_DIR / "permissive_pcb"
    for fname, cad in (
        ("boardflow_macro_v1.pt.gz", "kicad"),
        ("ad_macro_boardflow_v22_5gate.pt.gz", "ad26"),
        ("jlc_macro_boardflow_v2.pt.gz", "jlc"),
    ):
        fp = perm_root / "macro" / fname
        with gzip.open(fp, "rb") as f:
            bundle = torch.load(f, map_location="cpu", weights_only=False)
        for meta in (bundle["train"].get("metas") or []):
            sp = resolve_spdx(meta or {}, by_bid, by_repo)
            _add(str((meta or {}).get("repo") or (meta or {}).get("board_id")), cad, sp, str((meta or {}).get("board_id") or ""), "Macro")

    # 4. Clean-room pure-permissive Micro train packs
    for fname, cad in (
        ("v3_layout_train.pkl", "kicad"),
        ("ad_micro_train_v22_5gate.pkl", "ad26"),
        ("jlc_micro_train_v2.pkl", "jlc"),
        ("v3_critic_routed_train.pkl", "kicad"),
    ):
        fp = perm_root / "micro" / fname
        rows = pickle.loads(fp.read_bytes())
        for r in rows:
            meta = r.get("sample", r) if isinstance(r, dict) else {}
            if not isinstance(meta, dict):
                meta = {}
            if isinstance(r, dict) and meta is not r:
                merged = dict(meta)
                for k in ("board_id", "repo", "license", "license_spdx"):
                    if r.get(k) and not merged.get(k):
                        merged[k] = r[k]
                meta = merged
            sp = resolve_spdx(meta, by_bid, by_repo)
            _add(str(meta.get("repo") or meta.get("board_id")), cad, sp, str(meta.get("board_id") or ""), "Micro")

    cad_cnt = collections.Counter()
    spdx_cnt = collections.Counter()
    total_boards = 0
    rows_sorted = sorted(ledger.values(), key=lambda x: (x["cad"], x["repo"].lower()))
    for ent in rows_sorted:
        nb = len(ent["boards"])
        total_boards += nb
        cad_cnt[ent["cad"]] += 1
        spdx_cnt[ent["spdx"]] += 1

    lines = [
        "# Third-Party Open-Hardware Attribution Notices (`OXME v4.0.0-apache2`)",
        "",
        f"- **Suite Version**: `4.0.0` (`apache2-permissive` — Full 5-Line Clean-Room From-Scratch Suite)",
        f"- **Generated At**: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        "- **Permissive-Only Verified**: `true` (`0` GPL / LGPL / CERN-OHL-S / CERN-OHL-W / CERN-OHL-1.2 / CC-BY-SA / NC boards included)",
        f"- **Total Verified Permissive Repositories**: `{len(rows_sorted)}` unique `(repo, cad)` entries covering `{total_boards}` unique board IDs across SCH, Sense, Macro, and Micro",
        f"- **Unique Repos by CAD**: `{dict(sorted(cad_cnt.items()))}`",
        f"- **Unique Repos by SPDX License**: `{dict(sorted(spdx_cnt.items()))}`",
        "",
        "All 7 ONNX neural models (`sense`, `draft`, `draft_judge`, `macro`, `micro`, `micro_judge_balanced`,",
        "`micro_judge_copper`) and companion assets in `apache2/` were trained strictly",
        "**From-Scratch** exclusively on the permissive open-source hardware repositories listed below.",
        "",
        "| Repository | CAD | SPDX License | Modalities | Boards |",
        "| :--- | :---: | :--- | :--- | ---: |",
    ]
    for ent in rows_sorted:
        mods = ", ".join(sorted(ent["modalities"]))
        lines.append(f"| `{ent['repo']}` | {ent['cad']} | `{ent['spdx']}` | {mods} | {len(ent['boards'])} |")

    out_p = P.RELEASE_APACHE2_DIR / "THIRD_PARTY_NOTICES.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[NOTICES OK] Wrote {out_p}: {len(rows_sorted)} unique permissive repos, {total_boards} boards, cad={dict(cad_cnt)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
