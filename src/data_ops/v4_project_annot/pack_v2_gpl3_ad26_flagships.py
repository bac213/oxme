# -*- coding: utf-8 -*-
r"""Pack Zone 2 (`gpl3`) AD26 Flagship Boards into V4.2 Workspaces for Free Gemini Web (`v1.5-gpl3` prep).

Strictly Zone 2 (`GPL-3.0 / LGPL / CC-BY-SA-4.0` ONLY; ZERO CERN-OHL-S/W/1.2, ZERO CC-BY-SA-3.0, ZERO NC).
Every workspace project_id carries explicit `ad26__gpl3_*` prefix and manifests/annotations are written strictly
to Zone 2 isolated paths (`v2_gpl3_ad26_flagship_gemini_web_manifest.json` -> `annotations_v2_gpl3/`).
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (str(OXME_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
import pack_project_workspace as PW  # noqa: E402

ALLOWED_GPL3_SPDX = {
    "GPL-3.0", "GPL-3.0-only", "GPL-3.0-or-later",
    "LGPL-3.0", "LGPL-3.0-only", "LGPL-3.0-or-later",
    "LGPL-2.1", "LGPL-2.1-only", "LGPL-2.1-or-later",
    "CC-BY-SA-4.0",
}

AD26_GPL3_DIR = P.DATASETS_DIR / "raw_cad" / "ad26_expansion" / "gpl3"


def _family_key(bid: str, repo: str) -> str:
    body = bid.lower()
    body = re.sub(r"_[0-9a-f]{4}$", "", body)
    body = re.sub(r"[_-](\d+v\d+|v\d+(\.\d+)?|r\d+[_.]\d+|rev[_-]?\d+[a-z]?)$", "", body)
    body = re.sub(r"[_-]0\d$", "", body)
    return f"{repo.lower()}::{body}"


def main() -> int:
    t0 = time.time()
    qm = json.loads((AD26_GPL3_DIR / "ad26_gpl3_4gate_quality_manifest.json").read_text(encoding="utf-8"))
    boards = qm.get("boards") or {}

    # 1. Filter to Zone 2 GPL3 flagship sweet-spot boards (accepted + PDF + 1-6 sheets + flagship complexity)
    cands: List[Tuple[float, str, Dict[str, Any]]] = []
    for bid, b in boards.items():
        if not (b.get("accepted") and b.get("has_pdf")):
            continue
        lic = str(b.get("license") or "").strip()
        if lic not in ALLOWED_GPL3_SPDX:
            continue
        m = b.get("metrics") or {}
        layers = int(m.get("layers") or 2)
        n_comp = int(m.get("n_comp") or 0)
        sch = int(b.get("sch_sheets") or 0)
        if not (layers >= 4 or sch >= 2 or n_comp >= 60):
            continue
        if sch > 6:
            # Keep ultra-multi-sheet (>6 sheets) for Codex/Helium later; 1-6 sheets is Gemini Web's sweet spot!
            continue
        score = layers * 35.0 + sch * 22.0 + min(n_comp, 400) * 0.5
        cands.append((score, bid, b))

    # Deduplicate revisions per family & cap max 2 boards per repo for maximum diversity
    by_fam: Dict[str, List[Tuple[float, str, Dict[str, Any]]]] = collections.defaultdict(list)
    for sc, bid, b in cands:
        by_fam[_family_key(bid, str(b.get("repo") or bid))].append((sc, bid, b))
    fam_best = [sorted(v, key=lambda x: (-x[0], x[1]))[0] for v in by_fam.values()]

    by_repo: Dict[str, List[Tuple[float, str, Dict[str, Any]]]] = collections.defaultdict(list)
    for sc, bid, b in fam_best:
        by_repo[str(b.get("repo") or bid)].append((sc, bid, b))
    selected: List[Tuple[float, str, Dict[str, Any]]] = []
    for grp in by_repo.values():
        selected.extend(sorted(grp, key=lambda x: (-x[0], x[1]))[:2])
    selected.sort(key=lambda x: (-x[0], x[1]))

    print(f"[PACK GPL3 AD26] sweet-spot flagship cands={len(cands)} -> dedup/capped={len(selected)} ({len(by_repo)} repos)", flush=True)

    eligible: List[Dict[str, Any]] = []
    skipped = collections.Counter()

    for idx, (sc, bid, b) in enumerate(selected, 1):
        lic = str(b["license"]).strip()
        assert lic in ALLOWED_GPL3_SPDX, f"Forbidden license blocked: {bid} ({lic})"
        src_dir = AD26_GPL3_DIR / "exports" / bid
        pcb_p = src_dir / "ad26_pcb_geometry.json"
        if not pcb_p.is_file():
            skipped["missing_export"] += 1
            continue
        # Ensure explicit `gpl3_` marker in project_id so Zone 2 is visibly impossible to confuse with Zone 1!
        norm_bid = bid if bid.startswith("gpl3_") else f"gpl3_{bid}"
        pid = f"ad26__{norm_bid}"
        m = b.get("metrics") or {}
        layers = int(m.get("layers") or 2)
        proj = {
            "project_id": pid,
            "raw_id": bid,
            "cad_source": "ad26",
            "repo": b["repo"],
            "license": lic,
            "source_dir": str(src_dir),
            "copper_layers": layers,
            "track_count": int(m.get("n_trk") or 0),
            "via_count": int(m.get("n_via") or 0),
        }
        try:
            ws = PW.pack_project(proj, force=False)
            gt = json.loads((ws / "ground_truth.json").read_text(encoding="utf-8"))
        except Exception as exc:
            skipped["pack_err"] += 1
            continue

        n_ics = len(gt.get("active_ics") or [])
        n_sch_imgs = sum(1 for im in (gt.get("rendered_images") or []) if "sch_" in im)
        has_pcb = any("pcb_" in im for im in (gt.get("rendered_images") or []))
        if n_ics < 1 or n_ics > 18:
            skipped["ic_out_of_sweet_spot"] += 1
            continue
        if n_sch_imgs < 1 or n_sch_imgs > 6:
            skipped["sch_out_of_sweet_spot"] += 1
            continue
        if not has_pcb:
            skipped["zero_pcb_render"] += 1
            continue

        eligible.append({
            "project_id": pid,
            "raw_id": bid,
            "zone": "gpl3",
            "cad_source": "ad26",
            "repo": b["repo"],
            "license_spdx": lic,
            "copper_layers": layers,
            "n_comps": len(gt.get("components") or []),
            "n_ics": n_ics,
            "n_sch_imgs": n_sch_imgs,
            "source_dir": str(src_dir),
            "priority": round(layers * 35.0 + n_ics * 16.0 + n_sch_imgs * 20.0 + min(len(gt.get("components") or []), 350) * 0.5, 1),
        })
        if idx % 40 == 0 or idx == len(selected):
            print(f"  [PACK GPL3 {idx}/{len(selected)}] eligible={len(eligible)} skipped={dict(skipped)} ({time.time()-t0:.1f}s)", flush=True)

    eligible.sort(key=lambda x: (-x["priority"], x["project_id"]))
    out_p = P.V4_CORPUS_DIR / "v2_gpl3_ad26_flagship_gemini_web_manifest.json"
    doc = {
        "schema": "oxme.v2_flagship_manifest.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "license_zone": "gpl3_isolated_only",
        "assigned_engine": "gemini_web_tasks_neon_v42",
        "task_label": "V2_GPL3_AD26_GEMINI_WEB",
        "count": len(eligible),
        "by_spdx": dict(collections.Counter(x["license_spdx"] for x in eligible)),
        "skipped": dict(skipped),
        "projects": eligible,
    }
    out_p.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {out_p.name} | count={len(eligible)} | by_spdx={doc['by_spdx']} ({time.time()-t0:.1f}s)", flush=True)
    for i, x in enumerate(eligible[:8], 1):
        print(f"  {i}. L{x['copper_layers']} S{x['n_sch_imgs']} IC{x['n_ics']:2d} C{x['n_comps']:3d} | {x['project_id'][:52]} ({x['license_spdx']})", flush=True)

    # Smoke-test build_packet on top 2 boards
    import gemini_web_bridge as gwb
    for x in eligible[:2]:
        pkt = gwb.build_packet(x)
        print(f"  [PACKET OK] {x['project_id'][:46]} | pages={pkt['pdf_pages']} pdf={pkt['pdf_kb']:.0f}KB gt={pkt['gt_txt_kb']:.1f}KB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
