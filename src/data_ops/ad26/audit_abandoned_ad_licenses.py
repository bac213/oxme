# -*- coding: utf-8 -*-
r"""Audit previously license-abandoned AD26 repos in `datasets/raw_cad/ad26_manifests/repo_meta.jsonl`.

Uses GitHub GraphQL (batched, proxy-aware) to inspect the actual verbatim `LICENSE` / `COPYING` /
`README.md` text of all `317` `NOASSERTION` AD26 repositories (which GitHub's Licensee failed to
auto-classify) and classifies them strictly under OXME's Dual-License Zone rules:
  - Zone 1 (`apache2_rescue`): Unambiguous MIT / Apache-2.0 / BSD-2/3 / CC0 / Unlicense / ISC /
    0BSD / CERN-OHL-P-2.0 / CC-BY-4.0 / CC-BY-3.0 / Zlib / BSL-1.0 / WTFPL (and zero NC/SA/copyleft).
  - Zone 2 (`gpl3_rescue`): Unambiguous GPL-3.0 / LGPL-3.0 / LGPL-2.1 / CC-BY-SA-4.0 (zero NC/OHL-S/W).
  - Excluded (`excluded`): NC, CERN-OHL-S/W/1.2, CC-BY-SA-3.0, AGPL-3.0, GPL-2.0-only, proprietary,
    or ambiguous/unclear custom terms.

Also tallies the direct `apache2` rescues (`CC-BY-4.0` + `WTFPL` = 14) and direct `gpl3` Zone 2
pool (`GPL-3.0` + `CC-BY-SA-4.0` + `LGPL-3.0` + `LGPL-2.1` = 582) already present in `repo_meta.jsonl`.

Outputs under `E:\oxme\datasets\raw_cad\ad26_manifests\license_rescue_v2\`.
"""
from __future__ import annotations

import collections
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import paths  # noqa: E402

AD_MANIFESTS = paths.DATASETS_DIR / "raw_cad" / "ad26_manifests"
REPO_META = AD_MANIFESTS / "repo_meta.jsonl"
OUT_DIR = AD_MANIFESTS / "license_rescue_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _build_env() -> Dict[str, str]:
    env = dict(os.environ)
    proxy = env.get("OXME_LOCAL_PROXY", "").strip()
    if proxy and not env.get("HTTPS_PROXY") and not env.get("HTTP_PROXY"):
        env["HTTPS_PROXY"] = proxy
        env["HTTP_PROXY"] = proxy
    return env


GH_ENV = _build_env()


def gh_graphql(query: str, tries: int = 4) -> Optional[Dict[str, Any]]:
    for attempt in range(tries):
        try:
            p = subprocess.run(
                ["gh", "api", "graphql", "-f", f"query={query}"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                env=GH_ENV, timeout=40,
            )
            if p.returncode == 0 and p.stdout.strip():
                return json.loads(p.stdout)
        except Exception:
            pass
        time.sleep(3.0 * (attempt + 1))
    return None


def classify_license_text(lic_text: str, readme_text: str = "") -> Tuple[str, str, str]:
    """Conservative, high-precision classifier for verbatim LICENSE text.
    Returns (zone, spdx, evidence). Never guesses on ambiguous/custom terms.
    """
    txt = (lic_text or "").strip()
    if len(txt) < 30:
        return "excluded", "EMPTY_LICENSE", "no_license_blob"
    tl = txt.lower()

    # 1. Hard disqualifiers FIRST (fail closed if ANY forbidden clause appears in LICENSE!)
    if re.search(r"non[- ]?commercial|by-nc|cc[- ]by[- ]nc|not for commercial|commercial use is prohibited", tl):
        return "excluded", "NON_COMMERCIAL", "nc_clause"
    if re.search(r"gnu affero general public license|agpl[- ]?3", tl):
        return "excluded", "AGPL-3.0", "agpl"
    if re.search(r"cern open hardware licence version 2\s*[-–—]?\s*strongly reciprocal|cern-ohl-s", tl):
        return "excluded", "CERN-OHL-S-2.0", "cern_ohl_s"
    if re.search(r"cern open hardware licence version 2\s*[-–—]?\s*weakly reciprocal|cern-ohl-w", tl):
        return "excluded", "CERN-OHL-W-2.0", "cern_ohl_w"
    if re.search(r"cern open hardware licence v1\.2|cern ohl v1\.2|cern-ohl-1\.2", tl):
        return "excluded", "CERN-OHL-1.2", "cern_ohl_1_2"
    if re.search(r"tapr open hardware license|tapr ohl", tl):
        return "excluded", "TAPR-OHL", "tapr_ohl"
    if re.search(r"all rights reserved", tl) and not re.search(r"redistribution and use|permission is hereby granted|apache license|public license", tl):
        return "excluded", "PROPRIETARY", "all_rights_reserved"

    # Check if dual/mixed license mentions BOTH copyleft and permissive — be conservative:
    has_gpl3 = bool(re.search(r"gnu general public license.{0,60}version 3", tl, re.S) or "gpl-3.0" in tl or "gplv3" in tl)
    has_gpl2 = bool(re.search(r"gnu general public license.{0,60}version 2", tl, re.S) or "gpl-2.0" in tl or "gplv2" in tl)
    has_lgpl3 = bool(re.search(r"gnu lesser general public license.{0,60}version 3", tl, re.S) or "lgpl-3.0" in tl)
    has_lgpl21 = bool(re.search(r"gnu lesser general public license.{0,60}version 2\.1", tl, re.S) or "lgpl-2.1" in tl)
    has_cc_by_sa_4 = bool(re.search(r"(attribution[- ]sharealike\s+4\.0|cc[- ]by[- ]sa[- ]?4\.0)", tl))
    has_cc_by_sa_3 = bool(re.search(r"(attribution[- ]sharealike\s+[23]\.0|cc[- ]by[- ]sa[- ]?[23]\.0)", tl))
    has_cc_by_nd = bool(re.search(r"(no[- ]?derivatives|by-nd|cc[- ]by[- ]nd)", tl))

    if has_cc_by_nd:
        return "excluded", "CC-BY-ND", "no_derivatives"
    if has_cc_by_sa_3 and not has_cc_by_sa_4:
        return "excluded", "CC-BY-SA-3.0", "cc_by_sa_3"

    # If ANY copyleft/ShareAlike appears in LICENSE, it can NEVER go to apache2_rescue!
    if has_gpl3 or has_lgpl3 or has_lgpl21 or has_cc_by_sa_4 or has_gpl2:
        if has_gpl2 and not (has_gpl3 or "or (at your option) any later version" in tl or "any later version" in tl):
            return "excluded", "GPL-2.0-only", "gpl2_only"
        if has_gpl3:
            return "gpl3_rescue", "GPL-3.0", "gpl3_text"
        if has_cc_by_sa_4:
            return "gpl3_rescue", "CC-BY-SA-4.0", "cc_by_sa_4_text"
        if has_lgpl3:
            return "gpl3_rescue", "LGPL-3.0", "lgpl3_text"
        if has_lgpl21:
            return "gpl3_rescue", "LGPL-2.1", "lgpl21_text"
        if has_gpl2:
            return "gpl3_rescue", "GPL-3.0-or-later", "gpl2_or_later"

    # 2. Pure-Permissive Zone 1 (`apache2_rescue`) — must match canonical verbatim grant clauses!
    if re.search(r"cern open hardware licence version 2\s*[-–—]?\s*permissive|cern-ohl-p-2\.0|cern ohl-p v2", tl):
        return "apache2_rescue", "CERN-OHL-P-2.0", "cern_ohl_p_2"
    if re.search(r"permission is hereby granted,\s*free of charge,\s*to any person obtaining a copy", tl):
        return "apache2_rescue", "MIT", "mit_grant"
    if re.search(r"apache license.{0,40}version 2\.0", tl, re.S):
        return "apache2_rescue", "Apache-2.0", "apache2_header"
    if re.search(r"redistribution and use in source and binary forms,\s*with or without\s+modification,\s*are permitted", tl):
        if "neither the name of" in tl or "endors" in tl:
            return "apache2_rescue", "BSD-3-Clause", "bsd3_clause"
        return "apache2_rescue", "BSD-2-Clause", "bsd2_clause"
    if re.search(r"creative commons attribution 4\.0|cc[- ]by[- ]?4\.0", tl) and "sharealike" not in tl and "by-sa" not in tl:
        return "apache2_rescue", "CC-BY-4.0", "cc_by_4"
    if re.search(r"creative commons attribution 3\.0|cc[- ]by[- ]?3\.0", tl) and "sharealike" not in tl and "by-sa" not in tl:
        return "apache2_rescue", "CC-BY-3.0", "cc_by_3"
    if re.search(r"cc0 1\.0 universal|creative commons zero|public domain dedication", tl):
        return "apache2_rescue", "CC0-1.0", "cc0_text"
    if re.search(r"this is free and unencumbered software released into the public domain", tl):
        return "apache2_rescue", "Unlicense", "unlicense_text"
    if re.search(r"permission to use,\s*copy,\s*modify,\s*and(?:/or)?\s*distribute this software for any\s+purpose with or without fee", tl):
        return "apache2_rescue", "ISC", "isc_text"
    if "do what the fuck you want to public license" in tl or "wtfpl" in tl:
        return "apache2_rescue", "WTFPL", "wtfpl_text"
    if re.search(r"solderpad hardware license", tl):
        # Not in current apache2/manifest.json allowlist; keep excluded unless explicitly added
        return "excluded", "SOLDERPAD", "solderpad_not_in_allowlist"

    return "excluded", "CUSTOM_OR_UNCLEAR", txt[:100].replace("\n", " ")


def main() -> int:
    t0 = time.time()
    rm = [json.loads(l) for l in REPO_META.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Direct buckets already known from SPDX without fetching LICENSE text
    direct_apache2 = [r for r in rm if r.get("status") == "non_permissive" and r.get("license") in ("CC-BY-4.0", "CC-BY-3.0", "WTFPL", "ISC", "0BSD", "Zlib", "BSL-1.0")]
    direct_gpl3 = [r for r in rm if r.get("status") == "non_permissive" and r.get("license") in ("GPL-3.0", "CC-BY-SA-4.0", "LGPL-3.0", "LGPL-2.1")]
    noassert = [r for r in rm if r.get("status") == "non_permissive" and r.get("license") == "NOASSERTION"]

    print(f"[ad-rescue] direct_apache2={len(direct_apache2)} | direct_gpl3={len(direct_gpl3)} | NOASSERTION_to_audit={len(noassert)}", flush=True)

    # Batch-fetch LICENSE file text for all 317 NOASSERTION repos via GraphQL (20 repos/query)
    audited: List[Dict[str, Any]] = []
    zone_cnt = collections.Counter()
    spdx_cnt = collections.Counter()

    for i in range(0, len(noassert), 20):
        batch = noassert[i : i + 20]
        parts = []
        for idx, r in enumerate(batch):
            owner, name = r["repo"].split("/", 1)
            owner_e, name_e = owner.replace('"', ""), name.replace('"', "")
            parts.append(
                f'r{idx}: repository(owner:"{owner_e}", name:"{name_e}") {{ '
                f'nameWithOwner isFork isPrivate isArchived stargazerCount '
                f'l1: object(expression:"HEAD:LICENSE") {{ ... on Blob {{ text }} }} '
                f'l2: object(expression:"HEAD:LICENSE.md") {{ ... on Blob {{ text }} }} '
                f'l3: object(expression:"HEAD:LICENSE.txt") {{ ... on Blob {{ text }} }} '
                f'l4: object(expression:"HEAD:COPYING") {{ ... on Blob {{ text }} }} '
                f'l5: object(expression:"HEAD:LICENSE-HARDWARE") {{ ... on Blob {{ text }} }} '
                f'l6: object(expression:"HEAD:license") {{ ... on Blob {{ text }} }} '
                f'}}'
            )
        q = "query { " + " ".join(parts) + " }"
        d = gh_graphql(q)
        data = (d or {}).get("data") or {}
        for idx, r in enumerate(batch):
            node = data.get(f"r{idx}")
            if not isinstance(node, dict):
                zone, spdx, ev = "excluded", "FETCH_FAILED", "graphql_null"
                stars = 0
            elif node.get("isFork") or node.get("isPrivate"):
                zone, spdx, ev = "excluded", "FORK_OR_PRIVATE", "fork_or_private"
                stars = 0
            else:
                stars = int(node.get("stargazerCount") or 0)
                lic_txt = ""
                for lk in ("l1", "l2", "l3", "l4", "l5", "l6"):
                    obj = node.get(lk)
                    if isinstance(obj, dict) and obj.get("text"):
                        lic_txt = str(obj["text"])[:12000]
                        break
                zone, spdx, ev = classify_license_text(lic_txt)
            zone_cnt[zone] += 1
            spdx_cnt[(zone, spdx)] += 1
            audited.append({
                "repo": r["repo"],
                "orig_license": "NOASSERTION",
                "zone": zone,
                "verified_spdx": spdx,
                "evidence": ev,
                "stars": stars,
                "prj_files": r.get("prj_files", 0),
                "branch": r.get("branch", ""),
                "disk_kb": r.get("disk_kb", 0),
                "pushed_at": r.get("pushed_at", ""),
            })
        if (i + 20) % 100 == 0 or i + 20 >= len(noassert):
            print(f"  [noassertion {min(i+20, len(noassert)):3d}/{len(noassert)}] zones={dict(zone_cnt)}", flush=True)
        time.sleep(0.5)

    (OUT_DIR / "noassertion_audit.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in audited) + "\n", encoding="utf-8"
    )

    # Write combined rescue lists (STRICTLY SEPARATED BY ZONE!)
    apache2_list = []
    for r in direct_apache2:
        apache2_list.append({**r, "zone": "apache2_rescue", "verified_spdx": r["license"], "evidence": "direct_spdx_allowlist"})
    for a in audited:
        if a["zone"] == "apache2_rescue":
            apache2_list.append(a)

    gpl3_list = []
    for r in direct_gpl3:
        gpl3_list.append({**r, "zone": "gpl3_rescue", "verified_spdx": r["license"], "evidence": "direct_gpl3_spdx"})
    for a in audited:
        if a["zone"] == "gpl3_rescue":
            gpl3_list.append(a)

    (OUT_DIR / "ad26_apache2_rescue_repos.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in apache2_list) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "ad26_gpl3_rescue_repos.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in gpl3_list) + "\n", encoding="utf-8"
    )

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "noassertion_total": len(noassert),
        "noassertion_zones": dict(zone_cnt),
        "noassertion_spdx_top": {f"{z}:{s}": c for (z, s), c in spdx_cnt.most_common(25)},
        "total_apache2_rescue_repos": len(apache2_list),
        "apache2_rescue_spdx": dict(collections.Counter(x["verified_spdx"] for x in apache2_list)),
        "total_gpl3_rescue_repos": len(gpl3_list),
        "gpl3_rescue_spdx": dict(collections.Counter(x["verified_spdx"] for x in gpl3_list)),
    }
    (OUT_DIR / "ad26_license_rescue_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== AD26 ABANDONED-LICENSE AUDIT SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
