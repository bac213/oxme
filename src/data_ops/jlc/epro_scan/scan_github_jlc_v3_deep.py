# -*- coding: utf-8 -*-
r"""GitHub JLC EDA / EasyEDA Pro Deep Sharded Delta Scanner (v3, Apache-2.0 Clean-Room).

Discovers NET-NEW permissive-license GitHub repositories containing native EasyEDA / JLC EDA Pro
projects (.epro, .epro2, .eprj3, unpacked .epcb/.esch) that were missed by the v2 shallow scan:
  1. Time-sharded & license-scoped Repo Search (breaks GitHub's 1000-result & stars-only ceiling,
     covering 2024-2026 repos + Chinese keywords: 立创 / 嘉立创EDA / 立创开源 / epro / EasyEDA Pro).
  2. Expanded Code Search including `extension:esch2` (498+ hits missed by v2), `extension:epcb2`,
     `extension:epro`, `extension:epro2`, `extension:eprj3`, `extension:epcb`, `extension:esch`,
     and Pro v3 header magic (`"DOCHEAD" "SCH_PAGE"` / `"DOCHEAD" "PCB"`).
  3. Delta-only GraphQL metadata + git/trees scan: skips all 1,724 repos already audited in v2
     so we get an exact, fast measurement of remaining net-new GitHub JLC Pro yield.
  4. Strict SPDX allowlist aligned 100% with `apache2/manifest.json`; logs GPL-3.0/LGPL/CC-BY-SA-4.0
     separately in `gpl3_backlog_repos.jsonl` without mixing them into Apache-2.0 candidates.

Outputs under `E:\oxme\datasets\raw_cad\jlc_raw\v3_deep_scan\`.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import paths  # noqa: E402

JLC_RAW = paths.DATASETS_DIR / "raw_cad" / "jlc_raw"
V2_DIR = JLC_RAW / "epro_scan"
OUT_DIR = JLC_RAW / "v3_deep_scan"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Strict Apache-2.0 Zone 1 upstream SPDX allowlist (matches apache2/manifest.json 100%)
APACHE2_ALLOWED_SPDX = {
    "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause",
    "0BSD", "ISC", "CC0-1.0", "Unlicense", "CERN-OHL-P-2.0",
    "CC-BY-4.0", "CC-BY-3.0", "Zlib", "BSL-1.0", "WTFPL",
}
GPL3_BACKLOG_SPDX = {
    "GPL-3.0", "GPL-3.0-only", "GPL-3.0-or-later",
    "LGPL-3.0", "LGPL-2.1", "CC-BY-SA-4.0",
}

# Time-sharded & Chinese/Pro-expanded Repo Search queries (all license-scoped where high volume)
REPO_QUERIES = [
    # --- High-volume EasyEDA MIT/Apache sharded by creation year (breaks 400-star ceiling!) ---
    "easyeda license:mit created:<=2021-12-31",
    "easyeda license:mit created:2022-01-01..2022-12-31",
    "easyeda license:mit created:2023-01-01..2023-12-31",
    "easyeda license:mit created:2024-01-01..2024-12-31",
    "easyeda license:mit created:2025-01-01..2025-12-31",
    "easyeda license:mit created:>=2026-01-01",
    "easyeda license:apache-2.0 created:<=2023-12-31",
    "easyeda license:apache-2.0 created:2024-01-01..2024-12-31",
    "easyeda license:apache-2.0 created:2025-01-01..2025-12-31",
    "easyeda license:apache-2.0 created:>=2026-01-01",
    "easyeda license:bsd-3-clause created:>=2023-01-01",
    "easyeda license:bsd-2-clause created:>=2023-01-01",
    "easyeda license:cc0-1.0 created:>=2023-01-01",
    "easyeda license:unlicense created:>=2023-01-01",
    "easyeda license:isc created:>=2023-01-01",
    # --- Untapped Chinese JLC / 立创 / 嘉立创EDA queries ---
    "立创 license:mit created:<=2023-12-31",
    "立创 license:mit created:2024-01-01..2024-12-31",
    "立创 license:mit created:2025-01-01..2025-12-31",
    "立创 license:mit created:>=2026-01-01",
    "立创 license:apache-2.0 created:<=2024-12-31",
    "立创 license:apache-2.0 created:>=2025-01-01",
    "立创 license:bsd-3-clause",
    "立创 license:bsd-2-clause",
    "立创 license:cc0-1.0",
    "立创 license:unlicense",
    "嘉立创 license:mit created:>=2024-01-01",
    "嘉立创 license:apache-2.0 created:>=2024-01-01",
    "嘉立创 license:bsd-3-clause",
    "嘉立创EDA license:mit",
    "嘉立创EDA license:apache-2.0",
    "嘉立创EDA license:bsd-3-clause",
    "立创EDA license:mit created:>=2024-01-01",
    "立创EDA license:apache-2.0 created:>=2024-01-01",
    "立创开源 license:mit",
    "立创开源 license:apache-2.0",
    # --- Pro-specific & extension keyword queries ---
    "epro license:mit",
    "epro license:apache-2.0",
    "epro license:bsd-3-clause",
    "epro2 license:mit",
    "epro2 license:apache-2.0",
    "eprj3",
    "epcb2",
    "EasyEDA-Pro license:mit",
    "EasyEDA-Pro license:apache-2.0",
    '"EasyEDA Pro" license:mit',
    '"EasyEDA Pro" license:apache-2.0',
    "jlceda-pro",
    "lceda-pro",
    "jlceda license:mit created:>=2024-01-01",
    "jlceda license:apache-2.0 created:>=2024-01-01",
    "lceda license:mit created:>=2024-01-01",
    "lceda license:apache-2.0 created:>=2024-01-01",
    "oshwhub license:mit created:>=2024-01-01",
    "oshwhub license:apache-2.0 created:>=2024-01-01",
    # --- High-value permissive hardware licenses (CERN-OHL-P / MIT-0 / CC-BY) ---
    "easyeda license:cern-ohl-p-2.0",
    "jlceda license:cern-ohl-p-2.0",
    "立创 license:cern-ohl-p-2.0",
    "easyeda license:mit-0",
    "easyeda license:cc-by-4.0",
    "立创 license:cc-by-4.0",
    # --- High-star unscoped Pro topics/keywords (catches CERN-OHL-P / CC-BY / MIT-0) ---
    "嘉立创EDA stars:>=2",
    "立创EDA stars:>=2",
    "立创 PCB stars:>=3",
    "EasyEDA Pro stars:>=2",
    "epro pcb",
    "epro2 pcb",
]

CODE_QUERIES = [
    # Exact Pro extensions (note: extension:esch2 alone has ~498 hits and was NEVER in v2!)
    "extension:esch2",
    "extension:epcb2",
    "extension:epro",
    "extension:epro2",
    "extension:eprj3",
    "extension:epcb",
    "extension:esch",
    # Pro v3 JSONL header magic inside unpacked/repo files
    '"DOCHEAD" "SCH_PAGE"',
    '"DOCHEAD" "PCB" "LAYER"',
    '"editorVersion" "EasyEDA Pro"',
    '"PRO" "pcb" filename:project.json',
]


def _build_env() -> Dict[str, str]:
    env = dict(os.environ)
    proxy = env.get("OXME_LOCAL_PROXY", "").strip()
    if proxy and not env.get("HTTPS_PROXY") and not env.get("HTTP_PROXY"):
        env["HTTPS_PROXY"] = proxy
        env["HTTP_PROXY"] = proxy
    return env


GH_ENV = _build_env()


def gh_api(args: List[str], tries: int = 4, sleep_base: float = 3.0) -> Optional[Any]:
    for attempt in range(tries):
        try:
            p = subprocess.run(
                ["gh", "api"] + args,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=GH_ENV,
                timeout=35,
            )
        except subprocess.TimeoutExpired:
            time.sleep(sleep_base * (attempt + 1))
            continue
        if p.returncode == 0 and p.stdout.strip():
            try:
                return json.loads(p.stdout)
            except Exception:
                return None
        err = (p.stderr or "") + (p.stdout or "")
        el = err.lower()
        if "rate limit" in el or "403" in el or "secondary rate" in el:
            wait = min(65.0, 15.0 * (attempt + 1))
            print(f"  [rate-limit] waiting {wait:.0f}s for {' '.join(args[:4])}...", flush=True)
            time.sleep(wait)
        elif "404" in el or "409" in el or "empty" in el:
            return None
        else:
            time.sleep(sleep_base * (attempt + 1))
    return None


def load_known_repos() -> Set[str]:
    known: Set[str] = set()
    p_disc = V2_DIR / "discovered_repos.json"
    if p_disc.is_file():
        for it in json.loads(p_disc.read_text(encoding="utf-8")):
            r = (it.get("repo") or "").strip().lower()
            if r:
                known.add(r)
    p_meta = V2_DIR / "repo_meta_v2.jsonl"
    if p_meta.is_file():
        for line in p_meta.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                r = (json.loads(line).get("repo") or "").strip().lower()
                if r:
                    known.add(r)
            except Exception:
                pass
    return known


def discover_new_repos(
    known_lower: Set[str],
    max_repo_pages: int = 10,
    max_code_pages: int = 10,
) -> Dict[str, Dict[str, Any]]:
    repos: Dict[str, Dict[str, Any]] = {}
    seen_known_hits = 0

    def add_repo(full: str, src: str, extra: Optional[Dict[str, Any]] = None) -> bool:
        nonlocal seen_known_hits
        if not full or "/" not in full:
            return False
        if full.lower() in known_lower:
            seen_known_hits += 1
            return False
        is_new = full not in repos
        r = repos.setdefault(full, {"repo": full, "sources": [], "stars": 0, "node_id": "", "license_hint": ""})
        if src not in r["sources"]:
            r["sources"].append(src)
        if extra:
            if extra.get("stars", 0) > r["stars"]:
                r["stars"] = extra["stars"]
            if extra.get("node_id") and not r["node_id"]:
                r["node_id"] = extra["node_id"]
            if extra.get("license_hint") and not r["license_hint"]:
                r["license_hint"] = extra["license_hint"]
        return is_new

    print(f"[1/3] Running {len(REPO_QUERIES)} sharded GitHub Repo Search queries (skipping {len(known_lower)} v2 repos)...", flush=True)
    for qi, q in enumerate(REPO_QUERIES, 1):
        new_q = 0
        total_hint = 0
        for page in range(1, max_repo_pages + 1):
            d = gh_api([
                "-X", "GET", "search/repositories",
                "-f", f"q={q}",
                "-f", "sort=updated",
                "-f", "order=desc",
                "-f", "per_page=100",
                "-f", f"page={page}",
            ])
            if not isinstance(d, dict):
                break
            if page == 1:
                total_hint = int(d.get("total_count") or 0)
            items = d.get("items") or []
            if not items:
                break
            for it in items:
                if it.get("fork") or it.get("private"):
                    continue
                lic = (it.get("license") or {}).get("spdx_id") or ""
                if add_repo(
                    it.get("full_name", ""),
                    f"repo:{q[:30]}",
                    {
                        "stars": int(it.get("stargazers_count") or 0),
                        "node_id": it.get("node_id") or "",
                        "license_hint": lic,
                    },
                ):
                    new_q += 1
            if len(items) < 100 or page * 100 >= total_hint:
                break
            time.sleep(2.3)
        print(f"  [repo {qi:02d}/{len(REPO_QUERIES)}] {q:44s} | tot={total_hint:4d} +new={new_q:3d} (net_new={len(repos)})", flush=True)
        time.sleep(2.2)

    print(f"[2/3] Running {len(CODE_QUERIES)} GitHub Code Search queries...", flush=True)
    for qi, q in enumerate(CODE_QUERIES, 1):
        new_q = 0
        total_hint = 0
        for page in range(1, max_code_pages + 1):
            d = gh_api([
                "-X", "GET", "search/code",
                "-f", f"q={q}",
                "-f", "per_page=100",
                "-f", f"page={page}",
            ])
            if not isinstance(d, dict):
                break
            if page == 1:
                total_hint = int(d.get("total_count") or 0)
            items = d.get("items") or []
            if not items:
                break
            for it in items:
                robj = it.get("repository") or {}
                if robj.get("fork") or robj.get("private"):
                    continue
                if add_repo(
                    robj.get("full_name", ""),
                    f"code:{q[:24]}",
                    {"node_id": robj.get("node_id") or ""},
                ):
                    new_q += 1
            if len(items) < 100 or page * 100 >= total_hint:
                break
            time.sleep(6.8)
        print(f"  [code {qi:02d}/{len(CODE_QUERIES)}] {q:38s} | tot={total_hint:4d} +new={new_q:3d} (net_new={len(repos)})", flush=True)
        time.sleep(6.8)

    print(f"[discover] net_new_unique_repos={len(repos)} (skipped {seen_known_hits} hits in v2 known repos)", flush=True)
    return repos


def fetch_repo_metadata(repos: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    all_list = list(repos.values())
    meta_by_name: Dict[str, Dict[str, Any]] = {}

    with_id = [r for r in all_list if r.get("node_id")]
    without_id = [r for r in all_list if not r.get("node_id")]

    print(f"[meta] GraphQL batch fetch for {len(all_list)} net-new repos (with_id={len(with_id)}, no_id={len(without_id)})...", flush=True)
    for i in range(0, len(with_id), 80):
        batch = with_id[i : i + 80]
        ids_str = ",".join(f'"{r["node_id"]}"' for r in batch)
        q = (
            "query { nodes(ids: [" + ids_str + "]) { ... on Repository { "
            "nameWithOwner isFork isArchived isPrivate stargazerCount diskUsage pushedAt "
            "licenseInfo { spdxId } defaultBranchRef { name } } } }"
        )
        d = gh_api(["graphql", "-f", f"query={q}"])
        if isinstance(d, dict):
            for n in (d.get("data") or {}).get("nodes") or []:
                if n and n.get("nameWithOwner"):
                    meta_by_name[n["nameWithOwner"]] = n
        time.sleep(0.6)

    for i in range(0, len(without_id), 40):
        batch = without_id[i : i + 40]
        parts = []
        for idx, r in enumerate(batch):
            owner, name = r["repo"].split("/", 1)
            owner_e = owner.replace('"', "")
            name_e = name.replace('"', "")
            parts.append(
                f'r{idx}: repository(owner:"{owner_e}", name:"{name_e}") {{ '
                f'nameWithOwner isFork isArchived isPrivate stargazerCount diskUsage pushedAt '
                f'licenseInfo {{ spdxId }} defaultBranchRef {{ name }} }}'
            )
        q = "query { " + " ".join(parts) + " }"
        d = gh_api(["graphql", "-f", f"query={q}"])
        if isinstance(d, dict):
            for n in (d.get("data") or {}).values():
                if isinstance(n, dict) and n.get("nameWithOwner"):
                    meta_by_name[n["nameWithOwner"]] = n
        time.sleep(0.6)

    rows = []
    for full, rinfo in sorted(repos.items()):
        m = meta_by_name.get(full)
        if not m:
            rows.append({"repo": full, "status": "meta_failed", "sources": rinfo["sources"]})
            continue
        lic = (m.get("licenseInfo") or {}).get("spdxId")
        if m.get("isPrivate"):
            st = "private"
        elif m.get("isFork"):
            st = "fork"
        elif not lic:
            st = "no_license"
        elif lic in APACHE2_ALLOWED_SPDX:
            st = "apache2_ok"
        elif lic in GPL3_BACKLOG_SPDX:
            st = "gpl3_backlog"
        else:
            st = "excluded"
        rows.append({
            "repo": full,
            "status": st,
            "license": lic,
            "stars": int(m.get("stargazerCount") or 0),
            "disk_kb": int(m.get("diskUsage") or 0),
            "archived": bool(m.get("isArchived")),
            "branch": (m.get("defaultBranchRef") or {}).get("name") or "HEAD",
            "pushed_at": m.get("pushedAt") or "",
            "sources": rinfo["sources"],
        })
    return rows


def scan_repo_trees(ok_repos: List[Dict[str, Any]], max_disk_kb: int = 800000) -> List[Dict[str, Any]]:
    cands: List[Dict[str, Any]] = []
    ok_repos = sorted(ok_repos, key=lambda x: (-x.get("stars", 0), x["repo"]))
    print(f"[3/3] Scanning git trees of {len(ok_repos)} NET-NEW Apache-2.0-permissive repos...", flush=True)

    std_pcb_re = re.compile(r"(^|/|[_-])(pcb|board|layout|easyeda)[^/]*\.json$", re.I)
    std_sch_re = re.compile(r"(^|/|[_-])(sch|schematic)[^/]*\.json$", re.I)

    for idx, r in enumerate(ok_repos, 1):
        repo = r["repo"]
        if r.get("disk_kb", 0) > max_disk_kb:
            continue
        branch = r.get("branch") or "HEAD"
        t = gh_api([f"repos/{repo}/git/trees/{branch}?recursive=1"], tries=2)
        if not isinstance(t, dict) or not t.get("tree"):
            continue
        blobs = [x for x in t["tree"] if x.get("type") == "blob" and x.get("path")]
        paths_list = [x["path"] for x in blobs]
        size_by_path = {x["path"]: int(x.get("size") or 0) for x in blobs}

        # 1. Single-file Pro archives: .epro / .epro2
        for p in paths_list:
            pl = p.lower()
            if pl.endswith(".epro") or pl.endswith(".epro2"):
                sz = size_by_path.get(p, 0)
                if sz < 2000:
                    continue
                fmt = "epro2" if pl.endswith(".epro2") else "epro"
                cands.append({
                    "board_id": f"{repo}::{p}",
                    "repo": repo,
                    "license": r["license"],
                    "license_group": r["status"],
                    "stars": r["stars"],
                    "pushed_at": r.get("pushed_at", ""),
                    "branch": branch,
                    "format": fmt,
                    "file": p,
                    "dir": os.path.dirname(p),
                    "size_bytes": sz,
                })

        bydir: Dict[str, List[str]] = collections.defaultdict(list)
        for p in paths_list:
            bydir[os.path.dirname(p)].append(p)

        # 2. Pro v3 folders (.eprj3 / .epcb2 / .esch2)
        eprj3_roots: Set[str] = set()
        for p in paths_list:
            pl = p.lower()
            if pl.endswith(".eprj3"):
                eprj3_roots.add(os.path.dirname(p))
            elif ".eprj3/" in pl:
                eprj3_roots.add(p[: pl.index(".eprj3/") + len(".eprj3")])
        if not eprj3_roots:
            # Also catch unpacked .epcb2 / .esch2 folders even without .eprj3 suffix
            for p in paths_list:
                pl = p.lower()
                if pl.endswith(".epcb2") or pl.endswith(".esch2"):
                    parent = os.path.dirname(os.path.dirname(p)) if os.path.basename(os.path.dirname(p)).lower() in ("pcb", "pcbs", "sch", "sheet", "sheets") else os.path.dirname(p)
                    eprj3_roots.add(parent)

        for root in sorted(eprj3_roots):
            prefix = (root + "/") if root else ""
            sub_paths = [p for p in paths_list if (p.startswith(prefix) if prefix else True)]
            epcb2s = [p for p in sub_paths if p.lower().endswith(".epcb2")]
            esch2s = [p for p in sub_paths if p.lower().endswith(".esch2")]
            if epcb2s:
                cands.append({
                    "board_id": f"{repo}::{root or '.'}",
                    "repo": repo,
                    "license": r["license"],
                    "license_group": r["status"],
                    "stars": r["stars"],
                    "pushed_at": r.get("pushed_at", ""),
                    "branch": branch,
                    "format": "eprj3",
                    "dir": root,
                    "n_epcb2": len(epcb2s),
                    "n_esch2": len(esch2s),
                    "pcb_files": epcb2s[:6],
                    "sch_files": esch2s[:12],
                })
            elif esch2s:
                cands.append({
                    "board_id": f"{repo}::{root or '.'}::esch2_only",
                    "repo": repo,
                    "license": r["license"],
                    "license_group": r["status"],
                    "stars": r["stars"],
                    "pushed_at": r.get("pushed_at", ""),
                    "branch": branch,
                    "format": "esch2_only",
                    "dir": root,
                    "n_esch2": len(esch2s),
                    "sch_files": esch2s[:12],
                })

        # 3. Unpacked Pro v2 (.epcb / .esch)
        epcb_dirs: Dict[str, List[str]] = collections.defaultdict(list)
        esch_dirs: Dict[str, List[str]] = collections.defaultdict(list)
        for p in paths_list:
            pl = p.lower()
            if pl.endswith(".epcb"):
                parent = os.path.dirname(os.path.dirname(p)) if os.path.basename(os.path.dirname(p)).lower() in ("pcb", "pcbs") else os.path.dirname(p)
                epcb_dirs[parent].append(p)
            elif pl.endswith(".esch"):
                parent = os.path.dirname(os.path.dirname(p)) if os.path.basename(os.path.dirname(p)).lower() in ("sheet", "sheets", "sch") else os.path.dirname(p)
                esch_dirs[parent].append(p)
        for d, pcbs in sorted(epcb_dirs.items()):
            schs = esch_dirs.get(d, [])
            cands.append({
                "board_id": f"{repo}::{d or '.'}::epcb",
                "repo": repo,
                "license": r["license"],
                "license_group": r["status"],
                "stars": r["stars"],
                "pushed_at": r.get("pushed_at", ""),
                "branch": branch,
                "format": "epcb_unpacked",
                "dir": d,
                "n_epcb": len(pcbs),
                "n_esch": len(schs),
                "pcb_files": pcbs[:6],
                "sch_files": schs[:12],
            })
        for d, schs in sorted(esch_dirs.items()):
            if d not in epcb_dirs:
                cands.append({
                    "board_id": f"{repo}::{d or '.'}::esch_only",
                    "repo": repo,
                    "license": r["license"],
                    "license_group": r["status"],
                    "stars": r["stars"],
                    "pushed_at": r.get("pushed_at", ""),
                    "branch": branch,
                    "format": "esch_only",
                    "dir": d,
                    "n_esch": len(schs),
                    "sch_files": schs[:12],
                })

        # 4. EasyEDA Standard JSON candidates
        if any(k in (repo.lower() + " " + " ".join(r.get("sources") or []).lower()) for k in ("easyeda", "lceda", "jlceda", "oshwhub", "立创")):
            for d, flist in sorted(bydir.items()):
                pcb_js = [p for p in flist if std_pcb_re.search(p) and 5000 <= size_by_path.get(p, 0) <= 25_000_000]
                sch_js = [p for p in flist if std_sch_re.search(p) and 2000 <= size_by_path.get(p, 0) <= 25_000_000]
                if pcb_js:
                    cands.append({
                        "board_id": f"{repo}::{d or '.'}::stdjson",
                        "repo": repo,
                        "license": r["license"],
                        "license_group": r["status"],
                        "stars": r["stars"],
                        "pushed_at": r.get("pushed_at", ""),
                        "branch": branch,
                        "format": "easyeda_std_json_cand",
                        "dir": d,
                        "n_pcb_json": len(pcb_js),
                        "n_sch_json": len(sch_js),
                        "pcb_files": pcb_js[:6],
                        "sch_files": sch_js[:12],
                    })

        if idx % 25 == 0 or idx == len(ok_repos):
            fmt_c = collections.Counter(c["format"] for c in cands)
            pro_repos = len({c["repo"] for c in cands if c["format"] in ("epro", "epro2", "eprj3", "epcb_unpacked")})
            print(f"  [tree {idx:4d}/{len(ok_repos)}] cands={len(cands)} pro_repos={pro_repos} | {dict(fmt_c)}", flush=True)
        time.sleep(0.25)

    return cands


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-repo-pages", type=int, default=10)
    ap.add_argument("--max-code-pages", type=int, default=10)
    ap.add_argument("--resume-meta", action="store_true", help="Reuse existing discovered_repos_v3.json")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[v3-deep] proxy={GH_ENV.get('HTTPS_PROXY', 'none')} out={OUT_DIR}", flush=True)
    known = load_known_repos()
    print(f"[v3-deep] loaded {len(known)} already-scanned v2 repos", flush=True)

    disc_path = OUT_DIR / "discovered_repos_v3.json"
    if args.resume_meta and disc_path.is_file():
        repos = {r["repo"]: r for r in json.loads(disc_path.read_text(encoding="utf-8"))}
        print(f"[v3-deep] resumed {len(repos)} discovered net-new repos", flush=True)
    else:
        repos = discover_new_repos(known, max_repo_pages=args.max_repo_pages, max_code_pages=args.max_code_pages)
        disc_path.write_text(json.dumps(list(repos.values()), ensure_ascii=False, indent=2), encoding="utf-8")

    meta_rows = fetch_repo_metadata(repos)
    with (OUT_DIR / "repo_meta_v3_new.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in meta_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Separate GPL-3.0 backlog log (strictly isolated, not scanned into apache2 candidates)
    gpl3_rows = [r for r in meta_rows if r["status"] == "gpl3_backlog"]
    with (OUT_DIR / "gpl3_backlog_repos.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in gpl3_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    st_cnt = collections.Counter(r["status"] for r in meta_rows)
    ok_lic = collections.Counter(r.get("license") for r in meta_rows if r["status"] == "apache2_ok")
    print(f"[meta] status={dict(st_cnt)} | apache2_licenses={dict(ok_lic)}", flush=True)

    ok_repos = [r for r in meta_rows if r["status"] == "apache2_ok"]
    cands = scan_repo_trees(ok_repos)

    uniq = {}
    for c in cands:
        uniq.setdefault(c["board_id"], c)
    cands = list(uniq.values())

    with (OUT_DIR / "jlc_v3_new_candidates.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for c in cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    pro_fmts = {"epro", "epro2", "eprj3", "epcb_unpacked"}
    pro_cands = [c for c in cands if c["format"] in pro_fmts]
    fmt_cnt = collections.Counter(c["format"] for c in cands)
    fmt_repos = {fmt: len({c["repo"] for c in cands if c["format"] == fmt}) for fmt in fmt_cnt}

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "v2_known_repos_skipped": len(known),
        "net_new_discovered_repos": len(repos),
        "repo_status_counts": dict(st_cnt),
        "apache2_ok_repos_scanned": len(ok_repos),
        "gpl3_backlog_repos_logged": len(gpl3_rows),
        "apache2_license_breakdown": dict(ok_lic),
        "total_new_candidates": len(cands),
        "pro_new_candidates": len(pro_cands),
        "pro_new_unique_repos": len({c["repo"] for c in pro_cands}),
        "format_counts": dict(fmt_cnt),
        "format_unique_repos": fmt_repos,
    }
    (OUT_DIR / "scan_v3_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== JLC GITHUB V3 DEEP DELTA SCAN SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
