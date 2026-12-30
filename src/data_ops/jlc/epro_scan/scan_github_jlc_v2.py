# -*- coding: utf-8 -*-
r"""GitHub JLC EDA / EasyEDA Native Repository & Project Scanner (v2: .epro / .epro2 / .eprj3 / unpacked .epcb / Std JSON).

Isolated under E:\rwkk\tools\pcb-foundation\expansion\jlc_scale\epro_scan\ so it never touches v1 files.
Uses license-scoped GitHub Repository Search + Code Search + batch GraphQL + git/trees scan
to discover permissive-license native JLC EDA projects at scale while respecting GitHub API rate limits.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

JLC_SCALE = Path(r"E:\rwkk\tools\pcb-foundation\expansion\jlc_scale")
OUT_DIR = JLC_SCALE / "epro_scan"
OUT_DIR.mkdir(parents=True, exist_ok=True)

WHITE = {
    "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "0BSD",
    "ISC", "Unlicense", "CC0-1.0", "Zlib", "BSL-1.0",
    "CERN-OHL-P-2.0", "Solderpad-Hardware-0.51", "Solderpad-Hardware-1.0",
}
CC_BY = {"CC-BY-4.0", "CC-BY-3.0", "CC-BY-2.0"}

REPO_QUERIES = [
    # License-scoped queries bypass GitHub's 1000-result cap and yield 100% permissive repos directly
    "easyeda license:mit",
    "easyeda license:apache-2.0",
    "easyeda license:bsd-3-clause",
    "easyeda license:bsd-2-clause",
    "easyeda license:unlicense",
    "easyeda license:cc0-1.0",
    "easyeda license:isc",
    "jlceda license:mit",
    "jlceda license:apache-2.0",
    "jlceda license:bsd-3-clause",
    "lceda license:mit",
    "lceda license:apache-2.0",
    "oshwhub license:mit",
    "oshwhub license:apache-2.0",
    "嘉立创 license:mit",
    "嘉立创 license:apache-2.0",
    "立创EDA license:mit",
    "立创EDA license:apache-2.0",
    "epro pcb license:mit",
    "epro pcb license:apache-2.0",
    "eprj3 license:mit",
    "eprj3 license:apache-2.0",
    # Topic queries (unscoped so we also catch CERN-OHL / MIT-0 / Solderpad / CC-BY)
    "topic:easyeda",
    "topic:jlceda",
    "topic:lceda",
    "topic:oshwhub",
    "topic:easyeda-pro",
    "jlceda stars:>=2",
    "lceda stars:>=2",
    "oshwhub stars:>=2",
    "easyeda stars:>=5",
    "epro easyeda",
    "epro2 easyeda",
]

CODE_QUERIES = [
    "extension:epro",
    "extension:epro2",
    "extension:eprj3",
    "extension:epcb2",
    "extension:epcb",
    "extension:esch",
    '"editorVersion" "docType" "3" extension:json',
    '"PRO" "pcb" filename:project.json',
]


def gh_api(args: List[str], tries: int = 4, sleep_base: float = 3.0) -> Optional[Any]:
    for attempt in range(tries):
        p = subprocess.run(
            ["gh", "api"] + args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if p.returncode == 0 and p.stdout.strip():
            try:
                return json.loads(p.stdout)
            except Exception:
                return None
        err = (p.stderr or "") + (p.stdout or "")
        if "rate limit" in err.lower() or "403" in err or "secondary rate" in err.lower():
            wait = min(65.0, 12.0 * (attempt + 1))
            print(f"  [rate-limit] waiting {wait:.0f}s for {' '.join(args[:4])}...", flush=True)
            time.sleep(wait)
        else:
            time.sleep(sleep_base * (attempt + 1))
    return None


def load_v1_known_repos() -> Set[str]:
    known: Set[str] = set()
    p = JLC_SCALE / "gh_jlc_repos.txt"
    if p.is_file():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                known.add(line.split("\t")[0].strip())
    return known


def discover_repos(max_repo_pages: int = 5, max_code_pages: int = 5) -> Dict[str, Dict[str, Any]]:
    repos: Dict[str, Dict[str, Any]] = {}

    def add_repo(full: str, src: str, extra: Optional[Dict[str, Any]] = None) -> None:
        if not full or "/" not in full:
            return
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

    # Seed with v1 repos too so we also check if any v1 repos had .epro/.epro2 missed earlier
    for full in load_v1_known_repos():
        add_repo(full, "v1_seed")

    print(f"[1/3] Running {len(REPO_QUERIES)} GitHub Repo Search queries...", flush=True)
    for qi, q in enumerate(REPO_QUERIES, 1):
        found_q = 0
        for page in range(1, max_repo_pages + 1):
            d = gh_api([
                "-X", "GET", "search/repositories",
                "-f", f"q={q}",
                "-f", "sort=stars",
                "-f", "order=desc",
                "-f", "per_page=100",
                "-f", f"page={page}",
            ])
            if not isinstance(d, dict):
                break
            items = d.get("items") or []
            if not items:
                break
            for it in items:
                if it.get("fork") or it.get("private"):
                    continue
                lic = (it.get("license") or {}).get("spdx_id") or ""
                add_repo(
                    it.get("full_name", ""),
                    f"repo:{q[:24]}",
                    {
                        "stars": int(it.get("stargazers_count") or 0),
                        "node_id": it.get("node_id") or "",
                        "license_hint": lic,
                    },
                )
                found_q += 1
            if len(items) < 100:
                break
            time.sleep(2.2)
        print(f"  [repo {qi:02d}/{len(REPO_QUERIES)}] {q:34s} -> +{found_q:3d} (unique={len(repos)})", flush=True)
        time.sleep(2.1)

    print(f"[2/3] Running {len(CODE_QUERIES)} GitHub Code Search queries...", flush=True)
    for qi, q in enumerate(CODE_QUERIES, 1):
        found_q = 0
        for page in range(1, max_code_pages + 1):
            d = gh_api([
                "-X", "GET", "search/code",
                "-f", f"q={q}",
                "-f", "per_page=100",
                "-f", f"page={page}",
            ])
            if not isinstance(d, dict):
                break
            items = d.get("items") or []
            if not items:
                break
            for it in items:
                robj = it.get("repository") or {}
                if robj.get("fork") or robj.get("private"):
                    continue
                add_repo(
                    robj.get("full_name", ""),
                    f"code:{q[:22]}",
                    {"node_id": robj.get("node_id") or ""},
                )
                found_q += 1
            if len(items) < 100:
                break
            time.sleep(6.5)
        print(f"  [code {qi:02d}/{len(CODE_QUERIES)}] {q:40s} -> +{found_q:3d} (unique={len(repos)})", flush=True)
        time.sleep(6.5)

    return repos


def fetch_repo_metadata(repos: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Verify license, fork status, default branch, stars, diskUsage via batched GraphQL."""
    all_list = list(repos.values())
    meta_by_name: Dict[str, Dict[str, Any]] = {}

    # Repos with node_id -> ultra-fast batch nodes() GraphQL
    with_id = [r for r in all_list if r.get("node_id")]
    without_id = [r for r in all_list if not r.get("node_id")]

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
        time.sleep(0.8)

    # Repos without node_id -> batched alias GraphQL (40 repos per query)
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
        time.sleep(0.8)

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
        elif lic in WHITE:
            st = "ok"
        elif lic in CC_BY:
            st = "cc_by"
        else:
            st = "non_permissive"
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
    """Scan git trees of permissive repos for .epro / .epro2 / .eprj3 / unpacked .epcb / EasyEDA JSON."""
    cands: List[Dict[str, Any]] = []
    # Sort by stars desc so highest-value repos get scanned first
    ok_repos = sorted(ok_repos, key=lambda x: (-x.get("stars", 0), x["repo"]))
    print(f"[3/3] Scanning git trees of {len(ok_repos)} permissive repos...", flush=True)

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
        paths = [x["path"] for x in blobs]
        size_by_path = {x["path"]: int(x.get("size") or 0) for x in blobs}

        # 1. Single-file Pro archives: .epro / .epro2 (ZIP archives containing .epcb + .esch)
        for p in paths:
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
                    "branch": branch,
                    "format": fmt,
                    "file": p,
                    "dir": os.path.dirname(p),
                    "size_bytes": sz,
                })

        # 2. Directory-based Pro formats: .eprj3 (v3) & unpacked .epcb+.esch (v2)
        bydir: Dict[str, List[str]] = collections.defaultdict(list)
        for p in paths:
            bydir[os.path.dirname(p)].append(p)

        # Also check parent dirs because .eprj3 projects often place PCB/SCH inside pcb/ and sch/ subdirs!
        eprj3_roots: Set[str] = set()
        for p in paths:
            pl = p.lower()
            if pl.endswith(".eprj3"):
                eprj3_roots.add(os.path.dirname(p))
            elif ".eprj3/" in pl:
                eprj3_roots.add(p[: pl.index(".eprj3/") + len(".eprj3")])

        for root in sorted(eprj3_roots):
            prefix = (root + "/") if root else ""
            sub_paths = [p for p in paths if (p.startswith(prefix) if prefix else True)]
            epcb2s = [p for p in sub_paths if p.lower().endswith(".epcb2")]
            esch2s = [p for p in sub_paths if p.lower().endswith(".esch2")]
            if epcb2s:
                cands.append({
                    "board_id": f"{repo}::{root or '.'}",
                    "repo": repo,
                    "license": r["license"],
                    "license_group": r["status"],
                    "stars": r["stars"],
                    "branch": branch,
                    "format": "eprj3",
                    "dir": root,
                    "n_epcb2": len(epcb2s),
                    "n_esch2": len(esch2s),
                    "pcb_files": epcb2s[:6],
                    "sch_files": esch2s[:12],
                })

        # Unpacked Pro v2 (.epcb + optional .esch in same repo subtree)
        epcb_dirs: Dict[str, List[str]] = collections.defaultdict(list)
        esch_dirs: Dict[str, List[str]] = collections.defaultdict(list)
        for p in paths:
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
                "branch": branch,
                "format": "epcb_unpacked",
                "dir": d,
                "n_epcb": len(pcbs),
                "n_esch": len(schs),
                "pcb_files": pcbs[:6],
                "sch_files": schs[:12],
            })

        # 3. EasyEDA Standard JSON candidates (only if repo mentions easyeda/lceda/oshwhub and has matching pcb+sch json)
        if any(k in (repo.lower() + " " + " ".join(r.get("sources") or []).lower()) for k in ("easyeda", "lceda", "jlceda", "oshwhub")):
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
            print(f"  [tree {idx:3d}/{len(ok_repos)}] candidates={len(cands)} | {dict(fmt_c)}", flush=True)
        time.sleep(0.35)

    return cands


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-repo-pages", type=int, default=4)
    ap.add_argument("--max-code-pages", type=int, default=4)
    ap.add_argument("--include-cc-by", action="store_true", default=True)
    args = ap.parse_args()

    t0 = time.time()
    repos = discover_repos(max_repo_pages=args.max_repo_pages, max_code_pages=args.max_code_pages)
    (OUT_DIR / "discovered_repos.json").write_text(
        json.dumps(list(repos.values()), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    meta_rows = fetch_repo_metadata(repos)
    with (OUT_DIR / "repo_meta_v2.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in meta_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    st_cnt = collections.Counter(r["status"] for r in meta_rows)
    ok_lic = collections.Counter(r.get("license") for r in meta_rows if r["status"] in ("ok", "cc_by"))
    print(f"[meta] status={dict(st_cnt)} | permissive_licenses={dict(ok_lic)}", flush=True)

    scan_statuses = {"ok", "cc_by"} if args.include_cc_by else {"ok"}
    ok_repos = [r for r in meta_rows if r["status"] in scan_statuses]
    cands = scan_repo_trees(ok_repos)

    # Deduplicate by board_id
    uniq = {}
    for c in cands:
        uniq.setdefault(c["board_id"], c)
    cands = list(uniq.values())

    with (OUT_DIR / "jlc_v2_candidates.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for c in cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    fmt_cnt = collections.Counter(c["format"] for c in cands)
    fmt_repos = {fmt: len({c["repo"] for c in cands if c["format"] == fmt}) for fmt in fmt_cnt}
    lic_cnt = collections.Counter(c["license_group"] for c in cands)
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "total_discovered_repos": len(repos),
        "repo_status_counts": dict(st_cnt),
        "permissive_repos_scanned": len(ok_repos),
        "total_candidates": len(cands),
        "unique_candidate_repos": len({c["repo"] for c in cands}),
        "format_counts": dict(fmt_cnt),
        "format_unique_repos": fmt_repos,
        "license_group_counts": dict(lic_cnt),
    }
    (OUT_DIR / "scan_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== JLC GITHUB V2 SCAN SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
