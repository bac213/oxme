# -*- coding: utf-8 -*-
r"""KiCad Dual-License Zone Incremental Expansion Pipeline (Discover + Quality-Filtered Direct Download).

Discovers NET-NEW GitHub KiCad repositories (strictly deduplicated against existing 3,113+ repos
in `datasets/sense/manifest_v2.json` and `datasets/raw_cad/kicad_raw_v2/`), verifies SPDX license
via batched GraphQL, scans git trees for `.kicad_pcb` + sibling `.kicad_sch` pairs, and downloads
ONLY real routed hardware boards directly via `raw.githubusercontent.com` (zero `.git` bloat!).

Strictly isolates output into two separate license zones:
  - Zone 1 (`apache2`): `E:\oxme\datasets\raw_cad\kicad_v3_expansion\apache2\{pcb,sch}\`
  - Zone 2 (`gpl3`):    `E:\oxme\datasets\raw_cad\kicad_v3_expansion\gpl3\{pcb,sch}\`

Fast quality gate applied inline on download (zero garbage stored):
  - Rejects obvious AI-skill/library/test-fixture repos & files < 15 KB or > 25 MB
  - Requires >= 10 footprints AND >= 20 copper `(segment` tracks (real routed PCB, not empty templates!)
  - Deduplicates by SHA-256 content hash
  - Downloads matching sibling `.kicad_sch` sheets (up to 16 sheets per board) so Draft / Sense / Macro all benefit!
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import paths  # noqa: E402

OUT_ROOT = paths.DATASETS_DIR / "raw_cad" / "kicad_v3_expansion"
SENSE_MANIFEST = paths.DATASETS_DIR / "sense" / "manifest_v2.json"
KICAD_RAW_OLD = paths.DATASETS_DIR / "raw_cad" / "kicad_raw_v2"

APACHE2_ALLOWED_SPDX = {
    "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause",
    "0BSD", "ISC", "CC0-1.0", "Unlicense", "CERN-OHL-P-2.0",
    "CC-BY-4.0", "CC-BY-3.0", "Zlib", "BSL-1.0", "WTFPL",
}
GPL3_ONLY_SPDX = {
    "GPL-3.0", "GPL-3.0-only", "GPL-3.0-or-later",
    "LGPL-3.0", "LGPL-2.1", "CC-BY-SA-4.0",
}

# Time-sharded high-yield GitHub Repo Search queries (separated by license family)
REPO_QUERIES = [
    # --- Zone 1: Apache-2.0 / MIT / BSD / CERN-OHL-P / CC-BY-4.0 (2024-2026 KiCad 8/9 wave!) ---
    "kicad license:mit created:2024-01-01..2024-12-31 stars:>=1",
    "kicad license:mit created:2025-01-01..2025-06-30 stars:>=1",
    "kicad license:mit created:2025-07-01..2025-12-31 stars:>=1",
    "kicad license:mit created:2026-01-01..2026-04-30",
    "kicad license:mit created:2026-05-01..2026-08-31",
    "kicad license:mit created:2026-09-01..2026-12-31",
    "kicad license:apache-2.0 created:2024-01-01..2025-12-31",
    "kicad license:apache-2.0 created:>=2026-01-01",
    "kicad license:cern-ohl-p-2.0",
    "kicad license:cc-by-4.0",
    "kicad license:bsd-3-clause created:>=2024-01-01",
    "kicad license:bsd-2-clause created:>=2024-01-01",
    "kicad license:cc0-1.0 created:>=2024-01-01",
    "kicad license:unlicense created:>=2024-01-01",
    "kicad_pcb license:mit created:>=2025-01-01",
    "kicad_pcb license:apache-2.0 created:>=2024-01-01",
    # --- Zone 2: GPL-3.0 / LGPL / CC-BY-SA-4.0 (NEVER crawled before for KiCad GPL-3.0!) ---
    "kicad license:gpl-3.0 created:<=2022-12-31 stars:>=3",
    "kicad license:gpl-3.0 created:2023-01-01..2023-12-31 stars:>=2",
    "kicad license:gpl-3.0 created:2024-01-01..2024-12-31 stars:>=1",
    "kicad license:gpl-3.0 created:2025-01-01..2025-12-31",
    "kicad license:gpl-3.0 created:>=2026-01-01",
    "kicad license:cc-by-sa-4.0",
    "kicad license:lgpl-3.0",
    "kicad license:lgpl-2.1",
]

# Skip obvious non-hardware repos (libraries, plugins, AI-skills, templates)
SKIP_REPO_RE = re.compile(
    r"(kicad[-_](lib|symbol|footprint|3d|plugin|script|mcp|skill|action|ci|docker|bom|parser|export|viewer|cli)|"
    r"pcb[-_](skill|agent|mcp|lint|audit|check|review)|footprints?$|symbols?$|3dmodels?$|pretty$|templates?$)",
    re.I,
)
SKIP_PATH_RE = re.compile(r"(^|/)(test|tests|fixture|fixtures|mock|example_bad|template|templates|backup|backups|fp-info-cache|__pycache__|\.git)/", re.I)

MIN_FREE_GB = 25.0
LOCK = threading.Lock()


def _build_env() -> Dict[str, str]:
    env = dict(os.environ)
    proxy = env.get("OXME_LOCAL_PROXY", "").strip()
    if proxy and not env.get("HTTPS_PROXY") and not env.get("HTTP_PROXY"):
        env["HTTPS_PROXY"] = proxy
        env["HTTP_PROXY"] = proxy
    return env


ENV = _build_env()


def _opener() -> urllib.request.OpenerDirector:
    px = ENV.get("HTTPS_PROXY") or ENV.get("HTTP_PROXY")
    if px:
        return urllib.request.build_opener(urllib.request.ProxyHandler({"https": px, "http": px}))
    return urllib.request.build_opener()


OPENER = _opener()


def gh_api(args: List[str], tries: int = 4) -> Optional[Any]:
    for attempt in range(tries):
        try:
            p = subprocess.run(
                ["gh", "api"] + args,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                env=ENV, timeout=35,
            )
            if p.returncode == 0 and p.stdout.strip():
                return json.loads(p.stdout)
            err = ((p.stderr or "") + (p.stdout or "")).lower()
            if "404" in err or "409" in err or "empty" in err:
                return None
            if "rate limit" in err or "403" in err or "secondary" in err:
                wait = min(65.0, 15.0 * (attempt + 1))
                print(f"  [kicad gh-rate-limit] sleeping {wait:.0f}s...", flush=True)
                time.sleep(wait)
                continue
        except Exception:
            pass
        time.sleep(3.0 * (attempt + 1))
    return None


def load_known_kicad_repos() -> Tuple[Set[str], Set[str]]:
    known_repos: Set[str] = set()
    known_sha8: Set[str] = set()
    if SENSE_MANIFEST.is_file():
        d = json.loads(SENSE_MANIFEST.read_text(encoding="utf-8"))
        boards = d["boards"] if isinstance(d.get("boards"), list) else list((d.get("boards") or {}).values())
        for b in boards:
            r = (b.get("repo") or "").strip().lower()
            if r:
                known_repos.add(r)
            sh = (b.get("sha256") or "").strip().lower()
            if sh:
                known_sha8.add(sh[:8])
    if (KICAD_RAW_OLD / "pcb").is_dir():
        for p in (KICAD_RAW_OLD / "pcb").iterdir():
            parts = p.stem.split("__")
            if len(parts) >= 3 and len(parts[-1]) == 8:
                known_sha8.add(parts[-1].lower())
    return known_repos, known_sha8


def discover_repos(known_lower: Set[str], max_pages: int = 5) -> Dict[str, Dict[str, Any]]:
    repos: Dict[str, Dict[str, Any]] = {}
    skipped_known = skipped_tool = 0
    print(f"[KiCad 1/4] Running {len(REPO_QUERIES)} sharded Repo Search queries (skipping {len(known_lower)} known repos)...", flush=True)
    for qi, q in enumerate(REPO_QUERIES, 1):
        new_q = tot = 0
        for page in range(1, max_pages + 1):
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
            if page == 1:
                tot = int(d.get("total_count") or 0)
            items = d.get("items") or []
            if not items:
                break
            for it in items:
                if it.get("fork") or it.get("private"):
                    continue
                full = it.get("full_name") or ""
                if not full or "/" not in full:
                    continue
                if full.lower() in known_lower:
                    skipped_known += 1
                    continue
                if SKIP_REPO_RE.search(full.split("/", 1)[1]):
                    skipped_tool += 1
                    continue
                if full not in repos:
                    repos[full] = {
                        "repo": full,
                        "node_id": it.get("node_id") or "",
                        "stars": int(it.get("stargazers_count") or 0),
                        "source_q": q[:36],
                    }
                    new_q += 1
            if len(items) < 100 or page * 100 >= tot:
                break
            time.sleep(2.4)
        print(f"  [kicad repo {qi:02d}/{len(REPO_QUERIES)}] {q:52s} | tot={tot:4d} +new={new_q:3d} (net={len(repos)})", flush=True)
        time.sleep(2.3)
    print(f"[KiCad discover] net_new={len(repos)} (skipped_known={skipped_known}, skipped_tool={skipped_tool})", flush=True)
    return repos


def fetch_meta(repos: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    all_list = [r for r in repos.values() if r.get("node_id")]
    meta_by: Dict[str, Dict[str, Any]] = {}
    print(f"[KiCad 2/4] GraphQL metadata for {len(all_list)} net-new repos...", flush=True)
    for i in range(0, len(all_list), 80):
        batch = all_list[i : i + 80]
        ids_s = ",".join(f'"{r["node_id"]}"' for r in batch)
        q = (
            "query { nodes(ids: [" + ids_s + "]) { ... on Repository { "
            "nameWithOwner isFork isPrivate isArchived stargazerCount diskUsage pushedAt "
            "licenseInfo { spdxId } defaultBranchRef { name } } } }"
        )
        d = gh_api(["graphql", "-f", f"query={q}"])
        if isinstance(d, dict):
            for n in (d.get("data") or {}).get("nodes") or []:
                if n and n.get("nameWithOwner"):
                    meta_by[n["nameWithOwner"]] = n
        time.sleep(0.5)

    out = []
    for full, info in sorted(repos.items()):
        m = meta_by.get(full)
        if not m or m.get("isFork") or m.get("isPrivate"):
            continue
        spdx = (m.get("licenseInfo") or {}).get("spdxId") or ""
        if spdx in APACHE2_ALLOWED_SPDX:
            zone = "apache2"
        elif spdx in GPL3_ONLY_SPDX:
            zone = "gpl3"
        else:
            continue
        out.append({
            "repo": full,
            "zone": zone,
            "license_spdx": spdx,
            "stars": int(m.get("stargazerCount") or 0),
            "disk_kb": int(m.get("diskUsage") or 0),
            "branch": (m.get("defaultBranchRef") or {}).get("name") or "main",
            "pushed_at": m.get("pushedAt") or "",
        })
    return out


def scan_kicad_trees(meta_rows: List[Dict[str, Any]], max_repos_per_zone: int = 800, skip_repos: Optional[Set[str]] = None) -> List[Dict[str, Any]]:
    skip_lower = {r.lower() for r in (skip_repos or set())}
    # Sort each zone by stars desc, pushed_at desc so highest-quality repos go first
    by_z = {"apache2": [], "gpl3": []}
    for r in meta_rows:
        if r["repo"].lower() in skip_lower:
            continue
        by_z[r["zone"]].append(r)
    selected = []
    for z in ("apache2", "gpl3"):
        by_z[z].sort(key=lambda x: (x["stars"], x["pushed_at"]), reverse=True)
        selected.extend(by_z[z][:max_repos_per_zone])

    print(f"[KiCad 3/4] Scanning git trees of {len(selected)} repos (apache2={min(len(by_z['apache2']), max_repos_per_zone)}, gpl3={min(len(by_z['gpl3']), max_repos_per_zone)})...", flush=True)
    cands: List[Dict[str, Any]] = []
    z_cnt = collections.Counter()
    for idx, r in enumerate(selected, 1):
        repo = r["repo"]
        branch = r["branch"]
        t = gh_api([f"repos/{repo}/git/trees/{branch}?recursive=1"], tries=2)
        if not isinstance(t, dict) or not t.get("tree"):
            continue
        pcbs_by_dir: Dict[str, List[Tuple[str, int]]] = collections.defaultdict(list)
        schs_by_dir: Dict[str, List[Tuple[str, int]]] = collections.defaultdict(list)
        for e in t["tree"]:
            if e.get("type") != "blob":
                continue
            p = e.get("path") or ""
            if SKIP_PATH_RE.search(p):
                continue
            sz = int(e.get("size") or 0)
            pl = p.lower()
            dd = p.rsplit("/", 1)[0] if "/" in p else ""
            if pl.endswith(".kicad_pcb") and 15_000 <= sz <= 25_000_000:
                pcbs_by_dir[dd].append((p, sz))
            elif (pl.endswith(".kicad_sch") or pl.endswith(".sch")) and 1_500 <= sz <= 15_000_000:
                schs_by_dir[dd].append((p, sz))
        # Cap to max 6 PCBs per repo to avoid variant-spam monorepos
        repo_pcbs = []
        for dd, plist in sorted(pcbs_by_dir.items()):
            slist = [sp for sp, _ in sorted(schs_by_dir.get(dd, []))[:16]]
            for pp, sz in sorted(plist, key=lambda x: -x[1])[:3]:
                repo_pcbs.append((dd, pp, sz, slist))
        repo_pcbs.sort(key=lambda x: (-len(x[3]), -x[2]))
        for dd, pp, sz, slist in repo_pcbs[:6]:
            cands.append({
                "zone": r["zone"],
                "repo": repo,
                "branch": branch,
                "license_spdx": r["license_spdx"],
                "stars": r["stars"],
                "pushed_at": r["pushed_at"],
                "dir": dd,
                "pcb_path": pp,
                "pcb_bytes": sz,
                "sch_paths": slist,
            })
            z_cnt[r["zone"]] += 1
        if idx % 50 == 0 or idx == len(selected):
            print(f"  [kicad tree {idx:4d}/{len(selected)}] cands={len(cands)} | by_zone={dict(z_cnt)}", flush=True)
        time.sleep(0.32)
    return cands


def _download_raw(repo: str, branch: str, rel_path: str, timeout: int = 25) -> Optional[bytes]:
    qpath = urllib.parse.quote(rel_path, safe="/")
    url = f"https://raw.githubusercontent.com/{repo}/{urllib.parse.quote(branch, safe='')}/{qpath}"
    req = urllib.request.Request(url, headers={"User-Agent": "oxme-kicad-harvester/1.0"})
    for attempt in range(2):
        try:
            with OPENER.open(req, timeout=timeout) as r:
                if r.status == 200:
                    return r.read()
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return None


def _check_kicad_pcb_quality(raw_bytes: bytes) -> Tuple[bool, Dict[str, Any]]:
    try:
        txt = raw_bytes.decode("utf-8", errors="ignore")
    except Exception:
        return False, {"reason": "decode_err"}
    if "(kicad_pcb" not in txt[:200]:
        return False, {"reason": "not_kicad_pcb"}
    m_ver = re.search(r"\(version\s+(\d+)\)", txt[:400])
    ver = m_ver.group(1) if m_ver else ""
    # Support KiCad 5/6/7 inline `(segment (` AND KiCad 8/9/10 multiline `(segment\n\t(`
    n_fp = len(re.findall(r"\((?:footprint|module)\s", txt))
    n_seg = len(re.findall(r"\((?:segment|arc)\s", txt))
    n_via = len(re.findall(r"\(via\s", txt))
    n_net = len(re.findall(r"\(net\s", txt))
    if n_fp < 10:
        return False, {"reason": f"few_fp({n_fp})"}
    if n_seg < 20:
        return False, {"reason": f"unrouted_seg({n_seg})"}
    return True, {"kicad_version": ver, "num_footprints": n_fp, "num_segments": n_seg, "num_vias": n_via, "num_nets": n_net}


def download_and_filter(cands: List[Dict[str, Any]], known_sha8: Set[str], workers: int = 8) -> Dict[str, Any]:
    for z in ("apache2", "gpl3"):
        (OUT_ROOT / z / "pcb").mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / z / "sch").mkdir(parents=True, exist_ok=True)

    seen_sha = set(known_sha8)
    stats = {"apache2": collections.Counter(), "gpl3": collections.Counter()}
    manifests: Dict[str, List[Dict[str, Any]]] = {"apache2": [], "gpl3": []}
    done_pairs: Set[Tuple[str, str]] = set()
    # Resume previously downloaded boards cleanly without re-downloading
    for z in ("apache2", "gpl3"):
        mp = OUT_ROOT / z / f"manifest_{z}.jsonl"
        if mp.is_file():
            for l in mp.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not l.strip():
                    continue
                try:
                    rec = json.loads(l)
                    if (OUT_ROOT / z / rec["local_pcb"]).is_file():
                        manifests[z].append(rec)
                        seen_sha.add(rec["sha256"][:8])
                        done_pairs.add((rec["repo"], rec["pcb_path"]))
                        stats[z]["resumed"] += 1
                except Exception:
                    pass
    todo_cands = [c for c in cands if (c["repo"], c["pcb_path"]) not in done_pairs]
    done_n = 0

    print(f"[KiCad 4/4] Direct-downloading & quality-filtering {len(todo_cands)}/{len(cands)} candidate PCBs (resumed={len(done_pairs)}, workers={workers})...", flush=True)

    def _job(c: Dict[str, Any]) -> None:
        nonlocal done_n
        z = c["zone"]
        # Strict firewall assertion
        if z == "apache2":
            assert c["license_spdx"] in APACHE2_ALLOWED_SPDX
        else:
            assert c["license_spdx"] in GPL3_ONLY_SPDX

        if shutil.disk_usage(str(OUT_ROOT)).free / (1024 ** 3) < MIN_FREE_GB:
            with LOCK:
                stats[z]["skip_low_disk"] += 1
            return

        raw = _download_raw(c["repo"], c["branch"], c["pcb_path"])
        if not raw:
            with LOCK:
                stats[z]["dl_fail"] += 1
            return
        sha = hashlib.sha256(raw).hexdigest()
        sha8 = sha[:8]
        with LOCK:
            if sha8 in seen_sha:
                stats[z]["dup_sha"] += 1
                return
            seen_sha.add(sha8)

        ok_q, qmeta = _check_kicad_pcb_quality(raw)
        if not ok_q:
            with LOCK:
                stats[z]["reject_" + qmeta.get("reason", "q").split("(")[0]] += 1
            return

        slug_repo = re.sub(r"[^A-Za-z0-9_.-]+", "_", c["repo"].replace("/", "_"))[:55]
        slug_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(c["pcb_path"]).stem)[:45]
        bid = f"{slug_repo}__{slug_stem}__{sha8}"
        pcb_dst = OUT_ROOT / z / "pcb" / f"{bid}.kicad_pcb"
        pcb_dst.write_bytes(raw)

        sch_saved = []
        for idx_s, sp in enumerate(c.get("sch_paths") or []):
            sraw = _download_raw(c["repo"], c["branch"], sp)
            if not sraw or len(sraw) < 400:
                continue
            ext = Path(sp).suffix.lower()
            sstem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(sp).stem)[:35]
            sdst = OUT_ROOT / z / "sch" / f"{bid}__{idx_s:02d}_{sstem}{ext}"
            sdst.write_bytes(sraw)
            sch_saved.append(str(sdst.relative_to(OUT_ROOT / z)))

        rec = {
            "board_id": bid,
            "zone": z,
            "repo": c["repo"],
            "branch": c["branch"],
            "license_spdx": c["license_spdx"],
            "stars": c["stars"],
            "pushed_at": c["pushed_at"],
            "pcb_path": c["pcb_path"],
            "local_pcb": str(pcb_dst.relative_to(OUT_ROOT / z)),
            "local_schs": sch_saved,
            "n_sch": len(sch_saved),
            "sha256": sha,
            **qmeta,
        }
        with LOCK:
            manifests[z].append(rec)
            stats[z]["accepted"] += 1
            if sch_saved:
                stats[z]["accepted_with_sch"] += 1
            done_n += 1
            if done_n % 100 == 0:
                print(
                    f"  [kicad dl] processed={done_n} | apache2_acc={stats['apache2']['accepted']} (sch={stats['apache2']['accepted_with_sch']}) | "
                    f"gpl3_acc={stats['gpl3']['accepted']} (sch={stats['gpl3']['accepted_with_sch']})",
                    flush=True,
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_job, todo_cands))

    out_sum = {}
    for z in ("apache2", "gpl3"):
        mp = OUT_ROOT / z / f"manifest_{z}.jsonl"
        mp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in manifests[z]) + ("\n" if manifests[z] else ""), encoding="utf-8")
        out_sum[z] = {
            "accepted_boards": len(manifests[z]),
            "accepted_unique_repos": len({r["repo"] for r in manifests[z]}),
            "accepted_with_sch": sum(1 for r in manifests[z] if r["n_sch"] > 0),
            "total_sch_sheets": sum(r["n_sch"] for r in manifests[z]),
            "spdx_breakdown": dict(collections.Counter(r["license_spdx"] for r in manifests[z])),
            "stats": dict(stats[z]),
        }
    return out_sum


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pages", type=int, default=4, help="Pages per Repo Search query (4=400 repos/query)")
    ap.add_argument("--max-repos-per-zone", type=int, default=650, help="Max top-starred/recent repos to tree-scan per zone")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume-download", action="store_true", help="Reuse saved candidates_kicad.jsonl & skip API discovery/tree scan")
    ap.add_argument("--resume-trees-remaining", action="store_true", help="Scan remaining un-scanned repos in repo_meta_kicad.jsonl and append to candidates + download")
    args = ap.parse_args()

    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"[KiCad-EXPANSION] proxy={ENV.get('HTTPS_PROXY', 'none')} out={OUT_ROOT}", flush=True)

    known_repos, known_sha8 = load_known_kicad_repos()
    print(f"[KiCad] loaded {len(known_repos)} known repos & {len(known_sha8)} known sha8 hashes", flush=True)

    if args.resume_trees_remaining and (OUT_ROOT / "repo_meta_kicad.jsonl").is_file():
        repos = json.loads((OUT_ROOT / "discovered_kicad_repos.json").read_text(encoding="utf-8"))
        meta_rows = [json.loads(l) for l in (OUT_ROOT / "repo_meta_kicad.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        old_cands = [json.loads(l) for l in (OUT_ROOT / "candidates_kicad.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] if (OUT_ROOT / "candidates_kicad.jsonl").is_file() else []
        # Skip the top-650 per zone already scanned in Round 1!
        r1_scanned: Set[str] = set()
        for z in ("apache2", "gpl3"):
            zr = [r for r in meta_rows if r["zone"] == z]
            zr.sort(key=lambda x: (x["stars"], x["pushed_at"]), reverse=True)
            for r in zr[:650]:
                r1_scanned.add(r["repo"])
        new_cands = scan_kicad_trees(meta_rows, max_repos_per_zone=args.max_repos_per_zone, skip_repos=r1_scanned)
        seen_c = {(c["repo"], c["pcb_path"]) for c in old_cands}
        merged_cands = list(old_cands) + [c for c in new_cands if (c["repo"], c["pcb_path"]) not in seen_c]
        (OUT_ROOT / "candidates_kicad.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in merged_cands) + "\n", encoding="utf-8")
        cands = merged_cands
        print(f"[KiCad Round-2] old_cands={len(old_cands)} + new_cands={len(new_cands)} -> merged={len(cands)}", flush=True)
    elif args.resume_download and (OUT_ROOT / "candidates_kicad.jsonl").is_file():
        repos = json.loads((OUT_ROOT / "discovered_kicad_repos.json").read_text(encoding="utf-8"))
        meta_rows = [json.loads(l) for l in (OUT_ROOT / "repo_meta_kicad.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        cands = [json.loads(l) for l in (OUT_ROOT / "candidates_kicad.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"[KiCad] resumed {len(cands)} candidates from candidates_kicad.jsonl", flush=True)
    else:
        repos = discover_repos(known_repos, max_pages=args.max_pages)
        (OUT_ROOT / "discovered_kicad_repos.json").write_text(json.dumps(list(repos.values()), ensure_ascii=False, indent=2), encoding="utf-8")

        meta_rows = fetch_meta(repos)
        (OUT_ROOT / "repo_meta_kicad.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in meta_rows) + "\n", encoding="utf-8")
        print("[KiCad meta] by zone:", dict(collections.Counter(r["zone"] for r in meta_rows)), flush=True)

        cands = scan_kicad_trees(meta_rows, max_repos_per_zone=args.max_repos_per_zone)
        (OUT_ROOT / "candidates_kicad.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cands) + "\n", encoding="utf-8")

    dl_sum = download_and_filter(cands, known_sha8, workers=args.workers)
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "known_repos_skipped": len(known_repos),
        "net_new_discovered_repos": len(repos),
        "meta_verified_repos": len(meta_rows),
        "candidate_pcbs": len(cands),
        "zones": dl_sum,
    }
    (OUT_ROOT / "kicad_expansion_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== KICAD DUAL-ZONE EXPANSION SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
