# -*- coding: utf-8 -*-
r"""Parallel sparse cloner for all 217 permissive GitHub JLC Pro repos (825 projects: .eprj3 / .epro2 / .epro / .epcb).

Isolated under E:\rwkk\tools\pcb-foundation\expansion\jlc_scale\epro_scan\repos\.
Uses git --depth 1 --filter=blob:none --sparse with exact file/dir patterns and core.longpaths=true
so we only download the actual EDA project files without bloated firmware/media blobs.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

SCAN_DIR = Path(r"E:\rwkk\tools\pcb-foundation\expansion\jlc_scale\epro_scan")
REPOS_DIR = SCAN_DIR / "repos"
V1_REPOS = Path(r"E:\rwkk\tools\pcb-foundation\expansion\jlc_scale\repos")
RES_PATH = SCAN_DIR / "clone_v2_results.jsonl"

LOCK = threading.Lock()
PRO_FORMATS = {"eprj3", "epro2", "epro", "epcb_unpacked"}


def run_git(args: List[str], cwd: Path | None = None, timeout: int = 120, tries: int = 2) -> Tuple[bool, str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "never"
    last_err = ""
    for attempt in range(tries):
        try:
            p = subprocess.run(
                ["git", "-c", "core.longpaths=true", "-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=30"] + args,
                cwd=str(cwd) if cwd else None,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            if p.returncode == 0:
                return True, p.stdout
            last_err = (p.stderr or p.stdout or "").strip()[:280]
        except subprocess.TimeoutExpired:
            last_err = f"timeout({timeout}s)"
        except Exception as exc:
            last_err = str(exc)[:280]
        time.sleep(3 * (attempt + 1))
    return False, last_err


def _expected_paths(c: Dict[str, Any]) -> List[str]:
    fmt = c["format"]
    if fmt in ("epro", "epro2"):
        return [c["file"]]
    paths = []
    for k in ("pcb_files", "sch_files"):
        for p in c.get(k) or []:
            paths.append(p)
    return paths


def _sparse_patterns(items: List[Dict[str, Any]]) -> List[str]:
    pats: List[str] = []
    seen = set()
    for c in items:
        fmt = c["format"]
        if fmt in ("epro", "epro2"):
            pat = "/" + c["file"].lstrip("/")
            if pat not in seen:
                seen.add(pat)
                pats.append(pat)
        else:
            d = (c.get("dir") or "").strip("/")
            if not d:
                # root-level project -> pull EDA files at root & immediate subdirs
                for ext in ("*.eprj3", "*.epcb2", "*.esch2", "*.epcb", "*.esch", "*.esym", "*.efoo", "project.json", "pcb/*", "sch/*", "PCB/*", "SHEET/*", "SYMBOL/*", "FOOTPRINT/*"):
                    pat = "/" + ext
                    if pat not in seen:
                        seen.add(pat)
                        pats.append(pat)
            else:
                pat = "/" + d + "/"
                if pat not in seen:
                    seen.add(pat)
                    pats.append(pat)
    return pats


def _check_present(repo_root: Path, c: Dict[str, Any]) -> Tuple[bool, List[str]]:
    exp = _expected_paths(c)
    found = [p for p in exp if (repo_root / p.replace("/", os.sep)).is_file()]
    if c["format"] in ("epro", "epro2"):
        return (len(found) > 0), found
    # For directory formats, require at least 1 PCB file present
    pcbs = [p for p in (c.get("pcb_files") or []) if (repo_root / p.replace("/", os.sep)).is_file()]
    return (len(pcbs) > 0), found


def clone_one_repo(job: Tuple[int, int, str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    idx, total, repo, items = job
    safe_name = repo.replace("/", "__")
    target = REPOS_DIR / safe_name
    v1_target = V1_REPOS / safe_name

    # Check if already completely satisfied in v1_target or target
    results: List[Dict[str, Any]] = []
    all_in_v1 = v1_target.is_dir() and all(_check_present(v1_target, c)[0] for c in items)
    if all_in_v1:
        for c in items:
            _, found = _check_present(v1_target, c)
            results.append({**c, "status": "ok", "local_repo": str(v1_target), "found_files": len(found), "note": "reused_v1"})
        print(f"[{idx:3d}/{total}] {repo:45s} | ok (reused_v1, {len(items)} projs)", flush=True)
        return results

    all_in_target = target.is_dir() and all(_check_present(target, c)[0] for c in items)
    if not all_in_target:
        note = ""
        if not (target / ".git").is_dir():
            ok, err = run_git(
                ["clone", "--depth", "1", "--filter=blob:none", "--no-checkout", "--sparse",
                 f"https://github.com/{repo}.git", str(target)],
                timeout=120,
            )
            if not ok:
                note = f"clone: {err}"
        if (target / ".git").is_dir():
            pats = _sparse_patterns(items)
            ok_s, err_s = run_git(["sparse-checkout", "set", "--no-cone"] + pats, cwd=target, timeout=90)
            if ok_s:
                ok_c, err_c = run_git(["checkout"], cwd=target, timeout=120)
                if not ok_c:
                    note = (note + f" | checkout: {err_c}").strip(" |")
            else:
                note = (note + f" | sparse: {err_s}").strip(" |")
            # Fallback: if any item still missing, try disabling sparse checkout only for small repos
            if not all(_check_present(target, c)[0] for c in items):
                run_git(["sparse-checkout", "disable"], cwd=target, timeout=120, tries=1)
    else:
        note = "already_present"

    ok_cnt = 0
    for c in items:
        ok_p, found = _check_present(target, c) if target.is_dir() else (False, [])
        if ok_p:
            ok_cnt += 1
        elif v1_target.is_dir():
            ok_v1, found_v1 = _check_present(v1_target, c)
            if ok_v1:
                ok_cnt += 1
                results.append({**c, "status": "ok", "local_repo": str(v1_target), "found_files": len(found_v1), "note": "reused_v1_partial"})
                continue
        results.append({
            **c,
            "status": "ok" if ok_p else "missing_or_failed",
            "local_repo": str(target),
            "found_files": len(found),
            "note": "" if ok_p else note[:240],
        })
    print(f"[{idx:3d}/{total}] {repo:45s} | ok={ok_cnt}/{len(items)} {('(' + note[:60] + ')') if ok_cnt < len(items) and note else ''}", flush=True)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    REPOS_DIR.mkdir(parents=True, exist_ok=True)
    cands = [
        json.loads(l)
        for l in (SCAN_DIR / "jlc_v2_candidates.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    pro = [c for c in cands if c.get("format") in PRO_FORMATS]

    # Resume support: skip already-ok board_ids
    done_ok = set()
    if RES_PATH.is_file():
        for l in RES_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
            if not l.strip():
                continue
            try:
                r = json.loads(l)
                if r.get("status") == "ok":
                    done_ok.add(r["board_id"])
            except Exception:
                pass

    by_repo: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for c in pro:
        if c["board_id"] not in done_ok:
            by_repo[c["repo"]].append(c)

    print(f"[jlc-v2-clone] total_pro={len(pro)} already_ok={len(done_ok)} remaining_repos={len(by_repo)} workers={args.workers}", flush=True)
    jobs = [(i, len(by_repo), repo, items) for i, (repo, items) in enumerate(sorted(by_repo.items()), 1)]

    all_new = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res_list in ex.map(clone_one_repo, jobs):
            with LOCK:
                with RES_PATH.open("a", encoding="utf-8", newline="\n") as f:
                    for r in res_list:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                all_new.extend(res_list)

    # Final dedup summary across full RES_PATH
    latest = {}
    for l in RES_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        if l.strip():
            try:
                r = json.loads(l)
                latest[r["board_id"]] = r
            except Exception:
                pass
    st = collections.Counter(r["status"] for r in latest.values())
    fmt_ok = collections.Counter(r["format"] for r in latest.values() if r["status"] == "ok")
    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "total_pro_projects": len(latest),
        "status_counts": dict(st),
        "ok_by_format": dict(fmt_ok),
        "ok_unique_repos": len({r["repo"] for r in latest.values() if r["status"] == "ok"}),
    }
    (SCAN_DIR / "clone_v2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== JLC V2 CLONE SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
