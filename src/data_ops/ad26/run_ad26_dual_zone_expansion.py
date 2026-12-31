# -*- coding: utf-8 -*-
r"""AD26 Dual-License Zone Expansion Pipeline (Tree Scan + Sparse Clone + Export-Ready Board Plans).

Processes previously license-abandoned AD26 repositories from `license_rescue_v2/` PLUS optional
2025-2026 net-new GitHub Altium discovery, keeping Zone 1 (`apache2`) and Zone 2 (`gpl3`)
STRICTLY ISOLATED in separate directories and separate `board_plan_*.jsonl` files:

  Zone 1 (`apache2/`): `E:\oxme\datasets\raw_cad\ad26_expansion\apache2\`
    - 54 rescued pure-permissive repos (CC-BY-4.0 / WTFPL / verified NOASSERTION MIT/Apache/BSD/CERN-OHL-P)
    - + net-new 2025-2026 pure-permissive Altium repos (not in existing 7,854 repo_meta.jsonl)

  Zone 2 (`gpl3/`): `E:\oxme\datasets\raw_cad\ad26_expansion\gpl3\`
    - 619 rescued GPL-3.0 / LGPL / CC-BY-SA-4.0 repos
    - + net-new 2025-2026 GPL-3.0 / CC-BY-SA-4.0 Altium repos

Purely background (NEVER launches Altium X2.EXE). Renames `.git` -> `.git_off` after sparse checkout
so AD26 `DM_OpenProject` opens every cloned project cleanly when the user runs batch export later.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import paths  # noqa: E402

AD_MANIFESTS = paths.DATASETS_DIR / "raw_cad" / "ad26_manifests"
RESCUE_DIR = AD_MANIFESTS / "license_rescue_v2"
REPO_META_OLD = AD_MANIFESTS / "repo_meta.jsonl"
OUT_ROOT = paths.DATASETS_DIR / "raw_cad" / "ad26_expansion"

APACHE2_ALLOWED_SPDX = {
    "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause",
    "0BSD", "ISC", "CC0-1.0", "Unlicense", "CERN-OHL-P-2.0",
    "CC-BY-4.0", "CC-BY-3.0", "Zlib", "BSL-1.0", "WTFPL",
}
GPL3_ONLY_SPDX = {
    "GPL-3.0", "GPL-3.0-only", "GPL-3.0-or-later",
    "LGPL-3.0", "LGPL-2.1", "CC-BY-SA-4.0",
}

SPARSE_PATTERNS = [
    "*.PrjPcb", "*.PRJPCB", "*.PcbDoc", "*.PCBDOC", "*.SchDoc", "*.SCHDOC",
    "*.SchLib", "*.SCHLIB", "*.PcbLib", "*.PCBLIB", "*.PrjPcbStructure",
    "*.OutJob", "*.Harness", "*.Annotation",
]
MIN_FREE_GB = 25.0
MAX_DISK_KB = 500_000  # skip giant >500MB binary/media monorepos
LOCK = threading.Lock()


def _build_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "never"
    proxy = env.get("OXME_LOCAL_PROXY", "").strip()
    if proxy and not env.get("HTTPS_PROXY") and not env.get("HTTP_PROXY"):
        env["HTTPS_PROXY"] = proxy
        env["HTTP_PROXY"] = proxy
    return env


ENV = _build_env()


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
                print(f"  [gh-rate-limit] sleeping {wait:.0f}s...", flush=True)
                time.sleep(wait)
                continue
        except Exception:
            pass
        time.sleep(3.0 * (attempt + 1))
    return None


def scan_ad_tree(repo: str, branch: str = "") -> Tuple[Optional[List[Dict[str, Any]]], str]:
    ref = branch or "HEAD"
    d = gh_api([f"repos/{repo}/git/trees/{ref}?recursive=1"], tries=3)
    if not isinstance(d, dict) or not d.get("tree"):
        if ref != "HEAD":
            d = gh_api([f"repos/{repo}/git/trees/HEAD?recursive=1"], tries=2)
        if not isinstance(d, dict) or not d.get("tree"):
            return None, "tree_fail"
    dirs: Dict[str, Dict[str, List[str]]] = collections.defaultdict(lambda: {"prj": [], "pcb": [], "sch": []})
    tot_pcb = 0
    for e in d["tree"]:
        if e.get("type") != "blob":
            continue
        p = e.get("path") or ""
        pl = p.lower()
        dd = p.rsplit("/", 1)[0] if "/" in p else ""
        if pl.endswith(".prjpcb"):
            dirs[dd]["prj"].append(p)
        elif pl.endswith(".pcbdoc"):
            dirs[dd]["pcb"].append(p)
            tot_pcb += 1
        elif pl.endswith(".schdoc"):
            dirs[dd]["sch"].append(p)

    # Match PrjPcb + PcbDoc in same dir (or PcbDoc in immediate subdir when PrjPcb sits one level up)
    boards: List[Dict[str, Any]] = []
    for dd, files in sorted(dirs.items()):
        prjs = files["prj"]
        pcbs = files["pcb"]
        schs = files["sch"]
        if not prjs:
            continue
        if not pcbs:
            # Check child subdirs under dd for PcbDoc/SchDoc
            prefix = (dd + "/") if dd else ""
            sub_pcbs = []
            sub_schs = list(schs)
            for dd2, f2 in dirs.items():
                if dd2 != dd and dd2.startswith(prefix) and dd2.count("/") <= (dd.count("/") + 2 if dd else 1):
                    sub_pcbs.extend(f2["pcb"])
                    sub_schs.extend(f2["sch"])
            pcbs = sub_pcbs
            schs = sub_schs
        if not pcbs:
            continue
        # Pair each PrjPcb with its best-matching PcbDoc (same stem preferred, else first)
        pcb_by_stem = {Path(x).stem.lower(): x for x in pcbs}
        used_pcbs: Set[str] = set()
        for prj in sorted(prjs):
            stem = Path(prj).stem.lower()
            pcb = pcb_by_stem.get(stem) or next((x for x in sorted(pcbs) if x not in used_pcbs), sorted(pcbs)[0])
            used_pcbs.add(pcb)
            boards.append({
                "prj_rel": prj,
                "pcb_rel": pcb,
                "sch_in_dir": len(schs),
                "repo_pcb": tot_pcb,
            })
    return boards, ("ok" if boards else "no_pcb_prj_pair")


def slug(repo: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", repo.replace("/", "__")).strip("_")


def make_board_id(zone: str, repo: str, prj_rel: str) -> str:
    stem = Path(prj_rel).stem
    raw = f"{repo.replace('/', '_')}_{stem}"
    s = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_")[:56]
    return f"gpl3_{s}" if zone == "gpl3" else s


def free_gb(p: Path) -> float:
    try:
        return shutil.disk_usage(str(p)).free / (1024 ** 3)
    except Exception:
        return 999.0


def run_git(args: List[str], cwd: Optional[Path] = None, timeout: int = 300) -> Tuple[int, str, str]:
    try:
        p = subprocess.run(
            ["git", "-c", "core.longpaths=true", "-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=30"] + args,
            cwd=str(cwd) if cwd else None,
            env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
        return p.returncode, p.stdout or "", p.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"
    except Exception as exc:
        return 125, "", str(exc)


def clone_repo_for_ad(zone_repos_dir: Path, repo: str, expected_rels: List[str]) -> Tuple[Path, bool, str]:
    dest = zone_repos_dir / slug(repo)
    g, off = dest / ".git", dest / ".git_off"
    if off.exists():
        if all((dest / p.replace("/", os.sep)).is_file() for p in expected_rels):
            return dest, True, "exists"
        try:
            os.rename(off, g)
        except Exception as exc:
            return dest, False, f"git_restore_failed:{exc}"

    if free_gb(zone_repos_dir) < MIN_FREE_GB:
        return dest, False, f"low_disk<{MIN_FREE_GB}GB"

    fresh = False
    if not g.exists():
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        url = f"https://github.com/{repo}.git"
        ok = False
        se = ""
        for attempt in (1, 2, 3):
            rc, _, se = run_git(["clone", "--depth", "1", "--filter=blob:none", "--no-checkout", "--sparse", url, str(dest)], timeout=240)
            if rc == 0:
                ok = True
                break
            shutil.rmtree(dest, ignore_errors=True)
            time.sleep(5 * attempt)
        if not ok:
            return dest, False, f"clone_failed:{se.strip()[:140]}"
        fresh = True

    ok_s = False
    se = ""
    for attempt in (1, 2, 3):
        rc, _, se = run_git(["sparse-checkout", "set", "--no-cone"] + SPARSE_PATTERNS, cwd=dest, timeout=180)
        if rc == 0:
            rc2, _, se2 = run_git(["checkout"], cwd=dest, timeout=240)
            if rc2 == 0:
                ok_s = True
                break
            se = se2
        time.sleep(5 * attempt)
    if not ok_s:
        return dest, False, f"sparse_failed:{se.strip()[:140]}"

    # Rename .git -> .git_off so AD26 DM_OpenProject opens partial clones cleanly!
    try:
        if g.exists():
            os.rename(g, off)
    except Exception as exc:
        return dest, False, f"git_rename_failed:{exc}"
    return dest, True, ("cloned" if fresh else "repaired")


def process_zone(zone: str, repos_list: List[Dict[str, Any]], clone_workers: int, skip_clone: bool) -> Dict[str, Any]:
    zdir = OUT_ROOT / zone
    repos_dir = zdir / "repos"
    zdir.mkdir(parents=True, exist_ok=True)
    repos_dir.mkdir(parents=True, exist_ok=True)

    cand_path = zdir / f"candidates_{zone}.jsonl"
    tree_state_path = zdir / f"tree_audit_{zone}.jsonl"
    plan_path = zdir / f"board_plan_{zone}.jsonl"

    # Resume already tree-scanned repos
    scanned_repos: Set[str] = set()
    existing_cands: List[Dict[str, Any]] = []
    if tree_state_path.is_file():
        for l in tree_state_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if l.strip():
                try:
                    scanned_repos.add(json.loads(l)["repo"])
                except Exception:
                    pass
    if cand_path.is_file():
        for l in cand_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if l.strip():
                try:
                    existing_cands.append(json.loads(l))
                except Exception:
                    pass

    # Filter oversized repos & enforce zone SPDX firewall!
    allowed_set = APACHE2_ALLOWED_SPDX if zone == "apache2" else GPL3_ONLY_SPDX
    todo_repos = []
    for r in repos_list:
        spdx = r.get("verified_spdx") or r.get("license") or ""
        assert spdx in allowed_set, f"FIREWALL VIOLATION: {r['repo']} spdx={spdx} not allowed in zone={zone}"
        if r["repo"] in scanned_repos:
            continue
        if int(r.get("disk_kb") or 0) > MAX_DISK_KB:
            continue
        todo_repos.append(r)

    print(f"\n[AD26:{zone}] total_repos={len(repos_list)} already_tree_scanned={len(scanned_repos)} todo_tree={len(todo_repos)}", flush=True)

    new_cands: List[Dict[str, Any]] = []
    st_cnt = collections.Counter()
    for idx, r in enumerate(todo_repos, 1):
        repo = r["repo"]
        spdx = r.get("verified_spdx") or r.get("license") or ""
        boards, st = scan_ad_tree(repo, r.get("branch") or "")
        st_cnt[st] += 1
        with tree_state_path.open("a", encoding="utf-8", newline="\n") as tf:
            tf.write(json.dumps({"repo": repo, "spdx": spdx, "status": st, "n_boards": len(boards or [])}, ensure_ascii=False) + "\n")
        if boards:
            for b in boards:
                rec = {
                    "zone": zone,
                    "repo": repo,
                    "license": spdx,
                    "evidence": r.get("evidence", ""),
                    "disk_kb": int(r.get("disk_kb") or 0),
                    "pushed_at": r.get("pushed_at", ""),
                    **b,
                }
                new_cands.append(rec)
                with cand_path.open("a", encoding="utf-8", newline="\n") as cf:
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if idx % 25 == 0 or idx == len(todo_repos):
            print(f"  [AD26:{zone} tree {idx:3d}/{len(todo_repos)}] new_boards={len(new_cands)} | status={dict(st_cnt)}", flush=True)
        time.sleep(0.32)

    all_cands = existing_cands + new_cands
    # Deduplicate candidates by (repo, prj_rel)
    uniq_c = {}
    for c in all_cands:
        uniq_c[(c["repo"], c["prj_rel"])] = c
    all_cands = list(uniq_c.values())

    by_repo: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for c in all_cands:
        by_repo[c["repo"]].append(c)

    print(f"[AD26:{zone}] tree complete: {len(all_cands)} candidate boards across {len(by_repo)} unique repos", flush=True)

    # Sparse-clone phase
    plan_rows: List[Dict[str, Any]] = []
    clone_st = collections.Counter()
    if not skip_clone and by_repo:
        print(f"[AD26:{zone}] starting sparse clone for {len(by_repo)} repos (workers={clone_workers}, free={free_gb(repos_dir):.1f}GB)...", flush=True)
        # Prioritize repos with schematics first, smaller disk first
        ordered_repos = sorted(
            by_repo.items(),
            key=lambda kv: (-sum(1 for x in kv[1] if x.get("sch_in_dir", 0) > 0), kv[1][0].get("disk_kb", 0), kv[0]),
        )

        def _work(item: Tuple[int, str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
            j_idx, rname, b_list = item
            exp_rels = []
            for b in b_list:
                exp_rels.extend([b["prj_rel"], b["pcb_rel"]])
            dest, ok, note = clone_repo_for_ad(repos_dir, rname, exp_rels)
            out_b = []
            ok_b = 0
            for b in b_list:
                prj_p = dest / b["prj_rel"].replace("/", os.sep)
                pcb_p = dest / b["pcb_rel"].replace("/", os.sep)
                b_ok = ok and prj_p.is_file() and pcb_p.is_file()
                if b_ok:
                    ok_b += 1
                    out_b.append({
                        "board_id": make_board_id(zone, rname, b["prj_rel"]),
                        "zone": zone,
                        "repo": rname,
                        "license": b["license"],
                        "status": "ok",
                        "note": note,
                        "prj": str(prj_p),
                        "pcb": str(pcb_p),
                        "sch_in_dir": b["sch_in_dir"],
                        "repo_pcb": b["repo_pcb"],
                        "disk_kb": b["disk_kb"],
                    })
            with LOCK:
                clone_st[note.split(":")[0]] += 1
                if j_idx % 15 == 0 or j_idx == len(ordered_repos) or not ok:
                    print(f"  [AD26:{zone} clone {j_idx:3d}/{len(ordered_repos)}] {rname[:42]:42s} | boards={ok_b}/{len(b_list)} ({note[:32]}) free={free_gb(repos_dir):.1f}GB", flush=True)
            return out_b

        jobs = [(i, rname, blist) for i, (rname, blist) in enumerate(ordered_repos, 1)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=clone_workers) as ex:
            for res in ex.map(_work, jobs):
                plan_rows.extend(res)

        # Deduplicate board_id safely (append short hash on collision)
        seen_ids: Set[str] = set()
        for r in plan_rows:
            bid = r["board_id"]
            if bid in seen_ids:
                import hashlib
                h4 = hashlib.md5((r["repo"] + "::" + r["prj"]).encode("utf-8")).hexdigest()[:4]
                r["board_id"] = f"{bid[:55]}_{h4}"
            seen_ids.add(r["board_id"])

        plan_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in plan_rows) + ("\n" if plan_rows else ""),
            encoding="utf-8",
        )

    return {
        "zone": zone,
        "input_repos": len(repos_list),
        "candidate_boards": len(all_cands),
        "candidate_unique_repos": len(by_repo),
        "candidate_boards_with_sch": sum(1 for c in all_cands if c.get("sch_in_dir", 0) > 0),
        "cloned_ready_boards": len(plan_rows),
        "cloned_ready_unique_repos": len({r["repo"] for r in plan_rows}),
        "cloned_ready_with_sch": sum(1 for r in plan_rows if r.get("sch_in_dir", 0) > 0),
        "clone_status": dict(clone_st),
        "board_plan_path": str(plan_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-clone", action="store_true")
    ap.add_argument("--zones", type=str, default="apache2,gpl3")
    args = ap.parse_args()

    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"[AD26-EXPANSION] proxy={ENV.get('HTTPS_PROXY', 'none')} free={free_gb(OUT_ROOT):.1f}GB", flush=True)

    zones = [z.strip() for z in args.zones.split(",") if z.strip()]
    summaries = {}
    if "apache2" in zones:
        ap_repos = [json.loads(l) for l in (RESCUE_DIR / "ad26_apache2_rescue_repos.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        summaries["apache2"] = process_zone("apache2", ap_repos, clone_workers=args.workers, skip_clone=args.skip_clone)
    if "gpl3" in zones:
        gp_repos = [json.loads(l) for l in (RESCUE_DIR / "ad26_gpl3_rescue_repos.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        summaries["gpl3"] = process_zone("gpl3", gp_repos, clone_workers=args.workers, skip_clone=args.skip_clone)

    out_summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "free_gb_after": round(free_gb(OUT_ROOT), 2),
        "zones": summaries,
    }
    (OUT_ROOT / "ad26_expansion_summary.json").write_text(json.dumps(out_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== AD26 DUAL-ZONE EXPANSION SUMMARY ===", flush=True)
    print(json.dumps(out_summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
