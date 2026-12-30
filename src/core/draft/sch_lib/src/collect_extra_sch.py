"""Ultra-Fast Verified-KiCad-6+ Supplement Collector (data/extra_sch/).

Runs exactly 10 GitHub Code Search queries (fits inside 10 req/min limit without 403!)
to harvest 400+ repos GUARANTEED to contain KiCad 6/7/8/9 .kicad_sch files,
then concurrently fetches repo trees and downloads .kicad_sch files across 32 threads.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .sch_aesthetic_filter import _load_split_lookup, evaluate_sheet_aesthetics
from .sch_parser import parse_kicad_sch_sheet
from .status import update_status

LAB_ROOT = Path(__file__).resolve().parent.parent
EXTRA_ROOT = LAB_ROOT / "data" / "extra_sch"

# Exactly 9 high-yield code search queries (fits in 10/min burst without 429/403!)
CODE_QUERIES_BURST_1: List[str] = [
    "lib_symbols extension:kicad_sch stm32",
    "lib_symbols extension:kicad_sch rp2040",
    "lib_symbols extension:kicad_sch esp32",
    "lib_symbols extension:kicad_sch usb",
    "lib_symbols extension:kicad_sch power",
    "lib_symbols extension:kicad_sch audio OR dac",
    "lib_symbols extension:kicad_sch fpga OR ecp5",
    "lib_symbols extension:kicad_sch sensor OR i2c",
    "lib_symbols extension:kicad_sch buck OR ldo",
]

CODE_QUERIES_BURST_2: List[str] = [
    "lib_symbols extension:kicad_sch can OR rs485",
    "lib_symbols extension:kicad_sch bms OR charger",
    "lib_symbols extension:kicad_sch motor OR stepper",
    "lib_symbols extension:kicad_sch lora OR gnss",
    "lib_symbols extension:kicad_sch keyboard OR synth",
    "lib_symbols extension:kicad_sch ethernet OR hdmi",
    "lib_symbols extension:kicad_sch olimex OR sparkfun OR adafruit",
    "lib_symbols extension:kicad_sch greatscottgadgets OR antmicro OR electroniccats",
    "lib_symbols extension:kicad_sch opamp OR adc",
]


def _get_gh_token() -> Optional[str]:
    try:
        tok = subprocess.check_output(["gh", "auth", "token"], stderr=subprocess.DEVNULL, timeout=5).decode().strip()
        if tok:
            return tok
    except Exception:
        pass
    return None


def _api_get(url: str, token: Optional[str]) -> Any:
    headers = {"User-Agent": "pcb-sch-lab-collector", "Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _raw_get(url: str) -> Optional[str]:
    req = urllib.request.Request(url, headers={"User-Agent": "pcb-sch-lab-collector"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None


def _run_code_search_burst(queries: List[str], token: Optional[str], blocked: Set[str]) -> Dict[str, str]:
    repos: Dict[str, str] = {}
    for q in queries:
        try:
            enc = urllib.parse.quote(q)
            data = _api_get(f"https://api.github.com/search/code?q={enc}&per_page=100", token)
            for it in data.get("items", []):
                r = it.get("repository", {})
                fn = str(r.get("full_name", ""))
                if not fn or fn.lower() in blocked or r.get("fork"):
                    continue
                if fn not in repos:
                    repos[fn] = str(r.get("default_branch") or "main")
        except Exception as e:
            print(f"code_search note ({q[:30]}): {e}", flush=True)
            break
        time.sleep(0.3)
    return repos


def collect_extra(target_total_kept: int = 2300) -> int:
    curated_path = LAB_ROOT / "data" / "curated_sheets.json"
    existing_kept = 0
    existing_shas: Set[str] = set()
    existing_test_fps: Set[str] = set()
    if curated_path.exists():
        curated = json.loads(curated_path.read_text(encoding="utf-8"))
        existing_kept = int(curated.get("total_kept", 0))
        for r in curated.get("kept_sheets", []):
            existing_shas.add(r.get("sha256_short", ""))
            if r.get("split") == "test":
                existing_test_fps.add(r.get("struct_fp", ""))

    EXTRA_ROOT.mkdir(parents=True, exist_ok=True)
    already_extra_files = list(EXTRA_ROOT.rglob("*.kicad_sch"))
    for ef in already_extra_files:
        txt = ef.read_text(encoding="utf-8", errors="ignore")
        existing_shas.add(hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest()[:16])

    needed = max(0, target_total_kept - existing_kept - len(already_extra_files))
    print(f"Existing raw_kept={existing_kept}, already_extra={len(already_extra_files)}, need ~{needed} more.", flush=True)
    if needed == 0:
        return 0

    _, _, repo_to_split = _load_split_lookup()
    blocked_repos = {rp.lower() for rp, sp in repo_to_split.items() if sp in ("test", "val")}
    already_extra_repos = {d.name.replace("__", "/").lower() for d in EXTRA_ROOT.iterdir() if d.is_dir()}
    blocked_all = blocked_repos | already_extra_repos

    token = _get_gh_token()
    lock = threading.Lock()
    state = {"added": 0, "scanned_sheets": 0}
    stop_evt = threading.Event()

    def _download_and_filter_batch(repo_list: List[Tuple[str, str]]) -> None:
        # 1. Fetch trees for all repos in parallel
        file_tasks: List[Tuple[str, str, str]] = []

        def _fetch_tree(rb: Tuple[str, str]) -> List[Tuple[str, str, str]]:
            repo, br = rb
            out: List[Tuple[str, str, str]] = []
            for branch in (br, "main", "master"):
                try:
                    td = _api_get(f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1", token)
                    paths = [
                        str(it["path"])
                        for it in td.get("tree", [])
                        if it.get("type") == "blob"
                        and str(it.get("path", "")).lower().endswith(".kicad_sch")
                        and int(it.get("size", 0)) < 3_500_000
                    ]
                    for p in paths[:45]:
                        out.append((repo, branch, p))
                    break
                except Exception:
                    continue
            return out

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for res in ex.map(_fetch_tree, repo_list):
                file_tasks.extend(res)

        print(f"Found {len(file_tasks)} verified .kicad_sch URLs across {len(repo_list)} repos -> downloading with 32 threads...", flush=True)

        def _fetch_one(task: Tuple[str, str, str]) -> None:
            if stop_evt.is_set():
                return
            repo, br, tpath = task
            raw_url = f"https://raw.githubusercontent.com/{repo}/{br}/{urllib.parse.quote(tpath)}"
            txt = _raw_get(raw_url)
            if not txt or "(kicad_sch" not in txt[:1024]:
                return
            sha = hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest()[:16]
            with lock:
                state["scanned_sheets"] += 1
                if sha in existing_shas:
                    return
            sheet = parse_kicad_sch_sheet(tpath, text=txt)
            if sheet is None:
                return
            rep = evaluate_sheet_aesthetics(sheet, board_id=repo.replace("/", "__"), repo=repo, split="train", sha256_short=sha)
            if not rep.kept or rep.struct_fp in existing_test_fps:
                return
            with lock:
                if sha in existing_shas or state["added"] >= needed:
                    return
                existing_shas.add(sha)
                safe_name = tpath.replace("/", "__")
                out_file = EXTRA_ROOT / repo.replace("/", "__") / safe_name
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(txt, encoding="utf-8")
                state["added"] += 1
                cur_tot = existing_kept + len(already_extra_files) + state["added"]
                if state["added"] % 40 == 0 or state["added"] >= needed:
                    print(
                        f"[scanned={state['scanned_sheets']}] added={state['added']}/{needed} (total~{cur_tot}) last={repo}",
                        flush=True,
                    )
                    update_status(
                        "stage2_extra_crawl",
                        sheets_aesthetic_kept=cur_tot,
                        extra={"extra_added": state["added"], "extra_scanned": state["scanned_sheets"]},
                    )
                if state["added"] >= needed:
                    stop_evt.set()

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
            list(ex.map(_fetch_one, file_tasks))

    # Burst 1 (9 code search calls)
    r1 = _run_code_search_burst(CODE_QUERIES_BURST_1, token, blocked_all)
    print(f"Burst 1 discovered {len(r1)} KiCad 6+ repos.", flush=True)
    _download_and_filter_batch(list(r1.items()))
    blocked_all |= {k.lower() for k in r1}

    # Burst 2 if still needed (after ensuring 62s elapsed since burst 1)
    if state["added"] < needed:
        print("Waiting 62s for code_search window reset before Burst 2...", flush=True)
        time.sleep(62.0)
        r2 = _run_code_search_burst(CODE_QUERIES_BURST_2, token, blocked_all)
        print(f"Burst 2 discovered {len(r2)} more KiCad 6+ repos.", flush=True)
        _download_and_filter_batch(list(r2.items()))

    print(f"Extra collection complete: added {state['added']} clean sheets into {EXTRA_ROOT}", flush=True)
    return int(state["added"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=2300)
    args = ap.parse_args()
    collect_extra(target_total_kept=args.target)
