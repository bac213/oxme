# -*- coding: utf-8 -*-
r"""Dual-License Zone-Isolated AD26 (`X2.EXE`) Batch Geometry + IR + PDF Exporter.

Exports cloned Altium boards from `datasets/raw_cad/ad26_expansion/{apache2,gpl3}/board_plan_*.jsonl`
using `C:\Program Files\Altium\AD26\X2.EXE` and `E:\oxme\src\core\rag\tools_ad26\ad26_batch_export.PrjScr`
into strictly isolated per-zone output trees:
  - Zone 1 (`apache2`): `datasets/raw_cad/ad26_expansion/apache2/exports/<board_id>/`
  - Zone 2 (`gpl3`):    `datasets/raw_cad/ad26_expansion/gpl3/exports/<board_id>/`

Features:
  - Strict zone SPDX firewall assertion on every board
  - Idempotent resume (skips boards with complete IR + SCH geom + PCB geom + PDF)
  - 110s watchdog with exact hanging-board culprit isolation (`watchdog_culprits_<zone>.txt`)
  - 20 GB free-disk safety floor
  - Optional `--zone both` runs `apache2` (197 boards) FIRST, then `gpl3` (1,222 boards) overnight!
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import paths  # noqa: E402

AD26_TOOLS = REPO_ROOT / "src" / "core" / "rag" / "tools_ad26"
EXP_ROOT = paths.DATASETS_DIR / "raw_cad" / "ad26_expansion"
X2_EXE = r"C:\Program Files\Altium\AD26\X2.EXE"
JOBS = AD26_TOOLS / "batch_jobs.txt"
RUN_LOG = AD26_TOOLS / "batch_run.log"
TEMPLATE = AD26_TOOLS / "ad26_batch_template.OutJob"
PRJSCR = AD26_TOOLS / "ad26_batch_export.PrjScr"
LOCK = EXP_ROOT / ".ad26_export.lock"

CORE_FILES = ("ad26_compiled_ir.json", "ad26_sch_geometry.json", "ad26_pcb_geometry.json")
PDF = "sch_pcb_export.pdf"
PDF_MIN_BYTES = 1024
DEADLINE_S = 2400
WATCHDOG_S = 110
MIN_FREE_GB = 20.0

ALLOWED_BY_ZONE = {
    "apache2": {
        "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause",
        "0BSD", "ISC", "CC0-1.0", "Unlicense", "CERN-OHL-P-2.0",
        "CC-BY-4.0", "CC-BY-3.0", "Zlib", "BSL-1.0", "WTFPL",
    },
    "gpl3": {
        "GPL-3.0", "GPL-3.0-only", "GPL-3.0-or-later",
        "LGPL-3.0", "LGPL-2.1", "CC-BY-SA-4.0",
    },
}


def free_gb(p: Path) -> float:
    try:
        return shutil.disk_usage(str(p)).free / (1024 ** 3)
    except Exception:
        return 999.0


def pid_alive(pid: int) -> bool:
    try:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        ).stdout or ""
        return str(pid) in out
    except Exception:
        return False


def x2_running() -> bool:
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq X2.EXE", "/NH"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        ).stdout or ""
        return "X2.EXE" in out.upper()
    except Exception:
        return False


def kill_x2() -> None:
    subprocess.run(["taskkill", "/F", "/IM", "X2.EXE"], capture_output=True, timeout=30)
    time.sleep(4)


def acquire_lock() -> bool:
    EXP_ROOT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        try:
            pid = int(LOCK.read_text(encoding="utf-8").strip().split(",")[0])
        except Exception:
            pid = -1
        if pid > 0 and pid_alive(pid):
            print(f"[LOCKED] another export pid={pid} is active, aborting.", flush=True)
            return False
    LOCK.write_text(f"{os.getpid()},{datetime.datetime.now().isoformat()}", encoding="utf-8")
    return True


def ascii_ok(s: str) -> bool:
    try:
        s.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def probe(exports_dir: Path, board_id: str) -> Tuple[str, Dict[str, Any]]:
    d = exports_dir / board_id
    sizes = {}
    for fn in CORE_FILES + (PDF,):
        p = d / fn
        sizes[fn] = p.stat().st_size if p.is_file() else None
    core_ok = all(sizes.get(fn) for fn in CORE_FILES)
    pdf_ok = bool(sizes.get(PDF)) and int(sizes[PDF]) >= PDF_MIN_BYTES
    if core_ok and pdf_ok:
        return "ok", sizes
    if core_ok:
        return "core_ok_pdf_bad", sizes
    if any(sizes.get(fn) for fn in CORE_FILES):
        return "partial", sizes
    return "missing", sizes


def summarize_export(exports_dir: Path, board_id: str) -> Dict[str, Any]:
    d = exports_dir / board_id
    out: Dict[str, Any] = {}
    p = d / "ad26_pcb_geometry.json"
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            out["pcb_components"] = len(data.get("components") or [])
            out["pcb_pads"] = len(data.get("pads") or [])
            out["pcb_tracks"] = len(data.get("tracks") or [])
        except Exception as exc:
            out["pcb_json_error"] = str(exc)[:80]
    p = d / "ad26_sch_geometry.json"
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            sheets = data.get("sheets") or []
            out["sch_sheets"] = len(sheets)
            out["sch_symbols"] = sum(len(s.get("symbols") or []) for s in sheets)
        except Exception as exc:
            out["sch_json_error"] = str(exc)[:80]
    return out


def write_jobs(boards: List[Dict[str, Any]], exports_dir: Path, log_fn) -> int:
    tpl = TEMPLATE.read_text(encoding="utf-8")
    lines = []
    for b in boards:
        prj, pcb = b["prj"], b["pcb"]
        if not os.path.isfile(prj) or not os.path.isfile(pcb):
            log_fn(f"SKIP_MISSING {b['board_id']}")
            continue
        if "|" in prj or "|" in pcb or not ascii_ok(prj) or not ascii_ok(pcb):
            log_fn(f"SKIP_NON_ASCII_OR_PIPE {b['board_id']}")
            continue
        out_dir = exports_dir / b["board_id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        out_pdf = out_dir / PDF
        out_ir = out_dir / "ad26_compiled_ir.json"
        out_oj = out_dir / "batch_job.OutJob"
        oj = (
            tpl.replace("__OUT_PDF__", str(out_pdf))
               .replace("__OUT_DIR__", str(out_dir))
               .replace("__OUT_FILE__", PDF)
        )
        out_oj.write_text(oj, encoding="ascii", errors="ignore")
        lines.append(f"{prj}|{out_oj}|{out_ir}|{pcb}")
    if not lines:
        return 0
    JOBS.write_text("\n".join(lines) + "\n", encoding="ascii", errors="ignore")
    log_fn(f"WROTE {len(lines)} job lines -> {JOBS.name}")
    return len(lines)


def run_x2_batch(log_fn, done_marker: str = "BATCH_DONE") -> bool:
    if RUN_LOG.exists():
        RUN_LOG.unlink(missing_ok=True)
    cmd = f'"{X2_EXE}" -RScriptingSystem:RunScript(ProjectName="{PRJSCR}"|ProcName="ad26_batch_export.pas>RunBatchExport")'
    log_fn("LAUNCH X2.EXE")
    proc = subprocess.Popen(cmd)
    start = time.time()
    last_len = -1
    last_progress = time.time()
    done = False
    while time.time() - start < DEADLINE_S:
        if proc.poll() is not None:
            done = True
            break
        if RUN_LOG.exists():
            try:
                txt = RUN_LOG.read_text(encoding="utf-8", errors="replace")
            except OSError:
                time.sleep(1)
                continue
            if len(txt) != last_len:
                last_len = len(txt)
                last_progress = time.time()
            if done_marker in txt:
                done = True
                time.sleep(4)
                break
        if time.time() - last_progress > WATCHDOG_S:
            log_fn(f"WATCHDOG_TRIGGERED (>{WATCHDOG_S}s no log progress)")
            break
        time.sleep(3)

    if proc.poll() is None:
        log_fn("TERMINATING X2.EXE")
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            time.sleep(2)
    # Ensure no lingering X2 process blocks next batch
    if x2_running():
        kill_x2()
    log_fn(f"BATCH_FINISHED done={done} elapsed={time.time() - start:.0f}s")
    return done


def export_zone(zone: str, batch_size: int, rounds: int, limit: int) -> Dict[str, Any]:
    zdir = EXP_ROOT / zone
    plan_p = zdir / f"board_plan_{zone}.jsonl"
    exports_dir = zdir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    results_p = zdir / f"export_results_{zone}.jsonl"
    summary_p = zdir / f"export_summary_{zone}.json"
    log_p = zdir / f"export_{zone}.log"
    culprit_p = zdir / f"watchdog_culprits_{zone}.txt"

    def log(msg: str) -> None:
        ln = f"{time.strftime('%H:%M:%S')} [{zone}] {msg}"
        print(ln, flush=True)
        with log_p.open("a", encoding="utf-8") as f:
            f.write(ln + "\n")

    allowed = ALLOWED_BY_ZONE[zone]
    boards = []
    seen = set()
    for l in plan_p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        bid = r.get("board_id")
        if not bid or bid in seen:
            continue
        lic = r.get("license", "")
        assert lic in allowed, f"FIREWALL VIOLATION in {zone}: {bid} license={lic}"
        seen.add(bid)
        boards.append(r)

    known_culprits = set()
    if culprit_p.exists():
        known_culprits = {x.strip() for x in culprit_p.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()}

    todo = []
    already_ok = 0
    for b in boards:
        st, _ = probe(exports_dir, b["board_id"])
        if st == "ok":
            already_ok += 1
            continue
        if b["board_id"] in known_culprits:
            continue
        if not os.path.isfile(b["prj"]) or not os.path.isfile(b["pcb"]):
            continue
        if not ascii_ok(b["prj"]) or not ascii_ok(b["pcb"]):
            continue
        todo.append(b)

    if limit > 0:
        todo = todo[:limit]

    log(f"START plan={len(boards)} already_ok={already_ok} todo={len(todo)} batch={batch_size} rounds={rounds} free={free_gb(exports_dir):.1f}GB")
    if not todo:
        return {"zone": zone, "plan": len(boards), "already_ok": already_ok, "attempted": 0}

    pending = list(todo)
    stopped_low_disk = False
    for rnd in range(1, rounds + 1):
        if not pending or stopped_low_disk:
            break
        log(f"ROUND {rnd}/{rounds} pending={len(pending)}")
        nxt = []
        for i in range(0, len(pending), batch_size):
            if free_gb(exports_dir) < MIN_FREE_GB:
                log(f"STOP_LOW_DISK free={free_gb(exports_dir):.1f}GB < {MIN_FREE_GB}GB")
                stopped_low_disk = True
                break
            chunk = pending[i : i + batch_size]
            log(f"BATCH {i+1}..{i+len(chunk)} / {len(pending)} (free={free_gb(exports_dir):.1f}GB)")
            active_chunk = list(chunk)
            tries = 0
            while active_chunk and tries < len(chunk) + 1:
                tries += 1
                if not write_jobs(active_chunk, exports_dir, log):
                    break
                done = run_x2_batch(log)
                if done:
                    break
                # Identify hanging culprit board
                culprit_prj = ""
                if RUN_LOG.exists():
                    try:
                        for ln in reversed(RUN_LOG.read_text(encoding="utf-8", errors="replace").splitlines()):
                            if "JOB_OPEN | " in ln:
                                culprit_prj = ln.split("JOB_OPEN | ", 1)[1].strip().lower()
                                break
                    except OSError:
                        pass
                remaining = []
                dropped = False
                for b in active_chunk:
                    st_b, _ = probe(exports_dir, b["board_id"])
                    if st_b == "ok":
                        continue
                    if not dropped and culprit_prj and b["prj"].strip().lower() == culprit_prj:
                        log(f"DROP_WATCHDOG_CULPRIT {b['board_id']}")
                        with culprit_p.open("a", encoding="utf-8") as cf:
                            cf.write(b["board_id"] + "\n")
                        dropped = True
                        continue
                    remaining.append(b)
                if not dropped and remaining:
                    log(f"DROP_WATCHDOG_FIRST {remaining[0]['board_id']}")
                    with culprit_p.open("a", encoding="utf-8") as cf:
                        cf.write(remaining[0]["board_id"] + "\n")
                    remaining = remaining[1:]
                active_chunk = remaining

            for b in chunk:
                st, sizes = probe(exports_dir, b["board_id"])
                row = {
                    "board_id": b["board_id"],
                    "zone": zone,
                    "repo": b.get("repo", ""),
                    "license": b.get("license", ""),
                    "round": rnd,
                    "status": st,
                    "sizes": sizes,
                    "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                }
                row.update(summarize_export(exports_dir, b["board_id"]))
                with results_p.open("a", encoding="utf-8") as rf:
                    rf.write(json.dumps(row, ensure_ascii=False) + "\n")
                log(
                    f"RESULT {b['board_id']} -> {st} | comps={row.get('pcb_components')} "
                    f"pads={row.get('pcb_pads')} sch_sh={row.get('sch_sheets')}"
                )
                if st != "ok" and b["board_id"] not in (
                    {x.strip() for x in culprit_p.read_text(encoding="utf-8", errors="replace").splitlines()} if culprit_p.exists() else set()
                ):
                    nxt.append(b)
        pending = nxt

    # Full zone rollup across ALL boards in board_plan
    final_counts: Dict[str, int] = {}
    for b in boards:
        st, _ = probe(exports_dir, b["board_id"])
        final_counts[st] = final_counts.get(st, 0) + 1
    summary = {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "zone": zone,
        "plan_boards": len(boards),
        "attempted_this_run": len(todo),
        "final_counts_all_plan": final_counts,
        "stopped_low_disk": stopped_low_disk,
        "free_gb_after": round(free_gb(exports_dir), 2),
    }
    summary_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"ZONE_SUMMARY {json.dumps(summary, ensure_ascii=False)}")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zone", choices=("apache2", "gpl3", "both"), default="both")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--kill-existing-x2", action="store_true")
    args = ap.parse_args()

    assert os.path.isfile(X2_EXE), f"AD26 X2.EXE not found: {X2_EXE}"
    assert PRJSCR.is_file(), f"PrjScr not found: {PRJSCR}"
    assert TEMPLATE.is_file(), f"OutJob template not found: {TEMPLATE}"

    if not acquire_lock():
        return 2
    try:
        if x2_running():
            if args.kill_existing_x2:
                kill_x2()
            else:
                print("[ABORT] X2.EXE is already running (pass --kill-existing-x2 to replace).", flush=True)
                return 3

        zones = ["apache2", "gpl3"] if args.zone == "both" else [args.zone]
        all_sum = {}
        for z in zones:
            all_sum[z] = export_zone(z, batch_size=args.batch, rounds=args.rounds, limit=args.limit)
        print("\n=== ALL REQUESTED AD26 ZONES COMPLETE ===", flush=True)
        print(json.dumps(all_sum, ensure_ascii=False, indent=2), flush=True)
        return 0
    finally:
        try:
            LOCK.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
