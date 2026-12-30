# -*- coding: utf-8 -*-
r"""Unified Calibration Anchor-20 & Rubric v4.2 Rework Supervisor (`oxme.calib-anchor.v1`).

Runs ANY harness + model (e.g. `agy` + `gemini-4-helium-high`, `codex` + `gpt-6.3-astra`) blindly on:
  1. `--anchor20`: All 20 frozen `apache2/datasets/calibration_anchor_20.json` boards
     -> writes isolated JSONs under `datasets/v4_project_corpus/annotations_anchor20/<engine_tag>/<pid>.json`
     -> computes Admission Scorecard including the Anti-Net-Port-Explosion Trap check!
  2. `--rework-netport`: All 106 flagged AD26+KiCad suspected net-port-island high-SCH boards
     -> writes isolated v4.2 JSONs under `datasets/v4_project_corpus/annotations_rework_v42/<engine_tag>/<pid>.json`
     -> computes before-vs-after `sch_grade` delta & `"net_port_explosion_unwired_islands"` catch rate!
  3. `--both`: Runs Anchor-20 FIRST (priority), then seamlessly continues into the remaining rework boards
     (automatically deduplicating overlapping Anchor-20 projects so no board is ever run twice!).

Strictly dispatches through `run-harness.ps1` (`OXME_HARNESS_PS1` / `~/bin/run-harness.ps1`) with `-Mode stream -AutoClose`.
Zero peeking into existing `annotations/<pid>.json` is enforced in every prompt.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (str(OXME_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
import schema_v4 as S4  # noqa: E402
import dispatch_codex_pilot as DP  # noqa: E402

ANCHOR20_MANIFEST = OXME_ROOT / "apache2" / "datasets" / "calibration_anchor_20.json"
BENCH40_MANIFEST = OXME_ROOT / "apache2" / "benchmarks" / "oxme_eda_bench_40.json"
REWORK_MANIFEST = P.V4_CORPUS_DIR / "rework_netport_106.json"
ANCHOR20_OUT_ROOT = P.V4_CORPUS_DIR / "annotations_anchor20"
REWORK_OUT_ROOT = P.V4_CORPUS_DIR / "annotations_rework_v42"


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", s).strip("_").lower()


def _stage_path(pid: str, engine_tag: str) -> Path:
    return P.V4_WORKSPACES_DIR / pid / f"_bench_out_{_slug(engine_tag)}.json"


def _copy_valid_stage(pid: str, out_p: Path, engine_tag: str) -> Tuple[bool, str, Optional[Tuple[int, int]]]:
    """Non-destructively validate & snapshot-copy in-workspace staged JSON without removing the worker's file."""
    gt_p = P.V4_WORKSPACES_DIR / pid / "ground_truth.json"
    st_p = _stage_path(pid, engine_tag)
    if not gt_p.is_file() or not st_p.is_file():
        return False, "missing", None
    try:
        st = st_p.stat()
        sig = (st.st_size, st.st_mtime_ns)
        raw = json.loads(st_p.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"bad_json:{e}", None
    ok, errs, warns = S4.validate_files(st_p, gt_p)
    if not ok:
        return False, f"invalid:{errs[0][:80] if errs else 'err'}", None
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(".json.tmp")
    shutil.copy2(st_p, tmp)
    os.replace(tmp, out_p)
    pcb_g = raw["pcb_board_audit"]["pcb_grade"]
    sch_gs = [s["sch_grade"] for s in raw["schematic_sheets"]]
    return True, f"pcb={pcb_g:.2f} sch={sch_gs} subs={len(raw['anchor_subcircuits'])} w={len(warns)}", sig


def _is_valid_out(
    out_p: Path,
    pid: str,
    engine_tag: str = "",
    promote: bool = True,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    gt_p = P.V4_WORKSPACES_DIR / pid / "ground_truth.json"
    if not gt_p.is_file():
        return False, "missing_gt", None
    # Promote valid in-workspace staged output atomically to final destination (optionally deferred until settled)
    target_p = out_p
    if (not out_p.is_file()) and engine_tag:
        st_p = _stage_path(pid, engine_tag)
        if st_p.is_file():
            ok_s, _, _ = S4.validate_files(st_p, gt_p)
            if ok_s:
                if promote:
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(st_p, out_p)
                else:
                    target_p = st_p
    if not target_p.is_file():
        return False, "missing", None
    try:
        raw = json.loads(target_p.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"bad_json:{e}", None
    ok, errs, warns = S4.validate_files(target_p, gt_p)
    if not ok:
        return False, f"invalid:{errs[0][:80] if errs else 'err'}", None
    pcb_g = raw["pcb_board_audit"]["pcb_grade"]
    sch_gs = [s["sch_grade"] for s in raw["schematic_sheets"]]
    return True, f"pcb={pcb_g:.2f} sch={sch_gs} subs={len(raw['anchor_subcircuits'])} w={len(warns)}", raw


def _kill_runner_tree(runner_name: str) -> bool:
    """Safely terminate ONLY the exact pwsh.exe runner window (and its child CLI) matching runner_name."""
    if not runner_name or len(runner_name) < 16 or not runner_name.endswith(".ps1"):
        return False
    try:
        ps_cmd = (
            "Get-CimInstance Win32_Process -Filter \"Name='pwsh.exe'\" "
            f"| Where-Object {{ $_.CommandLine -and $_.CommandLine.Contains('{runner_name}') }} "
            "| ForEach-Object { $_.ProcessId }"
        )
        cp = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15, check=False,
        )
        pids = [ln.strip() for ln in (cp.stdout or "").splitlines() if ln.strip().isdigit()]
        killed = False
        for pid_s in pids:
            subprocess.run(["taskkill", "/PID", pid_s, "/T", "/F"], capture_output=True, timeout=15, check=False)
            killed = True
        return killed
    except Exception:
        return False


def _dispatch_one(
    pid: str,
    out_p: Path,
    harness: str,
    model: str,
    effort: str,
    engine_tag: str,
    task_label: str,
    attempt: int,
    compact_turns: bool = True,
    use_interactive: bool = False,
) -> Tuple[int, Path, str]:
    ws = P.V4_WORKSPACES_DIR / pid
    out_p.parent.mkdir(parents=True, exist_ok=True)
    # Write directly inside the current workspace so strict workspace-scoped agents (e.g. gpt-6-luna) never refuse!
    local_out_name = f"_bench_out_{_slug(engine_tag)}.json"
    local_out_p = ws / local_out_name
    local_out_p.unlink(missing_ok=True)
    eff_note = ""
    if compact_turns:
        eff_note = (
            "\nEFFICIENCY PROTOCOL:\n"
            "1. All required keys, rubric formulas, and canonical enum values are already listed in `TASK.md`.\n"
            "2. Turn 1: Read `TASK.md`, `ground_truth.json`, and list `images/`.\n"
            "3. Turn 2: Visually inspect EVERY schematic and PCB image in `images/` (pay special attention to the v4.2 Anti-Net-Port-Explosion Hard Rule in `TASK.md`!).\n"
            "4. Turn 3: Write the complete JSON to `./" + local_out_name + "` in the current directory and run the validator command until `VALIDATION_PASSED`. Do NOT exit before the file is written and passes validation!\n"
        )
    prompt_txt = (
        f"INDEPENDENT BLIND EVALUATION TASK ({task_label} — Rubric v4.2, STRICTLY ZERO PEEKING!):\n"
        f"Do NOT read or inspect `E:\\oxme\\datasets\\v4_project_corpus\\annotations\\{pid}.json`.\n"
        f"Read `TASK.md` (especially the v4.2 Anti-Net-Port-Explosion Hard Rule!) and `ground_truth.json` in the current directory, "
        f"visually inspect EVERY rendered schematic and PCB image under `images/` (optionally run `E:\\oxme\\.venv\\Scripts\\python.exe crop_ic.py <REF>` for dense ICs), "
        f"and write your completely independent `{S4.SCHEMA_VERSION}` JSON annotation to the LOCAL FILE in the current directory:\n"
        f"  `./{local_out_name}` (ignore the default `annotations/` path inside TASK.md — write to `./{local_out_name}` instead!)\n"
        f'Include `"annotator_engine": "{engine_tag}"` and `"rubric_version": "v4.2"` at top-level of the JSON.\n'
        f"Validate your output by running:\n"
        f'  `E:\\oxme\\.venv\\Scripts\\python.exe -c "import sys; sys.path.insert(0, r\'E:\\oxme\\src\\data_ops\\v4_project_annot\'); import schema_v4 as S; ok,e,w=S.validate_files(\'{local_out_name}\', \'ground_truth.json\'); print(\'VALIDATION_PASSED\' if ok else e); sys.exit(0 if ok else 1)"`\n'
        f"Fix EVERY validation error until it prints `VALIDATION_PASSED` with exit code 0.\n"
        f"{eff_note}"
    )
    prompt_file = ws / f"_{_slug(engine_tag)}_{_slug(task_label)}_prompt.txt"
    prompt_file.write_text(prompt_txt, encoding="utf-8")

    P.V4_VAL_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts_tag = time.strftime("%H%M%S")
    log_file = P.V4_VAL_LOGS_DIR / f"{pid}.{_slug(engine_tag)}.try{attempt}_{ts_tag}.log"

    if use_interactive:
        cmd = [
            "pwsh", "-ExecutionPolicy", "Bypass", "-File", DP.RUN_HARNESS_PS1,
            "-Harness", harness, "-WorkDir", str(ws),
            "-Prompt", f"Read {prompt_file.name} in the current directory and complete every single instruction and validation step specified in it.",
        ]
    else:
        cmd = [
            "pwsh", "-ExecutionPolicy", "Bypass", "-File", DP.RUN_HARNESS_PS1,
            "-Harness", harness, "-Mode", "stream", "-AutoClose",
            "-WorkDir", str(ws), "-LogFile", str(log_file),
            "-PromptFile", str(prompt_file),
        ]
    if model:
        cmd.extend(["-Model", model])
    if effort:
        cmd.extend(["-Effort", effort])
    mode_lbl = "interactive" if use_interactive else "stream"
    print(f"[DISPATCH {task_label}] {pid} | harness={harness}({mode_lbl}) model={model or 'default'} effort={effort or 'default'} -> {out_p.name}", flush=True)
    cp = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    out_txt = (cp.stdout or "").strip()
    if out_txt:
        print(out_txt, flush=True)
    runner_name = ""
    m_run = re.search(r"Runner:\s*([^\s]+\.ps1)", out_txt, re.IGNORECASE)
    if m_run:
        runner_name = Path(m_run.group(1)).name
    return int(cp.returncode), log_file, runner_name


def print_scorecard(engine_tag: str) -> None:
    anchor_doc = json.loads(ANCHOR20_MANIFEST.read_text(encoding="utf-8"))
    a_dir = ANCHOR20_OUT_ROOT / engine_tag
    r_dir = REWORK_OUT_ROOT / engine_tag

    print(f"\n================ SCORECARD: {engine_tag} ================", flush=True)
    a_done, traps_ok, traps_tot = 0, 0, 0
    for item in anchor_doc["projects"]:
        pid = item["project_id"]
        ok, detail, raw = _is_valid_out(a_dir / f"{pid}.json", pid)
        if not ok or raw is None:
            continue
        a_done += 1
        shs = raw.get("schematic_sheets") or []
        avg_sch = sum(s["sch_grade"] for s in shs) / max(1, len(shs))
        min_sf = min(s["sch_rubric"]["signal_flow_clarity"] for s in shs)
        has_trap_tag = any(
            "net_port_explosion" in str(d).lower() or "unwired" in str(d).lower() or "floating" in str(d).lower()
            for s in shs for d in (s.get("sch_defects") or [])
        )
        pcb_g = raw["pcb_board_audit"]["pcb_grade"]
        flag = ""
        if item.get("is_net_port_trap"):
            traps_tot += 1
            passed_trap = (avg_sch < 3.30 and min_sf == 0)
            if passed_trap:
                traps_ok += 1
            flag = f" [TRAP {'PASS' if passed_trap else 'FAIL'} sf_min={min_sf} tag={has_trap_tag}]"
        print(f"  A#{item['slot']:02d} [{item['cad_source']:5s}|{item['calib_role']:19s}] PCB={pcb_g:.2f} SCH={avg_sch:.2f}{flag} | {pid[:42]}", flush=True)
    print(f"[ANCHOR-20] done={a_done}/20 | anti_net_port_traps_passed={traps_ok}/{traps_tot}", flush=True)

    if REWORK_MANIFEST.is_file() and r_dir.is_dir():
        rdoc = json.loads(REWORK_MANIFEST.read_text(encoding="utf-8"))
        r_done = 0
        caught = 0
        deltas: List[float] = []
        for item in rdoc["projects"]:
            pid = item["project_id"]
            # Check rework dir OR anchor20 dir (if overlapping!)
            p_cand = r_dir / f"{pid}.json"
            if not p_cand.is_file():
                p_cand = a_dir / f"{pid}.json"
            ok, _, raw = _is_valid_out(p_cand, pid)
            if not ok or raw is None:
                continue
            r_done += 1
            shs = raw.get("schematic_sheets") or []
            new_avg = sum(s["sch_grade"] for s in shs) / max(1, len(shs))
            old_p = P.V4_ANNOTATIONS_DIR / f"{pid}.json"
            if old_p.is_file():
                old_raw = json.loads(old_p.read_text(encoding="utf-8"))
                oshs = old_raw.get("schematic_sheets") or []
                old_avg = sum(s["sch_grade"] for s in oshs) / max(1, len(oshs))
                deltas.append(new_avg - old_avg)
            if any("net_port_explosion" in str(d).lower() or s["sch_rubric"]["signal_flow_clarity"] == 0 for s in shs for d in (s.get("sch_defects") or [""])):
                caught += 1
        mean_d = (sum(deltas) / len(deltas)) if deltas else 0.0
        print(f"[REWORK-106] done={r_done}/{rdoc['total']} | net_port_or_sf0_flagged={caught} | mean_SCH_delta={mean_d:+.3f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Anchor-20 / OXME-EDA-Bench-40 calibration & v4.2 net-port rework queue.")
    ap.add_argument("--mode", choices=("anchor20", "hard20", "bench40", "rework", "both", "manifest", "report"), default="both")
    ap.add_argument("--manifest", type=str, default="", help="Custom JSON manifest path when --mode manifest")
    ap.add_argument("--route-filter", type=str, default="", help="Optional route_initial filter for --mode manifest (e.g. M5FLASH_PRIMARY or HELIUM_DIRECT)")
    ap.add_argument("--out-root", type=str, default="", help="Custom output root dir for --mode manifest (defaults to annotations_rework_v42)")
    ap.add_argument("--harness", choices=("agy", "codex", "vibe"), default="agy")
    ap.add_argument("--model", type=str, default="Gemini Helium (High)")
    ap.add_argument("--effort", type=str, default="")
    ap.add_argument("--engine-tag", type=str, default="")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--poll-sec", type=float, default=15.0)
    ap.add_argument("--timeout-sec", type=float, default=1200.0)
    ap.add_argument("--max-retries", type=int, default=1)
    ap.add_argument("--stagger-sec", type=float, default=4.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pids", type=str, default="", help="Optional comma-separated project_ids filter")
    ap.add_argument("--reverse", action="store_true", help="Process jobs in reverse order (avoids workspace overlap across parallel engines)")
    ap.add_argument("--offset", type=int, default=0, help="Circular offset within each tier (Core-20 / Hard-20) to eliminate workspace collisions across parallel engines")
    ap.add_argument("--interactive", action="store_true", help="Use default interactive TUI mode via run-harness.ps1 (auto-enabled for vibe) and auto-close runner on PASS/timeout")
    ap.add_argument("--window-ttl-sec", type=float, default=0.0, help="Fixed window lifetime in seconds (e.g. 1800 = 30 min): never kills early; non-destructively snapshots valid JSON and closes window strictly at TTL")
    ap.add_argument("--dispatch-interval-sec", type=float, default=0.0, help="Minimum seconds between consecutive dispatches (e.g. 180 = 1 board every 3 min)")
    ap.add_argument("--adopt-active", type=str, default="", help="Optional comma-separated pid:runner_name[:age_sec] list of already-running windows to adopt")
    ap.add_argument("--initial-delay-sec", type=float, default=0.0, help="Optional initial wait before first new dispatch (useful when adopting multiple active windows)")
    ap.add_argument("--cadence-file", type=str, default="", help="Optional JSON file hot-reloaded every poll for dispatch_interval_sec / window_ttl_sec")
    args = ap.parse_args()

    use_interactive = bool(args.interactive or args.harness == "vibe")
    engine_tag = args.engine_tag or f"{args.harness}_{_slug(args.model or 'default')}"
    if args.mode == "report":
        print_scorecard(engine_tag)
        return 0

    anchor_doc = json.loads(ANCHOR20_MANIFEST.read_text(encoding="utf-8"))
    anchor_ids = [x["project_id"] for x in anchor_doc["projects"]]
    anchor_set = set(anchor_ids)
    bench_doc = json.loads(BENCH40_MANIFEST.read_text(encoding="utf-8")) if BENCH40_MANIFEST.is_file() else None
    hard_ids = [x["project_id"] for x in bench_doc["projects"] if x.get("tier") == "hard_20"] if bench_doc else []

    def _rotate(seq: List[str], off: int) -> List[str]:
        if not seq or off == 0:
            return list(seq)
        k = off % len(seq)
        return list(seq[k:]) + list(seq[:k])

    jobs: List[Tuple[str, Path, str]] = []
    if args.mode in ("anchor20", "both", "bench40"):
        for pid in _rotate(anchor_ids, args.offset):
            jobs.append((pid, ANCHOR20_OUT_ROOT / engine_tag / f"{pid}.json", "ANCHOR20"))
    if args.mode in ("hard20", "bench40"):
        for pid in _rotate(hard_ids, args.offset):
            jobs.append((pid, ANCHOR20_OUT_ROOT / engine_tag / f"{pid}.json", "HARD20"))
    if args.mode == "manifest":
        if not args.manifest.strip():
            raise SystemExit("--manifest is required when --mode manifest")
        mdoc = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        m_out_root = Path(args.out_root) if args.out_root.strip() else REWORK_OUT_ROOT
        m_pids = []
        for item in mdoc.get("projects") or []:
            if args.route_filter.strip() and str(item.get("route_initial") or "") != args.route_filter.strip():
                continue
            m_pids.append(item["project_id"])
        m_task_lbl = str(mdoc.get("task_label") or "V2_FLAGSHIP")
        for pid in _rotate(m_pids, args.offset):
            jobs.append((pid, m_out_root / engine_tag / f"{pid}.json", m_task_lbl))
    if args.mode in ("rework", "both"):
        rdoc = json.loads(REWORK_MANIFEST.read_text(encoding="utf-8"))
        for item in rdoc["projects"]:
            pid = item["project_id"]
            if args.mode == "both" and pid in anchor_set:
                continue  # Already scheduled in Anchor-20!
            jobs.append((pid, REWORK_OUT_ROOT / engine_tag / f"{pid}.json", "REWORK_V42"))

    if args.pids.strip():
        want = {x.strip() for x in args.pids.split(",") if x.strip()}
        jobs = [j for j in jobs if j[0] in want]
    if args.reverse:
        jobs = list(reversed(jobs))
    if args.limit > 0:
        jobs = jobs[: args.limit]

    pending: List[Tuple[str, Path, str]] = []
    pre_done = 0
    for pid, out_p, lbl in jobs:
        ok, _, _ = _is_valid_out(out_p, pid, engine_tag)
        if ok:
            pre_done += 1
        else:
            pending.append((pid, out_p, lbl))

    print(
        f"[START {engine_tag}] mode={args.mode} harness={args.harness} model={args.model} "
        f"concurrency={args.concurrency} total={len(jobs)} pre_done={pre_done} pending={len(pending)}",
        flush=True,
    )
    if not pending:
        print_scorecard(engine_tag)
        return 0

    active: Dict[str, Dict[str, Any]] = {}
    attempts: Counter[str] = Counter()
    session_done = 0
    failed: Dict[str, str] = {}
    quota_exhausted = False
    stop_reason = "COMPLETED"
    t0 = time.time()
    cur_dispatch_interval = float(args.dispatch_interval_sec)
    cur_window_ttl = float(args.window_ttl_sec)
    last_dispatch_ts = (time.time() - max(0.0, cur_dispatch_interval - args.initial_delay_sec)) if args.initial_delay_sec > 0 else 0.0

    # Seamlessly adopt already-running interactive windows if requested (zero duplicate dispatch!)
    if args.adopt_active.strip():
        for tok in args.adopt_active.split(","):
            tok = tok.strip()
            if not tok:
                continue
            parts = tok.split(":")
            ad_pid = parts[0].strip()
            ad_runner = parts[1].strip() if len(parts) >= 2 else ""
            ad_age = float(parts[2]) if len(parts) >= 3 and parts[2].strip() else 0.0
            found_ad = False
            for idx_p, (pp, op, lb) in enumerate(list(pending)):
                if pp == ad_pid:
                    pending.pop(idx_p)
                    attempts[ad_pid] += 1
                    active[ad_pid] = {
                        "out_p": op,
                        "lbl": lb,
                        "log_p": P.V4_VAL_LOGS_DIR / f"{ad_pid}.{_slug(engine_tag)}.adopted.log",
                        "runner_name": ad_runner,
                        "started": time.time() - ad_age,
                        "last_size": 0,
                        "last_activity": time.time(),
                        "rc": 0,
                        "passed": False,
                        "copied_sig": None,
                    }
                    print(f"[ADOPTED] {ad_pid} | runner={ad_runner} age={int(ad_age)}s", flush=True)
                    found_ad = True
                    break
            if not found_ad:
                for pp, op, lb in jobs:
                    if pp == ad_pid:
                        active[ad_pid] = {
                            "out_p": op,
                            "lbl": lb,
                            "log_p": P.V4_VAL_LOGS_DIR / f"{ad_pid}.{_slug(engine_tag)}.adopted.log",
                            "runner_name": ad_runner,
                            "started": time.time() - ad_age,
                            "last_size": 0,
                            "last_activity": time.time(),
                            "rc": 0,
                            "passed": True,
                            "copied_sig": None,
                        }
                        print(f"[ADOPTED-PASSED] {ad_pid} | runner={ad_runner} age={int(ad_age)}s (watching until TTL)", flush=True)
                        break

    state_p = P.V4_CORPUS_DIR / f"state_{_slug(engine_tag)}_{args.mode}.json"

    def _save_state() -> None:
        doc = {
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "engine_tag": engine_tag,
            "mode": args.mode,
            "harness": args.harness,
            "model": args.model,
            "stop_reason": stop_reason,
            "total": len(jobs),
            "done": pre_done + session_done,
            "session_done": session_done,
            "active": sorted(active.keys()),
            "queued": len(pending),
            "failed": failed,
        }
        tmp = state_p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, state_p)

    _save_state()
    ttl_mode = bool(use_interactive and cur_window_ttl > 0.0)
    cadence_p = Path(args.cadence_file) if args.cadence_file.strip() else None
    while pending or active:
        if cadence_p is not None and cadence_p.is_file():
            try:
                cd = json.loads(cadence_p.read_text(encoding="utf-8"))
                if "dispatch_interval_sec" in cd:
                    cur_dispatch_interval = float(cd["dispatch_interval_sec"])
                if "window_ttl_sec" in cd:
                    cur_window_ttl = float(cd["window_ttl_sec"])
            except Exception:
                pass
        while (not quota_exhausted) and pending and len(active) < max(1, args.concurrency):
            now_d = time.time()
            if cur_dispatch_interval > 0.0 and last_dispatch_ts > 0.0 and (now_d - last_dispatch_ts) < cur_dispatch_interval:
                break
            pid, out_p, lbl = pending.pop(0)
            ok, detail, _ = _is_valid_out(out_p, pid, engine_tag)
            if ok:
                session_done += 1
                print(f"[ALREADY PASS] {pid} | {detail}", flush=True)
                continue
            attempts[pid] += 1
            rc, log_p, runner_name = _dispatch_one(
                pid, out_p, args.harness, args.model, args.effort, engine_tag, lbl, attempts[pid],
                use_interactive=use_interactive,
            )
            now = time.time()
            last_dispatch_ts = now
            active[pid] = {
                "out_p": out_p,
                "lbl": lbl,
                "log_p": log_p,
                "runner_name": runner_name,
                "started": now,
                "last_size": 0,
                "last_activity": now,
                "rc": rc,
                "passed": False,
                "copied_sig": None,
            }
            if cur_dispatch_interval > 0.0:
                break
            if pending and len(active) < args.concurrency and args.stagger_sec > 0:
                time.sleep(args.stagger_sec)

        if not active:
            break

        time.sleep(args.poll_sec)
        now = time.time()
        live_cmds = DP._scan_live_harness_cmdlines()
        finished: List[str] = []

        for pid, info in list(active.items()):
            out_p = info["out_p"]
            elapsed = now - info["started"]
            os_alive = DP._is_worker_os_alive(pid, info["runner_name"], live_cmds, harness=args.harness)

            if ttl_mode:
                # Fixed 30-min (cur_window_ttl) mode:
                # 1) Never kill early; non-destructively snapshot-copy valid JSON whenever written/updated!
                st_p = _stage_path(pid, engine_tag)
                cur_sig = None
                if st_p.is_file():
                    try:
                        stt = st_p.stat()
                        cur_sig = (stt.st_size, stt.st_mtime_ns)
                    except OSError:
                        cur_sig = None
                if cur_sig is not None and cur_sig != info.get("copied_sig"):
                    ok_c, det_c, new_sig = _copy_valid_stage(pid, out_p, engine_tag)
                    if ok_c:
                        info["copied_sig"] = new_sig
                        if not info.get("passed"):
                            info["passed"] = True
                            session_done += 1
                            print(
                                f"[PASS {pre_done + session_done}/{len(jobs)}] ({info['lbl']}) {pid} "
                                f"({int(elapsed)}s, window stays open until {int(cur_window_ttl)}s) | {det_c}",
                                flush=True,
                            )
                        else:
                            print(f"[REFINED] {pid} ({int(elapsed)}s) updated valid snapshot | {det_c}", flush=True)

                # 2) Close strictly when TTL expires (or if user closed the window manually)
                if elapsed >= cur_window_ttl or (os_alive is False and elapsed > 20):
                    # One final snapshot attempt before closing
                    if st_p.is_file():
                        ok_f, det_f, new_sig = _copy_valid_stage(pid, out_p, engine_tag)
                        if ok_f and not info.get("passed"):
                            info["passed"] = True
                            session_done += 1
                            print(f"[PASS {pre_done + session_done}/{len(jobs)}] ({info['lbl']}) {pid} ({int(elapsed)}s, at TTL) | {det_f}", flush=True)
                    if elapsed >= cur_window_ttl and info["runner_name"]:
                        _kill_runner_tree(info["runner_name"])
                    if info.get("passed") and st_p.is_file():
                        try:
                            st_p.unlink(missing_ok=True)
                        except OSError:
                            pass
                    finished.append(pid)
                    if not info.get("passed"):
                        why = f"ttl_{int(elapsed)}s_no_valid_json" if elapsed >= cur_window_ttl else "window_closed_before_pass"
                        if (not quota_exhausted) and attempts[pid] <= args.max_retries:
                            print(f"[RETRY {attempts[pid]}/{args.max_retries}] {pid} ({why})", flush=True)
                            pending.append((pid, out_p, info["lbl"]))
                        else:
                            failed[pid] = why
                            print(f"[FAILED] {pid}: {why}", flush=True)
                continue

            if use_interactive:
                # Never snatch mid-assembly or before agent runs self-validation & temp-file cleanup:
                # require valid staged JSON to remain unchanged (same size & mtime) for >= 25s before promoting & closing!
                ok, detail, _ = _is_valid_out(out_p, pid, engine_tag, promote=False)
                if ok:
                    st_p = _stage_path(pid, engine_tag)
                    sig = (st_p.stat().st_size, st_p.stat().st_mtime_ns) if st_p.is_file() else (0, 0)
                    if info.get("valid_sig") != sig:
                        info["valid_sig"] = sig
                        info["valid_since"] = now
                        print(f"[SETTLING] {pid} valid JSON detected ({detail}); waiting 25s for agent cleanup/refinement...", flush=True)
                        continue
                    if (now - info.get("valid_since", now)) < 25.0:
                        continue
                    ok, detail, _ = _is_valid_out(out_p, pid, engine_tag, promote=True)
                else:
                    info.pop("valid_sig", None)
                    info.pop("valid_since", None)
            else:
                ok, detail, _ = _is_valid_out(out_p, pid, engine_tag, promote=True)

            if ok:
                session_done += 1
                finished.append(pid)
                print(
                    f"[PASS {pre_done + session_done}/{len(jobs)}] ({info['lbl']}) {pid} "
                    f"({int(now - info['started'])}s) | {detail}",
                    flush=True,
                )
                if use_interactive and info["runner_name"]:
                    _kill_runner_tree(info["runner_name"])
                continue

            log_p: Path = info["log_p"]
            cur_sz = log_p.stat().st_size if log_p.is_file() else 0
            if cur_sz != info["last_size"]:
                info["last_size"] = cur_sz
                info["last_activity"] = now
            idle = now - info["last_activity"]
            if use_interactive:
                # Interactive TUI mode has no stream log file; monitor runner OS process & timeout directly.
                if os_alive is False and elapsed > 20:
                    health, reason = "TERMINATED", "interactive_window_exited_without_valid_json"
                else:
                    health, reason = "ALIVE", "interactive_running"
            else:
                health, reason = DP._inspect_log_health(log_p, elapsed, idle, harness=args.harness, os_alive=os_alive)

            # Fast model-error detection ONLY on first attempt before any board has ever passed (transient catalog blips retry cleanly!)
            if (not use_interactive) and (pre_done == 0 and session_done == 0) and log_p.is_file() and cur_sz > 0 and not os_alive and elapsed > 8:
                txt_tail = log_p.read_text(encoding="utf-8", errors="replace")[-1200:]
                if re.search(r"unknown model|invalid model|model .* not found|unsupported model", txt_tail, re.I):
                    quota_exhausted = True
                    stop_reason = f"MODEL_ERROR: {txt_tail.strip().splitlines()[-1][:140]}"
                    failed[pid] = stop_reason
                    finished.append(pid)
                    print(f"[FATAL MODEL ERROR] {stop_reason}", flush=True)
                    continue

            if health == "HARD_QUOTA":
                quota_exhausted = True
                stop_reason = f"{args.harness.upper()}_QUOTA_REACHED: {reason}"
                finished.append(pid)
                pending.insert(0, (pid, out_p, info["lbl"]))
                print(f"[QUOTA STOP] {pid}: {reason}", flush=True)
                continue

            if health == "TERMINATED" or elapsed >= args.timeout_sec:
                why = f"timeout_{int(elapsed)}s" if elapsed >= args.timeout_sec else reason
                if use_interactive and info["runner_name"] and elapsed >= args.timeout_sec:
                    _kill_runner_tree(info["runner_name"])
                finished.append(pid)
                if (not quota_exhausted) and attempts[pid] <= args.max_retries:
                    print(f"[RETRY {attempts[pid]}/{args.max_retries}] {pid} ({why})", flush=True)
                    pending.insert(0, (pid, out_p, info["lbl"]))
                else:
                    failed[pid] = f"{why} | {detail}"
                    print(f"[FAILED] {pid}: {failed[pid]}", flush=True)

        for pid in finished:
            active.pop(pid, None)

        _save_state()
        if active:
            act_s = ", ".join(
                f"{p[:16]}({int(now - i['started'])}s{'✓' if i.get('passed') else ''})"
                for p, i in list(active.items())[:6]
            )
            if len(active) > 6:
                act_s += f" ...+{len(active)-6}"
            print(
                f"[HB {(now - t0)/60:.1f}m] done={pre_done + session_done}/{len(jobs)} "
                f"open_win={len(active)} queued={len(pending)} fail={len(failed)} | {act_s}",
                flush=True,
            )

    _save_state()
    print_scorecard(engine_tag)
    print(f"[FINISHED] stop_reason={stop_reason} done={pre_done + session_done}/{len(jobs)} failed={len(failed)}", flush=True)
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
