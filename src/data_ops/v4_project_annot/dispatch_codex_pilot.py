# -*- coding: utf-8 -*-
r"""Autonomous 1-Project-1-Session Codex Harness Dispatcher, Scale Queue & Quota-Aware Monitor (`v4_project_corpus`).

Strictly dispatches through `run-harness.ps1` (configurable via `OXME_HARNESS_PS1`, default `~/bin/run-harness.ps1`):
  - `-Mode stream -AutoClose -LogFile <log> -PromptFile <prompt>` for unattended autonomous runs
    (Windows Terminal auto-closes on finish; full stdout/stderr captured in `validation_logs\<pid>.log`).
  - Builds a deterministic **3-CAD Interleaved, Repo-Diversity-First Priority Queue** (`scale_queue.json`)
    across all 2,375 clean deduped projects so every unit of Codex quota maximizes cross-CAD balance & diversity.
  - Performs **Just-In-Time (JIT) workspace packing** (`pack_project_workspace.pack_project`) right before dispatch.
  - Detects **Codex usage/quota limits** cleanly: immediately pauses new dispatches on hard usage-limit exhaustion,
    gracefully drains active workers, runs `export_v4_rag_packs.py`, and writes resumable `scale_run_state.json`.
  - Periodically auto-exports all 4 v4.1 RAG libraries every N completions (`--export-every 20`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (str(OXME_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
import schema_v4 as S4  # noqa: E402

RUN_HARNESS_PS1 = os.environ.get("OXME_HARNESS_PS1") or str(Path.home() / "bin" / "run-harness.ps1")
SCALE_QUEUE_PATH = P.V4_CORPUS_DIR / "scale_queue.json"
SCALE_STATE_PATH = P.V4_CORPUS_DIR / "scale_run_state.json"

# Hard usage/plan quota exhaustion patterns (avoid generic circuit words like "current limit"!)
_HARD_QUOTA_RE = re.compile(
    r"(?:"
    r"hit your usage limit|"
    r"usage_limit|"
    r"usage limit|"
    r"you['’]ve reached your .*limit|"
    r"you have reached your .*limit|"
    r"usage limit reached|"
    r"usage limit exceeded|"
    r"plan usage limit|"
    r"weekly .*limit|"
    r"5-hour .*limit|"
    r"quota exceeded|"
    r"quota_exceeded|"
    r"exceeded your current quota|"
    r"exhausted your .*quota|"
    r"out of quota|"
    r"daily .*limit|"
    r"insufficient_quota|"
    r"spending limit|"
    r"credit balance.*(?:exhausted|too low|zero)|"
    r"out of credits|"
    r"limit will reset|"
    r"resets? (?:at|on|in) \d"
    r")",
    re.IGNORECASE,
)

# Transient / soft rate-limit patterns (backoff first; escalate if persistent)
_SOFT_RATELIMIT_RE = re.compile(
    r"(?:"
    r"\b429\b.*(?:too many requests|rate.?limit)|"
    r"too many requests|"
    r"rate.?limit(?:ed| exceeded| reached)?|"
    r"resource_exhausted|"
    r"model capacity|"
    r"try again (?:later|in \d+)"
    r")",
    re.IGNORECASE,
)


def _priority_sort_key(p: Dict[str, Any]) -> Tuple:
    """Sweet-spot production projects first: rich multi-sheet 4..32 IC boards before extreme 50+ IC monsters."""
    ics = int(p.get("active_ic_count") or 0)
    sh = int(p.get("sheet_count") or 1)
    rich = float(p.get("richness_score") or 0.0)
    # Tier 0: sweet-spot multi-sheet (4..32 ICs, >=2 sheets)
    # Tier 1: sweet-spot single-sheet (4..32 ICs) or large multi-sheet (33..48 ICs)
    # Tier 2: smaller (1..3 ICs) or huge (>48 ICs)
    if 4 <= ics <= 32 and sh >= 2:
        tier = 0
    elif (4 <= ics <= 32) or (33 <= ics <= 48 and sh >= 2):
        tier = 1
    else:
        tier = 2
    return (tier, -rich, -sh, -ics, str(p.get("project_id", "")))


def build_scale_queue(force: bool = False, permissive_only: bool = True) -> List[Dict[str, Any]]:
    """Build deterministic 3-CAD Round-Robin, Repo-Diversity-First priority queue (permissive-only by default)."""
    if SCALE_QUEUE_PATH.is_file() and not force:
        data = json.loads(SCALE_QUEUE_PATH.read_text(encoding="utf-8"))
        if (not permissive_only) or data.get("permissive_only") is True:
            return data["projects"]

    mp = P.V4_CORPUS_DIR / "prescreen_manifest.jsonl"
    if not mp.is_file():
        raise FileNotFoundError(f"Missing {mp}; run inventory_and_prescreen.py first.")
    all_projs = [json.loads(ln) for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if permissive_only:
        all_projs = [p for p in all_projs if p.get("is_permissive") is True]

    # Group by CAD -> by repo -> rank within repo -> interleave repo rounds (1 board/repo first!)
    cad_ordered: Dict[str, List[Dict[str, Any]]] = {}
    for cad in ("kicad", "ad26", "jlc"):
        c_list = [p for p in all_projs if p.get("cad_source") == cad]
        by_repo: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for p in c_list:
            by_repo[str(p.get("repo") or p.get("project_id"))].append(p)
        for rlist in by_repo.values():
            rlist.sort(key=_priority_sort_key)

        # Round 0 takes best project from each unique repo, Round 1 takes 2nd best, etc.
        max_depth = max((len(v) for v in by_repo.values()), default=0)
        ordered: List[Dict[str, Any]] = []
        for depth in range(max_depth):
            layer = [v[depth] for v in by_repo.values() if depth < len(v)]
            layer.sort(key=_priority_sort_key)
            ordered.extend(layer)
        cad_ordered[cad] = ordered

    # Strict 3-CAD round-robin interleave: kicad -> ad26 -> jlc -> kicad -> ad26 -> jlc ...
    interleaved: List[Dict[str, Any]] = []
    idx_map = {"kicad": 0, "ad26": 0, "jlc": 0}
    cad_cycle = ("kicad", "ad26", "jlc")
    while any(idx_map[c] < len(cad_ordered[c]) for c in cad_cycle):
        for c in cad_cycle:
            i = idx_map[c]
            if i < len(cad_ordered[c]):
                interleaved.append(cad_ordered[c][i])
                idx_map[c] = i + 1

    payload = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "permissive_only": bool(permissive_only),
        "total": len(interleaved),
        "cad_counts": {c: len(cad_ordered[c]) for c in cad_cycle},
        "first_90_cad_counts": dict(Counter(p["cad_source"] for p in interleaved[:90])),
        "first_300_cad_counts": dict(Counter(p["cad_source"] for p in interleaved[:300])),
        "projects": interleaved,
    }
    tmp = SCALE_QUEUE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, SCALE_QUEUE_PATH)
    print(
        f"[SCALE QUEUE BUILT] total={len(interleaved)} cad_counts={payload['cad_counts']} "
        f"first_300={payload['first_300_cad_counts']} -> {SCALE_QUEUE_PATH}",
        flush=True,
    )
    return interleaved


def _load_projects(source: str = "pilot") -> List[Dict[str, Any]]:
    if source == "scale":
        return build_scale_queue(force=False)
    if source == "all":
        mp = P.V4_CORPUS_DIR / "prescreen_manifest.jsonl"
        return [json.loads(ln) for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    mp = P.V4_CORPUS_DIR / "pilot_24_manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"Missing {mp}; run inventory_and_prescreen.py first.")
    return json.loads(mp.read_text(encoding="utf-8"))["projects"]


def _annotation_state(pid: str) -> Tuple[str, str]:
    """Return (state, detail) where state in {'PASS_V41', 'V40_NEEDS_UPGRADE', 'INVALID', 'PACKED', 'UNPACKED'}."""
    ws = P.V4_WORKSPACES_DIR / pid
    gt_p = ws / "ground_truth.json"
    ann_p = P.V4_ANNOTATIONS_DIR / f"{pid}.json"
    packed = gt_p.is_file() and (ws / "TASK.md").is_file()
    if not packed:
        return "UNPACKED", "workspace not packed"
    if not ann_p.is_file():
        return "PACKED", "no annotation yet"
    try:
        raw = json.loads(ann_p.read_text(encoding="utf-8"))
    except Exception as e:
        return "INVALID", f"bad json: {e}"
    sv = str(raw.get("schema_version", ""))
    ok, errs, warns = S4.validate_files(ann_p, gt_p)
    if ok:
        pcb_g = raw["pcb_board_audit"]["pcb_grade"]
        sch_gs = [s["sch_grade"] for s in raw["schematic_sheets"]]
        n_sub = len(raw["anchor_subcircuits"])
        return "PASS_V41", f"pcb={pcb_g:.2f} sch={sch_gs} subs={n_sub} warns={len(warns)}"
    if sv == "eda_project_v4.0":
        return "V40_NEEDS_UPGRADE", f"v4.0 -> needs v4.1 RAG fields ({len(errs)} missing checks)"
    return "INVALID", f"errs={len(errs)} first={errs[0][:90]}"


def check_status(projects: List[Dict[str, Any]], max_print: int = 40) -> Dict[str, int]:
    counts = {"PASS_V41": 0, "V40_NEEDS_UPGRADE": 0, "INVALID": 0, "PACKED": 0, "UNPACKED": 0}
    cad_pass: Counter[str] = Counter()
    shown = 0
    for idx, p in enumerate(projects):
        pid = p["project_id"]
        st, detail = _annotation_state(pid)
        counts[st] = counts.get(st, 0) + 1
        if st == "PASS_V41":
            cad_pass[str(p.get("cad_source", "?"))] += 1
        if len(projects) <= max_print or st in ("INVALID", "V40_NEEDS_UPGRADE") or (st == "PASS_V41" and shown < max_print):
            if st == "PACKED":
                detail = f"cad={p['cad_source']} sh={p['sheet_count']} c={p['comp_count']} ic={p['active_ic_count']}"
            print(f"  [{idx:04d}] {st:17s} {pid:54s} | {detail}")
            shown += 1
    print(
        f"\n[V4 SUMMARY] pass_v41={counts['PASS_V41']} ({dict(cad_pass)}) v40_upgrade={counts['V40_NEEDS_UPGRADE']} "
        f"invalid={counts['INVALID']} packed={counts['PACKED']} unpacked={counts['UNPACKED']} total={len(projects)}",
        flush=True,
    )
    return counts


def _scan_live_harness_cmdlines() -> Optional[List[Tuple[str, str]]]:
    """Query live (proc_name_lower, cmdline) for agy.exe / codex.exe / pwsh.exe via CIM once per poll cycle (~150ms)."""
    try:
        cp = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Process -Filter \"Name='agy.exe' OR Name='pwsh.exe' OR Name='codex.exe'\" "
                "| ForEach-Object { \"$($_.Name)`t$($_.CommandLine)\" }",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        if cp.returncode != 0:
            return None
        out: List[Tuple[str, str]] = []
        for ln in cp.stdout.splitlines():
            if "\t" in ln:
                nm, cmd = ln.split("\t", 1)
                if cmd.strip():
                    out.append((nm.strip().lower(), cmd))
        return out
    except Exception:
        return None


def _is_worker_os_alive(
    pid: str,
    runner_name: str,
    procs: Optional[List[Tuple[str, str]]],
    harness: str = "codex",
) -> Optional[bool]:
    """Return True if OS process table shows THIS harness's worker is alive (strictly isolates agy vs codex!)."""
    if procs is None:
        return None
    target_exe = f"{harness.lower()}.exe"
    for pname, c in procs:
        if runner_name and runner_name in c:
            return True
        if pname == target_exe and pid and (f"{pid}.json" in c or f"{pid}." in c or f"\\{pid}" in c or f"/{pid}" in c):
            return True
    return False


def _claim_lock_path(pid: str) -> Path:
    return P.V4_VAL_LOGS_DIR / f"{pid}.claim.lock"


def _try_acquire_claim(pid: str, engine: str, stale_sec: float = 2100.0) -> bool:
    """Atomically claim `pid` across concurrent Codex + AGY + Gemini-Web supervisors (0% collision!)."""
    P.V4_VAL_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    lp = _claim_lock_path(pid)
    # Also respect any currently write-locked stream log from another supervisor
    if _find_active_locked_log(pid) is not None:
        return False
    # Clean genuinely stale claim (>35 min old with no active log)
    if lp.is_file():
        try:
            age = time.time() - lp.stat().st_mtime
            if age > stale_sec:
                lp.unlink(missing_ok=True)
        except Exception:
            pass
    try:
        fd = os.open(str(lp), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(fd, json.dumps({"engine": engine, "pid": os.getpid(), "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}).encode("utf-8"))
        finally:
            os.close(fd)
        return True
    except FileExistsError:
        return False
    except OSError:
        return False


def _release_claim(pid: str) -> None:
    try:
        _claim_lock_path(pid).unlink(missing_ok=True)
    except Exception:
        pass


def _build_prompt(
    pid: str,
    is_upgrade_v40: bool,
    use_continue: bool,
    annotator_tag: str = "codex_v41",
    compact_turns: bool = False,
) -> str:
    ann = P.V4_ANNOTATIONS_DIR / f"{pid}.json"
    tag_note = f'Include `"annotator_engine": "{annotator_tag}"` at top-level of the JSON.'
    efficiency_note = ""
    if compact_turns:
        efficiency_note = (
            "\n\nEFFICIENCY PROTOCOL (Keep Full Visual + Schema Quality, Eliminate Wasted Shell Turns):\n"
            "1. Do NOT open or inspect `schema_v4.py` or `validate_me.py` source code — all required keys and enum values are already specified in `TASK.md`.\n"
            "2. Turn 1: Run ONE shell command to list `images/` and read both `TASK.md` and `ground_truth.json` together.\n"
            "3. Turn 2: Inspect all rendered schematic and PCB images under `images/` (skip `crop_ic.py` unless a dense IC is genuinely unreadable).\n"
            "4. Turn 3: Write the complete `eda_project_v4.1` JSON to the target path AND run `E:\\oxme\\.venv\\Scripts\\python.exe validate_me.py` in the SAME command so you finish cleanly in ~3-5 total turns.\n"
        )
    if is_upgrade_v40 and use_continue:
        return (
            f"We upgraded the project annotation schema from `eda_project_v4.0` to `{S4.SCHEMA_VERSION}` so this same "
            f"annotation directly powers our distilled Dual-RAG packs (`schemes[]` + `submodules[]`), PGIX v3, and "
            f"deterministic blueprint modules.\n\n"
            f"Please re-read the updated `TASK.md` in the current directory and upgrade the existing JSON at `{ann}` "
            f"in-place to `{S4.SCHEMA_VERSION}`. {tag_note}\n"
            f"Run `E:\\oxme\\.venv\\Scripts\\python.exe validate_me.py` until it prints `VALIDATION_PASSED` with 0 errors.\n"
            f"{efficiency_note}"
        )
    if is_upgrade_v40:
        return (
            f"Read `TASK.md`, `ground_truth.json`, the existing v4.0 draft at `{ann}`, and verify against the rendered "
            f"images under `images/`.\n"
            f"Upgrade `{ann}` to complete `{S4.SCHEMA_VERSION}` ({tag_note}) and run "
            f"`E:\\oxme\\.venv\\Scripts\\python.exe validate_me.py` until it prints `VALIDATION_PASSED` with 0 errors.\n"
            f"{efficiency_note}"
        )
    return (
        f"Read `TASK.md` and `ground_truth.json` in the current directory, inspect EVERY rendered schematic and PCB "
        f"image under `images/` (optionally run `E:\\oxme\\.venv\\Scripts\\python.exe crop_ic.py <REF>` for dense ICs), "
        f"write the complete `{S4.SCHEMA_VERSION}` annotation JSON to `{ann}` ({tag_note}), and run "
        f"`E:\\oxme\\.venv\\Scripts\\python.exe validate_me.py` until it prints `VALIDATION_PASSED` with 0 errors.\n"
        f"{efficiency_note}"
    )


def _is_log_locked(log_path: Path) -> bool:
    """Exact OS-level alive check on Windows: `Tee-Object` holds exclusive write lock while stream session runs."""
    if not log_path.is_file():
        return False
    try:
        with log_path.open("ab"):
            return False
    except PermissionError:
        return True
    except OSError:
        return True


def _find_active_locked_log(pid: str) -> Optional[Path]:
    """Detect if a Codex stream window for `pid` is already actively running (prevents duplicate launch on restart)."""
    if not P.V4_VAL_LOGS_DIR.is_dir():
        return None
    for cand in sorted(P.V4_VAL_LOGS_DIR.glob(f"{pid}*.log"), key=lambda p: p.stat().st_mtime, reverse=True):
        if cand.name.endswith(".prev.log"):
            continue
        if _is_log_locked(cand):
            return cand
    return None


def dispatch_project(
    pid: str,
    harness: str = "codex",
    mode: str = "stream",
    auto_close: bool = True,
    use_continue: bool = False,
    model: str = "",
    effort: str = "",
    attempt: int = 1,
    annotator_tag: str = "",
    log_tag: str = "",
    compact_turns: bool = False,
) -> Tuple[int, Path, str]:
    ltag = log_tag or harness
    ws = P.V4_WORKSPACES_DIR / pid
    if not (ws / "TASK.md").is_file():
        raise FileNotFoundError(f"Workspace not packed yet: {ws}; run pack_project_workspace.py first.")
    st, _ = _annotation_state(pid)
    if st == "PASS_V41":
        print(f"[SKIP] Already validated {S4.SCHEMA_VERSION}: {pid}", flush=True)
        return 0, P.V4_VAL_LOGS_DIR / f"{pid}.{ltag}.log", ""

    tag_name = annotator_tag or (f"{harness}_{re.sub(r'[^a-zA-Z0-9]+', '_', model).strip('_')}" if model else f"{harness}_v41")
    is_upgrade = (st == "V40_NEEDS_UPGRADE")
    prompt_txt = _build_prompt(
        pid,
        is_upgrade_v40=is_upgrade,
        use_continue=(use_continue and is_upgrade),
        annotator_tag=tag_name,
        compact_turns=compact_turns,
    )
    prompt_file = ws / f"_{ltag}_prompt.txt"
    prompt_file.write_text(prompt_txt, encoding="utf-8")

    P.V4_VAL_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    # Unique per-attempt + per-harness log filename guarantees zero Windows PermissionError collisions!
    ts_tag = time.strftime("%H%M%S")
    base_log = P.V4_VAL_LOGS_DIR / f"{pid}.{ltag}.log"
    log_file = base_log if (attempt <= 1 and not base_log.is_file()) else (P.V4_VAL_LOGS_DIR / f"{pid}.{ltag}.try{attempt}_{ts_tag}.log")

    cmd = [
        "pwsh",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        RUN_HARNESS_PS1,
        "-Harness",
        harness,
        "-Mode",
        mode,
        "-WorkDir",
        str(ws),
        "-PromptFile",
        str(prompt_file),
    ]
    if mode == "stream":
        cmd.extend(["-LogFile", str(log_file)])
    if auto_close:
        cmd.append("-AutoClose")
    if use_continue and is_upgrade:
        cmd.append("-Continue")
    if model:
        cmd.extend(["-Model", model])
    if effort:
        cmd.extend(["-Effort", effort])

    tag = "CONTINUE-UPGRADE" if (use_continue and is_upgrade) else ("FRESH-UPGRADE" if is_upgrade else "FRESH-ANNOT")
    print(f"[DISPATCH {harness.upper()} {tag}] {pid} | mode={mode} model={model or 'default'} log={log_file.name}", flush=True)
    cp = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    out_txt = (cp.stdout or "").strip()
    if out_txt:
        print(out_txt, flush=True)
    err_txt = (cp.stderr or "").strip()
    if err_txt:
        print(f"[HARNESS-STDERR] {err_txt[:300]}", flush=True)
    runner_name = ""
    m_run = re.search(r"Runner:\s*([^\s]+\.ps1)", out_txt, re.IGNORECASE)
    if m_run:
        runner_name = Path(m_run.group(1)).name
    return int(cp.returncode), log_file, runner_name


def _inspect_log_health(
    log_path: Path,
    elapsed_sec: float,
    idle_sec: float,
    harness: str = "codex",
    os_alive: Optional[bool] = None,
) -> Tuple[str, str]:
    """Inspect stream log lock + OS process liveness + tail.

    Note: `agy -p` buffers stdout until final completion, so `Tee-Object` does not create
    `log_path` until `agy` finishes. OS-level `os_alive` prevents false `log_not_created` kills!
    """
    log_exists = log_path.is_file()
    locked = _is_log_locked(log_path) if log_exists else False

    tail = ""
    txt_len = 0
    if log_exists:
        try:
            txt = log_path.read_text(encoding="utf-8", errors="replace")
            txt_len = len(txt)
            tail = txt[-3000:] if txt_len > 3000 else txt
        except Exception:
            if locked or os_alive is True:
                return ("RUNNING", "")
            return ("TERMINATED", "log_unreadable")

    # Check hard quota / rate limit whenever exited OR idle with error tail
    exited = (not locked) and (os_alive is False or (os_alive is None and elapsed_sec >= 20.0))
    if tail and ((exited and elapsed_sec >= 12.0) or idle_sec >= 25.0):
        m_hard = _HARD_QUOTA_RE.search(tail)
        if m_hard:
            return "HARD_QUOTA", f"quota_msg:{m_hard.group(0)[:60]}"
    if tail and ((exited and elapsed_sec >= 12.0) or idle_sec >= 40.0):
        m_soft = _SOFT_RATELIMIT_RE.search(tail)
        if m_soft:
            return "SOFT_RATELIMIT", f"ratelimit_msg:{m_soft.group(0)[:60]}"

    # Verified OS-level live process!
    if os_alive is True or locked:
        if harness == "agy":
            # agy -p buffers stdout until completion; bounded by outer timeout_sec
            return "RUNNING", ""
        if idle_sec >= 900.0:
            return "TERMINATED", f"locked_stalled_{int(idle_sec)}s"
        return "RUNNING", ""

    # Process is NOT alive in OS process table and NOT holding log lock
    if not log_exists:
        if os_alive is False and elapsed_sec >= 20.0:
            return "TERMINATED", "process_exited_no_log"
        return ("TERMINATED", "log_not_created") if elapsed_sec > 150.0 else ("RUNNING", "")

    if elapsed_sec >= 25.0 and txt_len > 0:
        return "TERMINATED", f"process_exited_no_pass(sz={txt_len})"
    if idle_sec >= 90.0 or (os_alive is False and elapsed_sec >= 25.0):
        return "TERMINATED", f"exited_empty_idle_{int(idle_sec)}s"
    return "RUNNING", ""


def _write_scale_state(state: Dict[str, Any], harness: str = "codex") -> None:
    sp = P.V4_CORPUS_DIR / f"scale_run_state_{harness}.json"
    tmp = sp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, sp)


def _run_periodic_export(reason: str) -> Optional[Dict[str, Any]]:
    try:
        import export_v4_rag_packs as EXP

        print(f"[AUTO-EXPORT RAG ({reason})] exporting all validated v4.1 annotations...", flush=True)
        summary = EXP.export_all()
        return summary
    except Exception as e:
        print(f"[WARN AUTO-EXPORT] failed ({reason}): {e}", flush=True)
        return None


def _ensure_packed_ready(proj: Dict[str, Any]) -> Tuple[bool, str]:
    """Just-In-Time pack workspace if needed and verify at least 1 schematic image rendered."""
    pid = proj["project_id"]
    ws = P.V4_WORKSPACES_DIR / pid
    gt_p = ws / "ground_truth.json"
    if not (gt_p.is_file() and (ws / "TASK.md").is_file()):
        try:
            import pack_project_workspace as PW

            PW.pack_project(proj, force=False)
        except Exception as e:
            return False, f"pack_exception:{e}"
    if not gt_p.is_file():
        return False, "missing_ground_truth_after_pack"
    try:
        gt = json.loads(gt_p.read_text(encoding="utf-8"))
        rendered_sch = [s for s in gt.get("sheets", []) if s.get("image_rel")]
        if not rendered_sch:
            return False, "zero_rendered_schematic_sheets"
        if not gt.get("active_ics"):
            return False, "zero_active_ics"
    except Exception as e:
        return False, f"bad_ground_truth:{e}"
    return True, "ok"


def run_batch_supervisor(
    target_projs: List[Dict[str, Any]],
    harness: str = "codex",
    concurrency: int = 5,
    poll_sec: float = 15.0,
    timeout_sec: float = 1500.0,
    max_retries: int = 1,
    try_continue_v40: bool = True,
    stagger_sec: float = 3.5,
    export_every: int = 20,
    model: str = "",
    effort: str = "",
    state_tag: str = "",
    stop_after_passes: int = 0,
    compact_turns: bool = False,
) -> int:
    """Autonomous JIT-packing, atomic-claim, quota-aware worker-pool supervisor (`codex` or `agy`)."""
    stag = state_tag or harness
    proj_map: Dict[str, Dict[str, Any]] = {p["project_id"]: p for p in target_projs}
    annotator_tag = f"{harness}_{re.sub(r'[^a-zA-Z0-9]+', '_', model).strip('_')}" if model else f"{harness}_v41"
    queue: List[str] = []
    pre_done_pids: List[str] = []
    session_done_pids: List[str] = []
    failed_pids: Dict[str, str] = {}
    pack_skipped: Dict[str, str] = {}

    for p in target_projs:
        pid = p["project_id"]
        st, _ = _annotation_state(pid)
        if st == "PASS_V41":
            pre_done_pids.append(pid)
        else:
            queue.append(pid)

    total_targets = len(target_projs)
    if not queue:
        print(f"[BATCH COMPLETE] All {len(pre_done_pids)}/{total_targets} projects already PASS {S4.SCHEMA_VERSION}!", flush=True)
        return 0

    active: Dict[str, Dict[str, Any]] = {}
    attempts: Dict[str, int] = {}
    soft_rl_timestamps: List[float] = []
    quota_exhausted = False
    stop_reason = "COMPLETED"
    quota_evidence = ""
    t_batch = time.time()
    last_export_count = 0
    backoff_until = 0.0

    # Adopt any already-running stream sessions belonging to THIS harness only (zero cross-harness stealing!)
    init_cmdlines = _scan_live_harness_cmdlines()
    remaining_queue: List[str] = []
    for pid in queue:
        locked_log = _find_active_locked_log(pid)
        if locked_log is not None and f".{stag}." in locked_log.name:
            st_l = locked_log.stat()
            attempts[pid] = 1
            active[pid] = {
                "started": st_l.st_ctime,
                "log_path": locked_log,
                "runner_name": "",
                "last_size": st_l.st_size,
                "last_activity": st_l.st_mtime,
                "used_continue": False,
                "launch_rc": 0,
            }
            print(f"[ADOPTED {harness.upper()} ACTIVE] {pid} | log={locked_log.name} ({st_l.st_size//1024}KB)", flush=True)
        elif harness == "agy" and _is_worker_os_alive(pid, "", init_cmdlines, harness="agy") is True:
            attempts[pid] = 1
            log_p = P.V4_VAL_LOGS_DIR / f"{pid}.agy.log"
            t_ad = time.time()
            active[pid] = {
                "started": t_ad,
                "log_path": log_p,
                "runner_name": "",
                "last_size": log_p.stat().st_size if log_p.is_file() else 0,
                "last_activity": t_ad,
                "used_continue": False,
                "launch_rc": 0,
            }
            print(f"[ADOPTED AGY OS-ALIVE] {pid} | log={log_p.name}", flush=True)
        else:
            remaining_queue.append(pid)
    queue = remaining_queue

    print(
        f"[{harness.upper()} SUPERVISOR START] model={model or 'default'} tag={annotator_tag} todo={len(queue)} "
        f"pre_done={len(pre_done_pids)} total={total_targets} concurrency={concurrency} timeout={int(timeout_sec)}s export_every={export_every}",
        flush=True,
    )

    def _save_state() -> None:
        cad_done = Counter(proj_map[p]["cad_source"] for p in (pre_done_pids + session_done_pids) if p in proj_map)
        _write_scale_state({
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "harness": harness,
            "model": model or "default",
            "annotator_tag": annotator_tag,
            "status": "STOPPED" if quota_exhausted else ("RUNNING" if (queue or active) else "DONE"),
            "stop_reason": stop_reason,
            "quota_evidence": quota_evidence,
            "total_targets": total_targets,
            "pre_done": len(pre_done_pids),
            "session_passed": len(session_done_pids),
            "total_passed": len(pre_done_pids) + len(session_done_pids),
            "cad_passed": dict(cad_done),
            "active_count": len(active),
            "queued_remaining": len(queue),
            "failed_count": len(failed_pids),
            "pack_skipped_count": len(pack_skipped),
            "elapsed_min": round((time.time() - t_batch) / 60.0, 2),
            "avg_min_per_project": (
                round(((time.time() - t_batch) / 60.0) / len(session_done_pids), 2)
                if session_done_pids
                else None
            ),
            "last_passed": session_done_pids[-5:],
            "recent_failed": dict(list(failed_pids.items())[-10:]),
        }, harness=stag)

    _save_state()

    while (queue and not quota_exhausted) or active:
        now = time.time()

        # Respect optional per-run headroom cap cleanly (stop dispatching new boards, drain active ones!)
        if stop_after_passes > 0 and not quota_exhausted and (len(session_done_pids) + len(active)) >= stop_after_passes:
            quota_exhausted = True
            stop_reason = f"REACHED_PASS_CAP_{stop_after_passes}"
            print(f"\n[{stag.upper()} HEADROOM CAP REACHED] passed={len(session_done_pids)} active={len(active)} cap={stop_after_passes} -> draining active workers cleanly!", flush=True)

        # 1. Fill free slots up to `concurrency` (atomic cross-engine claim prevents ANY collision!)
        while queue and not quota_exhausted and len(active) < concurrency and now >= backoff_until:
            if stop_after_passes > 0 and (len(session_done_pids) + len(active)) >= stop_after_passes:
                quota_exhausted = True
                stop_reason = f"REACHED_PASS_CAP_{stop_after_passes}"
                break
            pid = queue.pop(0)
            st, _ = _annotation_state(pid)
            if st == "PASS_V41":
                pre_done_pids.append(pid)
                continue
            if not _try_acquire_claim(pid, annotator_tag):
                continue

            ok_pack, pack_msg = _ensure_packed_ready(proj_map[pid])
            if not ok_pack:
                _release_claim(pid)
                pack_skipped[pid] = pack_msg
                print(f"[SKIP-PACK] {pid} -> {pack_msg}", flush=True)
                continue

            st, _ = _annotation_state(pid)
            if st == "PASS_V41":
                _release_claim(pid)
                pre_done_pids.append(pid)
                continue

            attempts[pid] = attempts.get(pid, 0) + 1
            use_cont = bool(try_continue_v40 and harness == "codex" and attempts[pid] == 1 and st == "V40_NEEDS_UPGRADE")
            try:
                rc, log_p, runner_name = dispatch_project(
                    pid,
                    harness=harness,
                    mode="stream",
                    auto_close=True,
                    use_continue=use_cont,
                    model=model,
                    effort=effort,
                    attempt=attempts[pid],
                    annotator_tag=annotator_tag,
                    log_tag=stag,
                    compact_turns=compact_turns,
                )
            except Exception as e:
                _release_claim(pid)
                failed_pids[pid] = f"dispatch_exception:{e}"
                print(f"[DISPATCH-ERR] {pid} -> {e}", flush=True)
                continue
            t_now = time.time()
            active[pid] = {
                "started": t_now,
                "log_path": log_p,
                "runner_name": runner_name,
                "last_size": log_p.stat().st_size if log_p.is_file() else 0,
                "last_activity": t_now,
                "used_continue": use_cont,
                "launch_rc": rc,
            }
            if queue and len(active) < concurrency and stagger_sec > 0:
                time.sleep(stagger_sec)
            now = time.time()

        if not active:
            if backoff_until > time.time() and not quota_exhausted:
                time.sleep(min(poll_sec, max(1.0, backoff_until - time.time())))
                continue
            break

        time.sleep(poll_sec)
        now = time.time()
        finished_now: List[str] = []
        live_cmdlines = _scan_live_harness_cmdlines()

        for pid, info in list(active.items()):
            st, detail = _annotation_state(pid)
            if st == "PASS_V41":
                # Ensure annotator_engine is tagged cleanly if the agent omitted it
                try:
                    ann_p = P.V4_ANNOTATIONS_DIR / f"{pid}.json"
                    raw_j = json.loads(ann_p.read_text(encoding="utf-8"))
                    if not raw_j.get("annotator_engine"):
                        raw_j["annotator_engine"] = annotator_tag
                        tmp_j = ann_p.with_suffix(".json.tmp")
                        tmp_j.write_text(json.dumps(raw_j, indent=2, ensure_ascii=False), encoding="utf-8")
                        os.replace(tmp_j, ann_p)
                except Exception:
                    pass
                _release_claim(pid)
                elapsed = now - info["started"]
                session_done_pids.append(pid)
                finished_now.append(pid)
                tot_done = len(pre_done_pids) + len(session_done_pids)
                print(
                    f"[{harness.upper()} PASS #{tot_done} (+{len(session_done_pids)} this run)] {pid} ({elapsed:.0f}s) | {detail}",
                    flush=True,
                )
                continue

            log_p: Path = info["log_path"]
            cur_sz = log_p.stat().st_size if log_p.is_file() else 0
            if cur_sz != info["last_size"]:
                info["last_size"] = cur_sz
                info["last_activity"] = now

            elapsed = now - info["started"]
            idle = now - info["last_activity"]
            os_alive = _is_worker_os_alive(pid, str(info.get("runner_name", "")), live_cmdlines, harness=harness)
            info["os_alive"] = os_alive
            health, reason = _inspect_log_health(log_p, elapsed, idle, harness=harness, os_alive=os_alive)
            timed_out = elapsed >= timeout_sec

            if health == "HARD_QUOTA":
                quota_exhausted = True
                stop_reason = f"{harness.upper()}_USAGE_LIMIT_REACHED"
                quota_evidence = f"{pid}: {reason}"
                _release_claim(pid)
                finished_now.append(pid)
                queue.insert(0, pid)
                print(f"\n[{harness.upper()} QUOTA LIMIT DETECTED] {quota_evidence} -> pausing new dispatches & draining active workers!", flush=True)
                continue

            if health == "SOFT_RATELIMIT":
                soft_rl_timestamps = [t for t in soft_rl_timestamps if now - t < 900.0]
                soft_rl_timestamps.append(now)
                _release_claim(pid)
                finished_now.append(pid)
                queue.insert(0, pid)
                if len(soft_rl_timestamps) >= 3:
                    quota_exhausted = True
                    stop_reason = f"{harness.upper()}_PERSISTENT_RATE_LIMIT"
                    quota_evidence = f"{len(soft_rl_timestamps)} hits in 15m; latest={pid}: {reason}"
                    print(f"\n[{harness.upper()} PERSISTENT RATE LIMIT] {quota_evidence} -> graceful stop!", flush=True)
                else:
                    backoff_until = now + 75.0
                    print(f"[{harness.upper()} RATE-LIMIT BACKOFF 75s] {pid} ({reason}) -> requeued (hit {len(soft_rl_timestamps)}/3)", flush=True)
                continue

            if health == "TERMINATED" or timed_out:
                why = f"timeout_{int(elapsed)}s" if timed_out else reason
                _release_claim(pid)
                finished_now.append(pid)
                if not quota_exhausted and attempts.get(pid, 1) <= max_retries:
                    print(
                        f"[{harness.upper()} RETRY {attempts[pid]}/{max_retries}] {pid} stopped ({why}, state={st}: {detail[:60]}) -> requeuing fresh",
                        flush=True,
                    )
                    queue.insert(0, pid)
                else:
                    failed_pids[pid] = f"{why} | {st}: {detail}"
                    print(f"[{harness.upper()} FAILED] {pid} ({failed_pids[pid]})", flush=True)

        for pid in finished_now:
            active.pop(pid, None)

        if export_every > 0 and (len(session_done_pids) - last_export_count) >= export_every:
            last_export_count = len(session_done_pids)
            _run_periodic_export(f"{harness}_checkpoint_{len(pre_done_pids) + len(session_done_pids)}")

        _save_state()

        if active:
            act_summary = ", ".join(
                f"{p[:20]}({int(now - info['started'])}s,{'LIVE' if info.get('os_alive') else str(info['last_size']//1024)+'KB'})"
                for p, info in active.items()
            )
            tot_done = len(pre_done_pids) + len(session_done_pids)
            q_tag = " [DRAINING-QUOTA]" if quota_exhausted else ""
            print(
                f"[{harness.upper()} HB {(now-t_batch)/60:.1f}m]{q_tag} total_pass={tot_done} (+{len(session_done_pids)}) "
                f"active={len(active)} queued={len(queue)} fail={len(failed_pids)} | {act_summary}",
                flush=True,
            )

    if session_done_pids:
        _run_periodic_export(f"{harness}_final_{stop_reason.lower()}")
    _save_state()

    tot_done = len(pre_done_pids) + len(session_done_pids)
    print(
        f"\n[{harness.upper()} SUPERVISOR FINISHED] stop_reason={stop_reason} elapsed={(time.time()-t_batch)/60:.1f}m | "
        f"session_passed={len(session_done_pids)} total_passed={tot_done}/{total_targets} "
        f"failed={len(failed_pids)} pack_skipped={len(pack_skipped)}",
        flush=True,
    )
    if quota_evidence:
        print(f"  QUOTA_EVIDENCE: {quota_evidence}", flush=True)
    for pid, why in list(failed_pids.items())[:15]:
        print(f"  FAIL: {pid} -> {why}", flush=True)
    return 0 if (quota_exhausted or not failed_pids) else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="Dispatch & autonomously monitor 1-project-1-session Codex annotations.")
    ap.add_argument("--status", action="store_true", help="Show v4.1 validation status")
    ap.add_argument("--build-scale-queue", action="store_true", help="Build/rebuild 3-CAD interleaved priority queue")
    ap.add_argument("--scale-queue", action="store_true", help="Target 3-CAD interleaved priority queue (all 2,375 projects)")
    ap.add_argument("--all-corpus", action="store_true", help="Target raw prescreen_manifest.jsonl")
    ap.add_argument("--project-id", type=str, default="", help="Dispatch a single project_id")
    ap.add_argument("--pilot-indices", type=str, default="", help="Comma-separated indices or ranges (e.g. 0-23)")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on number of projects from selected source")
    ap.add_argument("--max-new", type=int, default=0, help="Optional cap on number of pending (non-PASS_V41) projects to dispatch")
    ap.add_argument("--run-batch", action="store_true", help="Run autonomous worker-pool supervisor in stream+AutoClose mode")
    ap.add_argument("--concurrency", type=int, default=5, help="Max concurrent Codex stream sessions")
    ap.add_argument("--poll-sec", type=float, default=15.0)
    ap.add_argument("--timeout-sec", type=float, default=1500.0)
    ap.add_argument("--max-retries", type=int, default=1)
    ap.add_argument("--export-every", type=int, default=20, help="Auto-export v4.1 RAG packs every N new passes")
    ap.add_argument("--no-continue", action="store_true", help="Do not attempt -Continue on v4.0 sessions")
    ap.add_argument("--harness", type=str, default="codex", choices=("codex", "agy"), help="Harness CLI to run via run-harness.ps1")
    ap.add_argument("--large-first", action="store_true", help="Prioritize large/multi-sheet boards (>=11 ICs or >=6 sheets) first")
    ap.add_argument("--large-only", action="store_true", help="STRICTLY restrict to large/multi-sheet boards (>=11 ICs or >=6 sheets) and stop once done")
    ap.add_argument("--medium-only", action="store_true", help="STRICTLY restrict to medium boards (4-10 ICs, <=450 comps, non-large) and stop once done (NEVER touch small_other)")
    ap.add_argument("--med-small-only", action="store_true", help="STRICTLY restrict to medium (4-10 ICs) then small (1-3 ICs) non-large boards")
    ap.add_argument("--compact-turns", action="store_true", help="Append token-efficiency protocol to prompt (~3-5 shell turns instead of ~20 while keeping full visual+schema quality)")
    ap.add_argument("--state-tag", type=str, default="", help="Optional isolated tag for scale_run_state_<tag>.json and <pid>.<tag>.log")
    ap.add_argument("--stop-after-passes", type=int, default=0, help="Optional headroom cap: stop dispatching once passed+active reaches N")
    ap.add_argument("--mode", type=str, default="stream", choices=("stream", "interactive"))
    ap.add_argument("--no-autoclose", action="store_true")
    ap.add_argument("--model", type=str, default="")
    ap.add_argument("--effort", type=str, default="")
    ap.add_argument("--stagger-sec", type=float, default=3.5)
    args = ap.parse_args()

    if args.build_scale_queue:
        build_scale_queue(force=True)
        if not (args.status or args.run_batch):
            return 0

    source = "scale" if args.scale_queue else ("all" if args.all_corpus else "pilot")
    projects = _load_projects(source=source)

    if args.status:
        check_status(projects)
        return 0

    targets: List[Dict[str, Any]] = []
    if args.project_id:
        targets = [p for p in projects if p["project_id"] == args.project_id]
        if not targets:
            raise SystemExit(f"project_id not found: {args.project_id}")
    elif args.pilot_indices:
        for tok in args.pilot_indices.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "-" in tok:
                a, b = tok.split("-", 1)
                for k in range(int(a), int(b) + 1):
                    targets.append(projects[k])
            else:
                targets.append(projects[int(tok)])
    elif args.run_batch:
        targets = projects
    else:
        ap.print_help()
        return 1

    if args.large_only:
        targets = [p for p in targets if int(p.get("active_ic_count") or 0) >= 11 or int(p.get("sheet_count") or 1) >= 6]
    elif args.medium_only:
        non_lg = [p for p in targets if int(p.get("active_ic_count") or 0) < 11 and int(p.get("sheet_count") or 1) < 6]
        targets = [p for p in non_lg if 4 <= int(p.get("active_ic_count") or 0) <= 10 and int(p.get("comp_count") or 0) <= 450]
    elif args.med_small_only:
        non_lg = [p for p in targets if int(p.get("active_ic_count") or 0) < 11 and int(p.get("sheet_count") or 1) < 6]
        med = [p for p in non_lg if 4 <= int(p.get("active_ic_count") or 0) <= 10 and int(p.get("comp_count") or 0) <= 450]
        med_ids = {p["project_id"] for p in med}
        small = [p for p in non_lg if p["project_id"] not in med_ids]
        targets = med + small
    elif args.large_first:
        large = [p for p in targets if int(p.get("active_ic_count") or 0) >= 11 or int(p.get("sheet_count") or 1) >= 6]
        large_ids = {p["project_id"] for p in large}
        rest = [p for p in targets if p["project_id"] not in large_ids]
        targets = large + rest

    if args.limit > 0:
        targets = targets[: args.limit]

    if args.max_new > 0:
        pending_targets: List[Dict[str, Any]] = []
        for p in targets:
            pid = p["project_id"]
            st, _ = _annotation_state(pid)
            if st == "PASS_V41":
                continue
            if _claim_lock_path(pid).is_file() or _find_active_locked_log(pid) is not None:
                continue
            pending_targets.append(p)
            if len(pending_targets) >= args.max_new:
                break
        targets = pending_targets

    if args.run_batch:
        return run_batch_supervisor(
            targets,
            harness=args.harness,
            concurrency=max(1, args.concurrency),
            poll_sec=args.poll_sec,
            timeout_sec=args.timeout_sec,
            max_retries=args.max_retries,
            try_continue_v40=(not args.no_continue),
            stagger_sec=args.stagger_sec,
            export_every=args.export_every,
            model=args.model,
            effort=args.effort,
            state_tag=args.state_tag,
            stop_after_passes=args.stop_after_passes,
            compact_turns=args.compact_turns,
        )

    for i, proj in enumerate(targets):
        ok_p, msg_p = _ensure_packed_ready(proj)
        if not ok_p:
            print(f"[SKIP-PACK] {proj['project_id']}: {msg_p}", flush=True)
            continue
        rc, _, _ = dispatch_project(
            proj["project_id"],
            harness=args.harness,
            mode=args.mode,
            auto_close=(not args.no_autoclose),
            use_continue=(not args.no_continue),
            model=args.model,
            effort=args.effort,
            compact_turns=args.compact_turns,
        )
        if rc != 0:
            print(f"[WARN] Harness launcher returned rc={rc} for {proj['project_id']}", flush=True)
        if i + 1 < len(targets) and args.stagger_sec > 0:
            time.sleep(args.stagger_sec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
