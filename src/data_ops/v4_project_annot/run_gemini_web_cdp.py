# -*- coding: utf-8 -*-
r"""Standalone Local CDP Autonomous Runner for Gemini Web App (`对话 + Neon 高`, 1 Project = 1 Fresh Tab).

Connects cleanly to the user's explicitly authorized local Chrome remote-debugging session
(`%LOCALAPPDATA%\Google\Chrome\User Data\DevToolsActivePort` via `chrome://inspect/#remote-debugging`)
using Playwright `connect_over_cdp` — ZERO LLM orchestrator token cost!

Engineering Guarantees:
  - Strict `concurrency = 1` foreground active tab (prevents Chrome background SSE throttling & per-account concurrent aborts).
  - Strict `1 project = 1 brand-new chat` (`https://gemini.google.com/app`), always verifying `对话` + `Neon 高` (`高 超级详尽`).
  - Strict medium-board 3-CAD round-robin (`4 <= active_ics <= 10`, `1 <= sheets <= 5`), never colliding with Codex's large boards.
  - Optional `--calibration-pid <pid>` runs a Codex-already-annotated board into `gemini_web/calibration_compare/`
    and writes a detailed head-to-head `Gemini Neon 高 vs Codex` report without overwriting the Codex JSON.
  - Automatic 1-turn repair inside the same tab if `schema_v4.py` reports any validation errors.
  - Automatic clean pause on CAPTCHA, sign-in expiry, quota/usage limit, or consecutive generation refusals (NEVER bypasses checks!).
  - Closes each finished tab cleanly and auto-exports all 4 `v4.1` RAG libraries every `--export-every` passes and on exit.
"""
from __future__ import annotations

import argparse
import json
import os
import re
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
import gemini_web_bridge as GWB  # noqa: E402
import export_v4_rag_packs as EXP  # noqa: E402

GEMINI_STATE_PATH = GWB.GEMINI_WEB_DIR / "cdp_run_state.json"
CAL_DIR = GWB.GEMINI_WEB_DIR / "calibration_compare"

_QUOTA_OR_BLOCK_RE = re.compile(
    r"(?:reached your .*limit|usage limit|limit reached|try again later|too many requests|"
    r"you['’]ve reached|已达到.*上限|配额|额度已用完|verify you are human|captcha|recaptcha|人机验证)",
    re.IGNORECASE,
)
_REFUSAL_RE = re.compile(
    r"(?:having a hard time fulfilling|something went wrong|unable to process|无法完成|出了点问题)",
    re.IGNORECASE,
)


def _read_chrome_cdp_ws_url() -> str:
    port_file = Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "User Data" / "DevToolsActivePort"
    if not port_file.is_file():
        raise RuntimeError(
            f"Missing {port_file}. Open chrome://inspect/#remote-debugging in Google Chrome and enable remote debugging."
        )
    lines = [ln.strip() for ln in port_file.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    if len(lines) < 2:
        raise RuntimeError(f"Malformed DevToolsActivePort: {lines!r}")
    port, ws_path = lines[0], lines[1]
    if not ws_path.startswith("/"):
        ws_path = "/" + ws_path
    return f"ws://127.0.0.1:{port}{ws_path}"


def _build_3cad_medium_queue(
    min_ics: int = 4,
    max_ics: int = 10,
    max_sheets: int = 5,
    max_comps: int = 450,
    skip_head: int = 120,
    include_small: bool = False,
) -> List[Dict[str, Any]]:
    """Build strict 3-CAD interleaved queue of un-annotated medium (and optionally small) boards (`kicad -> ad26 -> jlc`)."""
    q = DP.build_scale_queue(force=False)
    ordered = q[skip_head:] + q[:skip_head]

    def _interleave(bmap: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        res: List[Dict[str, Any]] = []
        idx = {"kicad": 0, "ad26": 0, "jlc": 0}
        while any(idx[c] < len(bmap[c]) for c in ("kicad", "ad26", "jlc")):
            for c in ("kicad", "ad26", "jlc"):
                if idx[c] < len(bmap[c]):
                    res.append(bmap[c][idx[c]])
                    idx[c] += 1
        return res

    med_buckets: Dict[str, List[Dict[str, Any]]] = {"kicad": [], "ad26": [], "jlc": []}
    small_buckets: Dict[str, List[Dict[str, Any]]] = {"kicad": [], "ad26": [], "jlc": []}
    for p in ordered:
        cad = str(p.get("cad_source", ""))
        if cad not in med_buckets:
            continue
        ics = int(p.get("active_ic_count") or 0)
        sh = int(p.get("sheet_count") or 1)
        comps = int(p.get("comp_count") or 0)
        # Strictly exclude large boards (reserved for Codex)
        if ics >= 11 or sh >= 6:
            continue
        is_med = (min_ics <= ics <= max_ics and 1 <= sh <= max_sheets and comps <= max_comps)
        if not is_med and not include_small:
            continue
        pid = p["project_id"]
        st, _ = DP._annotation_state(pid)
        if st == "PASS_V41":
            continue
        if DP._find_active_locked_log(pid) is not None or DP._claim_lock_path(pid).is_file():
            continue
        if is_med:
            med_buckets[cad].append(p)
        else:
            small_buckets[cad].append(p)

    out = _interleave(med_buckets)
    if include_small:
        out.extend(_interleave(small_buckets))
    return out


def _select_gemini_mode(page, ui_mode: str = "tasks", level: str = "high") -> str:
    """Force (`任务` + `Neon`) or (`对话` + `Neon 高/中`) and return verified aria-label."""
    page.bring_to_front()
    page.wait_for_selector('button[aria-label*="模式选择器"]', timeout=30000)

    if ui_mode == "tasks":
        task_btn = page.locator("button", has_text=re.compile(r"^任务$")).first
        if task_btn.count() > 0 and task_btn.get_attribute("aria-pressed") != "true":
            task_btn.click()
            page.wait_for_timeout(500)
        mode_btn = page.locator('button[aria-label*="模式选择器"]').first
        cur = mode_btn.get_attribute("aria-label") or ""
        if "Neon" in cur:
            return f"任务 | {cur}"
        mode_btn.click()
        page.wait_for_timeout(400)
        neon_opt = page.locator('[role="menuitemradio"]', has_text="Neon").first
        if neon_opt.count() > 0:
            neon_opt.click()
            page.wait_for_timeout(500)
        cur = mode_btn.get_attribute("aria-label") or ""
        return f"任务 | {cur}"

    want_char = "高" if level == "high" else "中"
    opt_pat = re.compile(r"超级详尽|High", re.IGNORECASE) if level == "high" else re.compile(r"深度适中|Medium", re.IGNORECASE)

    chat_btn = page.locator("button", has_text=re.compile(r"^对话$")).first
    if chat_btn.count() > 0 and chat_btn.get_attribute("aria-pressed") != "true":
        chat_btn.click()
        page.wait_for_timeout(450)

    mode_btn = page.locator('button[aria-label*="模式选择器"]').first
    cur = mode_btn.get_attribute("aria-label") or ""
    if "Neon" in cur and want_char in cur:
        return cur

    mode_btn.click()
    page.wait_for_timeout(400)

    neon_opt = page.locator('[role="menuitemradio"]', has_text="Neon").first
    if neon_opt.count() > 0 and neon_opt.get_attribute("aria-checked") != "true":
        neon_opt.click()
        page.wait_for_timeout(400)
        cur = mode_btn.get_attribute("aria-label") or ""
        if "Neon" in cur and want_char in cur:
            return cur
        mode_btn.click()
        page.wait_for_timeout(400)

    tl_item = page.locator('[role="menuitem"]', has_text="思考等级").first
    if tl_item.count() > 0:
        tl_item.click()
        page.wait_for_timeout(500)
        target_opt = page.locator('[role="menuitemradio"]', has_text=opt_pat).first
        if target_opt.count() > 0:
            target_opt.click()
            page.wait_for_timeout(600)

    cur = mode_btn.get_attribute("aria-label") or ""
    return cur


def _upload_two_files(page, pdf_path: str, txt_path: str) -> None:
    page.bring_to_front()
    page.keyboard.press("Escape")
    page.wait_for_timeout(250)

    def _chips_ready() -> Dict[str, Any]:
        return page.evaluate(
            """() => {
              const txt = document.body.innerText || '';
              const hasPdf = txt.includes('PDF');
              const hasTxt = txt.includes('TXT');
              const closeBtns = document.querySelectorAll('button[aria-label*="close "], button[aria-label*="移除"], button[aria-label*="Remove"]').length;
              const busy = Array.from(document.querySelectorAll('mat-progress-spinner, [role="progressbar"]')).some(el => {
                const r = el.getBoundingClientRect();
                const cs = getComputedStyle(el);
                return r.width > 2 && r.height > 2 && cs.visibility !== 'hidden' && cs.display !== 'none' && cs.opacity !== '0';
              });
              return { hasPdf, hasTxt, closeBtns, busy };
            }"""
        )

    # Method 1 (Cleanest, zero modal/backdrop flake): direct hidden `<input type="file" accept=".txt,.pdf,...">`
    f_inp = page.locator('input[type="file"][accept*=".pdf"]').first
    if f_inp.count() == 0:
        up_btn = page.locator('button[aria-label="上传和工具"]').first
        if up_btn.get_attribute("aria-expanded") != "true":
            up_btn.click()
            page.wait_for_timeout(500)
        f_inp = page.locator('input[type="file"][accept*=".pdf"]').first

    uploaded_via_input = False
    if f_inp.count() > 0:
        try:
            f_inp.set_input_files([pdf_path, txt_path])
            uploaded_via_input = True
        except Exception as e:
            print(f"  [WARN direct input upload] {e} -> falling back to menu chooser", flush=True)

    # Wait up to 20s to confirm direct file-input upload triggered (larger 3-4MB PDFs need >6s!)
    t_chk = time.time()
    chips_ok = False
    while uploaded_via_input and (time.time() - t_chk < 20.0):
        r = _chips_ready()
        if (r["hasPdf"] and r["hasTxt"]) or r["busy"] or r["closeBtns"] >= 1:
            chips_ok = True
            break
        page.wait_for_timeout(500)

    if not chips_ok:
        up_btn = page.locator('button[aria-label="上传和工具"]').first
        if up_btn.get_attribute("aria-expanded") != "true":
            up_btn.click()
            page.wait_for_timeout(600)
        # Click ONLY the visible GEM-MENU-ITEM (`上传文件`), NEVER `[role="menuitem"]` which matches hidden placeholder!
        menu_item = page.locator('gem-menu-item[aria-label*="上传文件"]').first
        menu_item.wait_for(state="visible", timeout=10000)
        with page.expect_file_chooser(timeout=15000) as fc_info:
            menu_item.click()
        fc_info.value.set_files([pdf_path, txt_path])

    # Wait until both chips appear & spinner clears (up to 45s)
    t0 = time.time()
    while time.time() - t0 < 45.0:
        r = _chips_ready()
        if r["hasPdf"] and r["hasTxt"] and not r["busy"]:
            print("  [UPLOADED OK] PDF + TXT attachments verified ready", flush=True)
            page.wait_for_timeout(500)
            return
        page.wait_for_timeout(500)
    raise RuntimeError(f"Attachments did not finish uploading within 45s (state={_chips_ready()})")


def _send_prompt_and_wait(page, prompt_text: str, prev_code_count: int = 0, max_wait_sec: float = 900.0) -> Tuple[str, str]:
    """Send prompt and wait for complete JSON response, with instant `ERR_CONNECTION_RESET` & frozen-thought detection."""
    page.bring_to_front()
    net_errors: List[str] = []

    def _on_req_failed(req) -> None:
        url = req.url or ""
        if "gemini.google.com" in url or "clients6.google.com" in url:
            fail = str(req.failure or "")
            if any(k in fail for k in ("ERR_CONNECTION_RESET", "ERR_HTTP2_PROTOCOL_ERROR", "ERR_TIMED_OUT", "ERR_NETWORK_CHANGED", "ERR_CONNECTION_CLOSED")):
                if "StreamGenerate" in url or "BardChatUi" in url or "processSession" in url:
                    net_errors.append(f"{fail} ({url.split('?')[0][-45:]})")

    page.on("requestfailed", _on_req_failed)
    try:
        tb = page.locator('[role="textbox"][aria-label*="输入提示"], div.ql-editor[contenteditable="true"]').first
        tb.click()
        tb.fill(prompt_text)
        page.wait_for_timeout(400)
        send_btn = page.locator('button[aria-label="发送"]').first
        send_btn.click()

        t0 = time.time()
        last_len = 0
        last_growth = time.time()
        last_thought = ""
        last_thought_change = time.time()
        saw_generating = False

        # NEVER cut off while bytes are actively streaming! Allow up to max_wait_sec + 600s streaming grace.
        while (time.time() - t0 < max_wait_sec) or (last_len > 0 and (time.time() - last_growth) < 90.0 and (time.time() - t0) < max_wait_sec + 600.0):
            page.wait_for_timeout(5000)
            st = page.evaluate(
                """(prevCnt) => {
                  const stopBtn = document.querySelector('button[aria-label*="停止"], button[aria-label*="Stop"]');
                  const codes = Array.from(document.querySelectorAll('pre code, code-block code, pre'))
                    .map(c => (c.innerText || c.textContent || '').trim())
                    .filter(t => t.startsWith('{'));
                  const latest = codes.length > prevCnt ? codes[codes.length - 1] : '';
                  const bodyTail = (document.body.innerText || '').slice(-900);
                  const signedOut = Boolean(document.querySelector('a[href*="ServiceLogin"], button[aria-label*="登录"]')) && !document.querySelector('a[href*="SignOutOptions"]');
                  return {
                    generating: Boolean(stopBtn),
                    code_count: codes.length,
                    latest_len: latest.length,
                    starts: latest.startsWith('{'),
                    ends: latest.endsWith('}'),
                    latest_text: latest,
                    body_tail: bodyTail,
                    signed_out: signedOut,
                  };
                }""",
                prev_code_count,
            )

            if st["signed_out"]:
                return "AUTH_EXPIRED", "Google session signed out"
            if st["generating"]:
                saw_generating = True

            # Track thought-header updates while len == 0 (skip static privacy footer lines)
            _lines = [ln.strip() for ln in st["body_tail"].splitlines() if ln.strip() and "在新窗口中打开" not in ln and "未必正确无误" not in ln]
            cur_thought = _lines[-1] if _lines else ""
            if cur_thought != last_thought:
                last_thought = cur_thought
                last_thought_change = time.time()

            # Instant proxy/network reset detection when stream dropped silently during thinking!
            if net_errors and st["latest_len"] == 0 and (time.time() - last_thought_change) >= 25.0:
                return "NET_RESET", f"stream dropped: {net_errors[-1]}"
            # Note: Neon 高 frequently holds the final thought headline for 3-6 min before streaming JSON!
            # Only declare THINKING_FROZEN after 480s (8 full min) of zero headline & zero byte changes.
            if st["latest_len"] == 0 and saw_generating and (time.time() - last_thought_change) >= 480.0:
                return "THINKING_FROZEN", f"thought frozen 480s at {last_thought[:60]!r}"

            # Check quota / CAPTCHA immediately if not generating
            if not st["generating"] and (time.time() - t0 >= 10.0):
                m_q = _QUOTA_OR_BLOCK_RE.search(st["body_tail"])
                if m_q and st["latest_len"] < 1000:
                    return "QUOTA_OR_BLOCK", m_q.group(0)
                m_r = _REFUSAL_RE.search(st["body_tail"])
                if m_r and st["latest_len"] < 1000:
                    return "REFUSED", m_r.group(0)

            if st["latest_len"] > last_len:
                last_len = st["latest_len"]
                last_growth = time.time()

            # Clean completion!
            if not st["generating"] and st["starts"] and st["ends"] and st["latest_len"] >= 1500 and (saw_generating or time.time() - t0 >= 15.0):
                return "OK", st["latest_text"]

            # Mid-stream stall guard (150s with zero byte growth after streaming started)
            if last_len > 0 and (time.time() - last_growth) >= 150.0:
                return "STALLED_STREAM", f"stalled at {last_len} chars"

            el = int(time.time() - t0)
            if el % 30 < 5:
                print(f"    ... [{el:3d}s] gen={st['generating']} len={st['latest_len']} thought={cur_thought[:38]!r}", flush=True)

        return "TIMEOUT", f"exceeded {int(max_wait_sec)}s (len={last_len})"
    finally:
        try:
            page.remove_listener("requestfailed", _on_req_failed)
        except Exception:
            pass


def _write_calibration_report(pid: str, g_ann: Dict[str, Any]) -> Dict[str, Any]:
    CAL_DIR.mkdir(parents=True, exist_ok=True)
    (CAL_DIR / f"{pid}.gemini_neon_high.json").write_text(json.dumps(g_ann, indent=2, ensure_ascii=False), encoding="utf-8")
    c_p = P.V4_ANNOTATIONS_DIR / f"{pid}.json"
    c_ann = json.loads(c_p.read_text(encoding="utf-8"))

    g_subs = {s["anchor_ic_ref"]: s for s in g_ann["anchor_subcircuits"]}
    c_subs = {s["anchor_ic_ref"]: s for s in c_ann["anchor_subcircuits"]}
    ov = sorted(set(g_subs) & set(c_subs))
    l2_match = sum(1 for r in ov if g_subs[r]["topology_l2"] == c_subs[r]["topology_l2"])
    pgix_match = sum(1 for r in ov if g_subs[r]["pgix_family"] == c_subs[r]["pgix_family"])

    rows = []
    for r in sorted(set(g_subs) | set(c_subs)):
        gs, cs = g_subs.get(r), c_subs.get(r)
        rows.append({
            "ref": r,
            "l2_gemini": gs["topology_l2"] if gs else None,
            "l2_codex": cs["topology_l2"] if cs else None,
            "pgix_gemini": gs["pgix_family"] if gs else None,
            "pgix_codex": cs["pgix_family"] if cs else None,
            "eng_gemini": gs["scheme_engineering_grade"] if gs else None,
            "eng_codex": cs["scheme_engineering_grade"] if cs else None,
            "kp_gemini": len(gs["key_passive_refs"]) if gs else 0,
            "kp_codex": len(cs["key_passive_refs"]) if cs else 0,
        })

    rep = {
        "project_id": pid,
        "compared_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pcb_grade_gemini": g_ann["pcb_board_audit"]["pcb_grade"],
        "pcb_grade_codex": c_ann["pcb_board_audit"]["pcb_grade"],
        "pcb_delta": round(g_ann["pcb_board_audit"]["pcb_grade"] - c_ann["pcb_board_audit"]["pcb_grade"], 2),
        "pcb_rubric_gemini": g_ann["pcb_board_audit"]["pcb_rubric"],
        "pcb_rubric_codex": c_ann["pcb_board_audit"]["pcb_rubric"],
        "sch_grades_gemini": {s["sheet_name"]: s["sch_grade"] for s in g_ann["schematic_sheets"]},
        "sch_grades_codex": {s["sheet_name"]: s["sch_grade"] for s in c_ann["schematic_sheets"]},
        "subcircuits_gemini": len(g_subs),
        "subcircuits_codex": len(c_subs),
        "overlap_ics": len(ov),
        "l2_agreement": f"{l2_match}/{len(ov)}",
        "pgix_agreement": f"{pgix_match}/{len(ov)}",
        "per_ic": rows,
    }
    (CAL_DIR / f"{pid}.comparison_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def run_one_project(
    context,
    proj: Dict[str, Any],
    is_calibration: bool = False,
    max_wait_sec: float = 720.0,
    ui_mode: str = "tasks",
    thinking_level: str = "high",
    bench_out_dir: Optional[Path] = None,
    bench_engine_tag: str = "",
) -> Tuple[str, str]:
    """Run 1 project in 1 fresh Chrome tab under `任务 + Neon` (default) or `对话 + Neon 高/中`."""
    pid = proj["project_id"]
    pkt = GWB.build_packet(proj, stage_uploads_dir=None)
    pdf_p = pkt["pdf_path"]
    txt_p = pkt["gt_txt_path"]
    pdf_name = Path(pdf_p).name
    txt_name = Path(txt_p).name
    want_char = "高" if thinking_level == "high" else "中"
    model_tag = bench_engine_tag or (
        "gemini_web_tasks_neon"
        if ui_mode == "tasks"
        else ("gemini_web_neon_high" if thinking_level == "high" else "gemini_web_neon_med")
    )

    page = context.new_page()
    try:
        for nav_try in range(2):
            try:
                page.goto("https://gemini.google.com/app", wait_until="domcontentloaded", timeout=60000)
                break
            except Exception:
                if nav_try == 1:
                    raise
                page.wait_for_timeout(3000)
        mode_lbl = _select_gemini_mode(page, ui_mode=ui_mode, level=thinking_level)
        print(f"  [TAB READY] {pid} | mode={mode_lbl!r} | pdf={pkt['pdf_pages']}p ({pkt['pdf_kb']}KB)", flush=True)
        mode_ok = ("Neon" in mode_lbl) and (ui_mode == "tasks" or want_char in mode_lbl)
        if not mode_ok:
            print(f"  [WARN] Mode label is {mode_lbl!r}, retrying selection...", flush=True)
            mode_lbl = _select_gemini_mode(page, ui_mode=ui_mode, level=thinking_level)
            mode_ok = ("Neon" in mode_lbl) and (ui_mode == "tasks" or want_char in mode_lbl)
            if not mode_ok:
                return "MODE_FAILED", f"Could not confirm mode {ui_mode}/Neon (got {mode_lbl!r})"

        _upload_two_files(page, pdf_p, txt_p)
        prompt = (
            f"Read the attached ground-truth and v4.2 rubric specification in {txt_name} (especially the v4.2 "
            f"Anti-Net-Port-Explosion Hard Rule!) and inspect EVERY page of {pdf_name} (all schematic sheets, "
            f"whole-board PCB overview, and all IC closeups). Verify all component refs, sheet names, rubric grade "
            f"formulas, and zero CAD brand terms, then output ONLY the single complete valid eda_project_v4.1 JSON "
            f"object inside one fenced ```json ... ``` code block with zero truncation."
        )
        print(f"  [SUBMITTED] {pid} -> waiting for {model_tag}...", flush=True)
        status, payload = _send_prompt_and_wait(page, prompt, prev_code_count=0, max_wait_sec=max_wait_sec)
        if status != "OK":
            return status, payload

        # Save raw response & validate strictly
        GWB.GEMINI_RAW_DIR.mkdir(parents=True, exist_ok=True)
        prefix = "bench__" if bench_out_dir is not None else ("cal__" if is_calibration else "")
        raw_f = GWB.GEMINI_RAW_DIR / f"{prefix}{pid}.cdp.txt"
        raw_f.write_text(payload, encoding="utf-8")

        def _validate_current(txt_body: str) -> Tuple[bool, List[str], List[str], Optional[Dict[str, Any]]]:
            if is_calibration or bench_out_dir is not None:
                try:
                    g_ann = GWB.extract_json_from_text(txt_body)
                except Exception as e:
                    return False, [f"JSON parse failed: {e}"], [], None
                g_ann["annotator_engine"] = model_tag
                if bench_out_dir is not None:
                    g_ann["rubric_version"] = "v4.2"
                gt = json.loads((P.V4_WORKSPACES_DIR / pid / "ground_truth.json").read_text(encoding="utf-8"))
                ok, errs, warns = S4.validate_v4_annotation(g_ann, gt)
                return ok, errs, warns, g_ann
            ok, errs, warns = GWB.ingest_response(pid, raw_f, model_tag=model_tag)
            return ok, errs, warns, None

        ok, errs, warns, g_ann = _validate_current(payload)
        if not ok:
            print(f"  [REPAIR TURN] {pid} had {len(errs)} validation error(s): {errs[:3]} -> asking same session to fix...", flush=True)
            err_bullets = "\n".join(f"- {e}" for e in errs[:15])
            repair_prompt = (
                f"Our automated `schema_v4.1` validator found {len(errs)} error(s) in your JSON above:\n"
                f"{err_bullets}\n\n"
                f"Please fix ONLY these issues (using exact refs/sheets from {txt_name}, deterministic rubric formulas, "
                f"and zero CAD brand terms in prose) and output the COMPLETE corrected valid eda_project_v4.1 JSON inside "
                f"one fenced ```json ... ``` code block."
            )
            st2, payload2 = _send_prompt_and_wait(page, repair_prompt, prev_code_count=1, max_wait_sec=max_wait_sec)
            if st2 != "OK":
                return st2, f"repair_turn:{payload2}"
            raw_f.write_text(payload2, encoding="utf-8")
            ok, errs, warns, g_ann = _validate_current(payload2)

        if not ok:
            return "INVALID_AFTER_REPAIR", "; ".join(errs[:5])

        if bench_out_dir is not None and g_ann is not None:
            bench_out_dir.mkdir(parents=True, exist_ok=True)
            out_p = bench_out_dir / f"{pid}.json"
            tmp = out_p.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(g_ann, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, out_p)
            detail = (
                f"pcb={g_ann['pcb_board_audit']['pcb_grade']:.2f} "
                f"sch={[s['sch_grade'] for s in g_ann['schematic_sheets']]} "
                f"subs={len(g_ann['anchor_subcircuits'])} warns={len(warns)}"
            )
            return "PASS", detail

        if is_calibration and g_ann is not None:
            rep = _write_calibration_report(pid, g_ann)
            print(
                f"  [CAL PASS] {pid} | PCB G={rep['pcb_grade_gemini']} vs C={rep['pcb_grade_codex']} (d={rep['pcb_delta']:+.2f}) "
                f"| L2={rep['l2_agreement']} PGIX={rep['pgix_agreement']}",
                flush=True,
            )
            return "CAL_PASS", json.dumps(rep, ensure_ascii=False)

        ann = json.loads((P.V4_ANNOTATIONS_DIR / f"{pid}.json").read_text(encoding="utf-8"))
        detail = (
            f"pcb={ann['pcb_board_audit']['pcb_grade']:.2f} "
            f"sch={[s['sch_grade'] for s in ann['schematic_sheets']]} "
            f"subs={len(ann['anchor_subcircuits'])} warns={len(warns)}"
        )
        return "PASS", detail
    finally:
        # Before closing any unfinished tab, click Stop so Google's backend cancels cleanly (prevents concurrent refusal!)
        try:
            stop_btn = page.locator('button[aria-label*="停止"], button[aria-label*="Stop"]').first
            if stop_btn.count() > 0 and stop_btn.is_visible():
                stop_btn.click()
                page.wait_for_timeout(4000)
        except Exception:
            pass
        try:
            if len(context.pages) > 1:
                page.close()
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Autonomous local CDP runner for Gemini Web App (对话 + Neon 高).")
    ap.add_argument("--calibration-pid", type=str, default="", help="Optional Codex-annotated board to run first as head-to-head calibration")
    ap.add_argument("--max-boards", type=int, default=60, help="Max new medium boards to annotate in this run")
    ap.add_argument("--export-every", type=int, default=5, help="Auto-export v4.1 RAG packs every N new passes")
    ap.add_argument("--cooldown-sec", type=float, default=12.0, help="Polite cooldown between projects")
    ap.add_argument("--max-wait-sec", type=float, default=720.0, help="Max wait per Gemini turn before streaming grace")
    ap.add_argument("--ui-mode", type=str, default="tasks", choices=("tasks", "chat"), help="Gemini Web UI mode: tasks (async server-side, proxy-resilient!) or chat")
    ap.add_argument("--level", type=str, default="high", choices=("high", "med"), help="Thinking level when --ui-mode=chat")
    ap.add_argument("--fallback-med", action="store_true", help="Retry once on Neon 中 if chat Neon 高 hits NET_RESET/THINKING_FROZEN")
    ap.add_argument("--include-small", action="store_true", help="After remaining medium boards, continue seamlessly into 3-CAD interleaved small boards")
    ap.add_argument("--bench-suite", type=str, default="", choices=("", "anchor20", "hard20", "bench40"), help="Run isolated OXME-EDA-Bench suite into annotations_anchor20/<bench-tag>/ without overwriting primary annotations")
    ap.add_argument("--bench-tag", type=str, default="gemini_web_tasks_neon_v42", help="Output engine tag under annotations_anchor20/ when --bench-suite is set")
    ap.add_argument("--manifest", type=str, default="", help="Custom JSON manifest (e.g. v2_flagship_gemini_web_manifest.json) to annotate into --out-dir")
    ap.add_argument("--out-dir", type=str, default="", help="Output directory for --manifest mode (defaults to annotations_v2_expansion/<bench-tag>)")
    ap.add_argument("--retry-failed", type=int, default=1, help="In-session fresh-tab retries for transient board failures (keeps CDP authorization alive!)")
    ap.add_argument("--continue-to-main", action="store_true", help="After --bench-suite finishes, keep the same CDP connection alive and continue into unannotated main medium/large queue")
    args = ap.parse_args()

    from playwright.sync_api import sync_playwright

    ws_url = _read_chrome_cdp_ws_url()
    print(f"[GEMINI CDP RUNNER] Connecting to Chrome CDP: {ws_url}", flush=True)

    q_all = DP.build_scale_queue(force=False)
    proj_by_id = {p["project_id"]: p for p in q_all}
    bench_out_dir: Optional[Path] = None
    if args.manifest.strip():
        bench_out_dir = Path(args.out_dir) if args.out_dir.strip() else (P.V4_CORPUS_DIR / "annotations_v2_expansion" / args.bench_tag)
        bench_out_dir.mkdir(parents=True, exist_ok=True)
        m_doc = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        med_queue = []
        for x in m_doc.get("projects") or []:
            pid = x["project_id"]
            if (bench_out_dir / f"{pid}.json").is_file():
                continue
            med_queue.append({
                "project_id": pid,
                "cad_source": x.get("cad_source", pid.split("__")[0]),
                "sheet_count": int(x.get("n_sch_imgs") or x.get("sheet_count") or 1),
                "active_ic_count": int(x.get("n_ics") or x.get("active_ic_count") or 1),
                "comp_count": int(x.get("n_comps") or x.get("comp_count") or 0),
            })
        q_label = f"MANIFEST:{Path(args.manifest).stem}"
    elif args.bench_suite:
        bench_out_dir = P.V4_CORPUS_DIR / "annotations_anchor20" / args.bench_tag
        bench_out_dir.mkdir(parents=True, exist_ok=True)
        b_path = OXME_ROOT / "apache2" / "benchmarks" / "oxme_eda_bench_40.json"
        b_doc = json.loads(b_path.read_text(encoding="utf-8"))
        b_items = b_doc["projects"]
        if args.bench_suite == "anchor20":
            b_items = [x for x in b_items if x.get("tier") == "core_20"]
        elif args.bench_suite == "hard20":
            b_items = [x for x in b_items if x.get("tier") == "hard_20"]
        med_queue = []
        for x in b_items:
            pid = x["project_id"]
            if (bench_out_dir / f"{pid}.json").is_file():
                continue
            if pid in proj_by_id:
                med_queue.append(proj_by_id[pid])
        q_label = f"BENCH:{args.bench_suite.upper()}"
    else:
        med_queue = _build_3cad_medium_queue(include_small=bool(args.include_small))
        q_label = "MED+SMALL" if args.include_small else "MEDIUM"
    print(f"[{q_label} QUEUE] available={len(med_queue)} (first 12 cads={dict(Counter(p['cad_source'] for p in med_queue[:12]))})", flush=True)

    passed_list: List[str] = []
    failed_map: Dict[str, str] = {}
    stop_reason = "COMPLETED"
    consecutive_refusals = 0
    t_start = time.time()

    def _save_state(status: str, extra: Optional[Dict[str, Any]] = None) -> None:
        GWB.GEMINI_WEB_DIR.mkdir(parents=True, exist_ok=True)
        st = {
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "status": status,
            "stop_reason": stop_reason,
            "session_passed": len(passed_list),
            "session_failed": len(failed_map),
            "elapsed_min": round((time.time() - t_start) / 60.0, 2),
            "last_passed": passed_list[-5:],
            "recent_failed": dict(list(failed_map.items())[-5:]),
        }
        if extra:
            st.update(extra)
        tmp = GEMINI_STATE_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, GEMINI_STATE_PATH)

    with sync_playwright() as p:
        print("[CDP CONNECTING] If Chrome shows a remote-debugging confirmation dialog, click Allow...", flush=True)
        browser = p.chromium.connect_over_cdp(ws_url, timeout=90000)
        context = browser.contexts[0]
        print(f"[CDP CONNECTED] existing_pages={len(context.pages)}", flush=True)

        # 1. Optional Codex vs Gemini calibration benchmark first
        if args.calibration_pid:
            cal_proj = proj_by_id.get(args.calibration_pid)
            if not cal_proj:
                print(f"[WARN] calibration-pid not found in queue: {args.calibration_pid}", flush=True)
            else:
                print(f"\n=== [CALIBRATION BENCHMARK] {args.calibration_pid} ===", flush=True)
                try:
                    st, detail = run_one_project(context, cal_proj, is_calibration=True, max_wait_sec=args.max_wait_sec, ui_mode=args.ui_mode, thinking_level=args.level)
                    if st in ("NET_RESET", "THINKING_FROZEN", "TIMEOUT") and args.ui_mode == "chat" and args.level == "high" and args.fallback_med:
                        print(f"  [FALLBACK->MED] {args.calibration_pid} hit {st} on Neon 高 -> retrying with Neon 中...", flush=True)
                        st, detail = run_one_project(context, cal_proj, is_calibration=True, max_wait_sec=args.max_wait_sec, ui_mode="chat", thinking_level="med")
                except Exception as e:
                    st, detail = "EXCEPTION", str(e)
                print(f"[CALIBRATION RESULT] status={st} detail={str(detail)[:160]}", flush=True)
                if st in ("QUOTA_OR_BLOCK", "AUTH_EXPIRED", "EXCEPTION", "MODE_FAILED"):
                    stop_reason = f"CAL_{st}: {detail}"
                    _save_state("PAUSED", {"calibration_status": st})
                    print(f"[FAIL-FAST STOP] Calibration failed cleanly ({stop_reason}); halting instead of looping.", flush=True)
                    return 1
                time.sleep(args.cooldown_sec)

        # 2. Main loop (1 project = 1 fresh tab! In-session retries + optional seamless --continue-to-main so CDP auth is NEVER lost!)
        work_queue: List[Tuple[Dict[str, Any], Optional[Path], str]] = [
            (proj, bench_out_dir, (args.bench_tag if bench_out_dir is not None else ""))
            for proj in med_queue[: args.max_boards]
        ]
        if args.bench_suite and args.continue_to_main:
            # Also queue remaining unannotated Large + Medium boards inside the same authorized CDP session!
            main_q = _build_3cad_medium_queue(include_small=bool(args.include_small))
            # Prepend the 2 remaining unannotated large boards too if any
            unann_large = [
                p for p in q_all
                if (int(p.get("active_ic_count") or 0) >= 11 or int(p.get("sheet_count") or 0) >= 6 or int(p.get("comp_count") or 0) >= 250)
                and DP._annotation_state(p["project_id"])[0] != "PASS_V41"
            ]
            seen_main = set()
            for p in unann_large + main_q:
                if p["project_id"] not in seen_main:
                    seen_main.add(p["project_id"])
                    work_queue.append((p, None, ""))
            print(f"[AUTO-CONTINUE] Appended {len(seen_main)} main unannotated boards after {args.bench_suite} on the SAME CDP session.", flush=True)

        attempts_map: Counter[str] = Counter()
        idx = 0
        while work_queue:
            proj, cur_bench_dir, cur_bench_tag = work_queue.pop(0)
            idx += 1
            pid = proj["project_id"]
            if cur_bench_dir is not None:
                if (cur_bench_dir / f"{pid}.json").is_file():
                    continue
            else:
                st_cur, _ = DP._annotation_state(pid)
                if st_cur == "PASS_V41":
                    continue
                if not DP._try_acquire_claim(pid, f"gemini_web_{args.ui_mode}_neon"):
                    continue

            attempts_map[pid] += 1
            print(
                f"\n=== [GEMINI #{idx} | rem={len(work_queue)} | try={attempts_map[pid]}] {pid} "
                f"(cad={proj['cad_source']} sh={proj['sheet_count']} ic={proj['active_ic_count']} target={'BENCH' if cur_bench_dir else 'MAIN'}) ===",
                flush=True,
            )
            t_p = time.time()
            try:
                st, detail = run_one_project(
                    context, proj, is_calibration=False, max_wait_sec=args.max_wait_sec,
                    ui_mode=args.ui_mode, thinking_level=args.level,
                    bench_out_dir=cur_bench_dir, bench_engine_tag=cur_bench_tag,
                )
                if st in ("NET_RESET", "THINKING_FROZEN", "TIMEOUT") and args.ui_mode == "chat" and args.level == "high" and args.fallback_med:
                    print(f"  [FALLBACK->MED] {pid} hit {st} on Neon 高 -> retrying with Neon 中...", flush=True)
                    st, detail = run_one_project(
                        context, proj, is_calibration=False, max_wait_sec=args.max_wait_sec,
                        ui_mode="chat", thinking_level="med",
                        bench_out_dir=cur_bench_dir, bench_engine_tag=cur_bench_tag,
                    )
            except Exception as e:
                st, detail = "EXCEPTION", str(e)
            finally:
                if cur_bench_dir is None:
                    DP._release_claim(pid)

            dt = time.time() - t_p
            if st == "PASS":
                consecutive_refusals = 0
                passed_list.append(pid)
                failed_map.pop(pid, None)
                print(f"  [PASS #{len(passed_list)}] {pid} ({dt:.0f}s) | {detail}", flush=True)
                if cur_bench_dir is None and args.export_every > 0 and (len(passed_list) % args.export_every == 0):
                    print(f"  [AUTO-EXPORT RAG] checkpoint after {len(passed_list)} Gemini passes...", flush=True)
                    EXP.export_all()
            elif st in ("QUOTA_OR_BLOCK", "AUTH_EXPIRED"):
                stop_reason = f"{st}: {detail}"
                print(f"\n[GRACEFUL STOP] {stop_reason}", flush=True)
                break
            else:
                failed_map[pid] = f"{st}: {detail}"
                print(f"  [FAIL] {pid} ({dt:.0f}s) -> {st}: {detail}", flush=True)
                if attempts_map[pid] <= args.retry_failed:
                    print(f"  [IN-SESSION RETRY] re-queuing {pid} at tail (attempt {attempts_map[pid]}/{args.retry_failed + 1})", flush=True)
                    work_queue.append((proj, cur_bench_dir, cur_bench_tag))
                consecutive_refusals += 1
                if consecutive_refusals >= 3:
                    print(f"\n[BACKOFF 60s] 3 consecutive transient failures ({st}); keeping CDP session alive and cooling down 60s...", flush=True)
                    consecutive_refusals = 0
                    time.sleep(60.0)

            _save_state("RUNNING")
            time.sleep(args.cooldown_sec)

    if passed_list and bench_out_dir is None:
        print(f"\n[FINAL AUTO-EXPORT RAG] exporting after {len(passed_list)} new Gemini Neon High passes...", flush=True)
        EXP.export_all()
    _save_state("FINISHED" if stop_reason == "COMPLETED" else "PAUSED")
    print(
        f"\n[GEMINI CDP RUNNER DONE] stop_reason={stop_reason} elapsed={(time.time()-t_start)/60:.1f}m "
        f"passed={len(passed_list)} failed={len(failed_map)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
