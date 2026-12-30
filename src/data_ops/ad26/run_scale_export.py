# -*- coding: utf-8 -*-
r"""AD 扩容批量导出：把 board_plan.jsonl 里的板分批交给 AD26 导出几何与 IR。

与 expansion/ad_pilot/run_pilot_export.py 同源（同一套 tools_ad26 作业格式与 Pascal 端），
差别只有：
1. 板清单来自 board_plan.jsonl（clone_candidates.py 产出），不写死在脚本里；
2. 分批导出（默认 10 块/批）+ 幂等：已经导出完整的板直接跳过；
3. 每批结束逐板校验，没完成的板进入下一轮重试，最多 --rounds 轮；
4. 单实例锁，避免两个导出进程抢 tools_ad26\batch_jobs.txt 与 batch_run.log；
5. 每块板每个轮次的结果落 export_results.jsonl，汇总落 export_summary.json。

用法：
    python run_scale_export.py                    # 跑完 board_plan 里所有未完成的板
    python run_scale_export.py --limit 40         # 只跑前 40 块
    python run_scale_export.py --batch 8 --rounds 2
    python run_scale_export.py --dry-run          # 只列出将要导出的板，不启动 AD
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = Path(r'E:\rwkk\tools\pcb-rag-judge-lab')
AD26_TOOLS = LAB / 'tools_ad26'
EXPORTS = LAB / 'altium_flagships' / 'exports'
X2_EXE = r'C:\Program Files\Altium\AD26\X2.EXE'
JOBS = AD26_TOOLS / 'batch_jobs.txt'
RUN_LOG = AD26_TOOLS / 'batch_run.log'
TEMPLATE = AD26_TOOLS / 'ad26_batch_template.OutJob'
PRJSCR = AD26_TOOLS / 'ad26_batch_export.PrjScr'

PLAN = HERE / 'board_plan.jsonl'
RESULTS = HERE / 'export_results.jsonl'
SUMMARY = HERE / 'export_summary.json'
LOG = HERE / 'export.log'
LOCK = HERE / '.export.lock'
BACKUPS = HERE / 'backups'

CORE_FILES = ('ad26_compiled_ir.json', 'ad26_sch_geometry.json', 'ad26_pcb_geometry.json')
PDF = 'sch_pcb_export.pdf'
PDF_MIN_BYTES = 1024

DEADLINE_S = 2400
WATCHDOG_S = 90


def log(msg):
    line = time.strftime('%H:%M:%S ') + msg
    print(line, flush=True)
    with LOG.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_plan():
    """读板清单；clone 脚本正在追加时半行 JSON 直接跳过；board_id 去重。"""
    rows, seen = [], set()
    if not PLAN.exists():
        return rows
    for line in PLAN.read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        bid = r.get('board_id')
        if not bid or bid in seen:
            continue
        if not r.get('prj') or not r.get('pcb'):
            continue
        seen.add(bid)
        rows.append(r)
    return rows


def probe(board_id):
    """返回 (状态, 各文件字节数)。核心三件套齐了但 PDF 坏 = core_ok_pdf_bad。"""
    d = EXPORTS / board_id
    sizes = {}
    for fn in CORE_FILES + (PDF,):
        p = d / fn
        sizes[fn] = p.stat().st_size if p.is_file() else None
    core_ok = all(sizes.get(fn) for fn in CORE_FILES)
    pdf_ok = bool(sizes.get(PDF)) and sizes[PDF] >= PDF_MIN_BYTES
    if core_ok and pdf_ok:
        status = 'ok'
    elif core_ok:
        status = 'core_ok_pdf_bad'
    elif any(sizes.get(fn) for fn in CORE_FILES):
        status = 'partial'
    else:
        status = 'missing'
    return status, sizes


def summarize(board_id):
    """从导出 JSON 里取几个计数，方便一眼看出这板值不值得进样本池。"""
    d = EXPORTS / board_id
    out = {}
    p = d / 'ad26_pcb_geometry.json'
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding='utf-8', errors='replace'))
            out['pcb_components'] = len(data.get('components') or [])
            out['pcb_pads'] = len(data.get('pads') or [])
        except Exception as ex:
            out['pcb_json_error'] = str(ex)[:80]
    p = d / 'ad26_sch_geometry.json'
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding='utf-8', errors='replace'))
            sheets = data.get('sheets') or []
            out['sch_sheets'] = len(sheets)
            out['sch_symbols'] = sum(len(s.get('symbols') or []) for s in sheets)
        except Exception as ex:
            out['sch_json_error'] = str(ex)[:80]
    p = d / 'ad26_compiled_ir.json'
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding='utf-8', errors='replace'))
            sheets = data.get('sheets') or []
            out['ir_sheets'] = len(sheets)
            out['ir_components'] = sum(len(s.get('components') or []) for s in sheets)
        except Exception as ex:
            out['ir_json_error'] = str(ex)[:80]
    return out


def pid_alive(pid):
    try:
        out = subprocess.run(['tasklist', '/FI', 'PID eq %d' % pid, '/NH'],
                             capture_output=True, text=True, encoding='utf-8',
                             errors='replace', timeout=60).stdout or ''
        return str(pid) in out
    except Exception:
        return False


def x2_running():
    try:
        out = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq X2.EXE', '/NH'],
                             capture_output=True, text=True, encoding='utf-8',
                             errors='replace', timeout=60).stdout or ''
        return 'X2.EXE' in out.upper()
    except Exception:
        return False


def acquire_lock():
    if LOCK.exists():
        try:
            pid = int(LOCK.read_text(encoding='utf-8').strip().split(',')[0])
        except Exception:
            pid = -1
        if pid > 0 and pid_alive(pid):
            log('LOCKED by pid %d, abort' % pid)
            return False
        log('stale lock (pid %s), taking over' % pid)
    LOCK.write_text('%d,%s' % (os.getpid(), datetime.datetime.now().isoformat()),
                    encoding='utf-8')
    return True


def ascii_ok(path):
    try:
        path.encode('ascii')
        return True
    except UnicodeEncodeError:
        return False


def write_jobs(boards):
    """写 4 段作业行（工程|OutJob|IR|PcbDoc），缺 PcbDoc 段 Pascal 端会跳过 PCB 几何。"""
    tpl = TEMPLATE.read_text(encoding='utf-8')
    lines = []
    for b in boards:
        prj, pcb = b['prj'], b['pcb']
        if not os.path.isfile(prj):
            log('MISSING_PRJ %s' % b['board_id'])
            continue
        if not os.path.isfile(pcb):
            log('MISSING_PCBDOC %s' % b['board_id'])
            continue
        if '|' in prj or '|' in pcb:
            log('SKIP_PIPE_IN_PATH %s' % b['board_id'])
            continue
        if not ascii_ok(prj) or not ascii_ok(pcb):
            # 作业文件是 ASCII 写出的，非 ASCII 路径会被静默吃掉字符，直接跳过更安全
            log('SKIP_NON_ASCII_PATH %s' % b['board_id'])
            continue
        out_dir = EXPORTS / b['board_id']
        out_dir.mkdir(parents=True, exist_ok=True)
        out_pdf = out_dir / PDF
        out_ir = out_dir / 'ad26_compiled_ir.json'
        out_oj = out_dir / 'batch_job.OutJob'
        oj = (tpl.replace('__OUT_PDF__', str(out_pdf))
                 .replace('__OUT_DIR__', str(out_dir))
                 .replace('__OUT_FILE__', PDF))
        out_oj.write_text(oj, encoding='ascii', errors='ignore')
        lines.append('%s|%s|%s|%s' % (prj, out_oj, out_ir, pcb))
    if not lines:
        log('NO_JOBS')
        return 0
    BACKUPS.mkdir(parents=True, exist_ok=True)
    if JOBS.exists():
        bak = BACKUPS / ('batch_jobs.%s.txt'
                         % datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
        shutil.copy2(JOBS, bak)
    JOBS.write_text('\n'.join(lines) + '\n', encoding='ascii', errors='ignore')
    log('WROTE %d job lines' % len(lines))
    return len(lines)


def run_batch(done_marker='BATCH_DONE'):
    """启动 X2 跑批处理；看门狗在长时间无日志进展时终止（通常是弹窗卡住）。"""
    if RUN_LOG.exists():
        RUN_LOG.unlink()
    cmd = ('"%s" -RScriptingSystem:RunScript(ProjectName="%s"|ProcName="ad26_batch_export.pas>RunBatchExport")'
           % (X2_EXE, PRJSCR))
    log('LAUNCH X2')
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
                txt = RUN_LOG.read_text(encoding='utf-8', errors='replace')
            except OSError:
                time.sleep(1)
                continue
            if len(txt) != last_len:
                last_len = len(txt)
                last_progress = time.time()
            if done_marker in txt:
                done = True
                time.sleep(5)
                break
        if time.time() - last_progress > WATCHDOG_S:
            log('WATCHDOG_TRIGGERED (>%ds no log progress)' % WATCHDOG_S)
            break
        time.sleep(3)

    if proc.poll() is None:
        log('TERMINATING X2')
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
    log('BATCH_FINISHED done=%s elapsed=%.0fs' % (done, time.time() - start))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='最多导出多少块板（0=不限）')
    ap.add_argument('--batch', type=int, default=10, help='每次启动 AD 处理多少块')
    ap.add_argument('--rounds', type=int, default=2, help='未完成的板最多重试几轮')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--kill-existing-x2', action='store_true',
                    help='启动前若 X2 已在运行则先杀掉（确认是自己遗留的再开）')
    args = ap.parse_args()

    culprit_file = HERE / 'watchdog_culprits.txt'
    known_culprits = set()
    if culprit_file.exists():
        known_culprits = {x.strip() for x in culprit_file.read_text(encoding='utf-8', errors='replace').splitlines() if x.strip()}
    boards = load_plan()
    log('plan boards=%d' % len(boards))
    todo, already = [], 0
    for b in boards:
        st, _ = probe(b['board_id'])
        if st == 'ok':
            already += 1
            continue
        if b['board_id'] in known_culprits:
            continue
        if not os.path.isfile(b['prj']) or not os.path.isfile(b['pcb']):
            log('SKIP_FILE_GONE %s' % b['board_id'])
            continue
        todo.append(b)
    if args.limit:
        todo = todo[:args.limit]
    log('todo=%d already_ok=%d' % (len(todo), already))

    if args.dry_run:
        for b in todo:
            st, sizes = probe(b['board_id'])
            log('DRY %s %s %s' % (b['board_id'], st, json.dumps(sizes)))
        return 0
    if not todo:
        log('NOTHING_TO_DO')
        return 0
    if not acquire_lock():
        return 2

    try:
        if x2_running():
            if args.kill_existing_x2:
                subprocess.run(['taskkill', '/F', '/IM', 'X2.EXE'], capture_output=True)
                time.sleep(5)
            else:
                log('X2 already running; abort (stale run -> --kill-existing-x2)')
                return 3

        pending = todo
        for rnd in range(1, args.rounds + 1):
            if not pending:
                break
            log('ROUND %d/%d pending=%d' % (rnd, args.rounds, len(pending)))
            nxt = []
            for i in range(0, len(pending), args.batch):
                chunk = pending[i:i + args.batch]
                log('BATCH %d..%d (%d boards)' % (i + 1, i + len(chunk), len(chunk)))
                active_chunk = list(chunk)
                max_tries = len(chunk) + 1
                tries = 0
                while active_chunk and tries < max_tries:
                    tries += 1
                    if not write_jobs(active_chunk):
                        break
                    done = run_batch()
                    if done:
                        break
                    # Identify the exact culprit board that triggered watchdog so healthy siblings continue!
                    culprit_prj = ''
                    if RUN_LOG.exists():
                        try:
                            for ln in reversed(RUN_LOG.read_text(encoding='utf-8', errors='replace').splitlines()):
                                if 'JOB_OPEN | ' in ln:
                                    culprit_prj = ln.split('JOB_OPEN | ', 1)[1].strip().lower()
                                    break
                        except OSError:
                            pass
                    remaining = []
                    dropped = False
                    for b in active_chunk:
                        st_b, _ = probe(b['board_id'])
                        if st_b == 'ok':
                            continue
                        if not dropped and culprit_prj and b['prj'].strip().lower() == culprit_prj:
                            log('DROP_WATCHDOG_CULPRIT %s' % b['board_id'])
                            with (HERE / 'watchdog_culprits.txt').open('a', encoding='utf-8') as cf:
                                cf.write(b['board_id'] + '\n')
                            dropped = True
                            continue
                        remaining.append(b)
                    if not dropped and remaining:
                        log('DROP_WATCHDOG_FIRST %s' % remaining[0]['board_id'])
                        with (HERE / 'watchdog_culprits.txt').open('a', encoding='utf-8') as cf:
                            cf.write(remaining[0]['board_id'] + '\n')
                        remaining = remaining[1:]
                    active_chunk = remaining
                for b in chunk:
                    st, sizes = probe(b['board_id'])
                    row = dict(board_id=b['board_id'], repo=b.get('repo', ''),
                               license=b.get('license', ''), round=rnd, status=st,
                               sizes=sizes,
                               ts=datetime.datetime.now().isoformat(timespec='seconds'))
                    row.update(summarize(b['board_id']))
                    with RESULTS.open('a', encoding='utf-8') as f:
                        f.write(json.dumps(row, ensure_ascii=False) + '\n')
                    log('RESULT %s %s pcb_comp=%s pads=%s sch_sym=%s'
                        % (b['board_id'], st, row.get('pcb_components'),
                           row.get('pcb_pads'), row.get('sch_symbols')))
                    if st != 'ok':
                        nxt.append(b)
            pending = nxt

        final = {}
        for b in todo:
            st, _ = probe(b['board_id'])
            final[st] = final.get(st, 0) + 1
        summary = dict(ts=datetime.datetime.now().isoformat(timespec='seconds'),
                       plan_boards=len(boards), already_ok=already,
                       attempted=len(todo), final=final)
        SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                           encoding='utf-8')
        log('SUMMARY %s' % json.dumps(summary, ensure_ascii=False))
        return 0
    finally:
        try:
            LOCK.unlink()
        except FileNotFoundError:
            pass


if __name__ == '__main__':
    raise SystemExit(main())
