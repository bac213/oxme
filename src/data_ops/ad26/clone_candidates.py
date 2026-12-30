# -*- coding: utf-8 -*-
r"""把候选工程所在的仓库稀疏克隆到管线既有位置，并生成导出计划。

只取 AD 相关文件（PrjPcb / PcbDoc / SchDoc / SchLib / PcbLib / PrjPcbStructure / OutJob / Harness），
用 --filter=blob:none + sparse-checkout，避免把整仓历史和大附件拉下来。

输出：
  clone_results.jsonl  每个候选工程一行（ok / missing_prj / missing_pcb / clone_failed）
  board_plan.jsonl     可导出板清单（board_id / prj / pcb / repo / license）
  clone.log            进度

运行：python clone_candidates.py [最多克隆多少个仓库]
"""
import json, os, re, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAND = HERE / 'candidates.jsonl'
RESULTS = HERE / 'clone_results.jsonl'
PLAN = HERE / 'board_plan.jsonl'
LOG = HERE / 'clone.log'
REPOS = Path(r'E:\rwkk\tools\pcb-rag-judge-lab\altium_flagships\repos')

PATTERNS = [
    '*.PrjPcb', '*.PRJPCB', '*.PcbDoc', '*.PCBDOC', '*.SchDoc', '*.SCHDOC',
    '*.SchLib', '*.SCHLIB', '*.PcbLib', '*.PCBLIB', '*.PrjPcbStructure',
    '*.OutJob', '*.Harness', '*.Annotation',
]
MIN_FREE_GB = 20.0
TIMEOUT = 900
WORKERS = 4
lock = threading.Lock()


def log(msg):
    line = time.strftime('%H:%M:%S ') + msg
    print(line, flush=True)
    with LOG.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def free_gb():
    try:
        return shutil.disk_usage(str(REPOS)).free / (1024 ** 3)
    except Exception:
        return 999.0


def slug(repo):
    return re.sub(r'[^A-Za-z0-9_]+', '_', repo.replace('/', '__')).strip('_')


def make_board_id(repo, prj):
    stem = Path(prj).stem
    raw = '%s_%s' % (repo.replace('/', '_'), stem)
    s = re.sub(r'[^A-Za-z0-9_]+', '_', raw).strip('_')
    return s[:60]


def git(args, cwd=None):
    env = dict(os.environ)
    env['GIT_LFS_SKIP_SMUDGE'] = '1'
    env['GIT_TERMINAL_PROMPT'] = '0'
    try:
        p = subprocess.run(['git'] + args, cwd=cwd, capture_output=True, text=True,
                           encoding='utf-8', errors='replace', timeout=TIMEOUT, env=env)
        return p.returncode, (p.stdout or ''), (p.stderr or '')
    except subprocess.TimeoutExpired:
        return 124, '', 'timeout'
    except Exception as ex:
        return 125, '', str(ex)


def clone_repo(repo, expected=()):
    """稀疏克隆单个仓库；已克隆过的补跑稀疏检出。返回 (dest, ok, note)。

    expected：仓库内应当存在的相对路径（候选工程的 PrjPcb / PcbDoc）。
    .git_off 存在但文件不全时，说明早先把 .git 改名时它的稀疏检出其实失败了，
    这时把 .git_off 改回 .git 再重跑检出。
    """
    dest = REPOS / slug(repo)
    g, off = dest / '.git', dest / '.git_off'
    if off.exists():
        if all((dest / p).exists() for p in expected):
            return dest, True, 'exists'
        try:
            os.rename(off, g)
        except Exception as ex:
            return dest, False, ('git_restore_failed: %s' % ex)
    fresh = False
    if not g.exists():
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        url = 'https://github.com/%s.git' % repo
        for attempt in (1, 2, 3, 4):
            rc, so, se = git(['clone', '--depth', '1', '--filter=blob:none', '--sparse', url, str(dest)])
            if rc == 0:
                break
            shutil.rmtree(dest, ignore_errors=True)
            time.sleep(10 * attempt)
        else:
            return dest, False, ('clone_failed: ' + (se or '')[:160])
        fresh = True
    # partial clone 下稀疏检出要现拉 blob，这一步最容易因网络失败；
    # 之前失败的仓库其实已经克隆成功，所以这里对已存在 .git 的仓库也要重跑（幂等）。
    for attempt in (1, 2, 3):
        rc, so, se = git(['sparse-checkout', 'set', '--no-cone'] + PATTERNS, cwd=str(dest))
        if rc == 0:
            break
        time.sleep(10 * attempt)
    else:
        return dest, False, ('sparse_failed: ' + (se or '')[:160])
    # AD26 打不开 partial clone 工作区里的工程（.git 在场时 DM_OpenProject 返回 Nil），
    # 检出完成后把 .git 改名规避；后续幂等判断认 .git_off。
    try:
        os.rename(g, off)
    except Exception as ex:
        return dest, False, ('git_rename_failed: %s' % ex)
    return dest, True, 'cloned' if fresh else 'repaired'


def main():
    # 参数：可选的位置参数=最多克隆多少个仓库；--retry-failed=把 clone_failed 的板重新排队
    retry_failed = '--retry-failed' in sys.argv
    nums = [a for a in sys.argv[1:] if a.isdigit()]
    limit = int(nums[0]) if nums else 10 ** 9
    if not CAND.exists():
        log('NO_CANDIDATES')
        return 1
    cands = []
    for line in CAND.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            cands.append(json.loads(line))
        except Exception:
            continue  # 筛选脚本正在追加，半行 JSON 直接跳过
    existing = []
    if RESULTS.exists():
        for line in RESULTS.read_text(encoding='utf-8').splitlines():
            if line.strip():
                try:
                    existing.append(json.loads(line))
                except Exception:
                    continue
    used_ids = set()
    for r in existing:
        if retry_failed and r.get('status') != 'ok':
            continue  # 非 ok 的板（clone_failed / missing_prj / missing_pcb）重新排队，
        used_ids.add(r.get('board_id'))  # board_id 复用原值，方便下游去重
    by_repo = {}
    skipped = 0
    for c in cands:
        if make_board_id(c['repo'], c['prj']) in used_ids:
            skipped += 1
            continue
        by_repo.setdefault(c['repo'], []).append(c)
    repos = sorted(by_repo, key=lambda r: (-len(by_repo[r]), r))[:limit]
    log('candidates=%d already_done=%d repos=%d todo=%d'
        % (len(cands), skipped, len(by_repo), len(repos)))

    plan = {}
    for repo in repos:
        for c in by_repo[repo]:
            bid = make_board_id(repo, c['prj'])
            base, n = bid, 2
            while bid in used_ids:
                bid = '%s_%d' % (base[:56], n)
                n += 1
            used_ids.add(bid)
            plan[(repo, c['prj'])] = bid

    stats = {'ok': 0, 'missing_prj': 0, 'missing_pcb': 0, 'clone_failed': 0, 'repos_ok': 0}

    def work(repo):
        if free_gb() < MIN_FREE_GB:
            log('LOW_DISK stop cloning at %s' % repo)
            return repo, False, 'low_disk'
        expected = [c['prj'] for c in by_repo[repo]] + [c['pcb'] for c in by_repo[repo]]
        dest, ok, note = clone_repo(repo, expected)
        rows = []
        for c in by_repo[repo]:
            bid = plan[(repo, c['prj'])]
            prj = dest / c['prj']
            pcb = dest / c['pcb']
            if not ok:
                st = 'clone_failed'
            elif not prj.is_file():
                st = 'missing_prj'
            elif not pcb.is_file():
                st = 'missing_pcb'
            else:
                st = 'ok'
            rows.append(dict(board_id=bid, repo=repo, license=c.get('license', ''),
                             status=st, note=note,
                             prj=str(prj), pcb=str(pcb),
                             sch_in_dir=c.get('sch_in_dir', 0),
                             repo_pcb=c.get('repo_pcb', 0),
                             disk_kb=c.get('disk_kb', 0)))
        with lock:
            with RESULTS.open('a', encoding='utf-8') as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
            with PLAN.open('a', encoding='utf-8') as f:
                for r in rows:
                    if r['status'] == 'ok':
                        f.write(json.dumps(r, ensure_ascii=False) + '\n')
            for r in rows:
                stats[r['status']] = stats.get(r['status'], 0) + 1
            if ok:
                stats['repos_ok'] += 1
        return repo, ok, note

    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for repo, ok, note in ex.map(work, repos):
            done += 1
            if done % 20 == 0:
                log('progress %d/%d stats=%s free=%.1fGB' % (done, len(repos), json.dumps(stats, ensure_ascii=False), free_gb()))
    log('DONE stats=%s free=%.1fGB' % (json.dumps(stats, ensure_ascii=False), free_gb()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
