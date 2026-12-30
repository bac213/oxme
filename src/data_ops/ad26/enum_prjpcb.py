# -*- coding: utf-8 -*-
r"""枚举 GitHub 上所有 .PrjPcb 文件。

代码搜索只索引文本文件：.PrjPcb 是 INI 文本所以能全量搜到，.PcbDoc/.SchDoc 是 OLE 二进制基本不进索引
（实测：搜到的 836 个 PcbDoc 严重漏计，文件树核对证实不在搜索结果里的仓库照样有 PcbDoc）。

用 size: 分区把 16704 个结果切开（单次查询上限 1000 条），逐页抓取，写入 gh_prjpcb_items.jsonl。
搜索 API 限速 10 次/分钟，脚本自带节流、重试与断点续跑。

运行：python enum_prjpcb.py
"""
import json, math, re, subprocess, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'gh_prjpcb_items.jsonl'
LOG = HERE / 'enum.log'
Q = 'extension:PrjPcb'
SLEEP = 6.2
seen = set()
calls = 0


def log(msg):
    line = time.strftime('%H:%M:%S ') + msg
    print(line, flush=True)
    with LOG.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def gh(q, page, per_page=100):
    """返回 (total_count, items)；网络或限速失败时退避重试。"""
    global calls
    delay = 5
    for attempt in range(1, 8):
        calls += 1
        p = subprocess.run(['gh', 'api', '-X', 'GET', 'search/code',
                            '-f', 'q=' + q, '-f', 'per_page=%d' % per_page,
                            '-f', 'page=%d' % page],
                           capture_output=True, text=True,
                           encoding='utf-8', errors='replace')
        if p.returncode == 0:
            try:
                d = json.loads(p.stdout)
            except Exception as ex:
                log('BADJSON %s page=%d %s' % (q, page, ex))
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            time.sleep(SLEEP)
            return int(d.get('total_count') or 0), d.get('items') or []
        err = (p.stderr or p.stdout or '').strip().replace('\n', ' ')[:200]
        log('RETRY %s page=%d attempt=%d err=%s' % (q, page, attempt, err))
        if 'rate limit' in err.lower():
            time.sleep(65)
        else:
            time.sleep(delay)
            delay = min(delay * 2, 60)
    log('GIVEUP %s page=%d' % (q, page))
    return None, []


def save(items):
    n = 0
    with OUT.open('a', encoding='utf-8') as f:
        for it in items:
            repo = (it.get('repository') or {}).get('full_name') or ''
            path = it.get('path') or ''
            key = (repo, path)
            if not repo or not path or key in seen:
                continue
            seen.add(key)
            f.write(json.dumps({'repo': repo,
                                'node_id': (it.get('repository') or {}).get('node_id') or '',
                                'path': path}, ensure_ascii=False) + '\n')
            n += 1
    return n


DONE = set()


def done_ranges():
    """从 enum.log 里读出已经抓完的叶子分区，重启时直接跳过（省搜索配额）。"""
    done = set()
    if LOG.exists() and OUT.exists():
        for line in LOG.read_text(encoding='utf-8', errors='replace').splitlines():
            m = re.search(r'RETRY|BADJSON|GIVEUP', line)
            if m:
                continue
            m = re.search(r'RANGE (\d+)\.\.(\d+) total=', line)
            if m:
                done.add((int(m.group(1)), int(m.group(2))))
    return done


def walk(lo, hi):
    if (lo, hi) in DONE:
        return
    q = '%s size:%d..%d' % (Q, lo, hi)
    total, items = gh(q, 1)
    if total is None or total == 0:
        return
    if total <= 1000 or lo >= hi:
        got = save(items)
        pages = min(10, math.ceil(total / 100))
        for pg in range(2, pages + 1):
            t2, it2 = gh(q, pg)
            if t2 is None:
                break
            got += save(it2)
        log('RANGE %d..%d total=%d saved=%d cum=%d calls=%d' % (lo, hi, total, got, len(seen), calls))
    else:
        mid = (lo + hi) // 2
        walk(lo, mid)
        walk(mid + 1, hi)


def main():
    if OUT.exists():
        for line in OUT.read_text(encoding='utf-8').splitlines():
            if line.strip():
                d = json.loads(line)
                seen.add((d['repo'], d['path']))
        log('RESUME with %d items' % len(seen))
    global DONE
    DONE = done_ranges()
    log('SKIP_DONE_RANGES=%d' % len(DONE))
    for lo, hi in ((0, 2000), (2001, 5000), (5001, 10000), (10001, 20000),
                   (20001, 50000), (50001, 100000), (100001, 1000000),
                   (1000001, 100000000)):
        walk(lo, hi)
    log('DONE items=%d calls=%d' % (len(seen), calls))


if __name__ == '__main__':
    main()
