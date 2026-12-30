# -*- coding: utf-8 -*-
r"""把枚举到的 .PrjPcb 仓库筛成可导出的候选工程。

三步：
  1. GraphQL 批量（100 个/次）取仓库元信息：许可、是否 fork、是否私有、默认分支、磁盘占用；
  2. 许可白名单（宽松开源）+ 排除 fork / 私有 / 空仓库；
  3. 对通过的仓库拉文件树（recursive），找出同时含 .PrjPcb 与 .PcbDoc 的目录作为候选工程。

输出：
  repo_meta.jsonl    每个仓库一行（含被排除原因）
  candidates.jsonl   每个候选工程一行
  filter.log         进度

运行：python filter_repos.py [最多处理多少个仓库]
"""
import json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ITEMS = HERE / 'gh_prjpcb_items.jsonl'
META = HERE / 'repo_meta.jsonl'
CAND = HERE / 'candidates.jsonl'
LOG = HERE / 'filter.log'

PERMISSIVE = {
    'MIT', 'MIT-0', 'Apache-2.0', 'BSD-2-Clause', 'BSD-3-Clause', '0BSD', 'ISC',
    'Unlicense', 'CC0-1.0', 'Zlib', 'BSL-1.0', 'CERN-OHL-P-2.0',
    'Solderpad-Hardware-0.51', 'Solderpad-Hardware-1.0',
}


def log(msg):
    line = time.strftime('%H:%M:%S ') + msg
    print(line, flush=True)
    with LOG.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def gh_json(args, tries=5):
    """调用 gh 并返回解析后的 JSON；失败退避重试，返回 None 表示放弃。"""
    delay = 4
    for attempt in range(1, tries + 1):
        p = subprocess.run(['gh'] + args, capture_output=True, text=True,
                           encoding='utf-8', errors='replace')
        if p.returncode == 0:
            try:
                return json.loads(p.stdout)
            except Exception as ex:
                log('BADJSON %s %s' % (args[:3], ex))
                time.sleep(delay)
                delay = min(delay * 2, 45)
                continue
        err = (p.stderr or p.stdout or '').strip().replace('\n', ' ')[:180]
        if 'rate limit' in err.lower():
            time.sleep(65)
        else:
            time.sleep(delay)
            delay = min(delay * 2, 45)
    return None


def load_repos():
    """返回 [(repo, node_id, prj_count)]，按工程数降序。"""
    counts, nodes = {}, {}
    if not ITEMS.exists():
        return []
    for line in ITEMS.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        r = d['repo']
        counts[r] = counts.get(r, 0) + 1
        if d.get('node_id'):
            nodes[r] = d['node_id']
    rows = [(r, nodes.get(r, ''), c) for r, c in counts.items()]
    rows.sort(key=lambda x: (-x[2], x[0]))
    return rows


def done_repos():
    done = set()
    if META.exists():
        for line in META.read_text(encoding='utf-8', errors='replace').splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)['repo'])
            except Exception:
                continue  # 被中止时可能留下半行 JSON，跳过后该仓库会重新处理
    return done


def fetch_meta(batch):
    """GraphQL 批量取仓库元信息。batch = [(repo, node_id)]"""
    ids = ', '.join('"%s"' % nid for _, nid in batch if nid)
    q = ('query { nodes(ids: [%s]) { ... on Repository { nameWithOwner isFork isArchived '
         'isPrivate licenseInfo { spdxId } defaultBranchRef { name } diskUsage pushedAt } } }' % ids)
    d = gh_json(['api', 'graphql', '-f', 'query=' + q])
    if not d:
        return {}
    out = {}
    for n in (d.get('data') or {}).get('nodes') or []:
        if not n:
            continue
        out[n.get('nameWithOwner') or ''] = n
    return out


def scan_tree(repo):
    """返回 (dirs, totals, truncated)；dirs[dir] = {'prj':[], 'pcb':[], 'sch':[]}"""
    d = gh_json(['api', 'repos/%s/git/trees/HEAD?recursive=1' % repo])
    if not d:
        return None, None, False
    dirs, tot = {}, {'prj': 0, 'pcb': 0, 'sch': 0}
    for e in d.get('tree') or []:
        if e.get('type') != 'blob':
            continue
        p = e.get('path') or ''
        low = p.lower()
        kind = 'prj' if low.endswith('.prjpcb') else ('pcb' if low.endswith('.pcbdoc') else ('sch' if low.endswith('.schdoc') else None))
        if not kind:
            continue
        tot[kind] += 1
        dd = p.rsplit('/', 1)[0] if '/' in p else ''
        dirs.setdefault(dd, {'prj': [], 'pcb': [], 'sch': []})[kind].append(p)
    return dirs, tot, bool(d.get('truncated'))


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 9
    rows = load_repos()
    done = done_repos()
    todo = [r for r in rows if r[0] not in done][:limit]
    log('repos=%d done=%d todo=%d' % (len(rows), len(done), len(todo)))
    stats = {'ok': 0, 'no_license': 0, 'non_permissive': 0, 'fork': 0, 'private': 0,
             'empty': 0, 'tree_fail': 0, 'no_pcb': 0, 'candidates': 0}
    i = 0
    while i < len(todo):
        batch = todo[i:i + 100]
        i += 100
        meta = fetch_meta([(r, nid) for r, nid, _ in batch])
        for repo, nid, cnt in batch:
            m = meta.get(repo)
            if m is None:
                d = gh_json(['api', 'repos/%s' % repo])
                if not d:
                    stats['tree_fail'] += 1
                    continue
                m = {'nameWithOwner': repo, 'isFork': d.get('fork'), 'isArchived': d.get('archived'),
                     'isPrivate': d.get('private'), 'licenseInfo': {'spdxId': (d.get('license') or {}).get('spdx_id')},
                     'defaultBranchRef': {'name': d.get('default_branch')}, 'diskUsage': (d.get('size') or 0) * 1024,
                     'pushedAt': d.get('pushed_at')}
            lic = ((m.get('licenseInfo') or {}).get('spdxId')) or ''
            rec = {'repo': repo, 'license': lic, 'prj_files': cnt,
                   'fork': bool(m.get('isFork')), 'archived': bool(m.get('isArchived')),
                   'private': bool(m.get('isPrivate')),
                   'branch': (m.get('defaultBranchRef') or {}).get('name') or '',
                   'disk_kb': m.get('diskUsage') or 0, 'pushed_at': m.get('pushedAt') or '',
                   'status': '', 'boards': 0}
            reason = None
            if rec['private']:
                reason = 'private'
            elif rec['fork']:
                reason = 'fork'
            elif not lic:
                reason = 'no_license'
            elif lic not in PERMISSIVE:
                reason = 'non_permissive'
            elif not rec['branch']:
                reason = 'empty'
            if reason:
                rec['status'] = reason
                stats[reason] += 1
                with META.open('a', encoding='utf-8') as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                continue
            dirs, tot, trunc = scan_tree(repo)
            if dirs is None:
                rec['status'] = 'tree_fail'
                stats['tree_fail'] += 1
                with META.open('a', encoding='utf-8') as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                continue
            cands = [(dd, v) for dd, v in dirs.items() if v['prj'] and v['pcb']]
            rec['boards'] = len(cands)
            rec['repo_pcb'] = tot['pcb']
            rec['repo_prj'] = tot['prj']
            rec['repo_sch'] = tot['sch']
            rec['truncated'] = trunc
            rec['status'] = 'ok' if cands else 'no_pcb'
            stats['ok' if cands else 'no_pcb'] += 1
            with META.open('a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            if cands:
                with CAND.open('a', encoding='utf-8') as f:
                    for dd, v in cands:
                        f.write(json.dumps({'repo': repo, 'license': lic, 'branch': rec['branch'],
                                            'dir': dd, 'prj': v['prj'][0], 'pcb': v['pcb'][0],
                                            'pcb_in_dir': len(v['pcb']), 'sch_in_dir': len(v['sch']),
                                            'repo_pcb': tot['pcb'], 'repo_prj': tot['prj'],
                                            'repo_sch': tot['sch'], 'disk_kb': rec['disk_kb'],
                                            'truncated': trunc}, ensure_ascii=False) + '\n')
                stats['candidates'] += len(cands)
        log('progress %d/%d stats=%s' % (min(i, len(todo)), len(todo), json.dumps(stats, ensure_ascii=False)))
        time.sleep(1.0)
    log('DONE stats=%s' % json.dumps(stats, ensure_ascii=False))


if __name__ == '__main__':
    main()
