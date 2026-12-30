# -*- coding: utf-8 -*-
r"""把本轮新板的 repo / license 汇总成提取器可读的 provenance 文件。

来源：export_results.jsonl（每板带 repo / license，来自克隆阶段的许可白名单）与
clone_results.jsonl（补齐 export_results 里缺的字段）。每块板取最后一次记录。

输出：new_boards_provenance.json（list[{board_id, repo, license}]）
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPORT_RESULTS = HERE / 'export_results.jsonl'
CLONE_RESULTS = HERE / 'clone_results.jsonl'
OUT = HERE / 'new_boards_provenance.json'


def read_rows(path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def main():
    by_id = {}
    for r in read_rows(CLONE_RESULTS):
        bid = r.get('board_id')
        if bid:
            by_id.setdefault(bid, {})['repo'] = r.get('repo', '')
            by_id.setdefault(bid, {})['license'] = r.get('license', '')
    for r in read_rows(EXPORT_RESULTS):
        bid = r.get('board_id')
        if not bid:
            continue
        cur = by_id.setdefault(bid, {})
        if r.get('repo'):
            cur['repo'] = r['repo']
        if r.get('license'):
            cur['license'] = r['license']
    out = [dict(board_id=bid, repo=v.get('repo', ''), license=v.get('license', ''))
           for bid, v in sorted(by_id.items())]
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    missing = [r['board_id'] for r in out if not r['repo'] or not r['license']]
    print('boards=%d missing_provenance=%d -> %s' % (len(out), len(missing), OUT))
    if missing:
        print('MISSING %s' % missing[:10])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
