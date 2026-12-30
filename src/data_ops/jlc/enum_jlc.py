import json, os, subprocess, time
BASE = 'E:/rwkk/tools/pcb-foundation/expansion/jlc_scale'
os.makedirs(BASE, exist_ok=True)
QUERIES = ['extension:eprj3', 'extension:epcb2', 'extension:esch2', 'extension:epcb', 'extension:esch']
def gh(args):
    for attempt in range(4):
        p = subprocess.run(['gh'] + args, capture_output=True, text=True, encoding='utf-8', errors='replace')
        if p.returncode == 0 and p.stdout:
            try:
                return json.loads(p.stdout)
            except Exception:
                pass
        time.sleep(5)
    return None
items = []
for q in QUERIES:
    page = 1
    while page <= 10:
        d = gh(['api', '-X', 'GET', 'search/code', '-f', 'q=' + q, '-f', 'per_page=100', '-f', 'page=' + str(page)])
        if d is None:
            print(q, 'page', page, 'FAILED'); break
        res = d.get('items', [])
        print(q, 'page', page, 'items', len(res), 'total', d.get('total_count'))
        for it in res:
            r = it.get('repository', {})
            items.append({'query': q, 'repo': r.get('full_name'), 'node_id': r.get('node_id'),
                          'path': it.get('path'), 'sha': it.get('sha'), 'size': it.get('size')})
        if len(res) < 100:
            break
        page += 1
        time.sleep(3)
    time.sleep(3)
with open(BASE + '/gh_jlc_items.jsonl', 'w', encoding='utf-8') as f:
    for it in items:
        f.write(json.dumps(it, ensure_ascii=False) + '\n')
repos = {}
for it in items:
    if it['repo']:
        repos.setdefault(it['repo'], it['node_id'])
with open(BASE + '/gh_jlc_repos.txt', 'w', encoding='utf-8') as f:
    for r, nid in sorted(repos.items()):
        f.write(r + '\t' + (nid or '') + '\n')
print('TOTAL items', len(items), 'unique repos', len(repos))
