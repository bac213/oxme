import json, os, subprocess, time, collections
BASE = 'E:/rwkk/tools/pcb-foundation/expansion/jlc_scale'
WHITE = {'MIT','MIT-0','Apache-2.0','BSD-2-Clause','BSD-3-Clause','0BSD','ISC','Unlicense',
         'CC0-1.0','Zlib','BSL-1.0','CERN-OHL-P-2.0','Solderpad-Hardware-0.51','Solderpad-Hardware-1.0'}
def gh_json(args, tries=4):
    for a in range(tries):
        p = subprocess.run(['gh'] + args, capture_output=True, text=True, encoding='utf-8', errors='replace')
        if p.returncode == 0 and p.stdout:
            try:
                return json.loads(p.stdout)
            except Exception:
                pass
        time.sleep(4)
    return None
repos = []
for line in open(BASE + '/gh_jlc_repos.txt', encoding='utf-8'):
    line = line.rstrip('\n')
    if not line:
        continue
    parts = line.split('\t')
    repos.append((parts[0], parts[1] if len(parts) > 1 else ''))
print('repos to check:', len(repos))
meta = {}
for i in range(0, len(repos), 100):
    batch = repos[i:i+100]
    ids = [n for _, n in batch if n]
    q = 'query { nodes(ids: [' + ','.join('"%s"' % x for x in ids) + ']) { ... on Repository { nameWithOwner isFork isArchived isPrivate licenseInfo { spdxId } defaultBranchRef { name } diskUsage pushedAt } } }'
    d = gh_json(['api', 'graphql', '-f', 'query=' + q])
    if d is None:
        print('GRAPHQL FAILED batch', i); continue
    for n in (d.get('data') or {}).get('nodes') or []:
        if not n:
            continue
        meta[n['nameWithOwner']] = n
    time.sleep(2)
print('meta fetched:', len(meta))
rows = []
for full, nid in repos:
    m = meta.get(full)
    if m is None:
        rows.append({'repo': full, 'status': 'meta_failed'}); continue
    lic = (m.get('licenseInfo') or {}).get('spdxId')
    if m.get('isPrivate'):
        st = 'private'
    elif m.get('isFork'):
        st = 'fork'
    elif lic is None:
        st = 'no_license'
    elif lic in WHITE:
        st = 'ok'
    else:
        st = 'non_permissive'
    rows.append({'repo': full, 'status': st, 'license': lic, 'archived': m.get('isArchived'),
                 'branch': (m.get('defaultBranchRef') or {}).get('name'), 'disk_kb': m.get('diskUsage')})
with open(BASE + '/repo_meta.jsonl', 'w', encoding='utf-8') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('license status:', dict(collections.Counter(r['status'] for r in rows)))
print('ok licenses:', dict(collections.Counter(r.get('license') for r in rows if r['status'] == 'ok')))
print('non_permissive licenses:', dict(collections.Counter(r.get('license') for r in rows if r['status'] == 'non_permissive')))
cands = []
for r in rows:
    if r['status'] != 'ok':
        continue
    t = gh_json(['api', 'repos/' + r['repo'] + '/git/trees/HEAD?recursive=1'])
    if t is None:
        print('TREE FAIL', r['repo']); continue
    paths = [x['path'] for x in t.get('tree', []) if x.get('type') == 'blob']
    bydir = collections.defaultdict(list)
    for p in paths:
        bydir[os.path.dirname(p)].append(p)
    for d, files in bydir.items():
        low = [f.lower() for f in files]
        has_eprj3 = any(f.endswith('.eprj3') for f in low)
        has_epcb2 = any(f.endswith('.epcb2') for f in low)
        if has_eprj3 and has_epcb2:
            cands.append({'repo': r['repo'], 'license': r['license'], 'dir': d,
                          'format': 'eprj3', 'prj': [f for f in files if f.lower().endswith('.eprj3')][0],
                          'pcb': [f for f in files if f.lower().endswith('.epcb2')][0],
                          'n_esch2': sum(1 for f in low if f.endswith('.esch2')),
                          'n_epcb2': sum(1 for f in low if f.endswith('.epcb2'))})
    time.sleep(1)
with open(BASE + '/candidates.jsonl', 'w', encoding='utf-8') as f:
    for c in cands:
        f.write(json.dumps(c, ensure_ascii=False) + '\n')
print('candidate projects (dir with .eprj3 + .epcb2):', len(cands), 'in', len(set(c['repo'] for c in cands)), 'repos')
