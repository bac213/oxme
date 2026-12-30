import json, os, subprocess, time, collections
BASE = 'E:/rwkk/tools/pcb-foundation/expansion/jlc_scale'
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
rows = [json.loads(l) for l in open(BASE + '/repo_meta.jsonl', encoding='utf-8') if l.strip()]
ok = [r for r in rows if r['status'] == 'ok']
print('ok repos:', len(ok))
cands = []
fails = []
for r in ok:
    t = gh_json(['api', 'repos/' + r['repo'] + '/git/trees/HEAD?recursive=1'])
    if t is None:
        fails.append(r['repo']); continue
    paths = [x['path'] for x in t.get('tree', []) if x.get('type') == 'blob']
    low = {p.lower(): p for p in paths}
    roots = sorted(set(os.path.dirname(p) for p in paths if p.lower().endswith('.eprj3')))
    for D in roots:
        pre = (D + '/') if D else ''
        pcbs = [p for p in paths if p.lower().startswith(pre.lower() + 'pcb/') and p.lower().endswith('.epcb2')]
        schs = [p for p in paths if p.lower().startswith(pre.lower() + 'sch/') and p.lower().endswith('.esch2')]
        prjs = [p for p in paths if os.path.dirname(p) == D and p.lower().endswith('.eprj3')]
        if pcbs and prjs:
            cands.append({'repo': r['repo'], 'license': r['license'], 'dir': D, 'format': 'eprj3',
                          'prj': prjs[0], 'pcb': pcbs[0], 'n_pcb': len(pcbs), 'n_sch_sheets': len(schs),
                          'truncated': bool(t.get('truncated'))})
    legacy_dirs = collections.defaultdict(lambda: {'pcb': [], 'sch': []})
    for p in paths:
        lp = p.lower()
        if lp.endswith('.epcb'):
            legacy_dirs[os.path.dirname(p)]['pcb'].append(p)
        elif lp.endswith('.esch'):
            legacy_dirs[os.path.dirname(p)]['sch'].append(p)
    for D, v in legacy_dirs.items():
        if v['pcb'] and v['sch']:
            cands.append({'repo': r['repo'], 'license': r['license'], 'dir': D, 'format': 'legacy_epcb_esch',
                          'prj': None, 'pcb': v['pcb'][0], 'n_pcb': len(v['pcb']), 'n_sch_sheets': len(v['sch']),
                          'truncated': bool(t.get('truncated'))})
    time.sleep(1)
with open(BASE + '/candidates.jsonl', 'w', encoding='utf-8') as f:
    for c in cands:
        f.write(json.dumps(c, ensure_ascii=False) + '\n')
print('tree fails:', fails)
print('CANDIDATES total:', len(cands), 'in repos:', len(set(c['repo'] for c in cands)))
print('by format:', dict(collections.Counter(c['format'] for c in cands)))
byrepo = collections.Counter(c['repo'] for c in cands)
print('top repos:', byrepo.most_common(15))
print('with sch sheets:', sum(1 for c in cands if c['n_sch_sheets'] > 0), '/', len(cands))
print('total sch sheets:', sum(c['n_sch_sheets'] for c in cands))
print('total pcb files:', sum(c['n_pcb'] for c in cands))
for c in cands[:25]:
    print('  ', c['repo'], '|', c['license'], '|', c['format'], '|', c['dir'] or '<root>', '| pcb', c['n_pcb'], '| sch', c['n_sch_sheets'])
