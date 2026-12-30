import json, os, subprocess, time
BASE = 'E:/rwkk/tools/pcb-foundation/expansion/jlc_scale'
REPOS = BASE + '/repos'
def run(args, cwd=None, tries=3):
    last = ''
    for a in range(tries):
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, encoding='utf-8', errors='replace')
        if p.returncode == 0:
            return True, p.stdout
        last = (p.stderr or '')[:400]
        time.sleep(6 * (a + 1))
    return False, last
rows = [json.loads(l) for l in open(BASE + '/clone_results.jsonl', encoding='utf-8') if l.strip()]
last = {}
for r in rows:
    last[r['board_id']] = r
bad = [r for r in last.values() if r['status'] != 'ok']
print('to repair:', len(bad))
byrepo = {}
for r in bad:
    byrepo.setdefault(r['repo'], []).append(r)
cands = {}
for l in open(BASE + '/candidates.jsonl', encoding='utf-8'):
    if l.strip():
        c = json.loads(l)
        cands[c['repo'] + '::' + (c['dir'] or '<root>')] = c
appended = []
for repo, items in byrepo.items():
    target = os.path.join(REPOS, repo.replace('/', '__'))
    dirs = sorted(set(x['dir'] for x in items if x['dir']))
    ok, err = run(['git', 'sparse-checkout', 'set', '--no-cone'] + ['/' + d + '/' for d in dirs], cwd=target)
    print(repo, 'sparse set:', ok, err[:160] if not ok else '')
    if not ok:
        run(['git', 'sparse-checkout', 'init', '--no-cone'], cwd=target)
        ok, err = run(['git', 'sparse-checkout', 'set', '--no-cone'] + ['/' + d + '/' for d in dirs], cwd=target)
        print('   retry:', ok, err[:160] if not ok else '')
    for x in items:
        c = cands[x['board_id']]
        pcb_abs = os.path.join(target, c['pcb'].replace('/', os.sep))
        st = 'ok' if os.path.exists(pcb_abs) else 'missing_pcb'
        print('   ', x['board_id'], st)
        if st == 'ok':
            appended.append({'board_id': x['board_id'], 'repo': repo, 'dir': x['dir'], 'license': x['license'],
                             'format': x['format'], 'pcb': c.get('pcb'), 'n_pcb': c['n_pcb'],
                             'n_sch_sheets': c['n_sch_sheets'], 'status': 'ok', 'note': 'sparse repair'})
with open(BASE + '/clone_results.jsonl', 'a', encoding='utf-8') as f:
    for a in appended:
        f.write(json.dumps(a, ensure_ascii=False) + '\n')
print('repaired:', len(appended))
# final verify all ok rows exist on disk
allrows = [json.loads(l) for l in open(BASE + '/clone_results.jsonl', encoding='utf-8') if l.strip()]
last = {}
for r in allrows:
    last[r['board_id']] = r
okc = 0; miss = []
for bid, r in last.items():
    if r['status'] == 'ok':
        t = os.path.join(REPOS, r['repo'].replace('/', '__'))
        if os.path.exists(os.path.join(t, r['pcb'].replace('/', os.sep))):
            okc += 1
        else:
            miss.append(bid)
print('FINAL ok verified on disk:', okc, '/', sum(1 for r in last.values() if r['status'] == 'ok'), 'missing:', miss[:10])
