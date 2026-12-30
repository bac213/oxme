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
    print(repo, 'sparse set:', ok, err[:200] if not ok else '')
    # force materialize: reset index to HEAD then checkout -f the dirs
    ok, err = run(['git', 'reset', '--hard', 'HEAD'], cwd=target)
    print('   reset --hard:', ok, err[:200] if not ok else '')
    ok, err = run(['git', 'checkout', '-f', 'HEAD', '--'] + dirs, cwd=target)
    print('   checkout -f:', ok, err[:240] if not ok else '')
    for x in items:
        c = cands[x['board_id']]
        pcb_abs = os.path.join(target, c['pcb'].replace('/', os.sep))
        st = 'ok' if os.path.exists(pcb_abs) else 'missing_pcb'
        print('   ', x['board_id'], st)
        if st == 'ok':
            appended.append({'board_id': x['board_id'], 'repo': repo, 'dir': x['dir'], 'license': x['license'],
                             'format': x['format'], 'pcb': c.get('pcb'), 'n_pcb': c['n_pcb'],
                             'n_sch_sheets': c['n_sch_sheets'], 'status': 'ok', 'note': 'sparse repair v2'})
with open(BASE + '/clone_results.jsonl', 'a', encoding='utf-8') as f:
    for a in appended:
        f.write(json.dumps(a, ensure_ascii=False) + '\n')
print('repaired:', len(appended))
allrows = [json.loads(l) for l in open(BASE + '/clone_results.jsonl', encoding='utf-8') if l.strip()]
last = {}
for r in allrows:
    last[r['board_id']] = r
stat = {}
for r in last.values():
    stat[r['status']] = stat.get(r['status'], 0) + 1
print('FINAL status:', stat)
