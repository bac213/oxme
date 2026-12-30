import json, os, subprocess, time, sys
BASE = 'E:/rwkk/tools/pcb-foundation/expansion/jlc_scale'
REPOS = BASE + '/repos'
os.makedirs(REPOS, exist_ok=True)
def run(args, cwd=None, tries=3):
    for a in range(tries):
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, encoding='utf-8', errors='replace')
        if p.returncode == 0:
            return True, p.stdout
        time.sleep(5 * (a + 1))
    return False, (p.stderr or '')[:300]
cands = [json.loads(l) for l in open(BASE + '/candidates.jsonl', encoding='utf-8') if l.strip()]
byrepo = {}
for c in cands:
    byrepo.setdefault(c['repo'], []).append(c)
print('repos to clone:', len(byrepo), 'projects:', len(cands), flush=True)
res_path = BASE + '/clone_results.jsonl'
done = set()
if os.path.exists(res_path):
    for l in open(res_path, encoding='utf-8'):
        if l.strip():
            done.add(json.loads(l)['board_id'])
for i, (repo, items) in enumerate(sorted(byrepo.items()), 1):
    target = os.path.join(REPOS, repo.replace('/', '__'))
    for c in items:
        bid = repo + '::' + (c['dir'] or '<root>')
        if bid in done:
            continue
        status = 'clone_failed'
        note = ''
        pcb_abs = os.path.join(target, c['pcb'].replace('/', os.sep)) if c.get('pcb') else None
        if os.path.exists(pcb_abs or ''):
            status = 'ok'; note = 'already present'
        else:
            if not os.path.isdir(os.path.join(target, '.git')):
                ok, err = run(['git', 'clone', '--depth', '1', '--filter=blob:none', '--sparse',
                               'https://github.com/' + repo + '.git', target])
                if not ok:
                    note = 'clone: ' + err
            if os.path.isdir(target):
                dirs = sorted(set(x['dir'] for x in items))
                if '' in dirs:
                    ok, err = run(['git', 'sparse-checkout', 'disable'], cwd=target)
                    if not ok:
                        note = 'sparse disable: ' + err
                else:
                    pats = ['/' + d + '/' for d in dirs]
                    ok, err = run(['git', 'sparse-checkout', 'set', '--no-cone'] + pats, cwd=target)
                    if not ok:
                        note = 'sparse set: ' + err
                if os.path.exists(pcb_abs or ''):
                    status = 'ok'; note = ''
                else:
                    ok2, err2 = run(['git', 'sparse-checkout', 'disable'], cwd=target)
                    if os.path.exists(pcb_abs or ''):
                        status = 'ok'; note = 'full checkout fallback'
                    else:
                        status = 'missing_pcb'; note = (note + ' | ' + err2)[:300]
        with open(res_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps({'board_id': bid, 'repo': repo, 'dir': c['dir'], 'license': c['license'],
                                'format': c['format'], 'pcb': c.get('pcb'), 'n_pcb': c['n_pcb'],
                                'n_sch_sheets': c['n_sch_sheets'], 'status': status, 'note': note},
                               ensure_ascii=False) + '\n')
        print('[%d/%d]' % (i, len(byrepo)), repo, '|', c['dir'] or '<root>', '|', status, note[:120], flush=True)
print('DONE', flush=True)
