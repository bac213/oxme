import json, os, subprocess, time
BASE = 'E:/rwkk/tools/pcb-foundation/expansion/jlc_scale'
REPOS = BASE + '/repos'
target = os.path.join(REPOS, 'anirudh12032008__macropad')
lock = os.path.join(target, '.git', 'index.lock')
print('lock exists:', os.path.exists(lock))
if os.path.exists(lock):
    try:
        os.remove(lock); print('removed lock')
    except Exception as e:
        print('remove lock failed:', e)
def run(args, cwd=None, tries=3):
    last=''
    for a in range(tries):
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, encoding='utf-8', errors='replace')
        if p.returncode == 0: return True, p.stdout
        last = (p.stderr or '')[:300]; time.sleep(4)
    return False, last
ok, e = run(['git', 'sparse-checkout', 'set', '--no-cone', '/PCB/'], cwd=target)
print('sparse set:', ok, e[:160] if not ok else '')
ok, e = run(['git', 'reset', '--hard', 'HEAD'], cwd=target)
print('reset:', ok, e[:160] if not ok else '')
pcb = os.path.join(target, 'PCB', 'PCB1.epcb')
print('pcb exists:', os.path.exists(pcb))
if os.path.exists(pcb):
    with open(BASE + '/clone_results.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps({'board_id': 'anirudh12032008/macropad::PCB', 'repo': 'anirudh12032008/macropad', 'dir': 'PCB',
                            'license': 'MIT', 'format': 'legacy_epcb_esch', 'pcb': 'PCB/PCB1.epcb', 'n_pcb': 1,
                            'n_sch_sheets': 1, 'status': 'ok', 'note': 'sparse repair v3'}, ensure_ascii=False) + '\n')
rows = [json.loads(l) for l in open(BASE + '/clone_results.jsonl', encoding='utf-8') if l.strip()]
last = {}
for r in rows: last[r['board_id']] = r
import collections
print('FINAL:', dict(collections.Counter(r['status'] for r in last.values())))
