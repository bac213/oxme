import json, os, collections, datetime
BASE = 'E:/rwkk/tools/pcb-foundation/expansion/jlc_scale'
REPOS = BASE + '/repos'
def parse_records(path):
    docs = collections.Counter(); types = collections.Counter(); empty = collections.Counter(); bad = 0; cur = None
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            s = line.strip()
            if not s: continue
            if '||' not in s: bad += 1; continue
            h, _, rest = s.partition('||')
            rest = rest.rstrip('|')
            try:
                hj = json.loads(h)
            except Exception:
                bad += 1; continue
            t = hj.get('type')
            if rest == '':
                empty[(cur, t)] += 1; continue
            try:
                pj = json.loads(rest)
            except Exception:
                bad += 1; continue
            if t == 'DOCHEAD':
                cur = pj.get('docType'); docs[cur] += 1
            types[(cur, t)] += 1
    return docs, types, empty, bad
rows = [json.loads(l) for l in open(BASE + '/clone_results.jsonl', encoding='utf-8') if l.strip()]
last = {}
for r in rows: last[r['board_id']] = r
ok = [r for r in last.values() if r['status'] == 'ok']
# debug a sch file
dbg = 0
for r in ok:
    root = os.path.join(REPOS, r['repo'].replace('/', '__'), (r['dir'] or '.').replace('/', os.sep))
    for rt, dns, fns in os.walk(root):
        for fn in fns:
            if fn.lower().endswith('.esch2') and dbg < 1:
                docs, types, empty, bad = parse_records(os.path.join(rt, fn))
                print('=== SCH SAMPLE', r['board_id'], fn, 'docs', dict(docs), 'bad', bad)
                print('   types', [(k[1], v) for k, v in types.most_common(18)])
                dbg += 1
                break
        if dbg: break
    if dbg: break
out = []
for r in ok:
    root = os.path.join(REPOS, r['repo'].replace('/', '__'), (r['dir'] or '.').replace('/', os.sep))
    pcb_files = []; sch_files = []
    for rt, dns, fns in os.walk(root):
        for fn in fns:
            low = fn.lower()
            if low.endswith('.epcb2'): pcb_files.append(os.path.join(rt, fn))
            elif low.endswith('.esch2'): sch_files.append(os.path.join(rt, fn))
    pcb = collections.Counter(); sch = collections.Counter(); bad = 0
    pcb_docs = 0; sch_docs = 0
    for p in pcb_files:
        docs, types, empty, b = parse_records(p)
        bad += b
        for (dt, t), c in types.items():
            if dt == 'PCB': pcb[t] += c
        pcb_docs += sum(1 for d in docs if d == 'PCB') or (1 if 'PCB' in docs else 0)
    for p in sch_files:
        docs, types, empty, b = parse_records(p)
        bad += b
        for (dt, t), c in types.items():
            if dt and ('SCH' in str(dt) or dt == 'SCH_PAGE'): sch[t] += c
        sch_docs += sum(c for d, c in docs.items() if d and 'SCH' in str(d))
    rec = {'board_id': r['board_id'], 'repo': r['repo'], 'license': r['license'], 'dir': r['dir'], 'format': r['format'],
           'n_pcb_files': len(pcb_files), 'n_sch_files': len(sch_files), 'bad_lines': bad,
           'pcb_components': pcb.get('COMPONENT', 0), 'pcb_pads': pcb.get('PAD_NET', 0), 'pcb_tracks': pcb.get('LINE', 0),
           'pcb_vias': pcb.get('VIA', 0), 'pcb_fills': pcb.get('FILL', 0), 'pcb_nets': pcb.get('NET', 0),
           'pcb_layers': pcb.get('LAYER', 0), 'pcb_size': sum(os.path.getsize(p) for p in pcb_files),
           'sch_components': sch.get('COMPONENT', 0), 'sch_wires': sch.get('WIRE', 0),
           'sch_netlabels': sch.get('NETLABEL', 0), 'sch_size': sum(os.path.getsize(p) for p in sch_files)}
    out.append(rec)
with open(BASE + '/jlc_profile.jsonl', 'w', encoding='utf-8') as f:
    for rec in out:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
print('profiled', len(out))
print('sample:', json.dumps(out[0], ensure_ascii=False))
sorted_out = sorted(out, key=lambda x: -x['pcb_components'])
for rec in sorted_out[:20]:
    print('%-52s comp=%-4d pads=%-5d tracks=%-5d vias=%-4d nets=%-4d sch_comp=%-4d sch_wire=%-4d' % (
        rec['board_id'][:52], rec['pcb_components'], rec['pcb_pads'], rec['pcb_tracks'], rec['pcb_vias'], rec['pcb_nets'], rec['sch_components'], rec['sch_wires']))
