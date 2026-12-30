import json, collections, os
BASE = 'E:/rwkk/tools/pcb-foundation/expansion/jlc_scale'
rows = [json.loads(l) for l in open(BASE + '/jlc_profile.jsonl', encoding='utf-8') if l.strip()]
AGENT_REPO = ['agent','guard','polish','gatepilot','fit-agent','physpcb','pinbridge','boardbringup','wish-eda','easyboard','pogoforge','easyeda-viewer','layout-polish','circuitguard','dfm-guard','jlc-pcb-fit']
FIX_DIR = ['fixtures','samples','examples','cases','benchmarks','tests','demo','submission','evidence']
def is_fixture(r):
    rp = r['repo'].lower(); d = (r['dir'] or '').lower()
    return any(k in rp for k in AGENT_REPO) or any('/' + k in '/' + d or d.startswith(k) or ('/' + k + '/') in ('/' + d + '/') for k in FIX_DIR)
def fp(r):
    return (r['pcb_components'], r['pcb_pads'], r['pcb_tracks'], r['pcb_vias'], r['pcb_nets'])
groups = collections.defaultdict(list)
for r in rows: groups[fp(r)].append(r)
def pref(r):
    return (0 if is_fixture(r) else 1, 1 if r['sch_components'] > 0 else 0, r['sch_components'], r['pcb_size'])
reps = []
for k, v in groups.items():
    best = sorted(v, key=pref, reverse=True)[0]
    r = dict(best); r['dup_count'] = len(v); r['dup_ids'] = [x['board_id'] for x in v]; r['fixture'] = is_fixture(best)
    reps.append(r)
def cls(r):
    c = r['pcb_components']; t = r['pcb_tracks']; v = r['pcb_vias']; n = r['pcb_nets']; s = r['sch_components']
    if c < 10: return 'D_tiny'
    if c > 400: return 'E_huge'
    if s <= 0: return 'C_no_sch'
    if t <= 0 or n < 5: return 'C_no_route'
    if c >= 20 and n >= 10 and t >= 50 and v >= 10: return 'A_high'
    return 'B_good'
for r in reps: r['verdict'] = cls(r)
reps.sort(key=lambda r: (r['verdict'], r['fixture'], -r['pcb_components']))
with open(BASE + '/jlc_quality_shortlist.jsonl', 'w', encoding='utf-8') as f:
    for r in reps:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('verdict x fixture:')
agg = collections.Counter((r['verdict'], r['fixture']) for r in reps)
for k in sorted(agg): print('  ', k, agg[k])
print()
lines = ['# JLC 高质量工程短名单（第一版）', '',
         '范围：GitHub 宽松许可仓库中已克隆的 84 个 .eprj3 工程（去重后 61 个唯一板型）。',
         '判据：组件 10–400（A 级要求 ≥20）、带原理图、走线/过孔齐全（A 级：走线≥50、过孔≥10）、网络≥10。',
         '结构指纹 = (组件, 焊盘, 走线, 过孔, 网络) 五元组。', '']
def table(verdict_label, title):
    sub = [r for r in reps if r['verdict'] == verdict_label]
    lines.append('## ' + title + '（' + str(len(sub)) + '）')
    lines.append('')
    lines.append('| # | board_id | 许可 | 组件 | 焊盘 | 走线 | 过孔 | 网络 | 原理图器件 | 类型 | 重复 |')
    lines.append('|---|---|---|---|---|---|---|---|---|---|---|')
    for i, r in enumerate(sub, 1):
        typ = '示例/夹具' if r['fixture'] else '真实项目'
        lines.append('| %d | %s | %s | %d | %d | %d | %d | %d | %d | %s | %d |' % (
            i, r['board_id'].replace('|', '/'), r['license'], r['pcb_components'], r['pcb_pads'], r['pcb_tracks'], r['pcb_vias'], r['pcb_nets'], r['sch_components'], typ, r['dup_count']))
    lines.append('')
table('A_high', 'A 级：可直接进 Macro/Micro 高质量池')
table('B_good', 'B 级：可用，但走线偏少或器件偏少')
open(BASE + '/jlc_quality_shortlist.md', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('real projects in A_high:')
for r in reps:
    if r['verdict'] == 'A_high' and not r['fixture']:
        print('  %-4d comp %-5d trk %-4d via %-4d net | %s' % (r['pcb_components'], r['pcb_tracks'], r['pcb_vias'], r['pcb_nets'], r['board_id'][:80]))
print('fixture/agent in A_high:')
for r in reps:
    if r['verdict'] == 'A_high' and r['fixture']:
        print('  %-4d comp %-5d trk %-4d via %-4d net | %s' % (r['pcb_components'], r['pcb_tracks'], r['pcb_vias'], r['pcb_nets'], r['board_id'][:80]))
