# -*- coding: utf-8 -*-
r"""Merge ad_scale Codex RAG outputs onto rag_library_v2 (1406 rows preserved byte-for-byte!) -> v3 JSONLs.

Also checks for zero competitor literals before printing merge_report.json.
"""
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import yaml

_OXME_ROOT = Path(__file__).resolve().parents[3]
if str(_OXME_ROOT) not in sys.path:
    sys.path.insert(0, str(_OXME_ROOT))
import paths as P  # noqa: E402

RAG_DIR = P.DS_RAG_DIR
OUT = P.DS_RAG_V3_OUT_DIR
SHARDS = RAG_DIR / 'shards'

sys.path.insert(0, str(P.CORE_RAG_DIR / 'src'))
from merge_and_build_rag import _extract_ground_truth_topology  # noqa: E402
from taxonomy_l2 import normalize_l2_category  # noqa: E402

COMPETITOR_RE = re.compile(r'kicad|ngspice', re.I)


def read_jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]


def dump_jsonl(p, rows):
    with p.open('w', encoding='utf-8', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def main():
    base_sub_p = RAG_DIR / 'v2_outputs' / 'paired_submodule_rag_v2.jsonl'
    base_sch_p = RAG_DIR / 'v2_outputs' / 'design_scheme_rag_v2.jsonl'
    old_sub = read_jsonl(base_sub_p)
    old_sch = read_jsonl(base_sch_p)
    cal_report = json.loads((RAG_DIR / 'v1_base_outputs' / 'cross_worker_calibration_report.json').read_text(encoding='utf-8'))
    cw = cal_report.get('cross_worker_calibration') or {}
    consensus_pcb = cw.get('consensus_pcb') or {}
    consensus_sch = cw.get('consensus_sch') or {}
    assert consensus_pcb and consensus_sch, 'missing consensus anchors'

    index = json.loads((RAG_DIR / 'ad_scale_shards_index.json').read_text(encoding='utf-8'))
    new_sub, new_sch = [], []
    seen = {r['id'] for r in old_sub}
    worker_bias, shard_stats = {}, []
    comp_hits = 0

    for name, expected in index['shards']:
        p = OUT / f'{name}.jsonl'
        cp = OUT / f'{name}_calibration.json'
        if not p.exists() or not cp.exists():
            shard_stats.append(dict(shard=name, expected=expected, done=0, status='pending'))
            continue
        raw_rows = read_jsonl(p)
        if len(raw_rows) < expected:
            shard_stats.append(dict(shard=name, expected=expected, done=len(raw_rows), status='in_progress_skipped'))
            continue
        pbias = sbias = 0.0
        n_anc = 0
        if cp.exists():
            cal = json.loads(cp.read_text(encoding='utf-8'))
            anchors = cal.get('anchors') if isinstance(cal, dict) else cal
            n_anc = len(anchors)
            pd = [float(a['pcb_grade_overall']) - consensus_pcb[a['id']] for a in anchors if a.get('id') in consensus_pcb]
            sd = [float(a['sch_grade_overall']) - consensus_sch[a['id']] for a in anchors if a.get('id') in consensus_sch]
            pbias = round(statistics.mean(pd), 3) if pd else 0.0
            sbias = round(statistics.mean(sd), 3) if sd else 0.0
        worker_bias[name] = dict(pcb_bias=pbias, sch_bias=sbias, anchors_scored=n_anc)

        sdir = SHARDS / name
        cnt = 0
        for rec in raw_rows:
            rid = str(rec.get('id', ''))
            if not rid or rid in seen:
                continue
            seen.add(rid)
            fact_path = sdir / 'facts' / f'{rid}.yaml'
            source_meta, gt = {}, {}
            if fact_path.exists():
                fact = yaml.safe_load(fact_path.read_text(encoding='utf-8'))
                gt = _extract_ground_truth_topology(fact)
                source_meta = {
                    'board_id': fact.get('board_id') or fact.get('id'),
                    'source_cad': fact.get('source_cad') or 'altium_native_ad26_v2',
                    'source_repo': fact.get('source_repo') or rec.get('source_repo'),
                    'license': fact.get('source_license') or rec.get('source_license'),
                    'anchor_ic': fact.get('anchor_ic') or gt.get('anchor_ic'),
                    'sheet_name': fact.get('sheet_file'),
                    'pcb_image_abs': str((sdir / 'pcb_images' / f'{rid}.png').resolve()),
                    'sch_image_abs': str((sdir / 'sch_images' / f'{rid}_sch.png').resolve()),
                }
            l2 = normalize_l2_category(rec)
            pcb_cal = round(max(1.0, min(5.0, float(rec['pcb_grade_overall']) - pbias)), 2)
            sch_cal = round(max(1.0, min(5.0, float(rec['sch_grade_overall']) - sbias)), 2)
            sub_row = {
                'id': rid, 'wave': 4,
                'family_auto': rec.get('family_auto'),
                'topology_category_l2': l2,
                'fine_topology_type': rec.get('fine_topology_type'),
                'subcircuit_title': rec.get('subcircuit_title'),
                'pcb_grade': pcb_cal, 'pcb_tier': rec.get('pcb_tier'),
                'sch_grade': sch_cal, 'sch_tier': rec.get('sch_tier'),
                'pcb_subscores': rec.get('pcb_subscores'),
                'sch_subscores': rec.get('sch_subscores'),
                **(rec.get('submodule_rag') or {}),
                'visual_critique_pcb': rec.get('visual_critique_pcb'),
                'visual_critique_sch': rec.get('visual_critique_sch'),
                'label_audit_flags': rec.get('label_audit_flags', []),
                'gt_topology': {
                    'anchor_ic': gt.get('anchor_ic'),
                    'key_ic_nets': gt.get('key_ic_nets', []),
                    'placement_stats': gt.get('placement_stats', {}),
                    'structured_bom': gt.get('structured_bom', []),
                },
                'source': source_meta,
            }
            sch_row = {
                'id': rid, 'wave': 4,
                'family_auto': rec.get('family_auto'),
                'topology_category_l2': l2,
                'fine_topology_type': rec.get('fine_topology_type'),
                'subcircuit_title': rec.get('subcircuit_title'),
                'scheme_engineering_grade': rec.get('scheme_engineering_grade'),
                'pcb_grade': pcb_cal, 'sch_grade': sch_cal,
                **(rec.get('design_scheme_rag') or {}),
                'gt_bom_and_nets': {
                    'anchor_ic': gt.get('anchor_ic'),
                    'structured_bom': gt.get('structured_bom', []),
                    'sch_key_ics': gt.get('sch_key_ics', []),
                    'sch_named_nets': gt.get('sch_named_nets', []),
                },
                'source': source_meta,
            }
            sub_check = {k: v for k, v in sub_row.items() if k != 'source'}
            sub_check['source'] = {k: v for k, v in source_meta.items() if not k.endswith('_abs')}
            sch_check = {k: v for k, v in sch_row.items() if k != 'source'}
            sch_check['source'] = sub_check['source']
            if COMPETITOR_RE.search(json.dumps(sub_check, ensure_ascii=False)):
                comp_hits += 1
            if COMPETITOR_RE.search(json.dumps(sch_check, ensure_ascii=False)):
                comp_hits += 1
            new_sub.append(sub_row)
            new_sch.append(sch_row)
            cnt += 1
        shard_stats.append(dict(shard=name, expected=expected, done=cnt, pcb_bias=pbias, sch_bias=sbias,
                                status='complete' if cnt >= expected else 'in_progress'))

    all_sub = old_sub + new_sub
    dump_jsonl(OUT / 'paired_submodule_rag_v3.jsonl', all_sub)
    dump_jsonl(OUT / 'design_scheme_rag_v3.jsonl', old_sch + new_sch)
    # Emit codex_gold_boards.json & codex_flawed_boards.json for downstream Gate-4 & gold-upsampling in next4 training
    board_grades = {}
    for r in all_sub:
        bid = str((r.get('source') or {}).get('board_id') or '').strip().lower()
        if not bid:
            continue
        if bid.startswith('ad_'):
            bid = bid[3:]
        g = r.get('pcb_grade')
        t = str(r.get('pcb_tier') or '').lower()
        ent = board_grades.setdefault(bid, {'grades': [], 'tiers': []})
        if isinstance(g, (int, float)):
            ent['grades'].append(float(g))
        if t:
            ent['tiers'].append(t)
    gold_boards, flawed_boards = {}, {}
    for bid, ent in board_grades.items():
        gs, ts = ent['grades'], ent['tiers']
        mg = round(sum(gs) / len(gs), 3) if gs else None
        if ('flawed' in ts) or (mg is not None and mg < 3.0):
            flawed_boards[bid] = {'mean_pcb_grade': mg, 'tiers': ts}
        elif mg is not None and mg >= 3.65:
            gold_boards[bid] = {'mean_pcb_grade': mg, 'tiers': ts}
    (OUT / 'codex_visual_audit_boards.json').write_text(
        json.dumps({'updated_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'gold_boards': gold_boards, 'flawed_boards': flawed_boards}, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    report = dict(
        updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        base_rows=len(old_sub), new_rows=len(new_sub), total_rows=len(old_sub) + len(new_sub),
        new_competitor_hits=comp_hits,
        new_l2=dict(Counter(r['topology_category_l2'] for r in new_sub).most_common()),
        worker_bias=worker_bias,
        shards=shard_stats,
    )
    (OUT / 'merge_report_v3.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
