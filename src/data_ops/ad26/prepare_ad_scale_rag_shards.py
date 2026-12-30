# -*- coding: utf-8 -*-
r"""Dynamic, repo-diverse, deduplicated shard builder for AD26 v2 scale exports -> 2-stream Codex RAG judging.

Reads:
  - tools/pcb-foundation/expansion/ad_scale/board_plan.jsonl
  - tools/pcb-foundation/expansion/ad_rag/outputs/paired_submodule_rag_v2.jsonl (skips already-covered boards!)
  - tools/pcb-rag-judge-lab/altium_flagships/exports/<board_id>/{ad26_pcb_geometry.json, ad26_compiled_ir.json, sch_pcb_export.pdf}

Outputs under tools/pcb-foundation/expansion/ad_scale/rag/:
  - shards/ad_scale_01..NN/ (each <= 18 items, with sch_images/, pcb_images/, facts/, manifest.json)
  - shards/_calibration_anchors/ (hardlinked from pcb-rag-judge-lab)
  - shards/prompts/ad_scale_01..NN.md
  - shards_index.json

Usage:
  & "E:\rwkk\tools\pcb-rag-judge-lab\.venv\Scripts\python.exe" prepare_ad_scale_rag_shards.py --max-shards 4 --max-per-repo 1
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import pymupdf
import yaml

LAB = Path(r'E:\rwkk\tools\pcb-rag-judge-lab')
sys.path.insert(0, str(LAB / 'src'))
from prepare_altium_flagship_shards import clean_sheet_components, PURE_IC_RE  # noqa: E402

AD_SCALE = Path(__file__).resolve().parent
AD_RAG = AD_SCALE.parent / 'ad_rag'
EXPORTS = LAB / 'altium_flagships' / 'exports'
RAG_ROOT = AD_SCALE / 'rag'
SHARDS = RAG_ROOT / 'shards'
PROMPTS = SHARDS / 'prompts'
RENDERED = RAG_ROOT / 'rendered'

PROMPT_TMPL = (
    "你是拥有 20 年高速/混合信号/射频/FPGA/功率电子量产经验的资深硬件架构总工，现在参与 "
    "**Altium 大规模开源名板精标（Wave 2 兼容 Schema）** 任务，审核通过本机 Altium Designer 26 原生编译导出的"
    "**开源硬件原理图页 + 整板 PCB 视图 + 原生编译网表/BOM 事实 YAML**，产出高权威度的**电路设计方案 RAG 卡**"
    "与**子模块设计规范 RAG 卡**。\n\n"
    "## 1. 你的独占分片与文件路径\n"
    "- **共享评分校准宪法（开评前必须先全文阅读！）**：`e:\\rwkk\\tools\\pcb-rag-judge-lab\\SCORING_RUBRIC.md`\n"
    "- **3 个跨波次公共校准锚点（必须先评这 3 对，使标尺与全库严格一致！）**：\n"
    "  `{root}\\shards\\_calibration_anchors`（清单 `manifest.json`）\n"
    "  → 你的校准输出文件：`{root}\\outputs\\{shard}_calibration.json`\n"
    "- **你的独占主分片**：`{shard}`（共 `{count}` 页，严格不超过 18 项，防止 272k 上下文压缩！）\n"
    "  - 分片目录：`{root}\\shards\\{shard}`（含 `manifest.json`、`sch_images/`、`pcb_images/`、`facts/`）\n"
    "  - 你的唯一主输出文件：`{root}\\outputs\\{shard}.jsonl`\n"
    "- **强制收尾校验命令（必须通过 wave 2 口径！）**：\n"
    "  `& \"e:\\rwkk\\tools\\pcb-rag-judge-lab\\.venv\\Scripts\\python.exe\" \"{ad_scale}\\validate_ad_scale_rag.py\" --shard {shard} --wave 2`\n\n"
    "## 2. 硬纪律\n"
    "1. **严格隔离**：绝不修改 `packages/`、`scripts/`、`release/` 或其他分片，也**不要**改动 `tools/pcb-rag-judge-lab/` 下的任何文件；**只写** `{shard}_calibration.json` 与 `{shard}.jsonl`。严禁执行 `git checkout` / `git restore`。\n"
    "2. **中性术语纪律**：输出 JSON 全部字段严禁出现任何第三方竞品 EDA 软件品牌词（保持中立专业术语，但可在 `source_repo` / `source_license` 如实保留开源项目仓名与协议）。\n"
    "3. **固定 28 类标准二级分类 `topology_category_l2`（必填，严格从以下 28 个枚举中选 1 个最贴切的）**：\n"
    "   sync_buck_converter, async_buck_converter, boost_or_buck_boost, ldo_linear_regulator, power_mux_or_ideal_diode, battery_charger_or_bms, audio_codec_or_dac_adc, class_d_or_audio_amp, opamp_filter_or_gain, precision_adc_frontend, analog_mux_or_reference, mcu_core_decoupling_xtal, mcu_flash_or_memory_bus, fpga_or_soc_power_io, clock_gen_or_pll, usb_c_pd_or_esd, usb_uart_or_hub_bridge, ethernet_phy_or_poe, can_rs485_fieldbus, lvds_or_highspeed_diff, i2c_spi_level_shift_io, rf_transceiver_matching, rf_switch_or_lna_pa, gnss_or_antenna_frontend, imu_or_mems_sensor, env_temp_current_sensor, motor_or_hbridge_driver, led_or_relay_driver\n"
    "4. **评分公式严格对齐宪法**：\n"
    "   - 所有子维度取 [1.0, 5.0] 步长 0.5；\n"
    "   - pcb_grade_overall = 0.25*compactness + 0.35*current_flow_si_pi + 0.20*symmetry_alignment + 0.20*routability_fanout（误差不超过 0.06）；\n"
    "   - sch_grade_overall = 0.30*signal_flow_clarity + 0.25*power_gnd_discipline + 0.25*whitespace_text_hygiene + 0.20*wire_vs_label_balance（误差不超过 0.06）；\n"
    "   - 档位：>= 4.45 masterpiece、3.65..4.44 solid、2.65..3.64 mediocre、< 2.65 flawed。\n"
    "   - 注意：本分片 `pcb_images/` 为整板 PCB 复合视图或与原理图同页图；请如实依据图中可见的真实布板/封装密度、接口隔离、器件位号进行客观评价，绝不编造看不见的细节！\n"
    "5. **可执行量化规则 + 真看图 + 真实位号引用**：\n"
    "   - `pcb_layout_rules` 至少 3 条、`sch_drawing_rules` 至少 2 条，**每条不少于 18 字**；\n"
    "   - `visual_critique_pcb` 与 `visual_critique_sch` 均不少于 45 字，必须点名本页图中真实可见的器件位号（如 U1/C12/R5/L1/J2）与具体设计细节；\n"
    "   - `design_scheme_rag.electrical_specs` 必填 6 键：vin_v, vout_v, current_or_power, clock_or_freq, protocol_or_interface, key_ic_mpn（图中/YAML 未明示则填 null，绝不瞎猜！）；\n"
    "   - 每条 JSON 额外带上 source_repo 和 source_license（从对应 `facts/<id>.yaml` 原样抄录）。\n"
    "6. **真看图 + 增量落盘 + 仓库洁净**：每次读 3–4 项的 `sch_images` + `pcb_images` + `facts`，审完立即追加写入 `{root}\\outputs\\{shard}.jsonl`（每行 1 个紧凑合法 UTF-8 JSON 对象）。严禁在 `E:\\rwkk\\` 根目录创建任何临时文件（需要临时拼图/脚本一律放 `$env:TEMP`）；严禁用超长命令行一次传大量 JSON（防止 Windows `os error 206`）。\n\n"
    "## 3. 输出字段格式（与 Wave 2 校验脚本 100% 兼容）\n"
    "校准文件 `{shard}_calibration.json` 含 anchors 数组（3 个锚点），每个锚点含 id、pcb_subscores、pcb_grade_overall、pcb_tier、sch_subscores、sch_grade_overall、sch_tier、brief_rationale。\n"
    "主输出每行 JSON 必须包含：id, source_repo, source_license, family_auto（取 YAML 中 domain_hint）, topology_category_l2, fine_topology_type, subcircuit_title, pcb_subscores, pcb_grade_overall, pcb_tier, sch_subscores, sch_grade_overall, sch_tier, scheme_engineering_grade, submodule_rag (sch_drawing_rules, pcb_layout_rules, sch_to_pcb_mapping, review_pitfalls, rag_summary_zh, rag_summary_en), design_scheme_rag (core_ic_role, electrical_specs, power_rails_and_strategy, key_peripheral_bom_pattern, protection_and_filtering, applicable_scenarios, scheme_summary_zh, scheme_summary_en), visual_critique_pcb, visual_critique_sch, label_audit_flags。\n\n"
    "完成后立刻运行校验命令，确认输出 **PASS [{shard}] {count}/{count} pairs | cal=3/3** 即可完工！\n"
)

THIN_KEYWORDS = {
    'lvds_highspeed': ('lvds', 'mipi', 'csi', 'dsi', 'hdmi', 'pcie', 'serdes', 'sata', 'gbe', 'fmc', 'diff', 'sdi'),
    'ethernet_poe': ('eth', 'ethernet', 'rgmii', 'rmii', 'phy', 'poe', 'rj45', 'dp838', 'ksz9', 'lan87', 'w5500', 'rtl82'),
    'gnss_rf': ('gnss', 'gps', 'ublox', 'neo-m', 'zed-f9', 'lna', 'pa_', 'rf_sw', 'pe42', 'sky', 'antenna', 'balun', 'mixer', 'sdr', 'lora', 'uwb'),
    'fpga_soc': ('fpga', 'zynq', 'kria', 'artix', 'kintex', 'spartan', 'ice40', 'ecp5', 'gowin', 'altera', 'cyclone', 'som', 'jetson', 'ddr3', 'ddr4', 'lpddr'),
    'imu_mems': ('imu', 'icm', 'bmi', 'bno055', 'mpu6', 'mpu9', 'lsm6', 'gyro', 'accel', 'mems', 'ahrs', 'flight'),
    'env_temp_current': ('ina2', 'acs7', 'shunt', 'bme280', 'bmp', 'sht3', 'sht4', 'tmp1', 'thermo', 'max318', 'pt100', 'energy', 'meter'),
    'mcu_flash_mem': ('qspi', 'flash', 'w25q', 'sdram', 'psram', 'emmc', 'nand', 'sram', 'eeprom', 'hyperram'),
    'audio': ('audio', 'amp', 'classd', 'class_d', 'codec', 'dac', 'pcm', 'tpa', 'max98', 'tas', 'speaker', 'hifi', 'headphone'),
    'bms_charger': ('bms', 'charger', 'battery', 'lipo', 'bq24', 'bq25', 'bq76', 'tp4056', 'mcp738', 'cell', 'mppt', 'solar'),
    'power_mux': ('mux', 'ideal_diode', 'diode', 'oring', 'lm5050', 'tps21', 'ltc44', 'power_path', 'load_switch'),
    'clock_pll': ('pll', 'clock', 'osc', 'si5351', 'si53', 'cdce', 'lmx', 'tcxo', 'ocxo', 'synth', 'vcxo'),
    'led_relay': ('led', 'rgb', 'ws2812', 'neopixel', 'relay', 'solenoid', 'driver', 'uln', 'dimmer', 'backlight'),
    'motor': ('motor', 'esc', 'inverter', 'bldc', 'foc', 'drv8', 'stepper', 'servo', 'hbridge', 'tmc'),
    'rf_sdr': ('sdr', 'rf', 'lora', 'ble', 'wifi', 'uwb', 'gnss', 'gps', 'antenna', 'lna', 'mixer', 'transceiver'),
    'power_dcdc': ('buck', 'boost', 'dcdc', 'smps', 'regulator', 'power', 'supply', 'psu', 'inverter'),
}


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def infer_domain_hint(board_id, sheet_name, comps):
    blob = (board_id + ' ' + sheet_name + ' ' + ' '.join(
        f"{c.get('footprint','')} {c.get('description','')} {c.get('value','')}" for c in comps[:40]
    )).lower()
    for dom, kws in THIN_KEYWORDS.items():
        if any(k in blob for k in kws):
            return dom
    return 'mixed_signal_embedded'


def load_covered_board_ids():
    covered = set()
    for p in (
        RAG_ROOT / 'outputs' / 'paired_submodule_rag_v3.jsonl',
        AD_RAG / 'outputs' / 'paired_submodule_rag_v2.jsonl',
        LAB / 'outputs' / 'paired_submodule_rag.jsonl',
    ):
        if not p.is_file():
            continue
        for line in p.read_text(encoding='utf-8', errors='replace').splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            bid = str((rec.get('source') or {}).get('board_id') or '').split('__')[0]
            if bid:
                covered.add(bid.lower())
                if bid.lower().startswith('ad_'):
                    covered.add(bid.lower()[3:])
    if SHARDS.is_dir():
        for yf in SHARDS.glob('ad_scale_*/facts/*.yaml'):
            try:
                head = yf.read_text(encoding='utf-8', errors='replace')[:600]
                m = re.search(r'^board_id:\s*[\'"]?([^\s\'"]+)', head, re.M)
                if m:
                    covered.add(m.group(1).lower())
            except Exception:
                pass
    return covered


def load_board_meta():
    meta = {}
    bp = AD_SCALE / 'board_plan.jsonl'
    if bp.is_file():
        for line in bp.read_text(encoding='utf-8', errors='replace').splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            bid = r.get('board_id')
            if bid:
                meta[bid] = r
    return meta


def struct_fingerprint(pcb_data):
    comps = pcb_data.get('components') or []
    sig = sorted(f"{str(c.get('ref',''))[:1]}:{str(c.get('footprint','')).lower()[:16]}" for c in comps)
    return hashlib.sha1('|'.join(sig).encode('utf-8')).hexdigest()[:16]


def infer_copper_layers(pcb_data):
    rep = int(pcb_data.get('copper_layer_count') or 0)
    seen = set()
    for t in (pcb_data.get('tracks') or []):
        l = t.get('layer')
        if l:
            seen.add(l)
    for v in (pcb_data.get('vias') or []):
        for k in ('l1', 'l2'):
            if v.get(k):
                seen.add(v[k])
    inferred = len(seen)
    if inferred >= 2:
        return max(rep, inferred)
    return rep


def score_board_for_rag(board_id, meta, pcb_data, ir_data):
    comps = pcb_data.get('components') or []
    tracks = pcb_data.get('tracks') or []
    vias = pcb_data.get('vias') or []
    layers = infer_copper_layers(pcb_data)
    nc = len(comps)
    score = 0.0
    if layers >= 6:
        score += 40
    elif layers >= 4:
        score += 25
    if tracks:
        score += 20
    if vias:
        score += 10
    if 25 <= nc <= 220:
        score += 20
    elif nc >= 15:
        score += 10
    blob = (board_id + ' ' + meta.get('repo', '') + ' ' + ' '.join(
        f"{c.get('value','')} {c.get('description','')}" for c in comps[:25]
    )).lower()
    for dom in ('lvds_highspeed', 'ethernet_poe', 'gnss_rf', 'fpga_soc', 'imu_mems', 'env_temp_current', 'mcu_flash_mem'):
        if any(k in blob for k in THIN_KEYWORDS[dom]):
            score += 45
            break
    for dom in ('audio', 'bms_charger', 'power_mux', 'clock_pll', 'led_relay', 'rf_sdr', 'motor'):
        if any(k in blob for k in THIN_KEYWORDS[dom]):
            score += 20
            break
    # Penalize obvious version duplicates in name
    if re.search(r'(_v\d|rev\d|copy|test|demo|backup|_2$|_3$)', board_id.lower()):
        score -= 5
    return score


def extract_board_sheets(board_id, meta, pcb_data, ir_data, max_sheets_per_board=3):
    out_dir = EXPORTS / board_id
    pdf_path = out_dir / 'sch_pcb_export.pdf'
    if not pdf_path.is_file() or pdf_path.stat().st_size < 10000:
        return []
    sheets = ir_data.get('sheets') or []
    if not sheets:
        return []
    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception:
        return []
    n_pages, n_sheets = len(doc), len(sheets)
    page_texts = [doc[i].get_text('text') for i in range(n_pages)]
    png_dir = RENDERED / board_id
    pcb_overview_idx = (n_pages - 1) if n_pages > n_sheets else None
    sch_page_indices = list(range(n_pages - 1)) if pcb_overview_idx is not None else list(range(n_pages))

    candidates = []
    used_pages = set()
    for sheet in sheets:
        comps = clean_sheet_components(sheet)
        n_ics = sum(1 for c in comps if PURE_IC_RE.match(c['ref']))
        if len(comps) < 8 or n_ics == 0:
            continue
        refs = [c['ref'] for c in comps]
        stem = Path(sheet['file']).stem.lower()
        best_pg, best_score = None, -1
        for pi in sch_page_indices:
            if pi in used_pages:
                continue
            txt = page_texts[pi]
            tokens = set(re.findall(r'\b[A-Za-z]{1,4}\d+[A-Za-z]?\b', txt))
            overlap = sum(1 for r in refs if r in tokens)
            bonus = 5 if stem in txt.lower() else 0
            sc = overlap * 10 + bonus
            if sc > best_score:
                best_score, best_pg = sc, pi
        if best_pg is None or best_score <= 0:
            continue
        used_pages.add(best_pg)
        dom = infer_domain_hint(board_id, sheet['file'], comps)
        thin_bonus = 25 if dom in ('audio', 'bms_charger', 'power_mux', 'clock_pll', 'led_relay') else 0
        candidates.append((thin_bonus + len(ics_list(comps)) * 5 + min(len(comps), 60), sheet, comps, best_pg, best_score, dom))

    candidates.sort(key=lambda x: -x[0])
    chosen = candidates[:max_sheets_per_board]
    if not chosen:
        doc.close()
        return []

    png_dir.mkdir(parents=True, exist_ok=True)
    needed_pages = {c[3] for c in chosen}
    if pcb_overview_idx is not None:
        needed_pages.add(pcb_overview_idx)
    page_pngs = {}
    for idx in sorted(needed_pages):
        pg = doc[idx]
        max_dim = max(pg.rect.width, pg.rect.height, 1.0)
        scale = min(2.2, max(1.1, 1950.0 / max_dim))
        pix = pg.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        out_png = png_dir / ('page_%02d.png' % (idx + 1))
        pix.save(str(out_png))
        page_pngs[idx] = out_png
    doc.close()

    pcb_png = page_pngs[pcb_overview_idx] if pcb_overview_idx is not None else None
    items = []
    for _, sheet, comps, best_pg, best_score, dom in chosen:
        slug = re.sub(r'[^A-Za-z0-9_]+', '_', Path(sheet['file']).stem).strip('_')[:30]
        bid_short = re.sub(r'[^A-Za-z0-9_]+', '_', board_id).strip('_')[:32]
        bid_hash = hashlib.md5(board_id.encode('utf-8')).hexdigest()[:4]
        item_id = f'ads_{bid_short}_{bid_hash}__{slug}__p{best_pg + 1:02d}'
        ics = ics_list(comps)
        net_counter = Counter()
        for c in comps:
            for n in c['nets']:
                if not n.upper().startswith('NET'):
                    net_counter[n] += 1
        fact_obj = {
            'id': item_id,
            'board_id': board_id,
            'source_cad': 'altium_native_ad26_v2',
            'source_repo': meta.get('repo', ''),
            'source_license': meta.get('license', ''),
            'domain_hint': dom,
            'sheet_file': sheet['file'],
            'pdf_page': best_pg + 1,
            'has_pcb_overview': pcb_png is not None,
            'pcb_v2_stats': {
                'copper_layer_count': infer_copper_layers(pcb_data),
                'components': len(pcb_data.get('components') or []),
                'pads': len(pcb_data.get('pads') or []),
                'tracks': len(pcb_data.get('tracks') or []),
                'vias': len(pcb_data.get('vias') or []),
            },
            'stats': {
                'active_components': len(comps),
                'ic_and_active_count': len(ics),
                'named_net_count': len(net_counter),
                'total_ir_nets': sheet.get('net_count', 0),
            },
            'key_ics': ics[:12],
            'sample_components': comps[:45],
            'top_named_nets': [n for n, _ in net_counter.most_common(35)],
        }
        items.append(dict(
            id=item_id, board_id=board_id, repo=meta.get('repo', ''),
            license=meta.get('license', ''), domain=dom,
            sch_png=page_pngs[best_pg], pcb_png=pcb_png or page_pngs[best_pg],
            fact_obj=fact_obj,
        ))
    return items


def ics_list(comps):
    return sorted([c for c in comps if PURE_IC_RE.match(c['ref'])], key=lambda x: (-x['pin_count'], x['ref']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-shards', type=int, default=4, help='Max shards to build (each <= 18 items)')
    ap.add_argument('--items-per-shard', type=int, default=18)
    ap.add_argument('--max-per-repo', type=int, default=2)
    ap.add_argument('--max-sheets-per-board', type=int, default=2)
    ap.add_argument('--start-index', type=int, default=1, help='Starting shard number (e.g. 5 -> ad_scale_05)')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    covered = load_covered_board_ids()
    board_meta = load_board_meta()
    candidates = []
    seen_fp = set()
    for d in sorted(EXPORTS.iterdir()):
        if not d.is_dir():
            continue
        bid = d.name
        if bid.lower() in covered or bid not in board_meta:
            continue
        pf = d / 'ad26_pcb_geometry.json'
        irf = d / 'ad26_compiled_ir.json'
        pdf = d / 'sch_pcb_export.pdf'
        if not (pf.is_file() and irf.is_file() and pdf.is_file() and pdf.stat().st_size >= 10000):
            continue
        try:
            pcb = json.loads(pf.read_text(encoding='utf-8-sig', errors='replace'))
            if len(pcb.get('components') or []) < 15:
                continue
            if 'AD26_PCBSERVER_NATIVE_V2' in str(pcb.get('geometry_source', '')) and len(pcb.get('tracks') or []) == 0:
                continue
            fp = struct_fingerprint(pcb)
            if fp in seen_fp:
                continue
            seen_fp.add(fp)
            ir = json.loads(irf.read_text(encoding='utf-8-sig', errors='replace'))
        except Exception:
            continue
        sc = score_board_for_rag(bid, board_meta[bid], pcb, ir)
        candidates.append((sc, bid, board_meta[bid], pcb, ir))

    candidates.sort(key=lambda x: -x[0])
    print(f'ELIGIBLE_UNIQUE_BOARDS={len(candidates)} (already_covered={len(covered)})', flush=True)
    if args.dry_run:
        for sc, bid, m, pcb, _ in candidates[:25]:
            print(f'  sc={sc:5.1f} | {bid:50s} | {m.get("repo")} | L={pcb.get("copper_layer_count")} c={len(pcb.get("components",[]))} t={len(pcb.get("tracks",[]))}')
        return 0

    max_total = args.max_shards * args.items_per_shard
    repo_cnt = Counter()
    all_items = []
    chosen_boards = []
    for sc, bid, m, pcb, ir in candidates:
        if len(all_items) >= max_total:
            break
        repo = m.get('repo', bid)
        if repo_cnt[repo] >= args.max_per_repo:
            continue
        items = extract_board_sheets(bid, m, pcb, ir, max_sheets_per_board=args.max_sheets_per_board)
        if not items:
            continue
        take = items[:max_total - len(all_items)]
        all_items.extend(take)
        repo_cnt[repo] += 1
        chosen_boards.append(dict(board_id=bid, repo=repo, license=m.get('license', ''), sheets=len(take), score=sc))
        print(f'  [PICK] {bid} ({repo}) +{len(take)} sheets -> total={len(all_items)}', flush=True)

    print(f'TOTAL_PICKED_ITEMS={len(all_items)} FROM_BOARDS={len(chosen_boards)} UNIQUE_REPOS={len(repo_cnt)}', flush=True)
    if not all_items:
        return 1

    SHARDS.mkdir(parents=True, exist_ok=True)
    summary = []
    per_shard = args.items_per_shard
    for i, start in enumerate(range(0, len(all_items), per_shard), args.start_index):
        chunk = all_items[start:start + per_shard]
        name = f'ad_scale_{i:02d}'
        s_dir = SHARDS / name
        if s_dir.exists():
            shutil.rmtree(s_dir)
        for sub in ('sch_images', 'pcb_images', 'facts'):
            (s_dir / sub).mkdir(parents=True, exist_ok=True)
        m_items = []
        for it in chunk:
            iid = it['id']
            sch_rel = f'sch_images/{iid}_sch.png'
            pcb_rel = f'pcb_images/{iid}.png'
            fact_rel = f'facts/{iid}.yaml'
            link(it['sch_png'], s_dir / sch_rel)
            link(it['pcb_png'], s_dir / pcb_rel)
            (s_dir / fact_rel).write_text(yaml.safe_dump(it['fact_obj'], allow_unicode=True, sort_keys=False), encoding='utf-8')
            m_items.append(dict(id=iid, family=it['domain'], source_repo=it['repo'], source_license=it['license'],
                                pcb_image=pcb_rel, sch_image=sch_rel, fact=fact_rel))
        (s_dir / 'manifest.json').write_text(json.dumps(
            dict(shard=name, count=len(m_items), source='altium_open_source_scale_ad26_v2', items=m_items),
            ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        PROMPTS.mkdir(parents=True, exist_ok=True)
        prompt_txt = PROMPT_TMPL.format(root=str(RAG_ROOT), ad_scale=str(AD_SCALE), shard=name, count=len(m_items))
        (PROMPTS / f'{name}.md').write_text(prompt_txt, encoding='utf-8')
        summary.append((name, len(m_items)))
        print(f'CREATED_SHARD {name}: {len(m_items)} items', flush=True)

    src_anchor = LAB / 'shards' / '_calibration_anchors'
    dst_anchor = SHARDS / '_calibration_anchors'
    if not dst_anchor.exists():
        for p in src_anchor.rglob('*'):
            if p.is_file():
                link(p, dst_anchor / p.relative_to(src_anchor))
    (RAG_ROOT / 'outputs').mkdir(parents=True, exist_ok=True)
    (RAG_ROOT / 'logs').mkdir(parents=True, exist_ok=True)
    idx_path = RAG_ROOT / 'shards_index.json'
    prev_shards = []
    prev_boards = []
    if idx_path.is_file():
        try:
            old_idx = json.loads(idx_path.read_text(encoding='utf-8'))
            prev_shards = [tuple(x) for x in old_idx.get('shards', []) if x[0] not in {n for n, _ in summary}]
            prev_boards = old_idx.get('boards', [])
        except Exception:
            pass
    merged_shards = prev_shards + summary
    idx_path.write_text(json.dumps(
        dict(boards=prev_boards + chosen_boards, shards=merged_shards, total_items=sum(c for _, c in merged_shards), unique_repos=len(repo_cnt)),
        ensure_ascii=False, indent=2), encoding='utf-8')
    print('SHARDS_READY:', summary, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
