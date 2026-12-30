# -*- coding: utf-8 -*-
r"""Prepare Wave-4 Targeted Thin-L2 Paired Sch+PCB Shards from remaining unjudged KiCad boards.

Targets the 10 thinnest L2 families currently below the 42/42 production RAG cap:
  1. class_d_or_audio_amp
  2. clock_gen_or_pll
  3. rf_switch_or_lna_pa
  4. async_buck_converter
  5. power_mux_or_ideal_diode
  6. can_rs485_fieldbus
  7. led_or_relay_driver
  8. analog_mux_or_reference
  9. audio_codec_or_dac_adc
 10. gnss_or_antenna_frontend

Strictly isolated under E:\rwkk\tools\pcb-foundation\expansion\ad_scale\rag\:
  - Never modifies tools/pcb-rag-judge-lab/.
  - Excludes test_boards, bench_50, and ALL previously judged IDs & (board_id, ref) pairs
    across pcb-rag-judge-lab/shards/* (including wave3_thin_*) and ad_scale/rag/*.
  - Emits <= 18 pairs per shard (kicad_w4_01..NN) + appends cleanly to shards_index.json.
  - Emits Wave-2-compatible prompts validated by validate_ad_scale_rag.py --wave 2.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

AD_SCALE = Path(__file__).resolve().parent
RAG_ROOT = AD_SCALE / "rag"
RAG_LAB = Path(r"E:\rwkk\tools\pcb-rag-judge-lab")
GNN_LAB = Path(r"E:\rwkk\tools\pcb-gnn-lab")
SCH_LAB = Path(r"E:\rwkk\tools\pcb-sch-lab")

sys.path.insert(0, str(RAG_LAB / "src"))
sys.path.insert(0, str(GNN_LAB))

from generate_wave2_prompts import L2_LIST_STR  # noqa: E402
from prepare_paired_shards import _copy_items_to_dir, _render_paired_board_group  # noqa: E402
from src.kicad_parser import parse_kicad_pcb  # noqa: E402

COMPETITOR_RE = re.compile(r"kicad|ngspice", re.I)

THIN_L2_SPECS: Dict[str, Tuple[str, re.Pattern[str], re.Pattern[str] | None]] = {
    "class_d_or_audio_amp": (
        "audio_amp_classd",
        re.compile(
            r"\b(tpa311[0-9]|tpa312[0-9]|tpa200[0-9]|tpa61[0-9]{2}|max98357|max9744|max9830|pam8403|pam8610|tas57[0-9]{2}|tas58[0-9]{2}|ssm23[0-9]{2}|lm386|lm4871|tda729[0-9]|tda749[0-9]|ht869|ns4168|lm4950|tpa325[0-9])\w*",
            re.I,
        ),
        None,
    ),
    "clock_gen_or_pll": (
        "mcu_xtal_decoupling",
        re.compile(
            r"\b(si5351|si534[0-9]|si533[0-9]|si539[0-9]|cdce9[0-9]{2}|cdcm6[0-9]{3}|lmx25[0-9]{2}|adf43[0-9]{2}|adf400[0-9]|ltc69[0-9]{2}|cs2000|ad95[0-9]{2}|ad985[0-9]|ad991[0-9]|ms5351|si570|tcxo|ocxo)\w*",
            re.I,
        ),
        None,
    ),
    "rf_switch_or_lna_pa": (
        "rf_matching_filter",
        re.compile(
            r"\b(pe42[0-9]{2}|sky13[0-9]|sky65|sky66|rfx24|se243|hmc[1-46-9][0-9]{2}|spf51|bga28|qpl9|sa612|ne602|si47[0-9]{2}|rda58|ad83[0-9]{2}|bgu[78][0-9]{3}|cg2179|as179|adl55|mga-[0-9]|rf_switch|lna)\w*",
            re.I,
        ),
        re.compile(r"hmc5883|hmc5983", re.I),
    ),
    "async_buck_converter": (
        "power_buck_dcdc",
        re.compile(
            r"\b(lm2596|lm2576|lm2575|lm267[0-9]|xl4015|xl4005|xl1509|mc34063|mp1584|tps5430|tps54331|tps54202|tps54302|tps5450|lm25011|lmr140|aoz1284|bd9g341|ncp3063|ap1509|act4088|lm2594|lm2574)\w*",
            re.I,
        ),
        None,
    ),
    "power_mux_or_ideal_diode": (
        "sensor_imu_power_mux",
        re.compile(
            r"\b(tps211[0-9]|tps212[0-9]|lm5050|lm66100|lm66200|ltc441[0-9]|ltc435[0-9]|max40200|tps259[0-9]|tps255[0-9]|tps229[0-9]|sy6280|fpf21[0-9]{2}|ap2151|ap2281|lm74700|lm74800)\w*",
            re.I,
        ),
        None,
    ),
    "can_rs485_fieldbus": (
        "usb_esd_interface",
        re.compile(
            r"\b(sn65hvd23|tja105[0-9]|tja104[0-9]|tcan104|tcan105|tcan33|mcp2551|mcp256[12]|mcp2515|sit1050|max485|max3485|sp3485|sp485|adm248|adm258|thvd14|sn65hvd7|iso1042|iso1050|iso308|max13487)\w*",
            re.I,
        ),
        None,
    ),
    "led_or_relay_driver": (
        "sensor_imu_power_mux",
        re.compile(
            r"\b(uln2003|uln2803|tlc59[0-9]{2}|is31fl|ht16k|max7219|tpic6|tps6116|lm340[0-9]|al880|pt4115|pc817|el817|tlp521|g5v-|srd-05|hk4100|pca9685|lp50[0-9]{2}|lp55[0-9]{2}|cat4101)\w*",
            re.I,
        ),
        None,
    ),
    "analog_mux_or_reference": (
        "opamp_adc_frontend",
        re.compile(
            r"\b(3253|cd4051|cd4052|cd4053|74hc4051|74hc4052|ts5a|tmux1|adg[0-9]{3}|dg4[0-9]{2}|ref3[0-9]{3}|ref5[0-9]{3}|lm4040|tl431|adr4[0-9]{2}|mcp472|dac8[0-9]{3}|dac7[0-9]{3}|max5[0-9]{3}|max6126|ref19[0-9])\w*",
            re.I,
        ),
        None,
    ),
    "audio_codec_or_dac_adc": (
        "audio_codec_dac",
        re.compile(
            r"\b(pcm5102|pcm5122|pcm1808|pcm1802|pcm290|wm8960|wm8978|wm8731|es8311|es8388|es9018|es9038|cs4344|cs4272|cs43l22|sgtl5000|tlv320aic|ak449|ak4558|uda1334|nau88|max9860|adau1701|adau1761)\w*",
            re.I,
        ),
        None,
    ),
    "gnss_or_antenna_frontend": (
        "rf_matching_filter",
        re.compile(
            r"\b(neo-m|neo-6|neo-7|neo-8|neo-f|max-m8|max-m10|sam-m8|zed-f9|l76|l86|lc76|lc29h|atgm33|pa1010|mt3339|max2659|bga7|ublox|gnss)\w*",
            re.I,
        ),
        None,
    ),
}

PROMPT_TMPL = (
    "你是拥有 20 年高速/混合信号/射频/音频/功率电子量产经验的资深硬件架构总工，现在参与 "
    "**Wave 4 稀缺 L2 子电路配对精标（Wave 2 兼容 Schema）** 任务，审核成对截取的"
    "**开源硬件原理图局部/全页视图 + 对应子电路 PCB 高清裁切图 + 网表/器件位置事实 YAML**，"
    "产出高权威度的**电路设计方案 RAG 卡**与**子模块设计规范 RAG 卡**。\n\n"
    "## 1. 你的独占分片与文件路径\n"
    "- **共享评分校准宪法（开评前必须先全文阅读！）**：`e:\\rwkk\\tools\\pcb-rag-judge-lab\\SCORING_RUBRIC.md`\n"
    "- **3 个跨波次公共校准锚点（必须先评这 3 对，使标尺与全库严格一致！）**：\n"
    "  `{root}\\shards\\_calibration_anchors`（清单 `manifest.json`）\n"
    "  → 你的校准输出文件：`{root}\\outputs\\{shard}_calibration.json`\n"
    "- **你的独占主分片**：`{shard}`（共 `{count}` 对，严格不超过 18 对，防止 272k 上下文压缩！）\n"
    "  - 分片目录：`{root}\\shards\\{shard}`（含 `manifest.json`、`sch_images/`、`pcb_images/`、`facts/`）\n"
    "  - 你的唯一主输出文件：`{root}\\outputs\\{shard}.jsonl`\n"
    "- **强制收尾校验命令（必须通过 wave 2 口径！）**：\n"
    "  `& \"e:\\rwkk\\tools\\pcb-rag-judge-lab\\.venv\\Scripts\\python.exe\" \"{ad_scale}\\validate_ad_scale_rag.py\" --shard {shard} --wave 2`\n\n"
    "## 2. 硬纪律\n"
    "1. **严格隔离**：绝不修改 `packages/`、`scripts/`、`release/` 或其他分片，也**不要**改动 `tools/pcb-rag-judge-lab/` 下的任何文件；**只写** `{shard}_calibration.json` 与 `{shard}.jsonl`。严禁执行 `git checkout` / `git restore`。\n"
    "2. **中性术语纪律（零竞品词）**：输出 JSON 全部字段严禁出现任何第三方竞品 EDA 软件品牌词（保持中立专业术语，绝不提软件名）。\n"
    "3. **固定 28 类标准二级分类 `topology_category_l2`（必填，严格从以下 28 个枚举中选 1 个最贴切的）**：\n"
    "   {l2_list}\n"
    "4. **评分公式严格对齐宪法**：\n"
    "   - 所有子维度取 [1.0, 5.0] 步长 0.5；\n"
    "   - pcb_grade_overall = 0.25*compactness + 0.35*current_flow_si_pi + 0.20*symmetry_alignment + 0.20*routability_fanout（误差不超过 0.06）；\n"
    "   - sch_grade_overall = 0.30*signal_flow_clarity + 0.25*power_gnd_discipline + 0.25*whitespace_text_hygiene + 0.20*wire_vs_label_balance（误差不超过 0.06）；\n"
    "   - 档位：>= 4.45 masterpiece、3.65..4.44 solid、2.65..3.64 mediocre、< 2.65 flawed。\n"
    "5. **可执行量化规则 + 真看图 + 真实位号引用**：\n"
    "   - `pcb_layout_rules` 至少 3 条、`sch_drawing_rules` 至少 2 条，**每条不少于 18 字**；\n"
    "   - `visual_critique_pcb` 与 `visual_critique_sch` 均不少于 45 字，必须点名本对图中真实可见的主控/核心 IC 与外围器件位号（如 U1/C12/R5/L1）与真实间距/回路/画法细节；\n"
    "   - `design_scheme_rag.electrical_specs` 必填 6 键：vin_v, vout_v, current_or_power, clock_or_freq, protocol_or_interface, key_ic_mpn（图中/YAML 未明示则填 null，绝不瞎猜！）；\n"
    "   - 每条 JSON 额外带上 source_repo 和 source_license（从对应 `facts/<id>.yaml` 如实抄录）。\n"
    "6. **真看图 + 增量落盘 + 仓库洁净**：每次读 3–4 对的 `sch_images` + `pcb_images` + `facts`，审完立即追加写入 `{root}\\outputs\\{shard}.jsonl`（每行 1 个紧凑合法 UTF-8 JSON 对象）。严禁在 `E:\\rwkk\\` 根目录创建任何临时文件（需要临时拼图/脚本一律放 `$env:TEMP`）；严禁用超长命令行一次传大量 JSON（防止 Windows `os error 206`）。\n\n"
    "## 3. 输出字段格式（与 Wave 2 校验脚本 100% 兼容）\n"
    "校准文件 `{shard}_calibration.json` 含 anchors 数组（3 个锚点），每个锚点含 id、pcb_subscores、pcb_grade_overall、pcb_tier、sch_subscores、sch_grade_overall、sch_tier、brief_rationale。\n"
    "主输出每行 JSON 必须包含：id, source_repo, source_license, family_auto（取 YAML 中 family_auto）, topology_category_l2, fine_topology_type, subcircuit_title, pcb_subscores, pcb_grade_overall, pcb_tier, sch_subscores, sch_grade_overall, sch_tier, scheme_engineering_grade, submodule_rag (sch_drawing_rules, pcb_layout_rules, sch_to_pcb_mapping, review_pitfalls, rag_summary_zh, rag_summary_en), design_scheme_rag (core_ic_role, electrical_specs, power_rails_and_strategy, key_peripheral_bom_pattern, protection_and_filtering, applicable_scenarios, scheme_summary_zh, scheme_summary_en), visual_critique_pcb, visual_critique_sch, label_audit_flags。\n\n"
    "完成后立刻运行校验命令，确认输出 **PASS [{shard}] {count}/{count} pairs | cal=3/3** 即可完工！\n"
)


def _collect_existing_used_keys() -> Tuple[Set[str], Set[Tuple[str, str]]]:
    used_ids: Set[str] = set()
    used_board_ic: Set[Tuple[str, str]] = set()
    for shards_root in (RAG_LAB / "shards", RAG_ROOT / "shards"):
        if not shards_root.exists():
            continue
        for mp in shards_root.glob("*/manifest.json"):
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
                for it in data.get("items", []):
                    iid = it.get("id", "")
                    if iid:
                        used_ids.add(iid)
                    fp = mp.parent / "facts" / f"{iid}.yaml"
                    if fp.exists():
                        txt = fp.read_text(encoding="utf-8", errors="ignore")[:1000]
                        mb = re.search(r"^board_id:\s*['\"]?([^\s'\"]+)", txt, re.M)
                        mr = re.search(r"^\s+ref:\s*['\"]?([^\s'\"]+)", txt, re.M)
                        if mb and mr:
                            used_board_ic.add((mb.group(1), mr.group(1).upper()))
            except Exception:
                continue
    for jl in (
        RAG_ROOT / "outputs" / "paired_submodule_rag_v3.jsonl",
        AD_SCALE.parent / "ad_rag" / "outputs" / "paired_submodule_rag_v2.jsonl",
        RAG_LAB / "outputs" / "paired_submodule_rag.jsonl",
    ):
        if not jl.is_file():
            continue
        for line in jl.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                rid = str(rec.get("id") or "")
                if rid:
                    used_ids.add(rid)
                src = rec.get("source") or {}
                bid = str(src.get("board_id") or "")
                anc = src.get("anchor_ic") or (rec.get("gt_topology") or {}).get("anchor_ic") or {}
                ref = str(anc.get("ref") or "").upper() if isinstance(anc, dict) else ""
                if bid and ref:
                    used_board_ic.add((bid, ref))
            except Exception:
                continue
    return used_ids, used_board_ic


def _scan_board_for_thin_ics(
    args: Tuple[str, str, str, int, List[str], bool, Set[Tuple[str, str]]]
) -> List[Dict[str, Any]]:
    bid, repo, pcb_path_str, stars, sch_files, has_curated, used_board_ic = args
    pcb_path = Path(pcb_path_str)
    out: List[Dict[str, Any]] = []
    try:
        parsed = parse_kicad_pcb(pcb_path)
        if not parsed.components or len(parsed.components) < 6:
            return out
        sch_blob = ""
        for sf in sch_files:
            try:
                sch_blob += "\n" + Path(sf).read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
        if not sch_blob:
            return out

        picked_cats: Set[str] = set()
        for c in parsed.components:
            if len(c.pads) < 3:
                continue
            ref_u = (c.ref or "").strip().upper()
            if not ref_u or ref_u.startswith(("#", "TP", "MH", "H", "FID")):
                continue
            if (bid, ref_u) in used_board_ic:
                continue
            val = (c.value or "").strip()
            fp = (c.footprint or "").strip()
            if len(val) < 3:
                continue
            search_str = f"{val} {fp}"

            matched_cat = None
            for cat, (fam, pat, neg) in THIN_L2_SPECS.items():
                if cat in picked_cats:
                    continue
                if pat.search(search_str) and not (neg and neg.search(search_str)):
                    matched_cat = (cat, fam)
                    break
            if not matched_cat:
                continue

            if f'"{c.ref}"' not in sch_blob and f'"{val}"' not in sch_blob:
                continue

            ic_nets = {p.net_name for p in c.pads if p.net_name}
            if len(ic_nets) < 2:
                continue
            conn_cnt = 0
            for other in parsed.components:
                if other.ref == c.ref:
                    continue
                d = ((other.x - c.x) ** 2 + (other.y - c.y) ** 2) ** 0.5
                if d <= 24.0 and any(p.net_name in ic_nets for p in other.pads if p.net_name):
                    conn_cnt += 1
                    if conn_cnt >= 3:
                        break
            if conn_cnt < 2:
                continue

            cat, fam = matched_cat
            picked_cats.add(cat)
            xs = [p.abs_x for p in c.pads]
            ys = [p.abs_y for p in c.pads]
            pkg_w = round(max(xs) - min(xs), 2) if xs else 4.0
            pkg_h = round(max(ys) - min(ys), 2) if ys else 4.0
            safe_ref = re.sub(r"[^A-Za-z0-9_]+", "_", ref_u)
            tid = f"w4k_{bid[:36]}__{safe_ref}"
            q_score = min(
                95.0,
                55.0 + min(25.0, conn_cnt * 6.0) + min(15.0, stars * 0.2) + (10.0 if has_curated else 0.0),
            )
            out.append({
                "template_id": tid,
                "board_id": bid,
                "source_repo": repo,
                "license": "open_source_verified",
                "family": fam,
                "quality_score": round(q_score, 2),
                "target_l2_hint": cat,
                "ic": {
                    "ref": c.ref,
                    "value": val[:48],
                    "pin_count": len(c.pads),
                    "pkg_mm": [pkg_w, pkg_h],
                },
                "_pcb_path": pcb_path_str,
                "_sch_files": sch_files,
                "_has_curated_sch": has_curated,
                "_stars": stars,
            })
    except Exception:
        pass
    return out


def _sanitize_fact(fact: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure clean neutral metadata and zero competitor words in fact fields."""
    fact["source_cad"] = "open_eda_paired"
    fact["source_license"] = fact.get("license") or "open_source_verified"
    sc = fact.get("schematic_context")
    if isinstance(sc, dict):
        sfile = str(sc.get("sheet_file") or "")
        if sfile:
            sfile = re.sub(r"\.kicad_sch$", "", sfile, flags=re.I)
            sc["sheet_file"] = COMPETITOR_RE.sub("eda", sfile)
            fact["sheet_file"] = sc["sheet_file"]
        for k in ("title", "sheet_name"):
            if isinstance(sc.get(k), str):
                sc[k] = COMPETITOR_RE.sub("eda", sc[k])
    return fact


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--items-per-shard", type=int, default=18)
    ap.add_argument("--start-index", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()

    t0 = time.time()
    total_target = args.num_shards * args.items_per_shard
    per_cat_target = max(4, (total_target + len(THIN_L2_SPECS) - 1) // len(THIN_L2_SPECS))

    used_ids, used_board_ic = _collect_existing_used_keys()
    print(f"[kicad-w4] excluding {len(used_ids)} existing IDs & {len(used_board_ic)} (board,ref) pairs", flush=True)

    splits = json.loads((GNN_LAB / "data" / "splits_v2.json").read_text(encoding="utf-8"))
    bs = splits.get("board_splits", {})
    test_boards = (
        set(bs["test"])
        if "test" in bs and isinstance(bs["test"], list)
        else {k for k, v in bs.items() if v == "test"}
    )

    manifest = json.loads((GNN_LAB / "data" / "manifest_v2.json").read_text(encoding="utf-8"))["boards"]
    bmap = {b["board_id"]: b for b in manifest}

    curated = json.loads((SCH_LAB / "data" / "curated_sheets.json").read_text(encoding="utf-8"))
    bench_50 = {str(Path(p).resolve()).lower() for p in curated.get("test_bench_50", [])}
    curated_map = {str(Path(s["path"]).resolve()).lower(): s for s in curated.get("kept_sheets", [])}
    curated_by_board = {
        s.get("board_id", "")
        for s in curated.get("kept_sheets", [])
        if s.get("split") in ("train", "val") and str(Path(s["path"]).resolve()).lower() not in bench_50
    }

    sch_root = GNN_LAB / "data" / "raw_v2_sch"
    sym_re = re.compile(r'\(property\s+"Value"\s+"([^"]+)"', re.I)
    scan_jobs = []
    for bid, binfo in bmap.items():
        if bid in test_boards:
            continue
        repo = str(binfo.get("repo", bid))
        if COMPETITOR_RE.search(bid) or COMPETITOR_RE.search(repo):
            continue
        pcb_p = GNN_LAB / binfo["local_file"]
        sdir = sch_root / bid
        if not pcb_p.exists() or not sdir.exists():
            continue
        sfiles = [p for p in sdir.glob("*.kicad_sch") if str(p.resolve()).lower() not in bench_50]
        if not sfiles:
            continue
        quick_hit = False
        for sf in sfiles:
            try:
                vals = " ".join(sym_re.findall(sf.read_text(encoding="utf-8", errors="ignore")))
            except Exception:
                continue
            for _, (_, pat, neg) in THIN_L2_SPECS.items():
                if pat.search(vals) and not (neg and neg.search(vals)):
                    quick_hit = True
                    break
            if quick_hit:
                break
        if quick_hit:
            scan_jobs.append((
                bid,
                repo,
                str(pcb_p),
                int(binfo.get("stars", 0)),
                [str(p) for p in sfiles],
                bid in curated_by_board,
                used_board_ic,
            ))

    print(f"[kicad-w4] pre-filtered {len(scan_jobs)} candidate boards ({time.time()-t0:.1f}s), scanning ICs...", flush=True)
    raw_cands: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_scan_board_for_thin_ics, scan_jobs):
            raw_cands.extend(res)

    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in raw_cands:
        if c["template_id"] not in used_ids:
            by_cat[c["target_l2_hint"]].append(c)

    selected: List[Dict[str, Any]] = []
    seen_tids: Set[str] = set()
    repo_counts: Dict[str, int] = defaultdict(int)
    pre_quota = max(6, int(per_cat_target * 1.8))

    for cat in THIN_L2_SPECS:
        pool = by_cat[cat]
        pool.sort(key=lambda x: ((20.0 if x["_has_curated_sch"] else 0.0) + x["quality_score"]), reverse=True)
        picked = 0
        for max_repo in (1, 2, 3):
            for c in pool:
                if picked >= pre_quota:
                    break
                if c["template_id"] in seen_tids or repo_counts[c["source_repo"]] >= max_repo:
                    continue
                seen_tids.add(c["template_id"])
                repo_counts[c["source_repo"]] += 1
                selected.append(c)
                picked += 1
        print(f"  [pool] {cat:28s}: found={len(pool):3d}, queued={picked:2d}", flush=True)

    by_board: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in selected:
        by_board[t["_pcb_path"]].append(t)

    renders_root = RAG_ROOT / "rendered_kicad_w4"
    renders_root.mkdir(parents=True, exist_ok=True)
    rjobs = [(p, ts, renders_root, curated_map) for p, ts in by_board.items()]
    rendered: List[Dict[str, Any]] = []
    cat_by_tid = {t["template_id"]: t["target_l2_hint"] for t in selected}

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_render_paired_board_group, rjobs), 1):
            for it in res:
                it["target_l2_hint"] = cat_by_tid.get(it["id"], "unknown")
                it["fact"]["target_l2_hint"] = it["target_l2_hint"]
                _sanitize_fact(it["fact"])
                rendered.append(it)
            if i % 20 == 0 or i == len(rjobs):
                print(f"  [render] boards {i}/{len(rjobs)} -> rendered {len(rendered)} pairs ({time.time()-t0:.1f}s)", flush=True)

    final_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in rendered:
        final_by_cat[it["target_l2_hint"]].append(it)

    # Round-robin across the 10 thin L2 categories until we hit exact total_target
    for cat in THIN_L2_SPECS:
        final_by_cat[cat].sort(
            key=lambda x: ((20.0 if x["is_curated_sch"] else 0.0) + x["auto_quality_score"]),
            reverse=True,
        )

    kept: List[Dict[str, Any]] = []
    cat_summary: Dict[str, int] = defaultdict(int)
    cursors = {cat: 0 for cat in THIN_L2_SPECS}
    while len(kept) < total_target:
        progressed = False
        for cat in THIN_L2_SPECS:
            if len(kept) >= total_target:
                break
            idx = cursors[cat]
            arr = final_by_cat[cat]
            if idx < len(arr):
                kept.append(arr[idx])
                cursors[cat] += 1
                cat_summary[cat] += 1
                progressed = True
        if not progressed:
            break

    rng = random.Random(args.seed)
    rng.shuffle(kept)

    shards_root = RAG_ROOT / "shards"
    pdir = shards_root / "prompts"
    out_dir = RAG_ROOT / "outputs"
    pdir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (RAG_ROOT / "logs").mkdir(parents=True, exist_ok=True)

    new_shards_pairs: List[Tuple[str, int]] = []
    shard_summaries = []
    for offset in range(args.num_shards):
        chunk = kept[offset * args.items_per_shard : (offset + 1) * args.items_per_shard]
        if not chunk:
            break
        sname = f"kicad_w4_{args.start_index + offset:02d}"
        sinfo = _copy_items_to_dir(chunk, shards_root / sname, sname)
        shard_summaries.append(sinfo)
        new_shards_pairs.append((sname, sinfo["count"]))

        pfile = pdir / f"{sname}.md"
        txt = PROMPT_TMPL.format(
            root=str(RAG_ROOT),
            ad_scale=str(AD_SCALE),
            shard=sname,
            count=sinfo["count"],
            l2_list=L2_LIST_STR,
        )
        pfile.write_text(txt, encoding="utf-8")
        print(f"CREATED_SHARD {sname}: {sinfo['count']} pairs -> {pfile}", flush=True)

    # Append cleanly into RAG_ROOT / shards_index.json without overwriting existing ad_scale_* entries
    idx_path = RAG_ROOT / "shards_index.json"
    old_idx = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.is_file() else {}
    new_names = {n for n, _ in new_shards_pairs}
    prev_shards = [tuple(x) for x in old_idx.get("shards", []) if x[0] not in new_names]
    merged_shards = prev_shards + new_shards_pairs
    old_idx["shards"] = merged_shards
    old_idx["total_items"] = sum(c for _, c in merged_shards)
    old_idx["kicad_w4_cat_summary"] = dict(cat_summary)
    idx_path.write_text(json.dumps(old_idx, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "elapsed_sec": round(time.time() - t0, 1),
                "total_kept": len(kept),
                "target_l2_counts": dict(cat_summary),
                "shards": new_shards_pairs,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
