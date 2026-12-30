#!/usr/bin/env python3
"""Batch-export curated open-source Altium Designer flagship boards using local
Altium Designer 26 (X2.EXE) -> render vector PDFs with PyMuPDF -> align sheets
with AD26 native compiled IR (BOM + MPN + pin-level netlist) -> slice into
<= 18 items/shard for gpt-6.3-astra xhigh multimodal RAG distillation."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf
import yaml

ROOT = Path(r"e:\rwkk\tools\pcb-rag-judge-lab")
AD26_TOOLS = ROOT / "tools_ad26"
X2_EXE = Path(r"C:\Program Files\Altium\AD26\X2.EXE")
FLAGSHIP_ROOT = ROOT / "altium_flagships"
REPOS_DIR = FLAGSHIP_ROOT / "repos"
EXPORTS_DIR = FLAGSHIP_ROOT / "exports"
SHARDS_DIR = ROOT / "shards"
PROMPTS_DIR = SHARDS_DIR / "prompts"

MAX_ITEMS_PER_SHARD = 18

BOARD_CATALOG = [
    {
        "board_id": "odrive_v3",
        "repo": "odriverobotics/ODriveHardware",
        "license": "MIT",
        "domain": "high_power_foc_motor_drive",
        "glob": "ODriveHardware/v3/*.PrjPcb",
    },
    {
        "board_id": "zynq_video",
        "repo": "antmicro/zynq-video-board",
        "license": "Apache-2.0",
        "domain": "fpga_soc_highspeed_video_carrier",
        "glob": "zynq-video-board*/**/*.PrjPcb",
    },
    {
        "board_id": "limesdr_mini_v2",
        "repo": "myriadrf/LimeSDR-Mini-v2",
        "license": "Solderpad-Hardware-2.1 (Apache-2.0)",
        "domain": "rf_sdr_ecp5_fpga_usb3",
        "glob": "LimeSDR-Mini-v2/**/*.PrjPcb",
    },
    {
        "board_id": "limesdr_xtrx",
        "repo": "myriadrf/LimeSDR-XTRX",
        "license": "Solderpad-Hardware-2.1 (Apache-2.0)",
        "domain": "rf_sdr_artix7_fpga_pcie",
        "glob": "LimeSDR-XTRX/hardware/1v4/*.PrjPcb",
    },
    {
        "board_id": "google_coral_baseboard",
        "repo": "antmicro/google-coral-baseboard",
        "license": "Apache-2.0",
        "domain": "edge_tpu_usbc_eth_csi_baseboard",
        "glob": "google-coral-baseboard*/**/*.PrjPcb",
    },
    {
        "board_id": "ultrascale_plus_module",
        "repo": "antmicro/ultrascale-plus-processing-module",
        "license": "Apache-2.0",
        "domain": "zynq_ultrascale_fpga_highspeed_power",
        "glob": "ultrascale-plus-processing-module*/**/*.PrjPcb",
    },
]

BATCH2_CATALOG = [
    {
        "board_id": "jetson_tx2_baseboard",
        "repo": "antmicro/jetson-tx2-deep-learning-platform",
        "license": "Apache-2.0",
        "domain": "jetson_tx2_industrial_baseboard_power_eth_can",
        "glob": "jetson-tx2-platform-src/**/jetson-tx-baseboard.PrjPcb",
    },
    {
        "board_id": "apalis_smart_vision",
        "repo": "antmicro/apalis-smart-vision-baseboard",
        "license": "Apache-2.0",
        "domain": "industrial_vision_eth_csi_power_baseboard",
        "glob": "apalis-smart-vision-src/**/*.PrjPcb",
    },
    {
        "board_id": "riscv_badge_fe310",
        "repo": "antmicro/riscv-badge-hw",
        "license": "Apache-2.0",
        "domain": "riscv_mcu_bms_charger_led_audio",
        "glob": "riscv-badge-src/**/*Badge*.PrjPcb",
    },
    {
        "board_id": "parallella_lcd_board",
        "repo": "antmicro/parallella-lcd-baseboard",
        "license": "Apache-2.0",
        "domain": "lvds_lcd_backlight_boost_baseboard",
        "glob": "parallella-lcd-src/**/*.PrjPCB",
    },
    {
        "board_id": "odrive_v2_inverter",
        "repo": "odriverobotics/ODriveHardware",
        "license": "MIT",
        "domain": "high_power_3phase_motor_inverter",
        "glob": "ODriveHardware/v2/Inverter.PrjPcb",
    },
]

IC_REF_RE = re.compile(r"^(U|IC|Q|T|L|J|X|Y|D|FB|FL)\d+", re.IGNORECASE)
PURE_IC_RE = re.compile(r"^(U|IC|Q|M|T)\d+", re.IGNORECASE)
NON_BOM_RE = re.compile(r"^(TP|FID|MH|H|M|LOGO|FRAME|NT|MECH)\d*", re.IGNORECASE)


def find_prj(board: dict[str, Any]) -> Path | None:
    hits = sorted(REPOS_DIR.glob(board["glob"]))
    return hits[-1] if hits else None


def run_ad26_batch(jobs: list[tuple[dict[str, Any], Path, Path]]) -> None:
    """Run AD26 once for all pending projects."""
    tpl = (AD26_TOOLS / "ad26_batch_template.OutJob").read_text(encoding="utf-8")
    job_lines = []
    for board, prj_path, out_dir in jobs:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_pdf = out_dir / "sch_pcb_export.pdf"
        out_ir = out_dir / "ad26_compiled_ir.json"
        out_oj = out_dir / "batch_job.OutJob"
        if out_pdf.exists() and out_pdf.stat().st_size > 10000 and out_ir.exists() and out_ir.stat().st_size > 500:
            print(f"[SKIP_CACHED] {board['board_id']}", flush=True)
            continue
        oj_text = (
            tpl.replace("__OUT_PDF__", str(out_pdf))
            .replace("__OUT_DIR__", str(out_dir))
            .replace("__OUT_FILE__", "sch_pcb_export.pdf")
        )
        out_oj.write_text(oj_text, encoding="ascii", errors="ignore")
        job_lines.append(f"{prj_path}|{out_oj}|{out_ir}")

    if not job_lines:
        print("ALL_AD26_EXPORTS_CACHED", flush=True)
        return

    log_path = AD26_TOOLS / "batch_run.log"
    if log_path.exists():
        log_path.unlink()
    jobs_file = AD26_TOOLS / "batch_jobs.txt"
    jobs_file.write_text("\n".join(job_lines) + "\n", encoding="ascii", errors="ignore")

    cmd_str = f'"{X2_EXE}" -RScriptingSystem:RunScript(ProjectName="{AD26_TOOLS / "ad26_batch_export.PrjScr"}"|ProcName="ad26_batch_export.pas>RunBatchExport")'
    print(f"LAUNCHING_AD26_BATCH | jobs={len(job_lines)} | cmd={cmd_str}", flush=True)
    proc = subprocess.Popen(cmd_str)

    deadline = time.time() + max(90, len(job_lines) * 60)
    last_log_len = -1
    last_progress_ts = time.time()
    done = False
    while time.time() < deadline:
        if proc.poll() is not None:
            done = True
            break
        if log_path.exists():
            txt = log_path.read_text(encoding="utf-8", errors="replace")
            if len(txt) != last_log_len:
                last_log_len = len(txt)
                last_progress_ts = time.time()
            if "BATCH_DONE" in txt:
                done = True
                time.sleep(4)
                break
        if time.time() - last_progress_ts > 45:
            print("AD26_STALL_WATCHDOG_TRIGGERED (>45s no log progress, likely modal dialog)", flush=True)
            break
        time.sleep(3)

    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
    print(f"AD26_BATCH_FINISHED | done={done}", flush=True)
    if log_path.exists():
        print(log_path.read_text(encoding="utf-8", errors="replace"), flush=True)


def clean_sheet_components(sheet: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for c in sheet.get("components") or []:
        ref = (c.get("ref") or "").strip()
        if not ref or "?" in ref or NON_BOM_RE.match(ref):
            continue
        params = c.get("params") or {}
        val = (
            params.get("Value")
            or params.get("Comment")
            or params.get("Part Number")
            or params.get("MPN")
            or params.get("Manufacturer Part Number")
            or c.get("description")
            or ""
        )
        mpn = (
            params.get("Manufacturer Part Number")
            or params.get("MPN")
            or params.get("Part Number")
            or params.get("PartNumber")
            or ""
        )
        mfr = params.get("Manufacturer") or params.get("MFR") or ""
        pins = c.get("pins") or []
        nets = sorted({(p.get("net") or "").strip() for p in pins if (p.get("net") or "").strip()})
        out.append(
            {
                "ref": ref,
                "value": str(val).strip()[:60],
                "mpn": str(mpn).strip()[:60],
                "manufacturer": str(mfr).strip()[:40],
                "footprint": (c.get("footprint") or "").strip()[:50],
                "description": (c.get("description") or "").strip()[:80],
                "pin_count": len(pins),
                "nets": nets[:24],
            }
        )
    return out


def align_pdf_and_ir(board: dict[str, Any], out_dir: Path) -> list[dict[str, Any]]:
    pdf_path = out_dir / "sch_pcb_export.pdf"
    ir_path = out_dir / "ad26_compiled_ir.json"
    if not pdf_path.exists() or not ir_path.exists():
        print(f"[MISSING_EXPORT] {board['board_id']} pdf={pdf_path.exists()} ir={ir_path.exists()}", flush=True)
        return []

    ir = json.loads(ir_path.read_text(encoding="utf-8", errors="replace"))
    sheets = ir.get("sheets") or []
    doc = pymupdf.open(str(pdf_path))
    n_pages = len(doc)
    n_sheets = len(sheets)
    print(f"[ALIGN] {board['board_id']}: pdf_pages={n_pages}, ir_sheets={n_sheets}", flush=True)

    # Render all pages first
    png_dir = out_dir / "rendered_pages"
    png_dir.mkdir(parents=True, exist_ok=True)
    page_texts: list[str] = []
    page_pngs: list[Path] = []
    for idx in range(n_pages):
        pg = doc[idx]
        page_texts.append(pg.get_text("text"))
        # Target max dimension ~2000px for crisp multimodal reading
        max_dim = max(pg.rect.width, pg.rect.height, 1.0)
        scale = min(2.2, max(1.1, 1950.0 / max_dim))
        pix = pg.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        out_png = png_dir / f"page_{idx+1:02d}.png"
        pix.save(str(out_png))
        page_pngs.append(out_png)
    doc.close()

    # Check if last page is the PCB composite print (usually n_pages == n_sheets + 1)
    pcb_overview_png: Path | None = None
    sch_page_indices = list(range(n_pages))
    if n_pages > n_sheets:
        pcb_overview_png = page_pngs[-1]
        sch_page_indices = list(range(n_pages - 1))

    # Match each IR sheet to best PDF page by component designator overlap & filename hit
    used_pages: set[int] = set()
    items: list[dict[str, Any]] = []
    for s_idx, sheet in enumerate(sheets):
        comps = clean_sheet_components(sheet)
        n_ics = sum(1 for c in comps if PURE_IC_RE.match(c["ref"]))
        if len(comps) < 5 or (n_ics == 0 and len(comps) < 12):
            print(f"  [FILTER_SKIP] {board['board_id']}/{sheet['file']} comps={len(comps)} ics={n_ics}", flush=True)
            continue

        refs = [c["ref"] for c in comps]
        stem = Path(sheet["file"]).stem.lower()
        best_pg = None
        best_score = -1
        for pi in sch_page_indices:
            if pi in used_pages:
                continue
            txt = page_texts[pi]
            txt_lo = txt.lower()
            tokens = set(re.findall(r"\b[A-Za-z]{1,4}\d+[A-Za-z]?\b", txt))
            overlap = sum(1 for r in refs if r in tokens)
            bonus = 5 if stem in txt_lo else 0
            sc = overlap * 10 + bonus
            if sc > best_score:
                best_score = sc
                best_pg = pi

        if best_pg is None:
            continue
        used_pages.add(best_pg)

        slug = re.sub(r"[^A-Za-z0-9_]+", "_", Path(sheet["file"]).stem).strip("_")[:36]
        item_id = f"ad_{board['board_id']}__{slug}__p{best_pg+1:02d}"

        # Summarize key ICs, passives, and top nets
        ics = sorted(
            [c for c in comps if PURE_IC_RE.match(c["ref"])],
            key=lambda x: (-x["pin_count"], x["ref"]),
        )
        net_counter = Counter()
        for c in comps:
            for n in c["nets"]:
                if not n.upper().startswith("NET"):
                    net_counter[n] += 1

        fact_obj = {
            "id": item_id,
            "source_cad": "altium_native_ad26",
            "source_repo": board["repo"],
            "source_license": board["license"],
            "domain_hint": board["domain"],
            "sheet_file": sheet["file"],
            "pdf_page": best_pg + 1,
            "has_pcb_overview": pcb_overview_png is not None,
            "stats": {
                "active_components": len(comps),
                "ic_and_active_count": len(ics),
                "named_net_count": len(net_counter),
                "total_ir_nets": sheet.get("net_count", 0),
            },
            "key_ics": ics[:12],
            "sample_components": comps[:45],
            "top_named_nets": [n for n, _ in net_counter.most_common(35)],
        }

        items.append(
            {
                "id": item_id,
                "board_id": board["board_id"],
                "repo": board["repo"],
                "license": board["license"],
                "sch_png": page_pngs[best_pg],
                "pcb_png": pcb_overview_png or page_pngs[best_pg],
                "fact_obj": fact_obj,
            }
        )
        print(f"  [KEPT] {item_id} | page={best_pg+1} | match_score={best_score} | comps={len(comps)} ics={len(ics)}", flush=True)

    return items


def build_altium_prompt(shard_name: str, count: int) -> str:
    return f"""你是拥有 20 年高速/混合信号/射频/FPGA/功率电子量产经验的资深硬件架构总工，现在参与 **Altium 顶流开源名板精标（Wave 2 兼容 Schema）** 任务，审核通过本机 Altium Designer 26 原生编译导出的**顶级开源硬件原理图页 + 整板 PCB 视图 + 原生编译网表/BOM 事实 YAML**，产出最高权威度的**电路设计方案 RAG 卡**与**子模块设计规范 RAG 卡**。

## 1. 你的独占分片与文件路径
- **共享评分校准宪法（开评前必须先全文阅读！）**：`e:\\rwkk\\tools\\pcb-rag-judge-lab\\SCORING_RUBRIC.md`
- **3 个跨波次公共校准锚点（必须先评这 3 对，使标尺与全库严格一致！）**：
  `e:\\rwkk\\tools\\pcb-rag-judge-lab\\shards\\_calibration_anchors`（清单 `manifest.json`）
  → 你的校准输出文件：`e:\\rwkk\\tools\\pcb-rag-judge-lab\\outputs\\{shard_name}_calibration.json`
- **你的独占主分片**：`{shard_name}`（共 `{count}` 页殿堂级开源名板，严格 `<= 18` 项防止 272k 上下文压缩！）
  - 分片目录：`e:\\rwkk\\tools\\pcb-rag-judge-lab\\shards\\{shard_name}`（含 `manifest.json`、`sch_images/`、`pcb_images/`、`facts/`）
  - 你的唯一主输出文件：`e:\\rwkk\\tools\\pcb-rag-judge-lab\\outputs\\{shard_name}.jsonl`
- **强制收尾校验命令（必须通过 `--wave 2`！）**：
  `& "e:\\rwkk\\tools\\pcb-rag-judge-lab\\.venv\\Scripts\\python.exe" "e:\\rwkk\\tools\\pcb-rag-judge-lab\\src\\validate_rag_output.py" --shard {shard_name} --wave 2`

## 2. 硬纪律
1. **严格隔离**：绝不修改 `packages/`、`scripts/`、`release/` 或其他分片，**只写 `{shard_name}_calibration.json` 与 `{shard_name}.jsonl`**。严禁执行 `git checkout` / `git restore`。
2. **中性术语纪律**：输出 JSON 全部字段严禁出现任何第三方竞品 EDA 软件品牌词（保持中立专业术语，但可在 `source_repo` / `source_license` 如实保留开源项目仓名与协议）。
3. **固定 28 类标准二级分类 `topology_category_l2`（必填，严格从以下 28 个枚举中选 1 个最贴切的）**：
   `sync_buck_converter, async_buck_converter, boost_or_buck_boost, ldo_linear_regulator, power_mux_or_ideal_diode, battery_charger_or_bms, audio_codec_or_dac_adc, class_d_or_audio_amp, opamp_filter_or_gain, precision_adc_frontend, analog_mux_or_reference, mcu_core_decoupling_xtal, mcu_flash_or_memory_bus, fpga_or_soc_power_io, clock_gen_or_pll, usb_c_pd_or_esd, usb_uart_or_hub_bridge, ethernet_phy_or_poe, can_rs485_fieldbus, lvds_or_highspeed_diff, i2c_spi_level_shift_io, rf_transceiver_matching, rf_switch_or_lna_pa, gnss_or_antenna_frontend, imu_or_mems_sensor, env_temp_current_sensor, motor_or_hbridge_driver, led_or_relay_driver`
4. **评分公式严格对齐宪法**：
   - 所有子维度取 `[1.0, 5.0]` 步长 `0.5`；
   - `pcb_grade_overall = 0.25*compactness + 0.35*current_flow_si_pi + 0.20*symmetry_alignment + 0.20*routability_fanout`（误差 `<= 0.06`）；
   - `sch_grade_overall = 0.30*signal_flow_clarity + 0.25*power_gnd_discipline + 0.25*whitespace_text_hygiene + 0.20*wire_vs_label_balance`（误差 `<= 0.06`）；
   - 档位：`>= 4.45` `masterpiece`、`3.65..4.44` `solid`、`2.65..3.64` `mediocre`、`< 2.65` `flawed`。
   - 注意：本分片 `pcb_images/` 为整板 PCB 复合视图或与原理图同页图；请如实依据图中可见的真实布板/封装密度、接口隔离、器件位号进行客观评价，绝不编造看不见的细节！
5. **可执行量化规则 + 真看图 + 真实位号引用**：
   - `pcb_layout_rules` >= 3 条、`sch_drawing_rules` >= 2 条，**每条 `>= 18` 字**；
   - `visual_critique_pcb` 与 `visual_critique_sch` 均 `>= 45` 字，必须点名本页图中真实可见的器件位号（如 `U1/C12/R5/L1/J2`）与具体设计细节；
   - `design_scheme_rag.electrical_specs` 必填 6 键：`vin_v`, `vout_v`, `current_or_power`, `clock_or_freq`, `protocol_or_interface`, `key_ic_mpn`（图中/YAML 未明示则填 `null`，绝不瞎猜！）；
   - 每条 JSON 额外带上 `"source_repo"` 和 `"source_license"`（从对应 `facts/<id>.yaml` 原样抄录）。
6. **真看图 + 增量落盘**：每次读 3–4 项的 `sch_images` + `pcb_images` + `facts`，审完立即追加写入 `e:\\rwkk\\tools\\pcb-rag-judge-lab\\outputs\\{shard_name}.jsonl`（每行 1 个紧凑合法 UTF-8 JSON 对象）。

## 3. 输出字段格式（与 Wave 2 校验脚本 100% 兼容）
校准文件 `{shard_name}_calibration.json` 含 `{{"shard": "{shard_name}", "anchors": [...]}}`（3 个锚点）。
主输出每行 JSON 必须包含：`id`, `source_repo`, `source_license`, `family_auto`（取 YAML 中 `domain_hint`）, `topology_category_l2`, `fine_topology_type`, `subcircuit_title`, `pcb_subscores`, `pcb_grade_overall`, `pcb_tier`, `sch_subscores`, `sch_grade_overall`, `sch_tier`, `scheme_engineering_grade`, `submodule_rag` (`sch_drawing_rules`, `pcb_layout_rules`, `sch_to_pcb_mapping`, `review_pitfalls`, `rag_summary_zh`, `rag_summary_en`), `design_scheme_rag` (`core_ic_role`, `electrical_specs`, `power_rails_and_strategy`, `key_peripheral_bom_pattern`, `protection_and_filtering`, `applicable_scenarios`, `scheme_summary_zh`, `scheme_summary_en`), `visual_critique_pcb`, `visual_critique_sch`, `label_audit_flags`。

完成后立刻运行 `--wave 2` 校验命令，确认输出 **`PASS [{shard_name}] {count}/{count} pairs | cal=3/3`** 即可完工！
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1, choices=[1, 2])
    args = ap.parse_args()

    catalog = BOARD_CATALOG if args.batch == 1 else BATCH2_CATALOG
    start_shard_idx = 1 if args.batch == 1 else 3

    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    for board in catalog:
        prj = find_prj(board)
        if prj is None:
            print(f"[SKIP_NOT_FOUND] {board['board_id']} ({board['glob']})", flush=True)
            continue
        out_dir = EXPORTS_DIR / board["board_id"]
        jobs.append((board, prj, out_dir))
        print(f"[QUEUED] {board['board_id']} -> {prj}", flush=True)

    if not jobs:
        print("NO_ALTIUM_PROJECTS_FOUND")
        return 1

    run_ad26_batch(jobs)

    all_items: list[dict[str, Any]] = []
    for board, _, out_dir in jobs:
        all_items.extend(align_pdf_and_ir(board, out_dir))

    print(f"TOTAL_CURATED_ALTIUM_SHEETS={len(all_items)}", flush=True)
    if not all_items:
        return 1

    # Balanced slicing <= 19 items/shard
    n_shards = max(1, (len(all_items) + MAX_ITEMS_PER_SHARD - 1) // MAX_ITEMS_PER_SHARD)
    per_shard = (len(all_items) + n_shards - 1) // n_shards
    shard_idx = start_shard_idx
    manifest_summary = []
    for start in range(0, len(all_items), per_shard):
        chunk = all_items[start : start + per_shard]
        shard_name = f"altium_flagship_{shard_idx:02d}"
        shard_idx += 1
        s_dir = SHARDS_DIR / shard_name
        if s_dir.exists():
            shutil.rmtree(s_dir)
        (s_dir / "sch_images").mkdir(parents=True, exist_ok=True)
        (s_dir / "pcb_images").mkdir(parents=True, exist_ok=True)
        (s_dir / "facts").mkdir(parents=True, exist_ok=True)

        m_items = []
        for it in chunk:
            iid = it["id"]
            sch_rel = f"sch_images/{iid}_sch.png"
            pcb_rel = f"pcb_images/{iid}.png"
            fact_rel = f"facts/{iid}.yaml"
            shutil.copy2(it["sch_png"], s_dir / sch_rel)
            shutil.copy2(it["pcb_png"], s_dir / pcb_rel)
            (s_dir / fact_rel).write_text(
                yaml.safe_dump(it["fact_obj"], allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            m_items.append(
                {
                    "id": iid,
                    "family": it["fact_obj"]["domain_hint"],
                    "source_repo": it["repo"],
                    "source_license": it["license"],
                    "pcb_image": pcb_rel,
                    "sch_image": sch_rel,
                    "fact": fact_rel,
                }
            )

        (s_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "shard": shard_name,
                    "count": len(m_items),
                    "source": "altium_open_source_flagships_ad26_native",
                    "items": m_items,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (PROMPTS_DIR / f"{shard_name}.md").write_text(
            build_altium_prompt(shard_name, len(m_items)),
            encoding="utf-8",
        )
        manifest_summary.append((shard_name, len(m_items)))
        print(f"CREATED_SHARD {shard_name}: {len(m_items)} sheets -> {s_dir}", flush=True)

    print("ALTIUM_SHARDS_READY:", manifest_summary, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
