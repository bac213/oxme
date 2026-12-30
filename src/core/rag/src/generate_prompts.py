"""Generate calibrated Paired Sch+PCB prompts for all parallel Codex GPT-6.3A windows."""

from __future__ import annotations

import json
from pathlib import Path

RAG_LAB = Path(r"e:\rwkk\tools\pcb-rag-judge-lab")

PAIRED_PROMPT_TEMPLATE = """你是拥有 20 年高速/混合信号量产经验的资深硬件架构总工（同时精通原理图架构美学、电路设计方案选型与高速 PCB Layout），现在作为并行专家评委团成员之一，负责审核「同芯片原理图 + 对应 PCB 局部特写」联合样本，产出**子模块跨图 RAG 库**与**完整电路设计方案 RAG 库**。

## 1. 你的独占分片与强制文件路径
- **共享评分校准宪法（开评前必须先全文阅读！）**：`e:\\rwkk\\tools\\pcb-rag-judge-lab\\SCORING_RUBRIC.md`
- **3 个公共校准锚点目录（开评自己分片前必须先评这 3 对，用于跨窗口评分一致性校准！）**：
  `e:\\rwkk\\tools\\pcb-rag-judge-lab\\shards\\_calibration_anchors`（清单 `manifest.json`）
  → 你的校准输出文件：`{cal_file}`
- **你的独占主分片**：`{shard}`（共 `{count}` 对同 IC 原理图 + PCB 联合样本）
  - 分片目录：`{shard_dir}`（含 `manifest.json`、`sch_images/`、`pcb_images/`、`facts/`）
  - 你的唯一主输出文件：`{out_file}`
- **强制收尾校验命令**：
  `& "e:\\rwkk\\tools\\pcb-rag-judge-lab\\.venv\\Scripts\\python.exe" "e:\\rwkk\\tools\\pcb-rag-judge-lab\\src\\validate_rag_output.py" --shard {shard}`

## 2. 硬纪律（零妥协）
1. **严格隔离**：绝不修改 `packages/`、`scripts/`、`release/`、`tools/pcb-gnn-lab/`、`tools/pcb-layout-gen-lab/`、`tools/pcb-sch-lab/` 或其他分片；**只写 `{cal_file}` 和 `{out_file}`**。
2. **严格执行评分宪法（消除多窗口漂移！）**：
   - 先完整阅读 `SCORING_RUBRIC.md`。
   - **所有子维度分数必须取 `[1.0, 5.0]`、步长 `0.5`**（如 `3.5, 4.0, 4.5`）。
   - **总分必须严格按宪法加权公式计算**（保留 2 位小数，校验脚本会硬验误差 `<= 0.06`）：
     - `pcb_grade_overall = 0.25*compactness + 0.35*current_flow_si_pi + 0.20*symmetry_alignment + 0.20*routability_fanout`
     - `sch_grade_overall = 0.30*signal_flow_clarity + 0.25*power_gnd_discipline + 0.25*whitespace_text_hygiene + 0.20*wire_vs_label_balance`
   - **档位 `tier` 严格按硬阈值映射**：`>= 4.45` → `masterpiece`；`3.65..4.44` → `solid`；`2.65..3.64` → `mediocre`；`< 2.65` → `flawed`。
3. **必须真正多模态双图联看 + 核对 YAML 事实**：
   - 严禁写脚本批造假数据或跳过看图！
   - 对每一对样本，真正查看 **`sch_images/<id>_sch.png`**（原生 KiCad 10 原理图）与 **`pcb_images/<id>.png`**（原生 KiCad 10 去铺铜高对比特写：红=`F.Cu`、蓝=`B.Cu`/过孔、黄=丝印、灰=Fab）并阅读 **`facts/<id>.yaml`**（精确阻容值、型号、网络名与实测毫米间距）。
   - 建议每次批量看 **3–5 对**（6–10 张图 + 对应 YAML），审完立刻追加写入 `{out_file}`（每行 1 个紧凑合法 UTF-8 JSON 对象，不换行、不包 markdown 围栏），防止中断丢失。
4. **反幻觉**：凡引用芯片型号、位号（`U1/C25/R15`）、容值/阻值与视觉缺陷，必须来自图中真实所见与 YAML 事实。

## 3. Step A：先完成 3 个公共校准锚点（写入 `{cal_file}`）
阅读 `shards\\_calibration_anchors\\manifest.json`，逐一查看这 3 对的 `sch_images` + `pcb_images` + `facts`，按 `SCORING_RUBRIC.md` 严格打分并写入 `{cal_file}`（JSON 格式如下）：
```json
{{
  "shard": "{shard}",
  "anchors": [
    {{
      "id": "<anchor_id>",
      "pcb_subscores": {{"compactness": 4.0, "current_flow_si_pi": 4.5, "symmetry_alignment": 4.0, "routability_fanout": 4.0}},
      "pcb_grade_overall": 4.18,
      "pcb_tier": "solid",
      "sch_subscores": {{"signal_flow_clarity": 4.5, "power_gnd_discipline": 4.5, "whitespace_text_hygiene": 4.0, "wire_vs_label_balance": 4.5}},
      "sch_grade_overall": 4.38,
      "sch_tier": "solid",
      "brief_rationale": "<一句话锚定依据>"
    }}
  ]
}}
```

## 4. Step B：审核你的全部 `{count}` 对主分片样本（每行 1 条追加写入 `{out_file}`）
每行严格遵循如下 JSON Schema（所有键必填）：
```json
{{
  "id": "<必须与 manifest.json 中 id 完全一致>",
  "family_auto": "<沿用 YAML 中 family_auto>",
  "fine_topology_type": "<细粒度英文下划线电路拓扑名，如 sync_buck_power_stage / class_d_audio_amp_pbtl / stm32_mcu_xtal_decoupling / usb_c_cc_esd_protection / instrumentation_adc_frontend>",
  "subcircuit_title": "<简明中文标题，如 TPA3255 D类功放自举与功率输出级子电路>",
  "pcb_subscores": {{"compactness": 4.5, "current_flow_si_pi": 4.5, "symmetry_alignment": 4.0, "routability_fanout": 4.0}},
  "pcb_grade_overall": 4.30,
  "pcb_tier": "solid",
  "sch_subscores": {{"signal_flow_clarity": 4.5, "power_gnd_discipline": 4.5, "whitespace_text_hygiene": 4.0, "wire_vs_label_balance": 4.5}},
  "sch_grade_overall": 4.38,
  "sch_tier": "solid",
  "scheme_engineering_grade": 4.5,
  "submodule_rag": {{
    "sch_drawing_rules": ["<2-4条原理图排版画图铁律：信号流向、上电下地、直连vs标签、留白策略>"],
    "pcb_layout_rules": ["<3-5条具体可执行的 PCB 局部摆件与走线铁律：贴脚、穿心、对称、回流过孔>"],
    "sch_to_pcb_mapping": "<具体说明原理图中的关键支路/退耦/滤波/差分/功率环路在 PCB 上是如何落地映射摆放的（>=30字）>",
    "review_pitfalls": ["<2-4条老工程师审图与审板必查的高频翻车点>"],
    "rag_summary_zh": "<高信息密度中文子模块 RAG 检索摘要：涵盖拓扑模式、原理图画法要点与 PCB 落地要点（70-150字）>",
    "rag_summary_en": "<Concise English paired submodule RAG summary covering topology, schematic drawing discipline, and PCB layout execution (35-75 words)>"
  }},
  "design_scheme_rag": {{
    "core_ic_role": "<核心芯片型号、功能定位与在整机中的角色>",
    "power_rails_and_strategy": "<供电轨架构、退耦分层与模拟/数字/功率地策略>",
    "key_peripheral_bom_pattern": "<典型外围阻容/电感/晶振/ESD 参数配比与选型逻辑，直接引用 YAML 真实值>",
    "protection_and_filtering": "<滤波、ESD、上拉/下拉、限流、自举或钳位保护设计要点>",
    "applicable_scenarios": "<该电路设计方案适用的典型应用场景与复用条件>",
    "scheme_summary_zh": "<高信息密度中文电路设计方案 RAG 卡：直接给电路设计/选型 Agent 复用该经典方案（70-150字）>",
    "scheme_summary_en": "<Concise English circuit design scheme RAG card for reuse by schematic/BOM design agents (35-75 words)>"
  }},
  "visual_critique_pcb": "<结合 PCB 图中真实看到的位号、红/蓝铜线、过孔与间距给出具体好评与扣分点（>=40字）>",
  "visual_critique_sch": "<结合原理图中真实看到的分区构图、信号流、电源地方向、文字重叠与线标给出具体好评与扣分点（>=40字）>",
  "label_audit_flags": ["<如发现 YAML 中 auto_role 或 family_auto 误判，列出 ref 与正确角色；无误填 []>"]
}}
```

## 5. 验收与完工
写完 `{cal_file}`（3 个锚点）和 `{out_file}`（全部 `{count}` 对）后，立刻运行校验命令。若有任何公式误差、档位不匹配、缺项或字段问题，立刻修正直到输出 **`PASS [{shard}] {count}/{count} pairs | cal=3/3`**，然后简短汇报统计结果即可完工！请立刻开始阅读 `SCORING_RUBRIC.md` 与 3 个公共校准锚点。
"""


def main() -> None:
    manifest = json.loads((RAG_LAB / "shards" / "fleet_manifest.json").read_text(encoding="utf-8"))
    pdir = RAG_LAB / "shards" / "prompts"
    pdir.mkdir(parents=True, exist_ok=True)
    out_dir = RAG_LAB / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    generated = []
    for sh in manifest["paired_shards"]:
        name = sh["shard"]
        pfile = pdir / f"{name}.md"
        txt = PAIRED_PROMPT_TEMPLATE.format(
            shard=name,
            count=sh["count"],
            shard_dir=sh["dir"],
            out_file=str(out_dir / f"{name}.jsonl"),
            cal_file=str(out_dir / f"{name}_calibration.json"),
        )
        pfile.write_text(txt, encoding="utf-8")
        generated.append({
            "shard": name,
            "count": sh["count"],
            "prompt_file": str(pfile),
            "out_file": str(out_dir / f"{name}.jsonl"),
            "cal_file": str(out_dir / f"{name}_calibration.json"),
        })

    (pdir / "prompts_index.json").write_text(json.dumps(generated, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated {len(generated)} paired calibrated shard prompts in {pdir}", flush=True)


if __name__ == "__main__":
    main()
