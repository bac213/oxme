"""Generate upgraded Wave 2 prompts (L2 28-class taxonomy + electrical_specs + actionable rules + refDes grounding)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

RAG_LAB = Path(r"e:\rwkk\tools\pcb-rag-judge-lab")
sys.path.insert(0, str(RAG_LAB / "src"))
from taxonomy_l2 import L2_TAXONOMY  # noqa: E402

L2_LIST_STR = ", ".join(L2_TAXONOMY)

WAVE2_PROMPT_TEMPLATE = """你是拥有 20 年高速/混合信号量产经验的资深硬件架构总工（同时精通原理图架构美学、电路设计方案选型与高速 PCB Layout），现在参与 **Wave 2 升级版（v2 Schema）** 并行专家评委团，负责审核「同芯片原理图 + 对应 PCB 局部特写」联合样本，产出高精度的**子模块跨图 RAG 库**与**完整电路设计方案 RAG 库**。

## 1. 你的独占分片与强制文件路径
- **共享评分校准宪法（开评前必须先全文阅读！）**：`e:\\rwkk\\tools\\pcb-rag-judge-lab\\SCORING_RUBRIC.md`
- **3 个跨波次公共校准锚点（必须先评这 3 对，使 Wave 2 与 Wave 1 的 500 对严格对齐在同一标尺！）**：
  `e:\\rwkk\\tools\\pcb-rag-judge-lab\\shards\\_calibration_anchors`（清单 `manifest.json`）
  → 你的校准输出文件：`{cal_file}`
- **你的独占主分片**：`{shard}`（共 `{count}` 对同 IC 原理图 + PCB 联合样本）
  - 分片目录：`{shard_dir}`（含 `manifest.json`、`sch_images/`、`pcb_images/`、`facts/`）
  - 你的唯一主输出文件：`{out_file}`
- **强制收尾校验命令（注意 `--wave 2` 严格校验！）**：
  `& "e:\\rwkk\\tools\\pcb-rag-judge-lab\\.venv\\Scripts\\python.exe" "e:\\rwkk\\tools\\pcb-rag-judge-lab\\src\\validate_rag_output.py" --shard {shard} --wave 2`

## 2. Wave 2 四项质量升级硬纪律（必须全部满足，否则校验脚本报错！）
1. **严格隔离**：绝不修改 `packages/`、`scripts/`、`release/`、`tools/pcb-gnn-lab/`、`tools/pcb-layout-gen-lab/`、`tools/pcb-sch-lab/` 或其他分片；**只写 `{cal_file}` 和 `{out_file}`**。
2. **严格遵守统一评分宪法（消除跨窗口漂移）**：
   - 所有子维度分数必须取 **`[1.0, 5.0]` 步长 `0.5`**；
   - 加权总分公式误差 `<= 0.06`：
     - `pcb_grade_overall = 0.25*compactness + 0.35*current_flow_si_pi + 0.20*symmetry_alignment + 0.20*routability_fanout`
     - `sch_grade_overall = 0.30*signal_flow_clarity + 0.25*power_gnd_discipline + 0.25*whitespace_text_hygiene + 0.20*wire_vs_label_balance`
   - 硬档位阈值：`>= 4.45` `masterpiece`、`3.65..4.44` `solid`、`2.65..3.64` `mediocre`、`< 2.65` `flawed`。
3. **固定 28 类标准二级分类 `topology_category_l2`（必填，必须严格从以下 28 个枚举中选 1 个最贴切的）**：
   `{l2_list}`
4. **结构化电气规格 `design_scheme_rag.electrical_specs`（必填，未知填 `null`，绝不瞎猜！）**：
   必须包含 6 个键：`vin_v`, `vout_v`, `current_or_power`, `clock_or_freq`, `protocol_or_interface`, `key_ic_mpn`。
5. **可执行量化规则 + 双图必引真实位号（拒绝 6 字空短语！）**：
   - `pcb_layout_rules` 至少 **3 条**、`sch_drawing_rules` 至少 **2 条**，**每条长度必须 `>= 18` 字**，写明「做什么 + 量化要求或电气原因」（如 `"100nF高频退耦C5紧贴U1电源脚<=2mm摆放并就近双孔下地以压低回流电感"`）；
   - `visual_critique_pcb` 与 `visual_critique_sch` 均需 `>= 45` 字，**两项点评都必须点名图中真实可见的器件位号（如 `U1/C5/R2/L1`）与具体视觉细节**（校验脚本强制要求原理图点评位号引用率 `>= 70%`）！
6. **真看双图 + 增量落盘**：严禁写脚本批造假数据！每批查看 3–5 对的 `sch_images` + `pcb_images` + `facts`，审完即追加写入 `{out_file}`（每行 1 个紧凑合法 UTF-8 JSON 对象）。

## 3. Step A：先完成 3 个公共校准锚点（写入 `{cal_file}`）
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

## 4. Step B：审核你的全部 `{count}` 对主分片（每行 1 条写入 `{out_file}`）
```json
{{
  "id": "<与 manifest.json 中 id 完全一致>",
  "family_auto": "<沿用 YAML 中 family_auto>",
  "topology_category_l2": "<严格从上述 28 类标准枚举中选 1 个>",
  "fine_topology_type": "<超细粒度英文下划线电路拓扑名>",
  "subcircuit_title": "<简明中文标题>",
  "pcb_subscores": {{"compactness": 4.5, "current_flow_si_pi": 4.5, "symmetry_alignment": 4.0, "routability_fanout": 4.0}},
  "pcb_grade_overall": 4.30,
  "pcb_tier": "solid",
  "sch_subscores": {{"signal_flow_clarity": 4.5, "power_gnd_discipline": 4.5, "whitespace_text_hygiene": 4.0, "wire_vs_label_balance": 4.5}},
  "sch_grade_overall": 4.38,
  "sch_tier": "solid",
  "scheme_engineering_grade": 4.5,
  "submodule_rag": {{
    "sch_drawing_rules": ["<2-4条原理图排版画图铁律，每条>=18字，含具体操作与原因>"],
    "pcb_layout_rules": ["<3-5条具体可执行的PCB局部摆件与走线铁律，每条>=18字，含距离/层/过孔等量化要求>"],
    "sch_to_pcb_mapping": "<具体说明原理图关键支路在PCB上如何落地映射摆放（>=40字，含位号）>",
    "review_pitfalls": ["<2-4条老工程师审图与审板必查高频雷区>"],
    "rag_summary_zh": "<高信息密度中文子模块RAG检索摘要（80-160字）>",
    "rag_summary_en": "<Concise English paired submodule RAG summary (40-80 words)>"
  }},
  "design_scheme_rag": {{
    "core_ic_role": "<核心芯片型号、功能定位与在整机中的角色>",
    "electrical_specs": {{
      "vin_v": "<输入电压如 '5V' 或 '9-24V'，图中/YAML未明示则填 null>",
      "vout_v": "<输出电压如 '3.3V'，不适用或未明示填 null>",
      "current_or_power": "<电流或功率如 '1A' / '15.4W'，未知填 null>",
      "clock_or_freq": "<晶振或开关频率如 '12MHz' / '550kHz'，未知填 null>",
      "protocol_or_interface": "<协议或接口如 'USB2.0/UART' / 'I2C' / 'RMII/Ethernet'，未知填 null>",
      "key_ic_mpn": "<核心芯片准确型号如 'TPS5430DDAR' 或 'RP2040'>"
    }},
    "power_rails_and_strategy": "<供电轨架构、退耦分层与模拟/数字/功率地策略>",
    "key_peripheral_bom_pattern": "<典型外围阻容/电感/晶振/ESD 参数配比与选型逻辑，直接引用 YAML 真实值>",
    "protection_and_filtering": "<滤波、ESD、上拉/下拉、限流、自举或钳位保护设计要点>",
    "applicable_scenarios": "<该电路设计方案适用的典型应用场景与复用条件>",
    "scheme_summary_zh": "<高信息密度中文电路设计方案RAG卡（80-160字）>",
    "scheme_summary_en": "<Concise English circuit design scheme RAG card (40-80 words)>"
  }},
  "visual_critique_pcb": "<结合PCB图中真实位号、红/蓝铜线、过孔与毫米间距的具体好评与扣分点（>=45字）>",
  "visual_critique_sch": "<结合原理图中真实位号/区块、信号流、电源地方向与文字碰撞的具体好评与扣分点（>=45字）>",
  "label_audit_flags": ["<如发现 YAML 中 auto_role 或 family_auto 误判，列出 ref 及正确角色；无误填 []>"]
}}
```

## 5. 验收与完工
写完 `{cal_file}` 和 `{out_file}` 后立刻运行 `--wave 2` 校验命令，修正任何报错直到输出 **`PASS [{shard}] {count}/{count} pairs | cal=3/3`** 即可完工！请立即从阅读 `SCORING_RUBRIC.md` 与 3 个公共校准锚点开始。
"""


def main() -> None:
    manifest = json.loads((RAG_LAB / "shards" / "wave2_manifest.json").read_text(encoding="utf-8"))
    pdir = RAG_LAB / "shards" / "prompts"
    pdir.mkdir(parents=True, exist_ok=True)
    out_dir = RAG_LAB / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    generated = []
    for sh in manifest["wave2_shards"]:
        name = sh["shard"]
        pfile = pdir / f"{name}.md"
        txt = WAVE2_PROMPT_TEMPLATE.format(
            shard=name,
            count=sh["count"],
            shard_dir=sh["dir"],
            out_file=str(out_dir / f"{name}.jsonl"),
            cal_file=str(out_dir / f"{name}_calibration.json"),
            l2_list=L2_LIST_STR,
        )
        pfile.write_text(txt, encoding="utf-8")
        generated.append({
            "shard": name,
            "count": sh["count"],
            "prompt_file": str(pfile),
            "out_file": str(out_dir / f"{name}.jsonl"),
            "cal_file": str(out_dir / f"{name}_calibration.json"),
        })

    (pdir / "wave2_prompts_index.json").write_text(json.dumps(generated, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated {len(generated)} Wave 2 upgraded shard prompts in {pdir}", flush=True)


if __name__ == "__main__":
    main()
