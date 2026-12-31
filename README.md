# OXME — Open EDA / PCB Neural Model Factory (`v1.1.0`)

[![Zone 1: Apache-2.0](https://img.shields.io/badge/Zone%201%20(Code%20%2B%20apache2%2F)-Apache--2.0-blue.svg)](./apache2/LICENSE)
[![Zone 2: GPL-3.0](https://img.shields.io/badge/Zone%202%20(gpl3%2F)-GPL--3.0--only-orange.svg)](./gpl3/LICENSE)
[![REUSE SPDX](https://img.shields.io/badge/SPDX%20Boundary-REUSE.toml-brightgreen.svg)](./REUSE.toml)
[![Suite Version](https://img.shields.io/badge/Suite-v1.1.0--apache2%20(7%2F7%20Verified)-success.svg)](./MODEL_ROSTER.md)
[![Main App](https://img.shields.io/badge/Main%20App-JLC--Easy--EDA--Pi--Agents-blueviolet.svg)](https://github.com/bac213/JLC-Easy-EDA-Pi-Agents/)

**OXME** 是面向原理图（Schematic）与 PCB 自动布局、审查和知识检索的开源神经网络模型工厂与双许可发布仓。全套 `v1.1.0-apache2` 模型均基于**纯宽松开源硬件语料（`3,983` 个审计仓库、`6,430` 块板、`1,690` 块多引擎标定主板）从零训练（From-Scratch Clean-Room）**，采用**优胜门控（Champion-Gated，零回退）**策略升级 `Draft / Draft-Judge / Micro-Judge (Balanced & Copper)` 与 RAG 知识库，导出为轻量级跨平台 ONNX（全套 7 个模型仅 **`42.76 MB`**）。

> [!NOTE]
> **姐妹仓库 / 主工程开源地址**：[**bac213/JLC-Easy-EDA-Pi-Agents**](https://github.com/bac213/JLC-Easy-EDA-Pi-Agents/)  
> 面向嘉立创 EDA 专业版的多角色 AI 硬件设计桌面工作台：集成 OXME 全套轻量级本地 ONNX 模型与 RAG 知识库，跑通选型验算、建封装、原理图、PCB 布线铺铜、丝印、DFM 与官方 DRC 闭环，支持防篡改哈希链审计与跨版本重放，免 `.eext` 插件直驱。

---

## 0. 小白 3 分钟看懂仓库地图（先看这里！）

如果你不关心复杂的训练细节，只需要记住 **3 个文件夹** 和 **7 个模型各自干嘛**：

### 三个核心目录是干嘛的？

| 你想做什么 | 直接看这个目录 | 一句话说明 |
|---|---|---|
| **直接拿模型 / RAG / 数据去生产用** | **[`apache2/`](./apache2/)** | **默认主发布区（纯 `Apache-2.0`，可放心商用）**。里面装好了可直接加载的 `7/7` 个 ONNX 模型、`3` 个精炼版 Lite RAG 知识包，以及 `1,690` 块主板的开源打标数据集。 |
| **需要额外 `GPL-3.0 / CC-BY-SA-4.0` 扩展语料** | **[`gpl3/`](./gpl3/)** | **严格隔离的可选扩展区（`GPL-3.0-only`）**。目前收录 `11` 条 `CC-BY-SA-4.0` 额外标注数据，模型训练暂缓（`0/7`，后续可独立补齐，绝不污染 `apache2/`）。 |
| **想复现训练、看数据处理或跑验签** | **[`src/`](./src/)** | **全部训练、清洗、RAG 蒸馏、Colab 编排与质检脚本**（详见 [`src/README.md`](./src/README.md)）。核心技术文档精简归档在 [`research/`](./research/)（详见 [`research/README.md`](./research/README.md)）。 |

### 全套 7 个神经网络模型，从原理图到 PCB 怎么分工？

| 阶段 | 模型 (`apache2/models/...`) | 通俗理解：它帮你干什么？ |
|---|---|---|
| **① 识电路（通用）** | **`sense/sense.onnx`** (`6.36 MB`) | **电路模块“认人”**：把一颗 IC 周围的阻容、晶振、差分线自动认出功能角色和归属，同时输出子电路向量用于 RAG 相似检索。 |
| **② 画原理图（SCH）** | **`draft/draft.onnx`** (`7.08 MB`) | **原理图“自动排版师”**：决定器件怎么分块、信号流向从左到右怎么排、引脚朝向和“该连线还是打网络标号”。 |
| **③ 审原理图（SCH）** | **`draft/draft_judge.onnx`** (`4.10 MB`) | **原理图“美学与缺陷裁判”**：给一张原理图可读性打分，精准揪出反流、穿体线、标号遮挡等 6 类版面硬伤（跨 CAD 零偏见）。 |
| **④ PCB 大局（Macro）** | **`macro/macro.onnx`** (`6.54 MB`) | **整板“楼层规划师”**：综合原理图结构与物理约束，把各大功能模块在整块 PCB 上先安排好合理的大位置与朝向。 |
| **⑤ PCB 微操（Micro）** | **`micro/micro.onnx`** (`8.44 MB`) | **子电路“精摆大师”**：结合真实 Rust 布线引擎做强化学习微调，在模块内部精调每个器件的坐标与旋转，让走线更顺、过孔更少。 |
| **⑥ 审 PCB（均衡）** | **`micro/micro_judge_balanced.onnx`** (`5.12 MB`) | **PCB 候选“全能裁判”**：从多个布局候选里挑出铜皮连通率、线长、过孔综合表现最好的方案。 |
| **⑦ 审 PCB（极铜）** | **`micro/micro_judge_copper.onnx`** (`5.12 MB`) | **PCB 候选“铜皮优先裁判”**：当板子非常拥挤、首要目标是先保证 100% 布通时，专门锁定高通率候选。 |

> **生产直接取用清单（最常用）**：
> - **原理图全套（SCH）**：`apache2/models/sense/sense.onnx` + `apache2/models/draft/draft.onnx` + `apache2/models/draft/draft_judge.onnx`
> - **PCB 全套（Macro + Micro）**：`apache2/models/macro/macro.onnx` + `apache2/models/micro/micro.onnx` + `apache2/models/micro/micro_judge_balanced.onnx` + `apache2/models/micro/micro_judge_copper.onnx`
> - **精炼 RAG 生产三件套（共 `8.28 MB`）**：`apache2/rag/distilled-rag-pack.lite.json` + `apache2/rag/seed-modules.lite.json` + `apache2/rag/recurring-pitfalls.lite.json`

---

## 1. 清晰的双许可边界架构（`Apache-2.0` vs `GPL-3.0`）

仓库内每一个文件的许可归属都由机器可读的 [REUSE.toml](./REUSE.toml) 声明，并由 8 关自动审计脚本 [check_license_zones.py](./src/pipelines/v4/check_license_zones.py) 强制校验（详见 [LICENSING.md](./LICENSING.md)）：

| 许可区 | 目录范围 | 完整许可文本 | 语料范围与隔离规则 |
|---|---|---|---|
| **Zone 1 · `Apache-2.0`** *（默认主区）* | **`apache2/`** + `src/` + `schemas/` + `research/` | [LICENSE](./LICENSE) · [apache2/LICENSE](./apache2/LICENSE) | 全部源码 + **100% From-Scratch** 净室权重，严格仅使用 **`3,983` 个纯宽松开源硬件仓库**（`0` Copyleft / ShareAlike / NC）。默认集成发行版（`v1.1.0-apache2`）。 |
| **Zone 2 · `GPL-3.0-only`** *（严格隔离可选区）* | **`gpl3/`** | [gpl3/LICENSE](./gpl3/LICENSE) | 严格隔离的可选扩展区（`v1.0.0-gpl3` 待 `v1.5.0` 扩展，允许 `Permissive + GPL-3.0 / LGPL / CC-BY-SA-4.0`，拒绝 `CERN-OHL-S/W` 与 `NC`）。与 `apache2/` 保持完全一致的 ONNX ABI，绝不回流至 `apache2/`。 |

---

## 2. `v1.1.0-apache2` 全套模型实测总表（`7/7` 完工，`42.76 MB`，优胜门控零回退）

详细张量接口见 [CONTRACTS.md](./CONTRACTS.md)，完整花名册与旧版迁移映射见 [MODEL_ROSTER.md](./MODEL_ROSTER.md)，机器清单见 [apache2/manifest.json](./apache2/manifest.json)：

| Model ID | 角色 | 规范路径（`apache2/` 下） | 张量 ABI 契约 | 体积 / 算子 | 推理运行时 | `v1.1.0-apache2` 净室从零训练实测亮点 |
|---|---|---|---|---:|---|---|
| **`sense`** | 子电路识别 & RAG | `models/sense/sense.onnx` | `oxme.sense.v1` | `6.36 MB` / 20 | Rust 零依赖 | *(`v1.0.0` 冠军保留)* `best=0.5783` · `ad_val mF1=0.8109` · `kicad_test mF1=0.8013` · `jlc_val mF1=0.7815` |
| **`draft`** | 原理图布局生成 | `models/draft/draft.onnx` | **`oxme.draft.v2`** *(52d)* | `7.08 MB` / 22 | ONNX Runtime | **`v1.1.0` 升级** · `sel_v35=0.8553 (SWA Top-3)` · **`kicad_test pin_axis=83.56% (+2.87%)`** · `kicad_val netF1=91.37% (+1.80%)` · `4.65 ms/sheet` |
| **`draft_judge`** | 原理图裁判 & 查错 | `models/draft/draft_judge.onnx` | `oxme.draft_judge.v1` | `4.10 MB` / 19 | ONNX Runtime | **`v1.1.0` 升级** · **`sameL2_wacc=61.20% (+2.25%)`** · **`val_defAUC=0.9942` / `test_defAUC=0.9923`** · `CAD Probe=0.5270` · `Engine Probe=0.4821` |
| **`macro`** | 整板宏观规划 | `models/macro/macro.onnx` | `oxme.macro.v1` | `6.54 MB` / 40 | ONNX Runtime | *(`v1.0.0` 冠军保留)* `best=-0.5566` · `KiCad test hpwl=0.990 / dp95=4.85mm` · `JLC hpwl=0.846 / dp95=3.06mm / poseC2=62.6%` · `lock_drift=0` |
| **`micro`** | 子电路微操 (`fast`/`turbo`) | `models/micro/micro.onnx` | `oxme.micro.v1` | `8.44 MB` / 22 | ONNX Runtime | *(`v1.0.0` 冠军保留)* 真实 Rust RL `score 1.5816→1.5909` · `K1 Cu=79.44% / Col300=95.76%` · **`Oracle Cu=86.40% / Col300=100%`** |
| **`micro_judge_balanced`** | 布通裁判（均衡） | `models/micro/micro_judge_balanced.onnx` | `oxme.micro_judge.v1` | `5.12 MB` / 23 | ONNX Runtime | **`v1.1.0` 暴涨** · **`R5 S=+0.5668 (+0.042)` / `Top1Hit=96.35%`** · `CuR1=0.0061` · `ViaR2=0.286` · **`KiCad Test AUC=0.9446 (+8.6%)` / `JLC AUC=0.9413 (+6.3%)`** |
| **`micro_judge_copper`** | 布通裁判（极铜） | `models/micro/micro_judge_copper.onnx` | `oxme.micro_judge.v1` | `5.12 MB` / 23 | ONNX Runtime | **`v1.1.0` 暴涨** · **`R5 S=+0.7138 (+0.102!)` / `CuR1=0.0029 (-66%!)` / `Top1Hit=96.35%`** · `K296 S=+0.5545 (+0.073)` · **`Test AUC=0.9563` / `JLC AUC=0.9531`** |

> **注（`v1.5.0` 路线预告）**：本次 `v1.1.0` 实测中发现 KiCad 10（`version 20260206`）将焊盘/走线的 `(net <id> "<name>")` 改为了单引号字符串 `(net "<name>")`，已在 [`kicad_parser.py`](./src/core/sense/src/kicad_parser.py) 完整修复并补跑了全量 KiCad v3 **4-Gate 几何质检**（`apache2` 筛出 **`764` 块 `GOLD`** + `39 SILVER`、`gpl3` 筛出 **`512` 块 `GOLD`** + `31 SILVER`）。`Macro / Micro` 本版采用优胜门控保持 `v1.0.0` 更强净室冠军权重，将在 `v1.5.0` 基于 4-Gate `GOLD` KiCad 10 + AD26 + JLC 语料重新从零训练。

---

## 3. 精炼 RAG 知识包与多引擎标定开源数据集（`v1.1.0`）

- **开源标注集（`apache2/datasets/`，随 Git 同步发布）**：
  - `v4_project_annotations_apache2.jsonl.gz`：**`1,690`** 块纯宽松 3-CAD 主板标注（`561` Altium + `206` JLC/EasyEDA 官方渲染 + `923` KiCad，`20.62 MB`，较 `v1.0.0` 扩充 **`+45.3%`**），全部经 Bench-40 标定对齐至统一评分标尺。
  - `v4_cross_audit_apache2.jsonl.gz`（`45` 块跨引擎盲测标定集）、`calibration_anchor_20.json` 与 `engine_calibration_registry.json`（6 引擎跨代校准注册表，新增无偏置 `vibe_mistral_5_flash_max_v42_nopersona`）。
- **精炼生产 RAG 包（`apache2/rag/`，已全面采用去版本号规范命名，详见 [`apache2/rag/manifest.json`](./apache2/rag/manifest.json)）**：
  - `distilled-rag-pack.lite.json`（`4.72 MB`）：`560` 套典型电路方案、`560` 个子模块、`250` 个整板方案、覆盖 `28` 个 L2 硬件大类（全量版 `18.40 MB`，含 `1,690` 套整板方案与 `12,403` 个子电路）。
  - `seed-modules.lite.json`（`3.22 MB`）：`741` 套 `board_proven` 实板验证子电路蓝图（全量版 `15.21 MB`，`2,280` 个模块）。
  - `recurring-pitfalls.lite.json`（`0.34 MB`）：经语义聚类与去位号泛化蒸馏的 **`240` 张中英双语避坑经验卡**（`0` 条单板噪声，`min_support=3`，`max_support=998`，全量版 `740` 张：`475` L2 审板 + `76` PCB + `189` SCH）。

---

## 4. 精简后的仓库目录结构

> 所有 `v1.0.0` 之前的旧权重与历史交接草稿已彻底归档至 Git 忽略目录（`legacy_weights/`、`legacy_archive/`），保持公开主仓干净、零包袱。

```text
oxme/
├── LICENSE                            # Verbatim Apache-2.0（代码、契约、文档默认许可）
├── NOTICE                             # Apache-2.0 NOTICE 与双许可边界声明
├── REUSE.toml                         # 机器可读 SPDX 路径映射（FSFE REUSE 3.3）
├── LICENSES/
│   ├── Apache-2.0.txt                 # 官方 Apache-2.0 原文
│   └── GPL-3.0-only.txt               # 官方 FSF GPL-3.0 原文
├── LICENSING.md                       # 双许可隔离规范与 SPDX 黑白名单
├── CONTRACTS.md                       # v1.0.0 统一版本号与精确 ONNX 张量 ABI 契约
├── MODEL_ROSTER.md                    # v1.0.0 全套模型花名册、成绩与旧路径迁移表
├── README.md                          # 本文档（仓库导览与快速上手）
├── paths.py                           # 全仓唯一路径配置真源（OXME_ROOT / OXME_APP_REPO）
├── sync_production.py                 # 一键运行双许可边界与 v1.0.0 契约验签
│
├── apache2/                           # [ZONE 1: Apache-2.0 — 100% 纯宽松净室发布区]
│   ├── LICENSE / NOTICE / README.md
│   ├── THIRD_PARTY_NOTICES.md         # 3,983 个纯宽松开源硬件仓库完整致谢台账
│   ├── manifest.json                  # v1.1.0-apache2 (7/7 COMPLETE & VERIFIED)
│   ├── datasets/                      # 1,690 主板标注 + 45 盲测 + Bench-40 跨引擎校准表
│   ├── models/                        # 7 个 ONNX 权重文件（Git 忽略，走 Release 附件分发）
│   └── rag/                           # 精炼 Lite / Full RAG 知识包、PGIX 标签与 manifest.json
│
├── gpl3/                              # [ZONE 2: GPL-3.0-only — 严格隔离可选扩展区]
│   ├── LICENSE / THIRD_PARTY_NOTICES.md / README.md
│   ├── manifest.json                  # v1.0.0-gpl3 (partial_staging, 0/7, 待 v1.5.0 按需构建)
│   ├── datasets/                      # 11 条 CC-BY-SA-4.0 额外开源标注数据
│   ├── models/                        # 可选 GPL-3.0 权重（Git 忽略）
│   └── rag/
│
├── schemas/
│   └── oxme.model-manifest.v2.schema.json
├── src/                               # 训练、数据清洗、RAG 蒸馏、Colab 编排与封包源码（见 src/README.md）
└── research/                          # 精选技术规范、审计报告与论文笔记（仅 7 篇核心文档，见 research/README.md）
```

---

## 5. 常用验证、打包与刷新命令

```bash
# 1. 运行 8 关全自动双许可边界 + 数据集 SPDX + ONNX 契约与元数据验签
python src/pipelines/v4/check_license_zones.py

# 2. 重新封包并生成 v1.1.0-apache2 (7/7 完整) 规范模型清单与 SHA-256
python src/pipelines/v4/package_release.py --suite-version 1.1.0 --zone apache2 --strict-complete

# 3. 导出并验签双许可区开源标注数据集（apache2/datasets/ 与 gpl3/datasets/）
python src/data_ops/v4_project_annot/export_open_datasets.py --suite-version 1.1.0

# 4. 重新蒸馏并推送纯宽松去版本号 RAG 生产包（apache2/rag/）
python src/data_ops/v4_project_annot/stage_apache2_rag.py

# 5. 重新生成 3,983 仓库纯宽松第三方开源致谢台账
python src/data_ops/v4_project_annot/regenerate_apache2_notices.py

# 6. 快捷一键验签入口
python sync_production.py
```
