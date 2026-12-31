# OXME 全系列模型统一花名册与契约映射（`MODEL_ROSTER.md`）

> **统一套件版本**：**`v1.1.0`**（自 `1.0.0` 正式公开发布起，全部 7 个模型、PGIX 模板索引与 RAG 包采用统一 SemVer 版本号与去版本号规范文件名，彻底与历史内部迭代编号切割）  
> **契约规范真源**：[CONTRACTS.md](./CONTRACTS.md) · **Manifest Schema**：`oxme.model-manifest.v2`（[schema](./schemas/oxme.model-manifest.v2.schema.json)） · **SPDX 分区声明**：[REUSE.toml](./REUSE.toml)  
> **顶层双许可区**：Zone 1 纯宽松 `Apache-2.0`（[apache2/](./apache2/) — **`7/7` 已全套从零完工验签，总计 `42.76 MB`，优胜门控零回退**）｜Zone 2 可选扩展 `GPL-3.0`（[gpl3/](./gpl3/) — 当前 `partial_staging`，`0/7` 待 `v1.5.0` 构建）  
> **一键边界与契约验签**：`python src/pipelines/v4/check_license_zones.py`（封包：`python src/pipelines/v4/package_release.py --suite-version 1.1.0 --zone apache2 --strict-complete`）

---

## 一、`v1.1.0-apache2` 纯宽松全新底座 7/7 完整发布清单（`status: complete`）

| `id` | 角色代号 | 所属管线 | 规范相对路径（双许可一致） | 张量 ABI 契约 | 体积 / 算子 / `sha256` 前缀 | 核心实测成绩（100% 纯宽松全新底座，优胜门控零回退） | 研发谱系 (`research_ref`) |
|---|---|---|---|---|---:|---|---|
| **`sense`** | `Sense` | 通用识图 | `models/sense/sense.onnx` | `oxme.sense.v1` | `6.36 MB` / `20 ops`<br>`bf4db51d9958` | *(`v1.0.0` 冠军保留)* `best=0.5783 (stage2_ep3)`，`ad_val mF1=0.8109`，`kicad_test mF1=0.8013`，`jlc_val mF1=0.7815`，`ext45 wF1=0.8252`，`PT/ORT=2.62e-6` | `sense_v1_apache2_scratch` ✅ |
| **`draft`** | `Draft` | 原理图 SCH | `models/draft/draft.onnx` | **`oxme.draft.v2`** *(52 维)* | `7.08 MB` / `22 ops`<br>`869071c295cc` | **`v1.1.0` 升级** · `sel_v35=0.8553 (peak_swa_top3)`，**`kicad_test pin_axis=83.56% (+2.87%)` / `pin_axis_all=85.63%` / `polarity=83.82%`**，`kicad_val netF1=91.37% (+1.80%)`，`PT/ORT=0.0`，`4.65 ms/sheet` | `draft_v1_apache2_scratch` ✅ |
| **`draft_judge`** | `Draft-Judge` | 原理图 SCH | `models/draft/draft_judge.onnx` | `oxme.draft_judge.v1` | `4.10 MB` / `19 ops`<br>`ad418eb31552` | **`v1.1.0` 升级** · **`sameL2_wacc=61.20% (+2.25%)`**，**`val_defAUC=0.9942` / `test_defAUC=0.9923 (n=176)`**，`CAD Probe AUC=0.5270`、`Engine Probe AUC=0.4821` | `draft_judge_v1_apache2_scratch` ✅ |
| **`macro`** | `Macro` | PCB 大局 | `models/macro/macro.onnx` | `oxme.macro.v1` | `6.54 MB` / `40 ops`<br>`7a47ec99387b` | *(`v1.0.0` 冠军保留)* `best=-0.5566`，`KiCad test hpwl=0.990 / dp95=4.85mm`，`JLC val hpwl=0.846 / dp95=3.06mm / poseC2=62.6%`，`lock_drift=0.0`，`PT/ORT=2.38e-6` | `macro_v1_apache2_scratch` ✅ |
| **`micro`** | `Micro` | PCB 微操 | `models/micro/micro.onnx` | `oxme.micro.v1` (`fast`/`turbo`) | `8.44 MB` / `22 ops`<br>`58aaca1d692f` | *(`v1.0.0` 冠军保留)* 真实 Rust RL `score 1.5816→1.5909 (step=60)`，`K1 Cu=79.44% / WL=32.42mm / Col300=95.76%`，**`Oracle Cu=86.40% / Col300=100%`**，净室 DAgger-R6 `172+118`，`PT/ORT=3.81e-6` | `micro_v1_guard_scratch_apache2` ✅ |
| **`micro_judge_balanced`** | `Micro-Judge` | PCB 均衡裁判 | `models/micro/micro_judge_balanced.onnx` | `oxme.micro_judge.v1` | `5.12 MB` / `23 ops`<br>`ba514753e44b` | **`v1.1.0` 暴涨** · **`R5 S=+0.5668 (+0.042)` / `Top1Hit=96.35% (+2.6%)`**，`CuR1=0.0061` / `ViaR2=0.286`，`K296 S=+0.4572`，**`KiCad Test AUC=0.9446 (+8.6%)` / `JLC AUC=0.9413 (+6.3%)`**，`PT/ORT=0.0` | `mj_v1_bal_apache2_scratch` ✅ |
| **`micro_judge_copper`** | `Micro-Judge` | PCB 极铜裁判 | `models/micro/micro_judge_copper.onnx` | `oxme.micro_judge.v1` | `5.12 MB` / `23 ops`<br>`fda4f31708ca` | **`v1.1.0` 暴涨** · **`R5 S=+0.7138 (+0.102!)` / `CuR1=0.0029 (-66%!)` / `Top1Hit=96.35%`**，`K296 S=+0.5545 (+0.073!)`，**`KiCad Test AUC=0.9563` / `JLC AUC=0.9531`**，`PT/ORT=0.0` | `mj_v1_cu_apache2_scratch` ✅ |

> **说明**：
> - `v1.1.0-apache2` 基于扩充后的 **`1,690` 块**纯宽松 3-CAD 标定主板（`+45.3%`）从零重训全套 7 模型并执行严格 **Champion-Gating（只升不降）** 审验收敛：`draft`、`draft_judge`、`micro_judge_balanced`、`micro_judge_copper` 与全套 RAG/数据集全面刷新记录；`sense`、`macro`、`micro` 保留更高分的 `v1.0.0` 纯宽松净室冠军权重（`sha256` 因嵌入 `suite_version=1.1.0` ONNX 元数据而更新）。
> - `v1.1.0` 排查出 KiCad 10（`version 20260206`）引号网络名解析问题后，已完成 `kicad_parser.py` 兼容修复与全量 KiCad v3 4-Gate 质检（`apache2: 764 GOLD / 39 SILVER`；`gpl3: 512 GOLD / 31 SILVER`），`Macro / Micro` 将于 `v1.5.0` 基于全量 4-Gate `GOLD` 3-CAD 语料重训。

---

## 二、历史内部命名（Pre-`1.0.0`）→ `v1.0.0` 规范路径对照

| 历史旧路径（已归档至 `legacy_weights/`） | `v1.0.0` 规范路径（`apache2/` 与 `gpl3/` 通用） | 契约变更说明 |
|---|---|---|
| `pcb-gnn/subcircuit_gnn.onnx` | `models/sense/sense.onnx` | `oxme.sense.v1`（正式纳入 `manifest.json` 统一验签） |
| `sch/sch_layout_gps_v3.onnx` | `models/draft/draft.onnx` | **`oxme.draft.v1(44d) → oxme.draft.v2(52d)`**（新增 8 维网名/电源旗标宽，Train-Serve 口径完全对齐） |
| `sch/sch_critic_gnn_v3.onnx` | `models/draft/draft_judge.onnx` | `oxme.draft_judge.v1`（张量契约不变，跨 CAD/跨引擎去偏大幅升级） |
| `macro/boardflow_hg_v21_sch_compact.onnx` | `models/macro/macro.onnx` | `oxme.macro.v1`（去除历史 `v21` 后缀，张量契约不变） |
| `micro/flow_v40_3cad_scratch.onnx` | `models/micro/micro.onnx` | `oxme.micro.v1`（单权重通过 `tiers.fast/turbo` 取代旧双条目 `micro_fast/micro_turbo`） |
| `micro/critic_v31_verihgn_bal.onnx` | `models/micro/micro_judge_balanced.onnx` | `oxme.micro_judge.v1`（去除历史 `v31` 后缀，张量契约不变） |
| `micro/critic_v31_verihgn_cu.onnx` | `models/micro/micro_judge_copper.onnx` | `oxme.micro_judge.v1`（去除历史 `v31` 后缀，张量契约不变） |
