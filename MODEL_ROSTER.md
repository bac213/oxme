# OXME 全系列模型统一花名册与契约映射（`MODEL_ROSTER.md`）

> **统一套件版本**：**`v1.0.0`**（自 `1.0.0` 正式公开发布起，全部 7 个模型、PGIX 模板索引与 RAG 包采用统一 SemVer 版本号与去版本号规范文件名，彻底与历史内部迭代编号切割）  
> **契约规范真源**：[CONTRACTS.md](./CONTRACTS.md) · **Manifest Schema**：`oxme.model-manifest.v2`（[schema](./schemas/oxme.model-manifest.v2.schema.json)） · **SPDX 分区声明**：[REUSE.toml](./REUSE.toml)  
> **顶层双许可区**：Zone 1 纯宽松 `Apache-2.0`（[apache2/](./apache2/) — **`7/7` 已全套从零完工验签，总计 `42.76 MB`**）｜Zone 2 可选扩展 `GPL-3.0`（[gpl3/](./gpl3/) — 当前 `partial_staging`，`0/7` 暂缓训练）  
> **一键边界与契约验签**：`python src/pipelines/v4/check_license_zones.py`（封包：`python src/pipelines/v4/package_release.py --suite-version 1.0.0 --zone apache2 --strict-complete`）

---

## 一、`v1.0.0-apache2` 纯宽松全新底座 7/7 完整发布清单（`status: complete`）

| `id` | 角色代号 | 所属管线 | 规范相对路径（双许可一致） | 张量 ABI 契约 | 体积 / 算子 / `sha256` 前缀 | 核心实测成绩（100% 纯宽松全新底座） | 研发谱系 (`research_ref`) |
|---|---|---|---|---|---:|---|---|
| **`sense`** | `Sense` | 通用识图 | `models/sense/sense.onnx` | `oxme.sense.v1` | `6.36 MB` / `20 ops`<br>`fe3d05e8d1d2` | `best=0.5783 (stage2_ep3)`，`ad_val mF1=0.8109`，`kicad_test mF1=0.8013`，`jlc_val mF1=0.7815`，`ext45 wF1=0.8252`，`PT/ORT=2.62e-6` | `sense_v1_apache2_scratch` ✅ |
| **`draft`** | `Draft` | 原理图 SCH | `models/draft/draft.onnx` | **`oxme.draft.v2`** *(52 维)* | `7.08 MB` / `22 ops`<br>`24846129edd9` | `sel_v35=0.8563 (peak_swa_top5)`，`kicad_test netF1=0.9226 / score=0.8666`，`ad_val blkAUC=0.9480 / score=0.8671`，`jlc_val flow_ρ=0.8908 / score=0.8493` | `draft_v1_apache2_scratch` ✅ |
| **`draft_judge`** | `Draft-Judge` | 原理图 SCH | `models/draft/draft_judge.onnx` | `oxme.draft_judge.v1` | `4.10 MB` / `19 ops`<br>`466560c49343` | **`CAD Probe AUC=0.5178`、`Engine Probe AUC=0.5080`**，`sel_v4=0.7994 (legacy=0.8113)`，`test_defects AUC=0.9906 / pair=97.08%`，`PT/ORT=3.81e-6` | `draft_judge_v1_apache2_scratch` ✅ |
| **`macro`** | `Macro` | PCB 大局 | `models/macro/macro.onnx` | `oxme.macro.v1` | `6.54 MB` / `40 ops`<br>`34bb670e8b1f` | `best=-0.5566`，`KiCad test hpwl=0.990 / dp95=4.85mm`，`JLC val hpwl=0.846 / dp95=3.06mm / poseC2=62.6%`，`lock_drift=0.0`，`PT/ORT=2.38e-6` | `macro_v1_apache2_scratch` ✅ |
| **`micro`** | `Micro` | PCB 微操 | `models/micro/micro.onnx` | `oxme.micro.v1` (`fast`/`turbo`) | `8.44 MB` / `22 ops`<br>`1e00b7642596` | 真实 Rust RL `score 1.5816→1.5909 (step=60)`，`K1 Cu=79.44% / WL=32.42mm / Col300=95.76%`，**`Oracle Cu=86.40% / Col300=100%`**，净室 DAgger-R6 `172+118`，`PT/ORT=3.81e-6` | `micro_v1_guard_scratch_apache2` ✅ |
| **`micro_judge_balanced`** | `Micro-Judge` | PCB 均衡裁判 | `models/micro/micro_judge_balanced.onnx` | `oxme.micro_judge.v1` | `5.12 MB` / `23 ops`<br>`7502ef1f70d5` | `R5 S=+0.5245 / Acc=68.11% / CuR2=0.0022 / Top2Hit=97.40%`，`K296 S=+0.4331`，`ECE_bal=0.0324`，`JLC Synth AUC=0.8788`，`PT/ORT=2.83e-6` | `mj_v1_bal_apache2_scratch` ✅ |
| **`micro_judge_copper`** | `Micro-Judge` | PCB 极铜裁判 | `models/micro/micro_judge_copper.onnx` | `oxme.micro_judge.v1` | `5.12 MB` / `23 ops`<br>`25e0c1bca349` | **`R5 S=+0.6120 / CuR2=0.0010 / Top2Hit=98.44%`**，`K296 S=+0.4814 / CuR2=0.0033`，`ECE_bal=0.0337`，**`KiCad Test AUC=0.9544` / `JLC AUC=0.9489`**，`PT/ORT=1.00e-5` | `mj_v1_cu_apache2_scratch` ✅ |

> **说明**：
> - `draft_judge` 受益于 `1,163` 块 Bench-40 跨引擎校准数据集与 6 引擎 CARD-HSIC 去偏，`CAD Probe AUC` 压低至 `0.5178`、`Engine Probe AUC` 压低至 `0.5080`（接近理想随机基线 `0.50`），彻底消除了对特定 EDA 软件或打标大模型的偏见。
> - 同步保留本地净室 RL 备选分支 `micro_v1_nft_scratch`（`best_score=1.5858`，位于 `models/v1_runs/apache2/`）供后续消融对比；封包脚本自动择优收录了更高分的 `micro_v1_guard_scratch`（`1.5909`）。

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
