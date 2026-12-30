# `src/` 源码导航（机器学习小白 3 分钟看懂版）

不用被 200 多个文件吓到——绝大多数都是底层数据结构、解析器和模型网络组件，**真正驱动 `OXME v1.0.0` 全流程干活的主入口只有下面这 10 个核心脚本**。

---

## 1. 一句话看懂 7 颗模型各干嘛（对应哪个训练文件）

| 模型 ID | 人话作用（它帮 EDA 干什么？） | 训练主脚本 |
| :--- | :--- | :--- |
| **`sense`** | **看懂电路分组**：把 PCB 上的电阻/电容归队到对应的芯片，并识别每个元件的电路角色（去耦、上拉、滤波等） | [train_sense_v3.py](pipelines/v4/draft_sense/train_sense_v3.py) |
| **`draft`** | **自动排原理图**：决定每个元件在原理图上的块分组、左右信号流向、引脚朝向与连线风格 | [train_draft_v35.py](pipelines/v4/draft_sense/train_draft_v35.py) |
| **`draft_judge`** | **原理图裁判**：给画好的原理图打可读性分、挑出 6 类画图毛病（重叠、端口爆炸、反向电源等） | [train_draft_judge_v4.py](pipelines/v4/draft_judge/train_draft_judge_v4.py) |
| **`macro`** | **大板模块粗排**：把整个 PCB 的芯片和功能模块按合理位置与旋转角度摆到板框里 | [train_macro_v25.py](pipelines/macro/train_macro_v25.py) |
| **`micro`** | **局部精细摆放**：用扩散流模型 + 真实 Rust 3D 走线强化学习，把芯片周边电容电阻摆到最容易走线的位置 | [train_micro_v40_mix_dflow.py](pipelines/micro/train_micro_v40_mix_dflow.py) + [train_micro_v42.py](pipelines/v4/micro/train_micro_v42.py) |
| **`micro_judge_balanced`** | **布线裁判（均衡版）**：在多套候选布局里挑出走线成功率、过孔数与线长最均衡的那一套 | [train_micro_judge_v4.py](pipelines/v4/micro_judge/train_micro_judge_v4.py) |
| **`micro_judge_copper`** | **布线裁判（高通率版）**：偏重极限铜线连通率的局部布局排序裁判 | [train_micro_judge_v4.py](pipelines/v4/micro_judge/train_micro_judge_v4.py) |

---

## 2. 三个日常主入口（想干什么就跑哪个）

### ① 准备数据 & 导出 RAG / 开源标注包（`src/data_ops/v4_project_annot/`）
- [audit_and_filter_licenses.py](data_ops/v4_project_annot/audit_and_filter_licenses.py)：按 SPDX 协议把项目严格切分为纯宽松（`apache2`）、GPL-3.0 兼容（`gpl3`）与不兼容报废区。
- [export_open_datasets.py](data_ops/v4_project_annot/export_open_datasets.py)：导出带 SHA-256 校验的 `apache2/datasets/` 与 `gpl3/datasets/` 开源标注包。
- [export_v4_rag_packs.py](data_ops/v4_project_annot/export_v4_rag_packs.py) + [distill_pitfalls.py](data_ops/v4_project_annot/distill_pitfalls.py) + [stage_apache2_rag.py](data_ops/v4_project_annot/stage_apache2_rag.py)：接入 Bench-40 跨引擎校准分，导出开箱即用的 `apache2/rag/`（方案库、蓝图种子模块、双语高频通病卡）。
- [export_v4_training_packs.py](data_ops/v4_project_annot/export_v4_training_packs.py) + [build_permissive_pcb_packs.py](data_ops/v4_project_annot/build_permissive_pcb_packs.py)：生成 0 泄露、Bench-40 校准后的原理图与 PCB 洁净训练包。
- [run_anchor20_and_rework.py](data_ops/v4_project_annot/run_anchor20_and_rework.py) + [compare_anchor20.py](data_ops/v4_project_annot/compare_anchor20.py)：多 LLM 跨引擎基准测试（`OXME-EDA-Bench-40`）与自动化返工流水线。

### ② 一键上云从零训练全套 `v1.0.0`（`src/pipelines/v1/`）
- [run_v1_dual_license_colab.py](pipelines/v1/run_v1_dual_license_colab.py)：一键打包上传到 Google Colab GPU，自动按显存决定单路/双路并行、零旧权重污染从零训练全套模型，并自动拉回本地 `models/v1_runs/`。

### ③ 封包 ONNX & 双许可边界合规验签（`src/pipelines/v4/`）
- [package_release.py](pipelines/v4/package_release.py)：校验 Opset-17、算子白名单、输入输出张量契约与 ORT 推理，给每颗 ONNX 写入 `oxme.suite_version=1.0.0` 元数据并生成 `manifest.json`。
- [check_license_zones.py](pipelines/v4/check_license_zones.py)：一键执行 8 道法律与契约门禁，确保 `apache2/` 零 copyleft 渗漏、每份数据集与每颗 ONNX 校验 100% 通过。

---

## 3. 目录分工总览

```text
src/
├── pipelines/
│   ├── v1/                  # ★ v1.0.0 一键 Colab GPU 总控入口
│   ├── v4/                  # ★ 现役 7 颗模型的核心训练器 + 封包验签 + 合规门禁
│   └── draft_*/macro/micro* #   被 v4 训练器复用的底层数据加载/评估基类
├── data_ops/
│   ├── v4_project_annot/    # ★ 多模态标注、Bench-40 校准、RAG 精炼与训练包导出
│   ├── ad26/                #   Altium 开源工程解析与入库工具
│   └── jlc/                 #   EasyEDA Pro 开源工程解析与渲染工具
└── core/                    #   各模型底层网络定义（Sense/Draft/Macro/Micro/RAG）
```
