# 学术研读成果汇总、精确引用清单与致谢名录

> **统计口径**：截至 `2026-12-18 08:10`，本项目共完成 **41 篇独立核实 arXiv 前沿论文（2022–2026）** 的全文精读与源码对照审计（Wave-1 10 篇 + Wave-2 11 篇 + Wave-3 新增 19 篇 + Graph Transformer 综述 `2407.09777` 1 篇；另含 `PCBRouteAgent` v1/v2 双版与 `OptComp` 二轮复审），产出 **19 份逐行源码对照蓝图与 `-Effort max` 审计报告**（见 `tools/pcb-paper-research/reports/`）。
> **致谢原则**：实事求是区分 **「直接采纳落地」**、**「启发魔改/防坑」** 与 **「实验对照/审慎排除」**，绝不夸大引用关系，也绝不遗漏真正贡献了核心思想的作者与开源社区。

---

## 一、Tier 1：直接构成核心代码与 V3 架构骨架的 16 篇关键论文（重点致谢）

### 1. 图神经网络、图 Transformer 与超图表示底座
| 简称 | 精确标题与作者 | arXiv 链接 | 在本项目中的实际落地与演化 |
|---|---|---|---|
| **GraphGPS** | *Recipe for a General, Powerful, Scalable Graph Transformer* — Ladislav Rampášek, Mikhail Galkin et al. (NeurIPS 2022) | https://arxiv.org/abs/2205.12454 | 构成生产 `SubcircuitGPS v2.1`（`6.36 MB` 纯 Rust 推理）、`SchLayoutGPS v3` 与 `BoardFlow-HG` 局部消息传递 + 全局注意力的核心骨架。 |
| **Graph Transformers Survey** | *Graph Transformers: A Survey* — Ahsan Shehzad, Feng Xia, Shagufta Abid, Ciyuan Peng, Shuo Yu, Dongyu Zhang, Karin Verspoor | https://arxiv.org/abs/2407.09777 | 指导我们对比位置编码/结构编码与局部-全局混合范式，促成从纯 MPNN 升级为 `GraphGPS` 架构。 |
| **DE-HNN** | *DE-HNN: An effective neural model for Circuit Netlist representation* — Zhishang Luo, Truong Son Hy, Puoya Tabaghi, Donghyeon Koh, Michael Defferrard et al. | https://arxiv.org/abs/2404.00477 | 启发宏观整板有向超图网表建模；针对 PCB 大扇出电源/地网问题，我们在其基础上提出 **分层均值 + 显式 $\log(1+d)$ + 有界电源广播 + 全局地网隔离**（抑制电源淹没 `17.7×–31.7×`）。 |
| **TransPlace** | *TransPlace: Transferable Circuit Global Placement via Graph Neural Network* — Yunbo Hou et al. (KDD 2025) | https://arxiv.org/abs/2501.05667 | 启发跨板可迁移宏观布局框架；我们补齐了板对角线归一化、锁边真焊盘锚定与异形板可行域投影，落地于 `BoardFlow-HG v2.1`。 |

### 2. 流匹配、离散姿态生成与黑盒强化学习对齐
| 简称 | 精确标题与作者 | arXiv 链接 | 在本项目中的实际落地与演化 |
|---|---|---|---|
| **FlowPlace** | *FlowPlace: Flow Matching for Chip Placement* — Peng Xie, Ke Xue, Yunqi Shi, Ruo-Tong Chen et al. | https://arxiv.org/abs/2604.23658 | 启发局部与宏观 PCB **Flow Matching 条件生成 + 采样期硬零碰撞投影（`C_PCB`）** 范式。 |
| **Riemannian Flow Matching** | *Flow Matching on General Geometries* — Ricky T. Q. Chen, Yaron Lipman (ICLR 2024) | https://arxiv.org/abs/2302.03660 | 启发旋转流形与周期几何建模；用于确立乘积流形度规，并对比确定正交件用 `C_4 × Z_2` 离散群、仅任意角件保留 $SO(2)/C_m$。 |
| **Multimodal DFM** | *Generative Flows on Discrete State-Spaces: Enabling Multimodal Flows with Applications to Protein Co-Design* — Andrew Campbell, Jason Yim, Regina Barzilay, Tom Rainforth, Tommi Jaakkola (ICML 2024) | https://arxiv.org/abs/2402.04997 | 直接贡献了局部 PCB **`xy` 连续流 + 8 态联合姿态 token `z = k + 4b` 离散 Mask CTMC 双时钟多模态流**，使 `v2_test` 质心误差骤降 `-36.6%`（`4.941 → 3.126 mm`）。 |
| **Flow-GRPO** | *Flow-GRPO: Training Flow Matching Models via Online RL* — Jie Liu, Gongye Liu, Jiajun Liang et al. | https://arxiv.org/abs/2505.05470 | 直接构成我们用 **纯 Rust `ROUTE3D` 真黑盒反馈做在线 `LOO Flow-GRPO`**（SDE 采样化 + 组内留一基线 + 联合轨迹剪裁）的理论底座。 |
| **DoMinO (DFM-RL)** | *Discrete Flow Matching Policy Optimization* — Maojiang Su, Po-Chung Hsieh, Weimin Wu et al. | https://arxiv.org/abs/2604.06491 | 直接启发多模态离散姿态 CTMC 的前向跳跃对数似然记账与 KL 正则，并促使我们在 Phase 3.5 实现连续 XY + 离散姿态 **真联合对数比剪裁**。 |
| **LithoGRPO** | *LithoGRPO: Fast Inverse Lithography via GRPO Reinforced Flow Matching* — Yao Lai, Xuyuan Xiong, Zeyue Xue, Guojin Chen et al. | https://arxiv.org/abs/2606.00228 | Wave-3 S5 审计直接参考其在线物理仿真器奖励 + GRPO 稳定训练策略，帮助我们定位并清零了 `48.44%` 分离剪裁梯度偏差。 |

### 3. 纯 Rust 确定性布线、高速等长、BGA 规划与 Agentic 拥塞闭环
| 简称 | 精确标题与作者 | arXiv 链接 | 在本项目中的实际落地与演化 |
|---|---|---|---|
| **History-Aware Offline RL Routing** | *Routing Dense Layouts with History-Aware Offline Reinforcement Learning using LSTM* — Afsara Khan (NYU) | https://arxiv.org/abs/2609.08232 | 启发将 PathFinder 历史拥塞协商状态机压缩为纯 Rust 零依赖 **`[u8; 16]` 三档离线调度查表**（并在 V3.2 用 `step_v2` 消除停滞死锁）。 |
| **PCBRouteAgent** | *PCBRouteAgent: How Close Are LLM Agents to Becoming PCB Routing Engineers?* — Yue Zhang, Jilei Sun, Liqiang Jing, Yijie Wei et al. | https://arxiv.org/abs/2611.08175 | 直接启发 **4 通道无损 `congestion/v2` 拥塞热图 + 打磨后终验门（`VERIFY_V1`）+ 6 态 `Placement Rescue` 证据门与 `GuideDeltaV2` 行差量闭环**。 |
| **Obstacle-Aware Length-Matching** | *Obstacle-Aware Length-Matching Routing for Any-Direction Traces in Printed Circuit Board* — Weijie Fang, Longkun Guo, Jiawei Lin, Silu Xiong et al. | https://arxiv.org/abs/2407.19195 | 直接落地为纯安全 Rust `length_match.rs`（非单调离散槽高扫描绕孤岛 + 精确同心 45° 倒角差分蛇形等长，IPC `2.22 ms`）。 |
| **Whole-Route BGA Bus Planning** | *Whole-Route Planning of a Memory Bus Between Two BGAs: An Exact Model of Crossings and Layer Changes, Negotiated to DRC-Clean Copper* — Andrew Haas (IEEE TCAD) | https://arxiv.org/abs/2610.35601 | 直接落地为纯安全 Rust `bus_plan.rs`（逆序对 + `O(K log K)` `LIS(π)` + 引理 1 同侧最小过孔下界 `2(K-LIS)` + 三线交叉前驱与差分极性诊断，IPC `2.02 ms`）。 |

### 4. 原理图可验证编译与结构化契约
| 简称 | 精确标题与作者 | arXiv 链接 | 在本项目中的实际落地与演化 |
|---|---|---|---|
| **Weave** | *Weave: Verified Netlist-to-Schematic Conversion via Layered Graph Layout* — Senol Gulgonul | https://arxiv.org/abs/2607.03835 | 直接启发原理图分层编译器 + 切网代价决策 + **独立图元 Union-Find `MATCH` 连通等价认证**（196/196 洁净页 100% 认证，接入 `net_policy` 再降 `-14.71%` 交叉）。 |
| **SchGen** | *SchGen: PCB Schematic Generation with Semantic-Grounded Code Representations* — Qinpei Luo, Ruichun Ma (UCSD / Microsoft) | https://arxiv.org/abs/2605.30345 | 直接启发生产契约 `schIntentContract.ts` 的封闭 JSON 语义中间表示 **`sch.intent/2`**，禁止 Agent 绕过契约直接写裸坐标。 |

---

## 二、Tier 2：架构对比、评测设计、防坑排雷与后续储备（25 篇核实论文）

> 说明：这 25 篇论文同样经过全文精读与源码对照——部分贡献了关键**架构防坑决策**（如为何禁 `Adjoint Matching`、为何补 `R1–R5` 审计与 `verify_pcb_layout` 过孔见证），部分构成 **P2-3/Wave-4 后续储备**（如 `NetTAG`、`OptComp`、`FluxEDA`、`AgentDRC`）。

### A. 布局生成、扩散与物理协同（9 篇）
1. **ChipDiffusion** — *Chip Placement with Diffusion Models* (Vint Lee, Minh Nguyen, Pieter Abbeel, John Wawrzynek et al.) · https://arxiv.org/abs/2407.12282 — 与 `FlowPlace` 对照确立连续流采样步数与硬合法化边界。
2. **Adjoint Matching** — *Adjoint Matching: Fine-tuning Flow and Diffusion Generative Models with Memoryless Stochastic Optimal Control* (Carles Domingo-Enrich et al.) · https://arxiv.org/abs/2409.08861 — **关键排雷（审慎不采用）**：原理论证明需光滑可微奖励，而我方 `C_PCB` + `ROUTE3D` 为离散不可微黑盒，果断确立用 `Flow-GRPO` 而非盲目套用 `Adjoint Matching`。
3. **DiffPlace** — *DiffPlace: A Conditional Diffusion Framework for Simultaneous VLSI Placement Beyond Sequential Paradigms* (Kien Le Trung, Truong-Son Hy, IEEE TAI) · https://arxiv.org/abs/2510.15897 — 同时式全局生成与约束注入参考。
4. **EGGPlacer** — *EGGPlacer: Energy-Guided Generative Chip Placement with Diffusion Models* (Qi Zhou, Guojun Liu et al., HIT) · https://arxiv.org/abs/2610.33099 — 启发 `BoardFlow-HG` 精修器中“有界解析能量导数 + 近端阻尼”设计并规避梯度爆炸。
5. **DeepPCB** — *DeepPCB: Can AI Models Function as Practical PCB Co-Designers?* (Loren Ashfield, Daniel Rupawalla, Arcanum Labs) · https://arxiv.org/abs/2612.22897 — Wave-3 S2 审计参考，验证 PCB 协同设计真实评估维度。
6. **OmniLayout** — *OmniLayout: A Schematic-Coupled Multimodal Benchmark for Constraint-Aware Geometric Reasoning in PCB Layout* (Taiting Lu, Kaiyuan Lin et al.) · https://arxiv.org/abs/2607.03261 — 推动 `BoardFlow-HG v2.1` 原理图耦合先验（`SchCrossAdapter`）与 `poseV2_eq` 实焊盘对齐。
7. **Double-Layer IC Module Placement** — *A double-layer placement algorithm for integrated circuit-based modules on printed circuit board* (Hangyuan Li, Zhaoyang Yang et al.) · https://arxiv.org/abs/2502.14012 — 推动 Wave-3 S2 查出并修复 `pcb_legalize.rs` 终态双面过孔见证（`via_witness`）漏洞。
8. **Component-Centric RL Placement** — *Component Centric Placement Using Deep Reinforcement Learning* (Kart Leong Lim, IME A*STAR) · https://arxiv.org/abs/2602.23540 — 局部器件中心化状态表示与旋转动作空间对照。
9. **PlaceReasoner-Beta** — *PlaceReasoner-Beta: Reasoning-Driven Macro Placement and Benchmarking* (Qiufeng Li, Chengxuan Wang et al.) · https://arxiv.org/abs/2609.21263 — 宏观模块布局推理链与基准对照。

### B. 布线引擎、强化学习与基准环境（6 篇）
10. **PCBWorld** — *PCBWorld: A Benchmark Environment for Engine-Grounded PCB Routing Automation* (Hyungseok Song, Junseok Park, Won-Seok Choi et al., LG AI Research) · https://arxiv.org/abs/2607.05915 — 启发防作弊 `strict` 引擎落地评测协议（严禁脱离真实布线器刷纸面指标）。
11. **OmniRouting** — *OmniRouting: A Semantic-Coupled Multimodal Benchmark for Constraint-Aware Spatial Reasoning in PCB Routing* (Taiting Lu, Kaiyuan Lin et al.) · https://arxiv.org/abs/2608.04434 — 启发约束感知空间路由评估与差分/保护规则耦合。
12. **Flow-A\* Global Routing** — *A Global Routing Method for Electronic Circuit Design Integrating Flow Matching and Constrained A\** (Sanghoon Jin, Sumin Lee et al.) · https://arxiv.org/abs/2611.02304 — Wave-3 S1 对比全局流匹配引导 + 受限 A* 混合范式（后续全局导引储备）。
13. **CADET** — *CADET: Construction of PCB Routing Instances with Executable Demonstrations* (Hyungseok Song, Won-Seok Choi et al., LG AI Research) · https://arxiv.org/abs/2611.16913 — 启发可执行路由示范数据构造与 40 板分级压测基准。
14. **Offline RL Detailed Routing** — *Accelerating Detailed Routing Convergence through Offline Reinforcement Learning* (Afsara Khan, NYU) · https://arxiv.org/abs/2512.03594 — 与 `2609.08232` 互补，验证离线策略加速 PathFinder 收敛的收敛判据。
15. **VeriHGN** — *VeriHGN: Heterogeneous Graph-Based Congestion Prediction for Chip Layout Verification* (Runbang Hu, UT Arlington) · https://arxiv.org/abs/2603.11075 — 异构图拥塞预测参考，用于评估 `Critic` 物理辅助头与拥塞热图特征设计。

### C. 原理图生成、视觉评审与元件补全（5 篇）
16. **OmniSch** — *OmniSch: A Multimodal PCB Schematic Benchmark For Structured Diagram Visual Reasoning* (Taiting Lu, Kaiyuan Lin et al.) · https://arxiv.org/abs/2604.00270 — 直接指导 `schIntentContract.ts` 制定只读视觉审查白名单 **`sch.review/2`**（禁 VLM 盲改连接）。
17. **PCB Sch OptComp GNN** — *Graph Neural Networks for Automatic Addition of Optimizing Components in Printed Circuit Board Schematics* (Pascal Plettenberg, André et al.) · https://arxiv.org/abs/2506.10577 — 确立双门槛退耦/拉阻自动补全规划（平均误报 `≤ 0.2`/板、精确率 `≥ 90%`，Wave-4 待合流）。
18. **AMSchem** — *AMSchem: Automated Schematic Visualization of AMS Circuits via Verifiable Agentic Generation* (Yichen Shi, Zhiyuan Wang, Yao Lai et al.) · https://arxiv.org/abs/2611.12333 — Wave-3 S3 精读：可验证代理式原理图生成与拓扑自检思路。
19. **EEschematic** — *EEschematic: Multimodal-LLM Based AI Agent for Schematic Generation of Analog Circuit* (Chang Liu, University of Edinburgh) · https://arxiv.org/abs/2510.17002 — 多模态原理图代理闭环对照。
20. **Schemato** — *Schemato – An LLM for Netlist-to-Schematic Conversion* (Ryoga Matsuo, Stefan Uhlich et al.) · https://arxiv.org/abs/2411.13899 — 网表转原理图 LLM 路线与我们 GNN + 确定性编译路线对比。

### D. 预训练底座、Agent 基础设施与物理 SI/PI 代理（5 篇）
21. **NetTAG** — *NetTAG: A Multimodal RTL-and-Layout-Aligned Netlist Foundation Model via Text-Attributed Graph* (Wenji Fang, Wenkai Li et al.) · https://arxiv.org/abs/2504.09260 — 确立 `P2-3 NetTAG v3` 冻结四视图对比预训练与功能塔/质量塔解耦路线。
22. **AgentDRC** — *AgentDRC: Multi-Agent Algorithms for Spatially-Aware Automated DRC Correction* (Pengju Liu, Nuo Xu et al.) · https://arxiv.org/abs/2611.31876 — Wave-3 S4 启发范围守恒发布门（`evaluateCopperReleaseGate`）与防“删线过 DRC”校验。
23. **FluxEDA** — *FluxEDA: A Unified Execution Infrastructure for Stateful Agentic EDA* (Zhengrui Chen, Zixuan Song, Qi Sun, Cheng Zhuo, ZJU) · https://arxiv.org/abs/2603.25243 — Wave-3 S4 启发有状态票据版本控制与异步 `guideRevision` CAS 锁及 `workerEpoch` 隔离。
24. **Cross-Tech SI Surrogate** — *Buffer-Parameterized Machine Learning Surrogate Models for Cross-Technology Signal Integrity Analysis and Optimization* (Julian Withöft, Werner et al.) · https://arxiv.org/abs/2605.18170 — SI/PI 代理模型参数化与 `R1–R5` 确定性审计边界对照。
25. **From Layout to Physics** — *From Layout to Physics: Physics-Grounded Modeling for Label-Efficient Analog Layout Automation* (Minxing Chu, Xinting Jiang et al.) · https://arxiv.org/abs/2611.38565 — 物理先验与几何特征约束对照，佐证 `v2` 大杯实验结论（物理特征胜过盲目堆参数）。

---

## 三、经典基石算法与开源项目致谢

- **PathFinder 协商拥塞布线算法**：Larry McMurchie & Carl Ebeling, *"PathFinder: A Negotiation-Based Performance-Driven Router for FPGAs"* (FPGA 1995) — 本项目纯 Rust 8 轮动态历史拥塞路由引擎的经典基石。
- **Sugiyama 分层图布局算法**：Kozo Sugiyama, Shojiro Tagawa & Mitsuhiko Toda (IEEE TSMC 1981) — 原理图分层排布与最小化交叉基础。
- **Kuhn / 匈牙利二分图最大匹配**：Harold W. Kuhn (1955) — `si_pi_audit.rs` R5 需求槽顺序无关匹配核心。
- **RL_PCB 开源基准**：[LukeVassallo/RL_PCB](https://github.com/LukeVassallo/RL_PCB) — 提供 9 块真实独立盲测 PCB（我们用于零泄漏验证生产 `v2.1` GNN 达到 `F1 = 0.9396`）。
- **KiCad 开源社区与全球开源硬件作者**：KiCad 10 原生 CLI / 渲染器及 6,000+ 开源 KiCad 工程提供了真实工程数据与基准土壤。
- **基础生态**：Rust、PyTorch、ONNX Runtime、Node.js / TypeScript。

---

## 四、可直接复用的致谢文案模板（README / 致谢页）

### 中文精简版
> 本项目的 V3 神经-确定性协同 EDA 架构受益于众多学术界与开源社区的杰出工作，特此致谢：
> - **图网络与电路表示**：`GraphGPS` (Rampášek et al.)、`DE-HNN` (Luo et al.)、`TransPlace` (Hou et al.)、`NetTAG` (Fang et al.) 及 *Graph Transformers: A Survey* (Shehzad et al.)；
> - **多模态流匹配与在线强化学习**：`FlowPlace` (Xie et al.)、`Riemannian Flow Matching` (Chen & Lipman)、`Multimodal Discrete Flow Matching` (Campbell, Yim et al.)、`Flow-GRPO` (Liu et al.)、`DoMinO` (Su et al.) 与 `LithoGRPO` (Lai et al.)；
> - **PCB 布线、高速等长与 BGA 规划**：经典 `PathFinder` (McMurchie & Ebeling)、`PCBRouteAgent` (Zhang et al.)、`PCBWorld` / `CADET` (Song et al.)、历史感知离线 RL 布线 (Khan)、*Obstacle-Aware Length-Matching* (Fang, Guo et al.) 与 *Whole-Route Planning of a Memory Bus Between Two BGAs* (Haas)；
> - **原理图可验证编译与代理基础设施**：`Weave` (Gulgonul)、`SchGen` (Luo & Ma)、`OmniSch` / `OmniLayout` / `OmniRouting` (Lu, Lin et al.)、`OptComp GNN` (Plettenberg et al.)、`AgentDRC` (Liu et al.) 与 `FluxEDA` (Chen, Zhuo et al.)；
> - **开源基准与生态**：`KiCad` 社区与全球开源硬件作者、`LukeVassallo/RL_PCB`、Rust、PyTorch 与 ONNX Runtime。

### English Short Acknowledgments
> We gratefully acknowledge the researchers and open-source communities whose work directly inspired or informed our hybrid neural-deterministic EDA architecture: `GraphGPS` (Rampášek et al.), `DE-HNN` (Luo et al.), `TransPlace` (Hou et al.), `NetTAG` (Fang et al.), `FlowPlace` (Xie et al.), `Riemannian Flow Matching` (Chen & Lipman), `Multimodal Discrete Flow Matching` (Campbell, Yim et al.), `Flow-GRPO` (Liu et al.), `DoMinO` (Su et al.), `LithoGRPO` (Lai et al.), `PathFinder` (McMurchie & Ebeling), `PCBRouteAgent` (Zhang et al.), `PCBWorld` & `CADET` (Song et al.), history-aware offline RL routing (Khan), obstacle-aware PCB length matching (Fang, Guo et al.), exact BGA memory-bus route planning (Haas), `Weave` (Gulgonul), `SchGen` (Luo & Ma), `OmniSch`/`OmniLayout`/`OmniRouting` (Lu, Lin et al.), `OptComp GNN` (Plettenberg et al.), `AgentDRC` (Liu et al.), `FluxEDA` (Chen, Zhuo et al.), Jonathan R. Shewchuk (DCG 1997 exact geometric predicates), Snell et al. (ICLR 2025 test-time compute scaling), `CodeAct` (Wang et al., ICML 2024), Eric Horvitz (ACM CHI 1999 mixed-initiative UI), `AnalogCoder-Pro` (Lai et al.) & `SPICEPilot` (Vungarala et al.), Texas Instruments (`SPRAAR7J`, `SLVA959B`, `SCAA082A`, `SLVA773`, `SLYT614`, `SZZA009`, `SLVA680`, `SLVA689`, `SLVA704`, `SLVA477B`, `SLAA571A`, `SLYT701`) & STMicroelectronics (`AN2867`, `AN4488`) application notes, as well as the `KiCad` (`ngspice-46`) community, `LukeVassallo/RL_PCB`, Rust, PyTorch, and ONNX Runtime.

---

## 五、Wave-4 跨学科多源原版 PDF 新增精确引用（11 篇已完工精读 · 含 7 篇非 arXiv）

| 来源类型 | 精确标题与作者 / 机构 | 官方 / 原始链接 | 在本项目中的实际落地与贡献 |
|---|---|---|---|
| **TI 应用指南** | `SPRAAR7J`: *High-Speed Interface Layout Guidelines* (Texas Instruments, 2023) | https://www.ti.com/lit/pdf/spraar7 | 落地经验 RAG `guideline-pcb-highspeed-diffpair-return-path.md` 与 `pitfall-pcb-diffpair-split-plane-and-skew-end.md` + R7/R9 审计规格。 |
| **TI 应用指南** | `SLVA959B`: *Best Practices for Board Layout of Motor Drivers* (Texas Instruments, 2021) | https://www.ti.com/lit/an/slva959/slva959.pdf | 落地经验 RAG `guideline-pcb-thermal-pad-and-high-current.md` 与 `pitfall-pcb-thermal-via-spokes-and-trapped-copper.md` + R8 审计规格。 |
| **TI 应用指南** | `SCAA082A`: *High-Speed Layout Guidelines* (Texas Instruments, 2017) | https://www.ti.com/lit/an/scaa082a/scaa082a.pdf | 贡献高频回流路径、混合信号单完整地分区与排孔防反焊盘连槽规范。 |
| **TI 应用指南** | `SLVA773` & `SLYT614`: *Five Steps to a Good/Great PCB Layout of a Boost / Step-Down Converter* (TI) | https://www.ti.com/lit/an/slva773/slva773.pdf · https://www.ti.com/lit/an/slyt614/slyt614.pdf | 落地经验 RAG `guideline-pcb-dcdc-switching-layout.md` 与 `pitfall-pcb-dcdc-hotloop-sw-fb-coupling.md` + R6 审计规格。 |
| **计算几何经典** | *Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric Predicates* — Jonathan R. Shewchuk (DCG 1997 / UC Berkeley) | https://people.eecs.berkeley.edu/~jrs/papers/robustr.pdf | 确立 `eda-core` 整纳米 `i128` vs Shewchuk 自适应展开精确边界，查出 `voxel3d.rs:929` 整除边界误差并产出零依赖 `geometry2d.rs` 蓝图。 |
| **SPICE 闭环验证** | *AnalogCoder-Pro* (Yao Lai et al., 2025) & *SPICEPilot* (Deepak Vungarala et al., 2024) | https://arxiv.org/abs/2508.02518 · https://arxiv.org/abs/2410.20553 | 落地经验 RAG `guideline-hw-corner-electrical-verification.md` 与 `pitfall-hw-nominal-only-i2c-and-lc-f0-confusion.md`，发掘本机 KiCad 10 `ngspice-46` 共享库与 8 套最坏角模板。 |
| **顶会 Agent / UX** | *Scaling LLM Test-Time Compute Optimally* (Charlie Snell et al., ICLR 2025) · *CodeAct* (Xingyao Wang et al., ICML 2024) · *Principles of Mixed-Initiative User Interfaces* (Eric Horvitz, ACM CHI 1999) | https://arxiv.org/abs/2408.03314 · https://arxiv.org/abs/2402.01030 · https://erichorvitz.com/chi99horvitz.pdf | 确立难度自适应测试时搜索预算分配、“只读 CodeAct + 写入封闭契约”双轨工具规范、与 Horvitz 12 条工作台混合主动交互蓝图。 |

---

## 六、Wave-4B 原厂硬件与电路验证 PDF 精确引用（9 篇非 arXiv 工业文档 · 已全量完工落地）

| 来源类型 | 精确标题与作者 / 机构 | 官方 / 原始链接 | 在本项目中的实际落地与贡献 |
|---|---|---|---|
| **ST 应用指南** | `AN2867 Rev 25` (Oct 2026): *Guidelines for oscillator design on STM8AF/AL/S and STM32 MCUs/MPUs* (STMicroelectronics) | https://www.st.com/resource/en/application_note/an2867-guidelines-for-oscillator-design-on-stm8afals-and-stm32-mcusmpus-stmicroelectronics.pdf | 落地 `crystal_osc/1` 验证器 (`gmcrit` / `gain_margin` / `DL` / `RExt`) 与经验 RAG `guideline-st-an2867-crystal-gain-drive-layout.md`。 |
| **TI 应用指南** | `SZZA009`: *PCB Design Guidelines For Reduced EMI* (Texas Instruments) | https://www.ti.com/lit/an/szza009/szza009.pdf | 落地经验 RAG `guideline-ti-szza009-emi-return-loop.md`（2层 `L/W ≤ 3:1`、磁珠禁串地、高频边沿主导 EMI）。 |
| **TI 应用指南** | `SLVA680A`: *ESD Packaging and Layout Guide* (Texas Instruments) | https://www.ti.com/lit/an/slva680/slva680.pdf | 落地 `esd_stub/1` 验证器（`0.25 nH → +10 V` 过冲）与经验 RAG `guideline-ti-slva680-esd-direct-tvspath.md`。 |
| **ST 应用指南** | `AN4488 Rev 7`: *Getting started with STM32F4xxxx MCU hardware development* (STMicroelectronics) | https://www.st.com/resource/en/application_note/an4488-getting-started-with-stm32f4xxxx-mcu-hardware-development-stmicroelectronics.pdf | 落地经验 RAG `guideline-st-an4488-stm32f4-minimum-hardware.md`（`VCAP1/2`、`VDDA`、F4 `LSE ≤ 7 pF`、4/6 层叠层）。 |
| **TI 应用指南** | `SLAA571A`: *Design Challenges and Improvement Techniques for SAR ADC Driver Circuit* (Dale Li, Texas Instruments) | https://www.ti.com/lit/an/slaa571a/slaa571a.pdf | 落地 `sar_adc_bucket/1` 验证器（含非单调驻点扫描）与经验 RAG `pitfall-sar-adc-charge-bucket-settling.md`，抓出原 PDF 两处印刷勘误。 |
| **TI 经典电子书** | `SLYT701`: *The Signal: A compendium of blog posts on op amp design topics* (Bruce Trump, Texas Instruments) | https://www.ti.com/lit/eb/slyt701/slyt701.pdf | 落地经验 RAG `pitfall-opamp-capacitive-load-isolation.md` 与 `pitfall-opamp-single-supply-unused-channel.md`。 |
| **TI 应用指南** | `SLVA689A` (*I2C Bus Pullup Resistor Calculation*, Rajan Arora) & `SLVA704A` (*Understanding the I2C Bus*, Jonathan Valdez & Jared Becker) | https://www.ti.com/lit/an/slva689/slva689.pdf · https://www.ti.com/lit/an/slva704/slva704.pdf | 升级 `pitfall-i2c-pullup-open-drain.md` 并复证 `i2c_pullup/1` 全角公式与 400 pF 无单被动解临界。 |
| **TI 应用指南** | `SLVA477C`: *Basic Calculation of a Buck Converter's Power Stage* (Brigitte Hauke, Texas Instruments) | https://www.ti.com/lit/an/slva477b/slva477b.pdf | 升级 `buck_fb/1` 验证器（锁定正文式 (1) 防附录式 (15) $\eta$ 反转勘误 + 限流 + 大 L 卸载过冲）与经验 RAG `pitfall-buck-ccm-current-and-output-capacitor.md`。 |

---

## 七、Wave-4C 工业制造/总线防护与 NeurIPS Agent 工程精读（7 篇原版 PDF · 已全量完工）

| 来源类型 | 精确标题与作者 / 机构 | 官方 / 原始链接 | 在本项目中的实际落地与贡献 |
|---|---|---|---|
| **TI 封装工艺** | `SLUA271C`: *QFN/SON PCB Attachment* (Texas Instruments) | https://www.ti.com/lit/an/slua271c/slua271c.pdf | 落地经验 RAG `guideline-pcb-qfn-son-dfm-reflow.md`（NSMD、EP 钢网 `50%–70%` 分窗 vs X 光空洞 `≤50%`、宽厚比/面积比与热孔防漏锡）。 |
| **TI 工业总线** | `SLLA292A` (*Transient Immunity for RS-485*) · `SLOA101B` (*Introduction to the Controller Area Network*) · `SNVA021C / AN-1149` (*Layout Guidelines for Switching Power Supplies*) · `SLYY109B` (*USB Type-C and Power Delivery*) | https://www.ti.com/lit/an/slla292a/slla292a.pdf · https://www.ti.com/lit/an/sloa101b/sloa101b.pdf · https://www.ti.com/lit/an/snva021c/snva021c.pdf · https://www.ti.com/lit/wp/slyy109b/slyy109b.pdf | 落地经验 RAG `guideline-hw-rs485-can-industrial-bus-protection.md`（RS-485 三支路 TVS + MELF + IEC 61000-4-2/4/5 与 CAN 主干/分裂端接/支线 `≤0.3 m`），抓出 `SLOA101B` `1.1 Mbps` 单位勘误。 |
| **NeurIPS 2024** | *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering* — John Yang, Carlos E. Jimenez, Alexander Wettig et al. (Princeton) | https://arxiv.org/abs/2405.15793 | 指导 `rwkk` 设计 **EDA-ACI 紧凑分页 + 编辑期即时确定性 Linter**（蓝图 A），区分试排 `pending` 态与写板零冲突门禁。 |
| **NeurIPS 2023** | *Reflexion: Language Agents with Verbal Reinforcement Learning* — Noah Shinn, Federico Cassano, Ashwin Gopinath, Karthik Narasimhan, Shunyu Yao | https://arxiv.org/abs/2303.11366 | 确立 **G0–G3 物理证据门控蒸馏闭环**（蓝图 B），并抓出 `server.ts` 搜索经验卡误增 `adopted_count` 与 `recordFeedback` 污染 `updated_at` 两处真实生产缺陷。 |

## 八、Wave-4D 原厂 PDF 精确引用与落地（12 篇 TI 文档）

| 文档 | 官方原始链接 | 本项目落地 |
|---|---|---|
| `SLVA072`，*Technical Review of Low Dropout Voltage Regulator Operation and Performance* | https://www.ti.com/lit/an/slva072/slva072.pdf | LDO 拓扑、压差、ESR 稳定隧道、负载阶跃公式和 `guideline-hw-ldo-stability-esr-psrr`。 |
| `SLYT151`，*Understanding the load-transient response of LDOs* | https://www.ti.com/lit/eb/slyt151/slyt151.pdf | ESL、ESR、有效容量和 `L·di/dt` 瞬态预算，纳入同一张 LDO 指南。 |
| `SLVA118A`，*Linear Regulator Design Guide For LDOs* | https://www.ti.com/lit/an/slva118a/slva118a.pdf | `PD`、`θJA`、压差和 PCB 铜面积边界，作为 `thermal_budget/1` 证据边界。 |
| `SLYT202`，*Understanding power supply ripple rejection in linear regulators* | https://www.ti.com/lit/eb/slyt202/slyt202.pdf | PSRR 三频段与低压差增益塌缩，禁止静态分压替代 PSRR 验证。 |
| `SLVA670A`，*Managing Inrush Current* | https://www.ti.com/lit/an/slva670a/slva670a.pdf | `IINRUSH=CLOAD·dV/dt`、软启动和轨间时序，落地 `guideline-hw-inrush-current-and-power-sequencing`。 |
| `SLLA070D`，*RS-422 and RS-485 Standards Overview and System Configurations* | https://www.ti.com/lit/an/slla070d/slla070d.pdf | 单位负载、共模、端接、stub 和外部失效保护 KCL 约束。 |
| `SLYT499`，*Grounding in Mixed-Signal Systems Demystified, Part 1* | https://www.ti.com/lit/eb/slyt499/slyt499.pdf | AGND/DGND 功能边界、连续地平面和局部分区。 |
| `SLYT512`，*Grounding in Mixed-Signal Systems Demystified, Part 2* | https://www.ti.com/lit/eb/slyt512/slyt512.pdf | 跨槽回流反例、单点桥接和多转换器地平面组织。 |
| `SCAA048`，*Filtering Techniques: Isolating Analog and Digital Power Supplies in TI PLL-Based CDC Devices* | https://www.ti.com/lit/an/scaa048/scaa048.pdf | PLL 电源磁珠、三档去耦和 ESR/ESL 反谐振边界，落地 `guideline-ti-mixed-signal-grounding-and-power-filtering`。 |
| `SLYA014A`，*Latch-Up, ESD, and Other Phenomena* | https://www.ti.com/lit/an/slya014a/slya014a.pdf | 寄生 SCR、掉电 I/O 倒灌、钳位与限流，落地 `pitfall-cmos-latchup-power-sequencing-backpower`。 |
| `SLVA139`，*Reverse Current/Battery Protection Circuits* | https://www.ti.com/lit/an/slva139/slva139.pdf | PMOS D/S 朝向、体二极管、`VGS` 钳位和反灌关断，补强 `pitfall-pmos-reverse-polarity-vgs`。 |
| `SLVA462`，*Understanding Thermal Dissipation and Design of a Heatsink* | https://www.ti.com/lit/an/slva462/slva462.pdf | `TJ=TA+PD·θJA`、`θJA=θJC+θCS+θSA` 和气流/界面材料边界。 |

两份精读报告分别为 `Wave-4D Stream 1` 与 `Wave-4D Stream 2`。报告保留原 PDF 页码、Figure/Table 编号和相对 PNG 路径，并把原文保证值、历史示例、拓扑推导和缺证据的 `UNKNOWN` 分开记录。

## 九、Deep-4 原始论文引用与板级迁移裁决

| 来源 | 原始链接 | 本项目落地 |
|---|---|---|
| **NetTAG**，*A Multimodal RTL-and-Layout-Aligned Netlist Foundation Model via Text-Attributed Graph* | https://arxiv.org/abs/2504.09260 | 四视图 TAG、表达式/图对比、masked gate、graph-size 和 cross-stage 对齐的板级迁移边界。完整模型在当前数据和算力下裁决为 WAIT。 |
| **PCB Sch OptComp GNN**，*Graph Neural Networks for Automatic Addition of Optimizing Components in Printed Circuit Board Schematics* | https://arxiv.org/abs/2506.10577 | symbol/net 二部多重图、net 预过滤、无序 pair 预测和 pull-up/reset/decoupling 任务，落地 Controlled Component Masking 与 OptComp v1。 |

工程报告 `deep4_nettag_optcomp_gnn_63max.md` 保留原版 PDF、NetTAG HTML 和 8 张 PNG 图例路径。报告只把论文 AUPRC、现役 GPS 指标和未来 OptComp 门槛分别记录，不把它们互相替代。

## 十、Wave-5、Wave-6 与 SDR 跨学科证据

下列链接对应本轮原文与可复核入口。厂商表格中的条件保留在分域报告，解析示例和工程门槛均由项目另行标注。

- **W5-S1**　ST AN5165 Rev 11、AN5457 Rev 3，TI SWRA117D / AN043、SWRA328 / DN031。逐页定位见 `RF 匹配与天线`。特别核对 AN043 图 3 接地臂和馈电臂。
- **W5-S2**　TI SNLA387、SLVA948，ST AN4899 Rev 4、AN5036 Rev 9。顶面表征补证 [TI SPRA953D §3](https://www.ti.com/lit/an/spra953d/spra953d.pdf#page=8)。`分域笔记` 分开讨论磁性件开窗、引脚供电、热测和关断阻断。
- **W5-S3**　Liu 等 [Lost in the Middle](https://arxiv.org/html/2307.03172v3#A7.T6) 图 5、7、9、11 与表 6–7。Wang 等 [Voyager](https://arxiv.org/html/2305.16291v2#S2.F4) 图 4、9 和检索评估。Packer 等 [MemGPT](https://arxiv.org/html/2310.08560v2#S3.F6) 图 1–3、6–8。三篇原始 HTML 缓存和摘要校验值见 `交接报告`。
- **W6-S1**　TI SCEA044、SLVA675B、SCBA004E、SLUA373。另引 SCEA054A 的 TXB 缓冲与 SLUA887A 的高侧浮动电源。`电平转换与两类自举` 给出各自适用拓扑。
- **A**　[TI SN74CBT3253](https://www.ti.com/product/SN74CBT3253) 与 [SCDS018O 功能表](https://www.ti.com/lit/ds/symlink/sn74cbt3253.pdf#page=1)、[Micrometals T50-2](https://datasheets.micrometals.com/T50-2-DataSheet.pdf#page=1)、[ADI AN-874](https://www.analog.com/en/resources/app-notes/an-874.html)、[QRP Labs BPF](https://qrp-labs.com/bpfkit)。`完整证据分级` 区分产品数据、样机实验和本板假设。
- **B**　Murata 等 TCAD 1996 的 Sequence-Pair，Chang 等 DAC 2000 的 B*-Tree，Lin、Chang、Lin TCAD 2009 的对称岛。原文节号及 PCB 迁移限制见 `2B 阵列算法`。
- **C**　Kim、Lee、Kim 2005，DOI 10.1109/TADVP.2005.850503，另见 [ADI AN-1142](https://www.analog.com/en/resources/app-notes/an-1142.html)、[ADI AN-1368](https://www.analog.com/en/resources/app-notes/an-1368.html)、[村田电容反谐振](https://www.murata.com/en-eu/products/emc/emifil/library/knowhow/basic/s2-chapter06-p1)。`共板隔离报告` 给出带载两级解析反例。
