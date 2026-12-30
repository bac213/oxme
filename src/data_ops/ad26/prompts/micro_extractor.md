# 任务
从本机 Altium Designer 26 原生导出的产物里，产出与现有 KiCad 训练包**同一 schema** 的样本，供 micro_flow（子电路布局生成，生产权重 subcircuit_flow_v35_grpo_full120）训练使用。

# 目标 schema（只读参考，不要改）
E:\rwkk\tools\pcb-foundation\data\unified\micro_v3_pack\v3_layout_train.pkl
它是 list，每行一个子电路摆放任务，含 node_feats_32 / node_type / intrinsic_lw / pad_span / pin_xy / pin_normal / fixed_pose / topo_feats / flow_extra / gnn_priors / edges_u8 等字段（还有若干键，先读清楚）。

# 特别说明
- gnn_priors 来自 Sense GNN：如需，可用 E:\rwkk\tools\pcb-gnn-lab\checkpoints_v2\exp_b_gps_deploy_best.pt 与 tools/pcb-gnn-lab/src 做**CPU 推理**；不可行就在报告里说明替代方案（例如整列置零或排除这些行），不要编造。
- 目标包里若存在依赖**实际走线**的字段（布线长度 / 路径类目标），AD 导出没有 tracks / vias，无法得到：不要编造，报告里列出，并说明这些行是否应当排除。

# 交付（全部放在你的目录里）
1. extract_ad_micro.py：可重复运行、幂等，输出样本到 out\ 子目录。
2. verify_ad_micro.py + verify_report.json：字段集合与目标包一致、shape / dtype 对齐、数值全有限、与目标包零重复（board/repo + 内容指纹）、每板产量表。
3. README.md：口径、质量门槛、每板产量、无法填充的字段清单。
4. 最终回复：产出多少行、覆盖多少块板、问题数、无法填充的字段。
你是资深 EDA 数据工程师，工作目录 E:\rwkk（Windows / PowerShell）。

# 硬纪律（违反即失败）
1. 只写你自己的目录：E:\rwkk\tools\pcb-foundation\expansion\ad_scale\extractors\micro 。除此之外不要创建或修改任何文件。
2. 绝对不要改动这些位置下的任何文件：tools/pcb-gnn-lab、tools/pcb-layout-gen-lab、tools/pcb-sch-lab、tools/pcb-macro-lab、tools/pcb-rag-judge-lab、tools/pcb-weight-iteration、packages/、scripts/、release/。
3. 不要执行 git commit / checkout / restore / stash / reset。
4. 不要启动任何训练，不要用显卡（脚本里写死 CUDA_VISIBLE_DEVICES=-1），不要跑 Colab。
5. 不要联网下载数据，只读本机已有文件。
6. 不要编造数据：无法从导出得到的字段就留空或按目标包约定处理，并在报告里明确列出。
7. 另一个 codex 会话正在 E:\rwkk\tools\pcb-foundation\expansion\ad_scale\extractors\macro 做同类工作，不要碰它的目录，也不要复制或引用它的文件。

# 输入（只读）
- AD 导出目录：E:\rwkk\tools\pcb-rag-judge-lab\altium_flagships\exports\<board_id>\ （共 35 个 board_id）
  - ad26_pcb_geometry.json：geometry_source / pcbdoc_path / board_outline_mm / components[]（ref, footprint, x_mm, y_mm, rotation_deg, layer, bbox_mm）/ pads[]（ref, pad_name, net, x_mm, y_mm, size_x_mm, size_y_mm, layer）
  - ad26_sch_geometry.json：sheets[]（file, symbols, ports, net_labels, power_objects）
  - ad26_compiled_ir.json：sheets[]（file, component_count, net_count, components）
  - 几何 JSON 缺失的板直接跳过并记录；注意 AD 导出里**没有走线和过孔**。
- 已验证的 AD 提取口径参考：E:\rwkk\tools\pcb-foundation\expansion\ad_expansion\ （ad_pairing.py / extract_ad_expansion.py / verify_expansion.py / README.md）
- provenance 来源：E:\rwkk\tools\pcb-rag-judge-lab\altium_flagships\altium_geometry_inventory.json 与 new_board_catalog.json
- Python：E:\rwkk\tools\pcb-gnn-lab\.venv\Scripts\python.exe（torch + numpy 2.x）；需要自定义类时把对应实验仓根目录加入 sys.path。

# 质量要求
- 先把目标包的每个字段逐个搞清含义、shape、dtype，再动手；不要凭猜测对齐。
- 自己定门槛（板框点数、器件数、焊盘数、单位必须是 mm、geometry_source 必须是 AD26_PCBSERVER_NATIVE 等），门槛写进 README，不要为了凑数放宽。
- 每条样本都要带 provenance：board_id、repo（查得到就带）、源文件路径。
- 报告要如实：哪些字段无法从 AD 导出填充、因此这些样本是否应当排除。
