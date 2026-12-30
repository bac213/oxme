# -*- coding: utf-8 -*-
r"""Semantic EDA Pitfall Distiller & De-Designatorizing Clustering Engine.

Replaces naive exact-string prefix hashing in `export_v4_rag_packs.py` with a high-signal,
production-grade lesson-card distiller:
  1. De-designatorizes & generalizes raw audit text (strips board-specific `U12/R14/C8`,
     exact mm measurements, and pin numbers from generalized rule text).
  2. Maps every raw `pcb_defect`, `sch_defect`, and `review_pitfall` observation across all
     audited projects onto a comprehensive canonical EDA engineering pitfall taxonomy
     (covering PCB, Schematic, and L2-scoped Design Review domains) to compute TRUE unique-project
     support (`project_support`) with zero near-duplicate fragmentation.
  3. Emits BOTH global cross-board canonical cards AND high-support L2-scoped review cards
     (`(category, l2)` with `project_support >= 5`), plus TF-IDF cosine-clustered residual
     recurring patterns (`project_support >= 3`).
  4. Produces balanced, high-density lesson cards (100% `project_support >= 3` in Lite, zero
     `support=1` single-board clutter, balanced across `pcb_defect`, `sch_defect`, `review_pitfall`)
     while preserving backwards-compatible `kind`, `l2`, `project_support`, `text` keys!
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class CanonicalPitfallSpec:
    pitfall_id: str
    kind: str  # "pcb_defect" | "sch_defect" | "review_pitfall"
    category: str
    severity: str  # "critical" | "major" | "minor"
    title_zh: str
    title_en: str
    check_rule: str
    fix_action: str
    patterns: Tuple[str, ...]
    exclude_patterns: Tuple[str, ...] = ()


# Ordered from most specific to more general within each kind.
CANONICAL_SPECS: Tuple[CanonicalPitfallSpec, ...] = (
    # ==================== PCB DEFECTS ====================
    CanonicalPitfallSpec(
        pitfall_id="pcb_no_ground_plane",
        kind="pcb_defect",
        category="ground_plane",
        severity="critical",
        title_zh="双层/多层板缺失连续地平面或大面积铺铜，GND 回流依赖细走线",
        title_en="Missing continuous ground plane or copper pour; GND return relies on thin traces",
        check_rule="Verify dedicated continuous GND copper pours exist on inner or bottom layers with low-impedance return paths.",
        fix_action="Add solid GND copper pours on bottom (and unused top areas) stitched with distributed GND vias near IC ground pins and transitions.",
        patterns=(
            r"\bno\s+(?:solid\s+)?(?:ground|gnd)\s+(?:plane|pour|copper)",
            r"\b(?:absence|lack(?:s|ing)?|missing|omitted?)\s+(?:of\s+)?(?:any\s+)?(?:ground|gnd)\s+(?:copper\s+)?(?:plane|pour)",
            r"\bwithout\s+(?:a\s+)?(?:solid\s+|continuous\s+)?(?:ground|gnd)\s+(?:plane|pour)",
            r"\bno\s+copper\s+pour\b",
            r"\bgnd\s+return(?:s|\s+paths?)?\s+rel(?:y|ies)\s+on\s+(?:thin|narrow|routed|daisy)",
            r"\bno_gnd_pour\b|\bmissing_ground_plane\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="pcb_split_ground_return",
        kind="pcb_defect",
        category="ground_plane",
        severity="major",
        title_zh="地平面被密集底面走线切割或跨分割槽，高速/时钟信号回流路径受阻",
        title_en="Fragmented or split ground plane beneath active/high-speed traces degrades return paths",
        check_rule="Check bottom/reference GND plane continuity under high-speed buses, clocks, and switching nodes.",
        fix_action="Keep sensitive signals on top over an unbroken reference GND plane; shorten bottom-layer jumpers and add stitching vias at crossings.",
        patterns=(
            r"\b(?:split|fragmented|slotted|broken|cut|chopped)\s+(?:ground|gnd)\s+(?:plane|pour|return)",
            r"\bcross(?:es|ing)?\s+(?:a\s+)?(?:ground|gnd|plane)\s+split\b",
            r"\breturn\s+path\s+(?:discontinuit|interrupt|loop|fragment)",
            r"\bbottom[- ]layer\s+(?:traces?|routing)\s+(?:cut|slice|bisect|fragment|split)\s+(?:the\s+)?(?:ground|gnd)",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="pcb_distant_or_missing_decoupling",
        kind="pcb_defect",
        category="decoupling",
        severity="critical",
        title_zh="芯片电源引脚附近缺失本地去耦电容或摆放过远（>8mm）",
        title_en="Missing or distant local decoupling capacitors (>8mm) from IC supply pins",
        check_rule="Audit every active IC VDD/VCC pin for a local 100nF ceramic cap placed within <=5-8mm on the same copper layer.",
        fix_action="Place 100nF MLCCs immediately adjacent to IC power/GND pin pairs with short wide traces and direct vias to the GND plane.",
        patterns=(
            r"\b(?:missing|lack(?:s|ing)?|no|absent|without)\s+(?:a\s+)?(?:closely\s+placed\s+|nearby\s+|dedicated\s+|local\s+|adjacent\s+|100\s*nf\s+|ceramic\s+){0,3}(?:bypass|decoupling)\s+cap",
            r"\b(?:decoupling|bypass)\s+cap(?:acitor)?s?\s+(?:are\s+|is\s+)?(?:placed\s+)?(?:far|too\s+far|distant|remote|\d+(?:\.\d+)?\s*mm\s+away)",
            r"\b(?:distant|far|remote)\s+(?:local\s+)?(?:decoupling|bypass)\b",
            r"\bno\s+(?:nearby|local|close)\s+(?:decoupling|bypass)\b",
            r"\bno_local_decoupling\b|\bdistant_decoupling\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="pcb_opposite_side_decoupling",
        kind="pcb_defect",
        category="decoupling",
        severity="minor",
        title_zh="去耦电容或关键外围元件放置在背面导致过孔串联电感增加",
        title_en="Decoupling capacitors or critical passives placed on opposite PCB side adding via inductance",
        check_rule="Check whether high-frequency decoupling caps or crystal/feedback passives sit on the opposite side of their host IC.",
        fix_action="Move critical decoupling and timing passives to the same layer as the IC, or pair backside caps with dual short low-inductance vias.",
        patterns=(
            r"\b(?:decoupling|bypass|crystal|passive)s?\b.{0,45}\b(?:opposite|back|bottom)\s+(?:side|layer)\b",
            r"\b(?:placed|mounted)\s+on\s+(?:the\s+)?(?:opposite|bottom)\s+(?:side|layer)\b.{0,40}\b(?:via|inductance|decoupling|ic)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="pcb_traces_under_crystal_or_rf",
        kind="pcb_defect",
        category="crystal_rf_keepout",
        severity="major",
        title_zh="晶振/时钟/RF 天线下方或净空区存在数字走线或地铜违规",
        title_en="Digital traces routed beneath crystal oscillator or RF antenna keepout zone",
        check_rule="Inspect layers beneath crystals, oscillators, and RF antenna feed/keepout zones for stray digital traces or ground violations.",
        fix_action="Route digital traces around crystal bodies, surround crystals with a local GND guard ring, and enforce full copper keepout under chip/PCB antennas.",
        patterns=(
            r"\b(?:trace|signal|routing|copper|pour)s?\b.{0,50}\b(?:under|beneath|underneath)\s+(?:the\s+)?(?:\d+(?:\.\d+)?\s*[mk]?hz\s+)?(?:crystal|xtal|oscillator|antenna|rf\s+module)",
            r"\b(?:crystal|xtal|oscillator|antenna)\b.{0,45}\b(?:keepout|clearance|guard|underneath|beneath|traces?\s+under)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="pcb_large_switching_loop",
        kind="pcb_defect",
        category="switching_power_loop",
        severity="critical",
        title_zh="DC-DC 开关电源热回路（输入电容-SW-电感-续流回路）面积过大或电感/反馈走线过长",
        title_en="Oversized DC-DC switching hot loop or long SW/feedback traces elevating EMI and ripple",
        check_rule="Measure loop area of Cin -> VIN/SW -> inductor -> GND and check FB trace isolation from SW node.",
        fix_action="Pack input MLCC, regulator IC, inductor, and diode tightly on the same layer with short wide copper polygons; keep FB traces short and away from SW.",
        patterns=(
            r"\b(?:switching|hot|buck|boost|power)\s+(?:loop|node|current\s+loop)\b",
            r"\bsw\s+(?:node|trace|copper)\b",
            r"\binductor\b.{0,35}\b(?:far|distant|away|long\s+trace|loop)\b",
            r"\bfeedback\s+(?:trace|resistor|divider|path)\b.{0,35}\b(?:sw|switching|inductor|long|noise)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="pcb_thermal_vias_inadequate",
        kind="pcb_defect",
        category="thermal_management",
        severity="major",
        title_zh="功率器件/QFN 散热焊盘下方缺乏足够散热过孔或铜箔散热面积",
        title_en="Insufficient thermal vias or copper pour area under exposed pads / power devices",
        check_rule="Verify exposed thermal pads (QFN/DFN/TO-252/SOIC-EP) include a thermal via array connecting to inner/bottom GND pours.",
        fix_action="Add a 0.3mm-drill thermal via array (tented/plugged as required by assembly) under exposed pads tied to wide GND copper planes.",
        patterns=(
            r"\bthermal\s+(?:via|vias|pad|relief|copper|dissipation|pour)\b",
            r"\bexposed\s+(?:thermal\s+)?pad\b.{0,40}\b(?:via|vias|stitch|ground|copper)\b",
            r"\bheatsink|heat\s+dissipation\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="pcb_gnd_stitching_vias_sparse",
        kind="pcb_defect",
        category="ground_plane",
        severity="minor",
        title_zh="板级地过孔/缝合过孔稀疏，隔离区或铜皮孤岛未充分打孔连接",
        title_en="Sparse ground stitching vias or un-stitched copper islands across PCB",
        check_rule="Inspect GND copper pours for long peninsulas, floating islands, or sparse via stitching along board perimeter and layer transitions.",
        fix_action="Remove dead copper islands and add regular GND stitching vias along high-speed transitions, board edges, and pour boundaries.",
        patterns=(
            r"\b(?:stitching|ground|gnd)\s+vias?\b.{0,35}\b(?:sparse|few|missing|lack|insufficient|only|absent)\b",
            r"\b(?:sparse|few|insufficient|missing|lack\s+of)\s+(?:ground|gnd)?\s*stitching\s+vias?\b",
            r"\bcopper\s+island|dead\s+copper|unconnected\s+pour\b",
            r"\bexcessive\s+via|high\s+via\s+count|too\s+many\s+vias?\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="pcb_diff_pair_routing",
        kind="pcb_defect",
        category="highspeed_diff",
        severity="major",
        title_zh="USB / CAN / 以太网 / 高速差分对未紧耦合等长、跨层切换或偏离阻抗控制",
        title_en="USB/CAN/Ethernet/high-speed differential pairs uncoupled, length-mismatched, or split across layers",
        check_rule="Verify D+/D-, CANH/CANL, MDI, and MIPI/LVDS pairs remain closely coupled, length-matched, and over an unbroken reference plane.",
        fix_action="Route differential pairs side-by-side at controlled impedance with minimal via transitions and matched trace lengths.",
        patterns=(
            r"\b(?:differential|diff)\s+(?:pair|pairs|trace|traces|routing|impedance|length)\b",
            r"\b(?:usb|d\+/d-|dp/dm|canh|canl|lvds|mipi|ethernet|mdi)\b.{0,45}\b(?:length|skew|impedance|coupl|separate\s+layer|via|stub|unmatched)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="pcb_esd_connector_placement",
        kind="pcb_defect",
        category="esd_protection",
        severity="major",
        title_zh="USB 或外部接口缺少就近 ESD/TVS 保护器件或走线产生长支线（stub）",
        title_en="Missing or poorly placed ESD/TVS protection at USB/external connectors creating stubs",
        check_rule="Verify TVS/ESD diodes sit directly at the connector entry on a straight-through flow-through path before branching to the IC.",
        fix_action="Place low-capacitance ESD arrays immediately next to external connector pins with short direct GND vias and zero T-stubs.",
        patterns=(
            r"\b(?:esd|tvs)\b.{0,45}\b(?:missing|absent|lack|far|away|stub|connector|usb|port|placement)\b",
            r"\b(?:usb|connector|external\s+port)\b.{0,40}\b(?:no|missing|lacks?)\s+(?:esd|tvs|protection)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="pcb_narrow_power_traces",
        kind="pcb_defect",
        category="power_integrity",
        severity="major",
        title_zh="主电源/大电流走线过细或单过孔载流不足，存在压降与温升风险",
        title_en="Narrow power/high-current traces or single-via transitions risk voltage drop and heating",
        check_rule="Check current capacity (IPC-2152) of VIN/VBUS/VBAT/motor/buck traces and multi-via counts at layer changes.",
        fix_action="Widen power traces or use copper polygons, and parallel multiple vias on high-current layer transitions.",
        patterns=(
            r"\b(?:thin|narrow|undersized)\s+(?:power|supply|vbus|vbat|vin|motor|high[- ]current|gnd)\s+(?:trace|track|routing)\b",
            r"\b(?:power|high[- ]current|supply)\s+(?:trace|track)s?\b.{0,35}\b(?:thin|narrow|too\s+thin|single\s+via)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="pcb_silkscreen_issues",
        kind="pcb_defect",
        category="silkscreen_dfm",
        severity="minor",
        title_zh="PCB 丝印缺失位号、文字重叠、覆盖焊盘或缺乏极性/1脚标识",
        title_en="PCB silkscreen has omitted reference designators, overlapping text, pad collisions, or missing polarity markers",
        check_rule="Inspect top/bottom silkscreen layers for refdes readability, pad/via clipping, connector pinouts, and diode/IC pin-1 marks.",
        fix_action="Restore readable component designators clear of pads/vias, resolve text collisions, and add unambiguous pin-1/polarity/connector labels.",
        patterns=(
            r"\bsilkscreen\b|\bref(?:erence)?\s+designator(?:s)?\s+(?:are\s+)?(?:omitted|missing|overlap|clipped|crowded)",
            r"\b(?:missing|no)\s+(?:pin[- ]?1|polarity|silkscreen)\s+(?:mark|indicator|label)",
            r"\btext\s+overlap.{0,25}(?:pad|silk|via|component)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="pcb_mechanical_mounting_edge",
        kind="pcb_defect",
        category="mechanical_dfm",
        severity="minor",
        title_zh="缺少机械安装孔、板边安全间距不足或器件/铜皮过于贴近板框",
        title_en="Missing mechanical mounting holes or insufficient copper/component clearance to board edge",
        check_rule="Check mechanical mounting holes (with screw-head keepouts) and maintain >=0.5mm copper-to-edge / >=1.0mm component-to-edge clearance.",
        fix_action="Add grounded/isolated mounting holes as needed and pull traces, pours, and SMT components back from board edges and V-score lines.",
        patterns=(
            r"\b(?:no|missing|lack(?:s|ing)?)\s+(?:mechanical\s+)?mounting\s+holes?\b|\bno_mounting_holes\b|\bmissing_mechanical_mounting_holes\b|\bno_mechanical_mounting_holes\b",
            r"\b(?:board\s+edge|outline|edge\s+clearance|overhang|keepout)\b.{0,35}\b(?:close|clearance|violat|near|flush|protrud|tight)\b",
            r"\btoo\s+close\s+to\s+(?:the\s+)?(?:board\s+)?edge\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="pcb_traces_under_ic_or_analog",
        kind="pcb_defect",
        category="routing_crosstalk",
        severity="minor",
        title_zh="高噪声信号线穿越敏感模拟/电源芯片下方或邻近走线串扰风险高",
        title_en="Noisy digital/switching traces routed directly beneath sensitive ICs or parallel to analog signals",
        check_rule="Inspect routing underneath analog/ADC/sensor/MCU packages and check spacing between switching/clock and high-impedance nets.",
        fix_action="Separate analog/sensor and digital/switching regions, route noisy nets around sensitive ICs, and maintain >=3W spacing.",
        patterns=(
            r"\b(?:trace|traces|signal|signals|routing)\b.{0,35}\b(?:directly\s+)?(?:under|beneath|underneath)\s+(?:the\s+)?(?:ic|chip|mcu|adc|opamp|sensor|regulator|u\d+|ic\d+)\b",
            r"\bcrosstalk|parallel\s+run|analog.{0,25}digital\s+(?:mix|coupl|overlap|crosstalk)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="pcb_dfm_clearance_via_in_pad",
        kind="pcb_defect",
        category="dfm_clearance",
        severity="major",
        title_zh="焊盘间/过孔安全间距紧张、未堵孔盘中孔（via-in-pad）或锐角走线等 DFM 隐患",
        title_en="Tight pad/trace clearances, untented via-in-pad solder wicking, or acute-angle DFM hazards",
        check_rule="Run full DRC for trace-to-pad clearance, untented via-in-pad on SMD pads, acid traps, and tombstone asymmetry.",
        fix_action="Dog-bone vias outside SMD pads (or specify plugged/capped via-in-pad), eliminate acute trace junctions, and widen tight clearances.",
        patterns=(
            r"\bvia[- ]in[- ]pad\b|\bsolder\s+wick|\bacid\s+trap|\bacute[- ]angle|\btombston",
            r"\b(?:clearance|spacing)\b.{0,30}\b(?:tight|narrow|violat|insufficient|minimum|drc|courtyard|overlap)\b",
            r"\bcourtyard\s+overlap|component\s+(?:collision|overlap|crowding)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="pcb_isolation_creepage",
        kind="pcb_defect",
        category="safety_isolation",
        severity="critical",
        title_zh="高压/隔离电路原副边爬电距离或电气间隙不足，缺少开槽或隔离带标识",
        title_en="Insufficient primary-to-secondary creepage/clearance or missing isolation barrier on high-voltage sections",
        check_rule="Verify primary/secondary creepage and clearance across optocouplers, isolated DC-DCs, relays, and mains/48V+ circuits.",
        fix_action="Enforce strict copper/silkscreen keepout across the isolation barrier, add milled slots where required, and avoid bridging pours.",
        patterns=(
            r"\b(?:creepage|clearance|isolation\s+barrier|galvanic|high[- ]voltage|mains|primary.{0,15}secondary)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="pcb_testpoints_debug_access",
        kind="pcb_defect",
        category="testability_dft",
        severity="minor",
        title_zh="关键电源轨与调试接口缺少测试点（Test Points）或探针接触空间",
        title_en="Missing test points or probing access on primary power rails and debug/bring-up signals",
        check_rule="Check for accessible GND loops and test pads on VIN/3V3/5V/SWD/UART/I2C/reset nets for bring-up.",
        fix_action="Add dedicated labeled test pads for main power rails, GND clip posts, and key debug signals.",
        patterns=(
            r"\btest\s*point|\btest\s*pad|\bfiducial|\bprobing\s+access|\bbring[- ]?up\s+access\b",
        ),
    ),

    # ==================== SCHEMATIC DEFECTS ====================
    CanonicalPitfallSpec(
        pitfall_id="sch_net_port_explosion",
        kind="sch_defect",
        category="sch_signal_flow",
        severity="critical",
        title_zh="原理图呈“纯网络标签孤岛/端口爆炸”画法，元件间缺乏直接连线与可读信号流",
        title_en="Net-port explosion / unwired label-stub islands break visual schematic signal flow",
        check_rule="Verify related components inside a functional block (IC + decoupling + feedback + series passives) are directly wired instead of floating on isolated net labels.",
        fix_action="Wire intra-block components directly with clean left-to-right signal flow; reserve net labels/ports for inter-block buses and cross-sheet connections.",
        patterns=(
            r"\bnet_port_explosion_unwired_islands\b",
            r"\b(?:net[- ]?port|net[- ]?label|label[- ]?stub)\s+(?:explosion|island|islands|only|heavy|overuse)\b",
            r"\bunwired\s+island|\bfloating\s+island|\bfragmented\s+island|\bno\s+direct\s+wir",
            r"\b(?:rely|relies|relying|connect(?:ed|s)?)\s+(?:solely\s+|exclusively\s+|entirely\s+)?on\s+(?:net\s+)?labels?\s+(?:rather\s+than|instead\s+of)\s+(?:drawn\s+|direct\s+)?wire",
            r"\bdisconnect(?:ed)?\s+sub[- ]?blocks?\s+using\s+only\s+net\s+labels?\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="sch_power_gnd_symbol_orientation",
        kind="sch_defect",
        category="power_symbols",
        severity="major",
        title_zh="电源符号朝下/横向或 GND 符号朝上/横向摆放，违背原理图阅读规范",
        title_en="Sideways or inverted power supply and GND symbols violate schematic drawing conventions",
        check_rule="Audit every positive rail symbol (points UP) and GND/negative rail symbol (points DOWN) on all sheets.",
        fix_action="Rotate all positive supply flags to point upward and all GND/VSS symbols to point downward with clean vertical stubs.",
        patterns=(
            r"\b(?:sideways|inverted|upside[- ]?down|upward[- ]?pointing|downward[- ]?pointing|horizontal|rotated)\s+(?:[\+\-]?\d+(?:\.\d+)?v\s+|3v3\s+|5v\s+)?(?:power|gnd|ground|supply|vcc|vdd)\b",
            r"\b(?:power|gnd|ground)\s+(?:and\s+(?:gnd|power)\s+)?symbol(?:s)?\b.{0,40}\b(?:sideways|inverted|upside[- ]?down|upward|horizontal|point(?:ing)?\s+(?:up|down|left|right))",
            r"\bsideways_power_and_gnd_symbols\b|\binverted_and_sideways_power_gnd_symbols\b|\bsideways_gnd_symbols\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="sch_blank_title_block",
        kind="sch_defect",
        category="documentation",
        severity="minor",
        title_zh="原理图标题栏（Title / Revision / Date / Sheet）元数据未填写或缺失",
        title_en="Schematic title block metadata (Title, Revision, Date, Sheet) is blank or incomplete",
        check_rule="Verify every schematic sheet populates project title, revision, date, author/org, and sheet index.",
        fix_action="Fill in sheet title block fields consistently across the entire schematic hierarchy for version traceability.",
        patterns=(
            r"\btitle\s+block\b|\bblank_title_block\b|\bmissing_title_block\b",
            r"\b(?:sheet|drawing)\s+metadata\b.{0,30}\b(?:blank|empty|unpopulated|missing)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="sch_text_label_overlap",
        kind="sch_defect",
        category="readability",
        severity="major",
        title_zh="原理图存在文本/位号/参数/网络标签与连线或器件框重叠，影响可读性",
        title_en="Overlapping text, reference designators, values, or net labels collide with wires or symbols",
        check_rule="Visually inspect schematic exports for colliding designators, values, pin names, and net labels.",
        fix_action="Reposition component text and net labels with consistent grid spacing so zero annotations overlap wires or bodies.",
        patterns=(
            r"\b(?:text|label|designator|value|annotation|pin\s+name|refdes)s?\b.{0,35}\b(?:overlap|collid|clip|obscur|clutter|crowded)\b",
            r"\boverlapping\s+(?:text|label|net\s+label|designator|value|wire|symbol)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="sch_wires_crossing_bodies",
        kind="sch_defect",
        category="readability",
        severity="major",
        title_zh="原理图导线直接穿过元件本体、不必要交叉过多或存在四向十字节点风险",
        title_en="Wires routed across component bodies, excessive wire crossings, or ambiguous 4-way junctions",
        check_rule="Scan schematic wires for crossings through symbol outlines, diagonal wires, and ambiguous 4-way T-junctions.",
        fix_action="Reroute orthogonal wires cleanly around symbol outlines, minimize crossings, and split 4-way intersections into staggered 3-way T-junctions.",
        patterns=(
            r"\bwire(?:s)?\s+(?:cross|pass|run|cut)(?:es|ing)?\s+(?:through|across|over)\s+(?:component|symbol|ic|body|text|pin)",
            r"\b4[- ]?way\s+junction|\bfour[- ]?way\s+junction|\bdiagonal\s+wire|\bexcessive\s+wire\s+cross",
            r"\bwires?_crossing_body\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="sch_reversed_signal_flow",
        kind="sch_defect",
        category="sch_signal_flow",
        severity="minor",
        title_zh="原理图信号流向混乱（未遵循左进右出、上电源下地），功能分区界限模糊",
        title_en="Unclear or reversed schematic signal flow (violating left-to-right, top-power/bottom-GND layout)",
        check_rule="Check that inputs enter on the left, outputs exit on the right, power sits above, and functional blocks have clear whitespace/borders.",
        fix_action="Reorganize schematic blocks into a clear left-to-right flow with dashed grouping boxes and brief block titles.",
        patterns=(
            r"\b(?:left[- ]to[- ]right|signal\s+flow|right[- ]to[- ]left)\b.{0,35}\b(?:violat|revers|unclear|poor|inconsistent|clutter|confus|broken)\b",
            r"\bno\s+(?:functional\s+)?(?:grouping|boxes|boundaries|visual\s+separation)\b",
            r"\bcrowded\s+(?:single[- ]?sheet|schematic|layout)\b|\bovercrowded\s+sheet\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="sch_missing_values_ratings_mpn",
        kind="sch_defect",
        category="bom_completeness",
        severity="major",
        title_zh="原理图缺失关键器件阻容值、耐压/功率/介质规格或完整芯片型号（MPN）",
        title_en="Missing or generic component values, capacitor voltage/dielectric ratings, resistor wattage, or exact MPNs",
        check_rule="Audit schematic BOM annotations for exact part numbers, capacitor voltage/dielectric (X7R/C0G), resistor tolerance/wattage, and DNP flags.",
        fix_action="Annotate exact MPNs on active ICs and include voltage/dielectric/wattage/tolerance ratings on critical passives and shunts.",
        patterns=(
            r"\b(?:missing|omitted?|unspecified|generic|placeholder|blank|lacks?)\s+(?:a\s+|specific\s+|component\s+|manufacturer\s+)?(?:value|values|part\s+number|mpn|rating|wattage|voltage\s+rating|dielectric|tolerance|frequency\s+value)\b",
            r"\b(?:voltage|power|wattage|current|dielectric|load\s+capacitance)\s+(?:rating|value|spec)?s?\b.{0,35}\b(?:missing|omitted?|not\s+specified|unspecified|absent|lack)\b",
            r"\blacks?\s+(?:voltage|wattage|power|dielectric|part\s+number|mpn|value|frequency)\b",
            r"\bgeneric\s+(?:symbol|value|label|part)\b|\bplaceholder\s+(?:ref|value|text)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="sch_missing_decoupling",
        kind="sch_defect",
        category="decoupling",
        severity="critical",
        title_zh="原理图芯片供电引脚缺失本地去耦电容或去耦电容集中堆放远离对应芯片",
        title_en="Schematic omits local decoupling capacitors on IC power pins or hides them in an unrelated corner",
        check_rule="Confirm every IC power rail pin has explicit local decoupling caps drawn adjacent to the IC symbol (or clearly paired with the power unit).",
        fix_action="Add 100nF (plus bulk 4.7-10uF as needed) decoupling caps next to each IC's power pins with explicit rail labels.",
        patterns=(
            r"\b(?:missing|no|lacks?|omitted?|absent|without)\s+(?:a\s+|dedicated\s+|local\s+|nearby\s+|100\s*nf\s+|ceramic\s+){0,3}(?:decoupling|bypass)\s+cap",
            r"\bdecoupling\s+cap(?:acitor)?s?\b.{0,35}\b(?:missing|absent|omitted|banked\s+separately|far\s+from|unpaired)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="sch_unterminated_unused_pins",
        kind="sch_defect",
        category="erc_integrity",
        severity="major",
        title_zh="未使用/NC/使能引脚浮空且未标注 No-Connect（X）标识或默认上下拉状态",
        title_en="Unused, NC, or control/enable pins left floating without No-Connect markers or defined tie-offs",
        check_rule="Verify all unused pins have explicit ERC No-Connect flags and all CMOS inputs/EN/RESET/ADDR pins are tied to defined logic levels.",
        fix_action="Place explicit NC markers on intentionally unused pins and tie unused digital inputs, address pins, or EN pins through pull-up/down resistors.",
        patterns=(
            r"\b(?:floating|unconnected|unterminated|dangling)\s+(?:pin|pins|input|inputs|net|wire|en|enable|reset)\b",
            r"\bno[- ]?connect\s+(?:flag|marker|symbol|x)\b|\bmissing\s+nc\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="sch_missing_pullups_straps",
        kind="sch_defect",
        category="digital_interface",
        severity="major",
        title_zh="原理图 I2C/复位/片选/启动模式（BOOT/Strap）或 USB-C CC 引脚缺少上下拉电阻",
        title_en="Missing pull-up/pull-down resistors on I2C, reset, CS, boot/strapping, or USB-C CC lines",
        check_rule="Audit open-drain buses (I2C/INT), MCU BOOT/NRST/EN pins, SPI CS lines, and USB-C CC1/CC2 for required pull resistors.",
        fix_action="Add properly sized pull-up/pull-down resistors (e.g., 2.2k-4.7k I2C, 5.1k USB-C CC, 10k reset/CS/straps) referenced to the right rail.",
        patterns=(
            r"\b(?:missing|no|lacks?|absent)\s+(?:external\s+)?(?:pull[- ]?up|pull[- ]?down|5\.1k|cc1|cc2|boot|reset)\b",
            r"\b(?:i2c|sda|scl|cc1|cc2|nrst|reset|boot0?|strapping)\b.{0,35}\b(?:pull[- ]?up|pull[- ]?down|floating|missing|5\.1k)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="sch_missing_protection_esd",
        kind="sch_defect",
        category="esd_protection",
        severity="major",
        title_zh="外部连接器/USB/电源入口在原理图层面缺少 ESD、反接、过流或瞬态保护",
        title_en="External ports, USB, or power inputs omit ESD/TVS, reverse-polarity, or overcurrent protection",
        check_rule="Check every user-accessible connector and power entry for ESD/TVS diodes, fuse/PTC, and reverse-polarity protection.",
        fix_action="Add TVS/ESD protection on external signal lines and fuse + reverse-polarity diode/PFET protection at power inputs.",
        patterns=(
            r"\b(?:missing|no|lacks?|absent|without)\s+(?:any\s+)?(?:esd|tvs|overcurrent|reverse[- ]?polarity|surge|fuse|ptc|input)\s+protection\b",
            r"\b(?:esd|tvs|reverse[- ]?polarity|fuse|protection)\b.{0,30}\b(?:missing|absent|omitted|lacks?)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="sch_net_naming_ambiguity",
        kind="sch_defect",
        category="erc_integrity",
        severity="major",
        title_zh="网络命名不一致、全局/本地标签混用、同网多标签或电源域标注模糊",
        title_en="Inconsistent net naming, ambiguous global vs local labels, or unclear power-domain rail names",
        check_rule="Check for typo-prone net names, multiple conflicting labels on one wire, and unambiguous voltage rail naming (e.g. +3V3_A vs +3V3_D).",
        fix_action="Standardize rail and signal naming across sheets, use explicit sheet ports for hierarchy, and avoid conflicting dual labels on one net.",
        patterns=(
            r"\b(?:ambiguous|inconsistent|conflicting|duplicate|unclear|unnamed|generic)\s+(?:net|rail|power|port|bus)\s+(?:name|naming|label|labels)\b",
            r"\b(?:global|local)\s+(?:net\s+)?label\b.{0,30}\b(?:confus|mix|conflict|ambig|inconsistent)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="sch_missing_design_notes",
        kind="sch_defect",
        category="documentation",
        severity="minor",
        title_zh="关键电路（稳压输出公式、阻抗要求、跳线/DNP 配置、电流预算）缺少工程注释",
        title_en="Missing engineering notes for voltage formulas, impedance rules, jumper/DNP options, or current budgets",
        check_rule="Check whether regulators, differential interfaces, jumpers, and DNP parts carry concise schematic notes for layout and assembly.",
        fix_action="Add brief schematic callouts for Vout formulas, target differential impedance, max rail currents, and DNP/variant tables.",
        patterns=(
            r"\b(?:missing|no|lacks?)\s+(?:design\s+|engineering\s+|layout\s+|assembly\s+|dnp\s+)?note(?:s)?\b",
            r"\b(?:undocumented|unannotated|no\s+annotation)\b.{0,30}\b(?:jumper|dnp|variant|impedance|formula|voltage|current|pinout)\b",
        ),
    ),

    # ==================== REVIEW PITFALLS (DESIGN & L2-SPECIFIC) ====================
    CanonicalPitfallSpec(
        pitfall_id="rev_usb_c_cc_esd_vbus",
        kind="review_pitfall",
        category="usb_c_pd_esd",
        severity="critical",
        title_zh="USB/USB-C 接口需核查 CC1/CC2 独立 5.1k 下拉、低容值 ESD/TVS 及 VBUS 防倒灌/过压保护",
        title_en="Verify USB/USB-C independent 5.1k CC1/CC2 pull-downs, low-capacitance ESD/TVS, and VBUS back-feed/OVP",
        check_rule="Confirm CC1 and CC2 each have dedicated 5.1k pull-downs (never shorted together), D+/D- use low-C TVS (<3pF), and VBUS avoids 5V back-feeding into 3.3V domains.",
        fix_action="Use separate 5.1k 1% resistors on CC1/CC2, place USBLC6/TPD2E-class ESD at the receptacle, and add ideal-diode/PFET or Schottky VBUS protection.",
        patterns=(
            r"\b(?:usb[- ]?c|type[- ]?c|cc1|cc2|5\.1\s*k|vbus|d\+/d-|dp/dm|usblc|tpd\d)\b",
            r"\busb\b.{0,45}\b(?:esd|tvs|back[- ]?feed|5\.1k|cc|inrush|ovp|shield|impedance|enumerat|pull[- ]?up)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_buck_boost_switching_loop",
        kind="review_pitfall",
        category="switching_power",
        severity="critical",
        title_zh="开关电源（Buck/Boost）需核查电感饱和电流、输入/输出电容纹波与耐压、热回路面积及 FB 抗干扰",
        title_en="Verify Buck/Boost inductor saturation current, input/output cap voltage/ESR, hot-loop area, and FB noise immunity",
        check_rule="Check inductor Isat >= 1.3x peak current, ceramic DC-bias derating on Cin/Cout, tight switching loop, bootstrap cap, and FB divider placement away from SW.",
        fix_action="Select shielded inductor with >=30% Isat margin, derate X5R/X7R caps at working voltage, keep Cin-SW-L-GND loop minimal, and place FB divider at the IC.",
        patterns=(
            r"\b(?:buck|boost|switching|inductor|isat|saturation\s+current|sw\s+node|bootstrap|fb\s+divider|feedback\s+divider|ripple|soft[- ]?start|comp\s+pin|dcm|ccm)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_ldo_stability_thermal",
        kind="review_pitfall",
        category="ldo_power",
        severity="major",
        title_zh="LDO 线性稳压器需核查输入/输出电容 ESR 稳定性、压差余量与最大功耗温升（Pd=(Vin-Vout)*I）",
        title_en="Verify LDO input/output capacitor ESR stability range, dropout headroom, and thermal dissipation",
        check_rule="Compute worst-case Pd = (Vin_max - Vout) * Iload against package RthetaJA, and verify output cap capacitance/ESR matches the LDO datasheet (e.g. AMS1117 tantalum/ESR caveat).",
        fix_action="Check datasheet stable-ESR window (avoid ultra-low-ESR MLCC on legacy LDOs without series resistor), enlarge thermal copper pad, or switch to a buck if Pd > 0.5W.",
        patterns=(
            r"\b(?:ldo|dropout|linear\s+regulator|ams1117|ap2112|me6211|tps7|mic5|ld1117|esr\s+stabilit)\b",
            r"\b(?:power\s+dissipation|thermal\s+shutdown|junction\s+temperature)\b.{0,35}\b(?:ldo|regulator|vin|vout|linear)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_decoupling_derating_placement",
        kind="review_pitfall",
        category="decoupling",
        severity="major",
        title_zh="去耦/储能电容需核查直流偏压容值衰减（DC Bias）、耐压降额及引脚就近摆放",
        title_en="Verify decoupling/bulk capacitor DC-bias derating, voltage rating margin, and tight pin proximity",
        check_rule="Confirm MLCC rated voltage is >=2x operating rail (accounting for X5R/X7R DC bias drop) and placed <5mm from IC power pins.",
        fix_action="Use >=10V/16V rated X7R/X5R MLCCs on 3.3V/5V rails in adequate package sizes (0402/0603/0805) directly adjacent to each supply pin.",
        patterns=(
            r"\b(?:dc[- ]?bias|voltage\s+derating|derating|dielectric|x5r|x7r|y5v)\b",
            r"\b(?:decoupling|bypass|bulk)\s+cap(?:acitor)?s?\b.{0,45}\b(?:missing|insufficient|value|voltage|rating|close|proximity|esr|local)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_mcu_boot_reset_crystal_vdda",
        kind="review_pitfall",
        category="mcu_min_system",
        severity="critical",
        title_zh="MCU/SoC 最小系统需核查 BOOT/Strapping 引脚上电状态、NRST 复位滤波、VDDA 独立滤波及晶振负载电容匹配",
        title_en="Verify MCU/SoC boot/strapping pin defaults, NRST RC filtering, VDDA filtering, and crystal load capacitance",
        check_rule="Verify ESP32/STM32/RP2040 strapping pins cannot be pulled wrong by peripherals during boot, VDDA has ferrite/cap filtering, and CL = (C1*C2)/(C1+C2) + Cstray matches crystal spec.",
        fix_action="Add deterministic pull resistors on BOOT/EN/strapping pins, isolate VDDA with ferrite + 100nF/1uF, and size crystal load caps per datasheet CL minus 3-5pF stray.",
        patterns=(
            r"\b(?:strapping|boot0|boot1|nrst|vdda|vref\+|swdio|swclk|jtag|crystal\s+load|load\s+cap|hse|lse|esp32|stm32|rp2040|atmega)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_voltage_domain_level_shift",
        kind="review_pitfall",
        category="voltage_domains",
        severity="critical",
        title_zh="跨电压域接口（3.3V/5V/1.8V）需核查 IO 耐压、反灌漏电与电平转换器方向/开漏兼容性",
        title_en="Verify cross-voltage-domain IO tolerance (3.3V/5V/1.8V), back-powering leakage, and level-shifter compatibility",
        check_rule="Confirm non-5V-tolerant MCU pins never see 5V pull-ups, auto-direction translators (TXS/TXB) match open-drain/drive requirements, and unpowered domains cannot be back-powered via ESD diodes.",
        fix_action="Reference pull-ups strictly to the lower-voltage domain or insert proper open-drain/direction-controlled level shifters with VCCA <= VCCB.",
        patterns=(
            r"\b(?:5v[- ]?tolerant|non[- ]?ft|abs[- ]?max|level[- ]?shift|txs010|txb010|back[- ]?power|voltage\s+domain|logic\s+level|3\.3v.{0,20}5v|1\.8v.{0,20}3\.3v|vio|vcca|vccb)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_i2c_spi_pullups_bus",
        kind="review_pitfall",
        category="digital_interface",
        severity="major",
        title_zh="I2C/SPI/UART 总线需核查上拉电阻阻值与总线电容、片选默认拉高、TX/RX 交叉及地址冲突",
        title_en="Verify I2C pull-up sizing vs bus capacitance, SPI CS idle pull-ups, UART TX/RX crossover, and address conflicts",
        check_rule="Ensure exactly one effective pull-up pair on I2C (no stacked parallel pull-ups making Rp too low), idle-high CS on SPI flash/peripherals, and verified TX->RX orientation.",
        fix_action="Size I2C pull-ups (2.2k-4.7k) for bus speed/capacitance, add 10k CS pull-ups on shared SPI buses, and verify UART crossover and I2C 7-bit address uniqueness.",
        patterns=(
            r"\b(?:i2c|sda|scl|spi|miso|mosi|sclk|cs\s+pull|uart|tx/rx|rx/tx|open[- ]?drain|open[- ]?collector|bus\s+capacitance|i2c\s+address|wired[- ]?or)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_esd_external_protection",
        kind="review_pitfall",
        category="esd_protection",
        severity="major",
        title_zh="外部连接器/按键/传感器接口需核查 ESD 静电防护、限流保护及热插拔瞬态抑制",
        title_en="Verify ESD/TVS protection, series current limiting, and hot-plug surge suppression on external ports",
        check_rule="Check all off-board headers, buttons, sensors, and communication cables for TVS diodes and series current-limiting/EMI resistors.",
        fix_action="Add bidirectional TVS diodes close to external connectors and small series resistors/ferrites to limit fault current into MCU pins.",
        patterns=(
            r"\b(?:esd|tvs|surge|hot[- ]?plug|transient|over[- ]?voltage|ovp|clamp\s+diode)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_reverse_polarity_inrush_fuse",
        kind="review_pitfall",
        category="power_protection",
        severity="major",
        title_zh="电源输入/电池接口需核查防反接保护、过流保险丝（PTC/Fuse）与上电浪涌电流控制",
        title_en="Verify power/battery input reverse-polarity protection, fusing/PTC, and inrush current limiting",
        check_rule="Audit barrel jacks, terminal blocks, and battery connectors for reverse-polarity protection, overcurrent fuse, and hot-plug ceramic cap inrush ringing.",
        fix_action="Add PFET/Schottky reverse-polarity protection, resettable PTC or fuse sized above max load, and damped input bulk/TVS network.",
        patterns=(
            r"\b(?:reverse[- ]?polarity|inrush|ptc|polyfuse|fuse|overcurrent|short[- ]?circuit|hot[- ]?swap|battery\s+reverse|power\s+input\s+protection)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_battery_charger_bms",
        kind="review_pitfall",
        category="battery_bms",
        severity="critical",
        title_zh="充放电/BMS 电路需核查充电电流编程电阻、NTC 温度检测、电池保护阈值及负载路径管理（Power Path）",
        title_en="Verify battery charger Iprog resistor, NTC thermistor monitoring, BMS thresholds, and power-path load sharing",
        check_rule="Check Icharge vs cell C-rate, NTC pin biasing (never floating), load sharing while charging (preventing false termination), and LiPo over-discharge cutoff.",
        fix_action="Size PROG resistor safely for cell capacity, wire NTC (or 10k divider if disabled), and isolate system load from charger termination via PFET power-path.",
        patterns=(
            r"\b(?:battery|lipo|li[- ]?ion|bms|charger|charge\s+current|ntc|thermistor|iprog|power[- ]?path|termination\s+current|tp4056|bq2\d|mcp738)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_motor_hbridge_driver",
        kind="review_pitfall",
        category="motor_driver",
        severity="critical",
        title_zh="电机/H桥/MOSFET 驱动需核查自举电容与栅极电阻、续流/吸收保护、采样电阻开尔文连接及大电流散热",
        title_en="Verify motor/H-bridge bootstrap & gate resistors, flyback/snubber protection, Kelvin shunt sensing, and thermal dissipation",
        check_rule="Check gate drive resistor sizing, bootstrap cap/diode rating, inductive flyback clamping, Kelvin differential routing on current-sense shunts, and bulk VM capacitance.",
        fix_action="Place low-ESR bulk + MLCC close to VM/PGND, use Kelvin traces for current-sense shunts, size gate resistors to damp ringing, and verify MOSFET SOA/thermal vias.",
        patterns=(
            r"\b(?:motor|h[- ]?bridge|mosfet|gate\s+resistor|gate\s+drive|bootstrap|flyback|snubber|kelvin|current[- ]?sense|shunt|drv8|tmc2|l298|half[- ]?bridge|dead[- ]?time|desat|solenoid|relay\s+coil)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_analog_adc_opamp_noise",
        kind="review_pitfall",
        category="analog_precision",
        severity="major",
        title_zh="精密运放/ADC/音频前端需核查参考电压去耦、输入偏置与共模范围、抗混叠滤波及模拟地回流隔离",
        title_en="Verify precision op-amp/ADC/audio VREF decoupling, input common-mode range, anti-aliasing filtering, and analog ground return",
        check_rule="Check op-amp rail-to-rail input/output swing vs supply, ADC source impedance/RC anti-aliasing, VREF buffering/decoupling, and separation from digital/switching noise.",
        fix_action="Decouple VREF tightly, confirm op-amp common-mode headroom and capacitive-load stability, add RC anti-aliasing near ADC inputs, and keep analog returns quiet.",
        patterns=(
            r"\b(?:op[- ]?amp|adc|dac|vref|reference\s+voltage|common[- ]?mode|anti[- ]?aliasing|analog\s+ground|agnd|audio|codec|microphone|pga|instrumentation|filter\s+cutoff|gain\s+bandwidth|stability\s+margin|capacitive\s+load)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_can_rs485_ethernet_fieldbus",
        kind="review_pitfall",
        category="fieldbus_comms",
        severity="major",
        title_zh="CAN / RS-485 / 以太网通信接口需核查 120Ω 终端电阻、偏置/隔离、共模滤波及差分阻抗连续性",
        title_en="Verify CAN/RS-485 120-ohm termination, fail-safe biasing, Ethernet magnetics/isolation, and differential impedance",
        check_rule="Check switchable 120-ohm termination (split termination where applicable), bus ESD/common-mode choke, Ethernet Bob-Smith/chassis isolation, and TX/RX pair matching.",
        fix_action="Provide jumper-selectable 120-ohm termination and CAN/RS-485 TVS protection; preserve magnetics isolation barrier and 100-ohm/120-ohm differential impedance.",
        patterns=(
            r"\b(?:canh|canl|can\s+bus|rs[- ]?485|rs[- ]?232|120\s*(?:ohm|ω|r)|termination\s+resistor|ethernet|magnetics|rj45|bob[- ]?smith|phy|rmii|rgmii|poe|transceiver|fail[- ]?safe\s+bias)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_rf_antenna_matching",
        kind="review_pitfall",
        category="rf_antenna",
        severity="major",
        title_zh="RF/GNSS/无线模块需核查 50Ω 阻抗匹配网络（Pi 网络）、天线净空区、电源去耦与屏蔽回流",
        title_en="Verify RF/GNSS 50-ohm impedance matching network, antenna keepout clearance, and clean RF supply filtering",
        check_rule="Check coplanar waveguide 50-ohm geometry, Pi-matching placeholder pads near the antenna feed, full multi-layer keepout under PCB/chip antennas, and via fence.",
        fix_action="Include a 3-element Pi matching network at the feedpoint, calculate 50-ohm CPWG width for target stackup, stitch GND fence vias, and clear all copper in antenna keepout.",
        patterns=(
            r"\b(?:50\s*(?:ohm|ω)|antenna|pi[- ]?network|matching\s+network|rf\s+(?:trace|feed|path|front|switch|lna|pa)|gnss|gps|lora|ble|wifi|coplanar|cpwg|u\.?fl|sma\s+connector)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_thermal_current_rating",
        kind="review_pitfall",
        category="thermal_power",
        severity="major",
        title_zh="功率电阻/二极管/稳压器/接插件需核查额定电流、额定功耗及 PCB 散热铜箔过孔设计",
        title_en="Verify current/power ratings of passives, diodes, regulators, and connectors along with thermal via copper area",
        check_rule="Audit worst-case I^2*R dissipation on shunts/series resistors, diode forward current/Vf heating, connector pin current limits, and IC thermal pads.",
        fix_action="Derate passive power and connector current by >=50%, upgrade package wattage where needed, and add thermal vias/copper pours under heat sources.",
        patterns=(
            r"\b(?:thermal|wattage|power\s+rating|current\s+rating|overheat|dissipation|exposed\s+pad|epad|heatsink|temperature\s+rise|i2r)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_led_current_limiting",
        kind="review_pitfall",
        category="led_driver",
        severity="minor",
        title_zh="LED 指示灯/驱动通道需核查限流电阻阻值与功耗、GPIO 灌/拉电流上限及正向压降 Vf 匹配",
        title_en="Verify LED current-limiting resistor sizing, GPIO sink/source current limits, and forward-voltage headroom",
        check_rule="Check (Vrail - Vf) / R <= min(LED If_max, MCU GPIO pin/port max current) and resistor wattage rating.",
        fix_action="Add dedicated current-limiting resistors per parallel LED (never share one resistor across unequal Vf LEDs) and stay well within MCU per-pin and total-port current limits.",
        patterns=(
            r"\b(?:led|current[- ]?limiting\s+resistor|forward\s+voltage|gpio\s+(?:sink|source)\s+current|ws2812|neopixel)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_pcb_return_ground_noise",
        kind="review_pitfall",
        category="ground_emi",
        severity="major",
        title_zh="敏感子电路需核查下方完整地平面、避免底部信号线穿越引发回流割裂与串扰",
        title_en="Verify unbroken ground return plane beneath sensitive subcircuits without crossing bottom-layer noise traces",
        check_rule="Inspect PCB layers directly beneath oscillators, analog sensors, high-speed transceivers, and switching circuits for broken GND return paths.",
        fix_action="Keep a continuous reference GND plane under sensitive subcircuits and route unrelated digital signals outside their footprint area.",
        patterns=(
            r"\b(?:ground\s+plane|return\s+path|bottom[- ]?layer\s+(?:trace|signal)|ground\s+loop|emi|ground\s+bounce|stitching\s+via|split\s+ground|underneath|beneath)\b",
        ),
    ),
    CanonicalPitfallSpec(
        pitfall_id="rev_datasheet_pinout_footprint_trap",
        kind="review_pitfall",
        category="datasheet_errata",
        severity="critical",
        title_zh="核查芯片数据手册引脚定义、封装映射、NC/EPAD 接地要求及特殊引脚使能极性",
        title_en="Verify IC datasheet pinout-to-footprint mapping, NC/EPAD tie requirements, and enable/polarity traps",
        check_rule="Cross-check schematic symbol pin numbers, footprint pin-1 orientation, exposed pad net (GND vs floating vs VIN!), active-low vs active-high EN/RST, and datasheet NC/RSVD tie rules.",
        fix_action="Audit symbol/footprint against the official manufacturer datasheet package drawing and pin-description table before tape-out.",
        patterns=(
            r"\b(?:datasheet|pinout|pin[- ]?1|footprint|nc\s+pin|internally\s+nc|active[- ]?(?:low|high)|enable\s+pin|en\s+pin|address\s+pin|polarity|diode\s+orientation|package\s+variant|pin\s+mapping|tied\s+to\s+(?:vcc|gnd|vdd))\b",
        ),
    ),
)

# Regexes for stripping board-specific refdes, exact mm measurements, and pin numbers from examples
_REFDES_RE = re.compile(
    r"\b(?:IC|TP|FB|SW|JP|CN|CON|LED|RN|VR|TVS|MH|U|R|C|L|D|Q|J|P|X|Y|K|F|H|T)\d+(?:\s*[-/,&]\s*(?:(?:IC|TP|FB|SW|JP|CN|CON|LED|RN|VR|TVS|MH|U|R|C|L|D|Q|J|P|X|Y|K|F|H|T)?\d+))*\b"
)
_MM_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?(?:\s*[-–~to]+\s*\d+(?:\.\d+)?)?\s*(?:mm|mil|um|µm)\b", re.IGNORECASE)
_PIN_NUM_RE = re.compile(r"\bpins?\s+\d+(?:\s*[-/,&]\s*\d+)*\b", re.IGNORECASE)
_STOPWORDS: Set[str] = {
    "the", "and", "for", "with", "are", "from", "not", "that", "this", "without", "all",
    "has", "have", "can", "may", "into", "over", "near", "its", "only", "non", "but", "use",
    "using", "between", "each", "both", "when", "while", "which", "such", "also", "very",
    "too", "any", "other", "there", "their", "more", "than", "most", "some", "one", "two",
    "three", "per", "verify", "check", "confirm", "ensure", "should", "must", "could",
    "would", "during", "before", "after", "under", "across", "around", "directly", "board",
    "sheet", "schematic", "pcb", "layer", "component", "components", "circuit", "design",
    "ref", "pin", "pins", "mm",
}


def generalize_text(raw: str) -> str:
    """Remove board-specific reference designators and exact mm numbers to test generalizability."""
    s = str(raw or "").strip()
    s = _REFDES_RE.sub("<REF>", s)
    s = _MM_NUM_RE.sub("<DIST>", s)
    s = _PIN_NUM_RE.sub("pin <N>", s)
    s = re.sub(r"\(\s*<REF>(?:\s*[,/&]\s*<REF>)*\s*\)", "", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def _clean_observation(raw: str) -> str:
    """Produce a concise, de-personalized observation string without raw refdes or exact mm clutter."""
    s = str(raw or "").strip()
    # Replace refdes lists with generic words cleanly
    s = re.sub(r"\(\s*(?:(?:IC|TP|FB|SW|JP|CN|LED|RN|U|R|C|L|D|Q|J|P|X|Y|F|H)\d+[\s,/\-&]*)+[^)]*\)", "", s)
    s = _MM_NUM_RE.sub("excessive distance", s)
    s = re.sub(r"\b(?:IC|TP|FB|SW|JP|CN|RN|U|R|C|L|D|Q|J|P|X|Y|F|H)\d+(?:\s*[-/,&]\s*(?:(?:IC|TP|FB|SW|JP|CN|RN|U|R|C|L|D|Q|J|P|X|Y|F|H)?\d+))*\b", "component", s)
    s = re.sub(r"\s+([,.;:])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ;,-")
    return s[:180]


def _tokenize_sig(s: str) -> Set[str]:
    gen = generalize_text(s).lower()
    toks = set(re.findall(r"[a-z][a-z0-9_]{2,}", gen))
    return {t for t in toks if t not in _STOPWORDS and not t.startswith("ref")}


_COMPILED_BY_KIND: Dict[str, List[Tuple[CanonicalPitfallSpec, List[re.Pattern], List[re.Pattern]]]] = defaultdict(list)
for _sp in CANONICAL_SPECS:
    _COMPILED_BY_KIND[_sp.kind].append((
        _sp,
        [re.compile(p, re.IGNORECASE) for p in _sp.patterns],
        [re.compile(p, re.IGNORECASE) for p in _sp.exclude_patterns],
    ))


def match_canonical_spec(kind: str, text: str) -> Optional[CanonicalPitfallSpec]:
    for spec, pos_res, neg_res in _COMPILED_BY_KIND.get(kind, ()):
        if neg_res and any(nr.search(text) for nr in neg_res):
            continue
        if any(pr.search(text) for pr in pos_res):
            return spec
    return None


def _cluster_residuals(
    residuals: List[Dict[str, Any]],
    min_support: int = 3,
    sim_threshold: float = 0.52,
) -> List[Dict[str, Any]]:
    """Lightweight deterministic Jaccard/cosine token clustering on de-designatorized residual texts."""
    if not residuals:
        return []
    # Pre-group by exact generalized signature first
    by_sig: Dict[Tuple[str, str, Tuple[str, ...]], Dict[str, Any]] = {}
    for row in residuals:
        kind = row["kind"]
        l2 = row.get("l2", "")
        toks = sorted(_tokenize_sig(row["text"]))
        if len(toks) < 3:
            continue
        sig = (kind, l2 if kind == "review_pitfall" else "", tuple(toks[:12]))
        slot = by_sig.setdefault(sig, {
            "kind": kind,
            "l2": l2 if kind == "review_pitfall" else "",
            "tokens": set(toks),
            "projects": set(),
            "l2_counts": Counter(),
            "texts": [],
        })
        slot["projects"].add(row["pid"])
        if l2:
            slot["l2_counts"][l2] += 1
        if len(slot["texts"]) < 6:
            slot["texts"].append(row["text"])

    # Merge similar clusters within same (kind, l2) using greedy leader clustering (largest support first)
    seeds = sorted(by_sig.values(), key=lambda x: (-len(x["projects"]), -len(x["tokens"])))
    clusters: List[Dict[str, Any]] = []
    # Inverted index for fast candidate lookup
    inv: Dict[Tuple[str, str, str], List[int]] = defaultdict(list)

    for item in seeds:
        kind = item["kind"]
        l2_key = item["l2"]
        toks = item["tokens"]
        cand_hits: Counter[int] = Counter()
        for t in toks:
            for cid in inv.get((kind, l2_key, t), ()):
                cand_hits[cid] += 1
        best_cid = -1
        best_sim = 0.0
        for cid, inter in cand_hits.items():
            ctoks = clusters[cid]["tokens"]
            denom = math.sqrt(len(toks) * len(ctoks))
            sim = inter / denom if denom > 0 else 0.0
            if sim >= sim_threshold and sim > best_sim:
                best_sim = sim
                best_cid = cid
        if best_cid >= 0:
            c = clusters[best_cid]
            c["projects"].update(item["projects"])
            c["l2_counts"].update(item["l2_counts"])
            if len(c["texts"]) < 8:
                c["texts"].extend(item["texts"][: 8 - len(c["texts"])])
        else:
            cid = len(clusters)
            clusters.append({
                "kind": kind,
                "l2": l2_key,
                "tokens": set(toks),
                "projects": set(item["projects"]),
                "l2_counts": Counter(item["l2_counts"]),
                "texts": list(item["texts"]),
            })
            for t in toks:
                inv[(kind, l2_key, t)].append(cid)

    out: List[Dict[str, Any]] = []
    for c in clusters:
        sup = len(c["projects"])
        if sup < min_support:
            continue
        rep_clean = _clean_observation(min(c["texts"], key=lambda s: abs(len(s) - 90)))
        if len(rep_clean) < 18 or rep_clean.count("component") >= 4:
            continue
        top_l2s = [k for k, _ in c["l2_counts"].most_common(4) if k]
        primary_l2 = c["l2"] or (top_l2s[0] if top_l2s else "")
        h = hashlib.sha1(f"auto|{c['kind']}|{primary_l2}|{' '.join(sorted(c['tokens'])[:8])}".encode()).hexdigest()[:10]
        out.append({
            "id": f"pit_auto_{c['kind'][:3]}_{h}",
            "kind": c["kind"],
            "category": "clustered_recurring",
            "severity": "major" if sup >= 8 else "minor",
            "l2": primary_l2,
            "l2_categories": top_l2s,
            "project_support": sup,
            "title_en": rep_clean,
            "title_zh": "",
            "check_rule": rep_clean,
            "fix_action": "",
            "text": rep_clean,
            "sample_observations": list(dict.fromkeys(_clean_observation(t) for t in c["texts"][:3] if _clean_observation(t)))[:2],
        })
    return out


def distill_recurring_pitfalls(
    raw_events: Sequence[Dict[str, Any]],
    min_l2_card_support: int = 5,
    min_residual_support: int = 3,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Distill raw per-board defect/pitfall events into clean, clustered recurring pitfall cards.

    Each input event dict: `{"pid": str, "kind": "pcb_defect"|"sch_defect"|"review_pitfall", "l2": str, "text": str}`.
    Returns `(cards, stats)` sorted cleanly by `(-project_support, severity_rank, kind, id)`.
    """
    spec_hits: Dict[str, Dict[str, Any]] = {}
    spec_l2_hits: Dict[Tuple[str, str], Dict[str, Any]] = {}
    residuals: List[Dict[str, Any]] = []

    spec_by_id = {s.pitfall_id: s for s in CANONICAL_SPECS}
    matched_events = 0

    for ev in raw_events:
        pid = str(ev.get("pid") or "").strip()
        kind = str(ev.get("kind") or "").strip()
        l2 = str(ev.get("l2") or "").strip()
        text = str(ev.get("text") or "").strip()
        if not pid or not kind or len(text) < 10:
            continue

        spec = match_canonical_spec(kind, text)
        if spec is not None:
            matched_events += 1
            slot = spec_hits.setdefault(spec.pitfall_id, {
                "projects": set(),
                "l2_counts": Counter(),
                "samples": [],
            })
            slot["projects"].add(pid)
            if l2:
                slot["l2_counts"][l2] += 1
            if len(slot["samples"]) < 24:
                slot["samples"].append(text)

            # Also track L2-specific sub-clusters for review_pitfall so L2 retrieval gets laser-focused hits
            if kind == "review_pitfall" and l2:
                lslot = spec_l2_hits.setdefault((spec.pitfall_id, l2), {
                    "projects": set(),
                    "samples": [],
                })
                lslot["projects"].add(pid)
                if len(lslot["samples"]) < 12:
                    lslot["samples"].append(text)
        else:
            residuals.append({"pid": pid, "kind": kind, "l2": l2, "text": text})

    cards: List[Dict[str, Any]] = []

    # 1. Global canonical EDA pitfall cards (highest density & signal!)
    for pid_key, slot in spec_hits.items():
        sup = len(slot["projects"])
        if sup < 2:
            continue
        spec = spec_by_id[pid_key]
        top_l2s = [k for k, _ in slot["l2_counts"].most_common(5) if k]
        # Pick 2 clean, short, non-redundant generalized sample observations
        cleaned_samples: List[str] = []
        seen_s: Set[str] = set()
        for raw_s in sorted(slot["samples"], key=lambda s: abs(len(s) - 95)):
            cs = _clean_observation(raw_s)
            key_s = re.sub(r"[^a-z0-9]+", "", cs.lower())[:36]
            if len(cs) >= 20 and key_s not in seen_s and cs.count("component") <= 2:
                seen_s.add(key_s)
                cleaned_samples.append(cs)
                if len(cleaned_samples) >= 2:
                    break
        cards.append({
            "id": spec.pitfall_id,
            "kind": spec.kind,
            "category": spec.category,
            "severity": spec.severity,
            "l2": top_l2s[0] if (spec.kind == "review_pitfall" and top_l2s) else "",
            "l2_categories": top_l2s,
            "project_support": sup,
            "title_zh": spec.title_zh,
            "title_en": spec.title_en,
            "check_rule": spec.check_rule,
            "fix_action": spec.fix_action,
            "text": f"{spec.title_en}. {spec.fix_action}",
            "sample_observations": cleaned_samples,
        })

    # 2. High-support L2-scoped review_pitfall cards (gives every L2 domain direct targeted hits!)
    for (pid_key, l2), lslot in spec_l2_hits.items():
        sup = len(lslot["projects"])
        if sup < min_l2_card_support:
            continue
        spec = spec_by_id[pid_key]
        cleaned_samples = []
        seen_s = set()
        for raw_s in sorted(lslot["samples"], key=lambda s: abs(len(s) - 95)):
            cs = _clean_observation(raw_s)
            key_s = re.sub(r"[^a-z0-9]+", "", cs.lower())[:36]
            if len(cs) >= 20 and key_s not in seen_s and cs.count("component") <= 2:
                seen_s.add(key_s)
                cleaned_samples.append(cs)
                if len(cleaned_samples) >= 2:
                    break
        l2_pretty = l2.replace("_", " ")
        cards.append({
            "id": f"{spec.pitfall_id}__{l2}",
            "kind": "review_pitfall",
            "category": spec.category,
            "severity": spec.severity,
            "l2": l2,
            "l2_categories": [l2],
            "project_support": sup,
            "title_zh": f"[{l2}] {spec.title_zh}",
            "title_en": f"[{l2_pretty}] {spec.title_en}",
            "check_rule": spec.check_rule,
            "fix_action": spec.fix_action,
            "text": f"[{l2_pretty}] {spec.title_en}. {spec.fix_action}",
            "sample_observations": cleaned_samples,
        })

    # 3. Residual auto-clustered recurring patterns (strictly support >= min_residual_support!)
    residual_cards = _cluster_residuals(residuals, min_support=min_residual_support)
    cards.extend(residual_cards)

    sev_rank = {"critical": 0, "major": 1, "minor": 2}
    cards.sort(key=lambda c: (-int(c["project_support"]), sev_rank.get(c["severity"], 9), c["kind"], c["id"]))

    stats = {
        "raw_events_total": len(raw_events),
        "canonical_matched_events": matched_events,
        "canonical_match_rate": round(matched_events / max(1, len(raw_events)), 4),
        "residual_events": len(residuals),
        "distilled_cards_total": len(cards),
        "by_kind": dict(Counter(c["kind"] for c in cards)),
        "by_severity": dict(Counter(c["severity"] for c in cards)),
        "min_project_support": min((c["project_support"] for c in cards), default=0),
        "max_project_support": max((c["project_support"] for c in cards), default=0),
    }
    return cards, stats


def select_balanced_lite_pitfalls(
    cards: Sequence[Dict[str, Any]],
    max_total: int = 240,
    min_support: int = 3,
    include_auto_residuals: bool = False,
) -> List[Dict[str, Any]]:
    """Select balanced, ultra-high-density Lite pitfall cards across pcb_defect / sch_defect / review_pitfall.

    By default (`include_auto_residuals=False`), Lite emits ONLY verified bilingual canonical global +
    L2-scoped engineering lesson cards (zero noisy auto-clustered residual strings!).
    """
    eligible = [
        c for c in cards
        if int(c.get("project_support", 0)) >= min_support
        and (include_auto_residuals or not str(c.get("id", "")).startswith("pit_auto_"))
    ]
    # Keep ALL global canonical cards (non-L2-suffixed & non-auto) first, then balance L2 & auto cards across kinds
    global_canon = [c for c in eligible if "__" not in c["id"] and not c["id"].startswith("pit_auto_")]
    extra_by_kind: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in eligible:
        if c not in global_canon:
            extra_by_kind[c["kind"]].append(c)

    picked: List[Dict[str, Any]] = list(global_canon)
    seen_ids = {c["id"] for c in picked}

    # Round-robin across kinds so pcb_defect / sch_defect / review_pitfall are all strongly represented
    kinds = ("sch_defect", "pcb_defect", "review_pitfall")
    idx = 0
    while len(picked) < max_total:
        added = False
        for k in kinds:
            lst = extra_by_kind.get(k, [])
            if idx < len(lst):
                cand = lst[idx]
                if cand["id"] not in seen_ids:
                    picked.append(cand)
                    seen_ids.add(cand["id"])
                    added = True
                    if len(picked) >= max_total:
                        break
        if not added:
            break
        idx += 1

    sev_rank = {"critical": 0, "major": 1, "minor": 2}
    picked.sort(key=lambda c: (-int(c["project_support"]), sev_rank.get(c.get("severity", "minor"), 9), c["kind"], c["id"]))
    return picked
