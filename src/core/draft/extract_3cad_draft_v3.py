# -*- coding: utf-8 -*-
r"""3-CAD Draft v3.2 (`sch_layout_gps_v3`) Schematic Dataset Extractor + Parity Audit.

Adapts:
  1. AD26 Native V2 (`ad26_sch_geometry.json` + `ad26_compiled_ir.json`, Y-up mm)
  2. JLC Native Pro (`.epro2` Y-down / `.eprj3` Y-up / `.epro` Y-up, 10 mil = 0.254 mm)

directly into `pcb-sch-lab`'s canonical `SchSheetData` representation (KiCad Y-down mm
sheet space + Y-up mm library space) and calls `build_layout_graph_from_sheet()` verbatim
so every single feature, adjacency channel, DAG flow target, pin-axis/polarity/mirror target,
net-policy target, and slot prior follows 100% identical KiCad conventions.

Outputs strictly under `E:\rwkk\tools\pcb-foundation\expansion\ad_scale\next4_colab\draft_v32\`:
  - `ad_draft_v3_train.pkl`, `ad_draft_v3_val.pkl`
  - `jlc_draft_v3_train.pkl`, `jlc_draft_v3_val.pkl`
  - `draft_3cad_parity_report.json` (feature-parity audit + frozen parent zero-shot CPU eval)

Safety:
  - Strictly CPU-only (`CUDA_VISIBLE_DEVICES=-1`).
  - Never modifies `packages/`, `release/`, `tools/pcb-sch-lab/artifacts/v3/data/`, or frozen weights.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import collections
import hashlib
import json
import math
import pickle
import random
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

# Reuse EXACT canonical frozen V3 code extracted from v3_colab_bundle.tar.gz!
OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

SCH_LAB_ROOT = Path(r"E:\rwkk\tools\pcb-sch-lab")

from v3_src.sch_schema import (  # noqa: E402
    NET_POLICY_CLASSES,
    PIN_AXIS_CLASSES,
    SCH_GRID_MM,
    classify_net,
    classify_sch_component,
    clean_net_name,
    is_polarized_component,
    parse_sch_value_features,
)
from v3_src.sch_parser import (  # noqa: E402
    SchCompInst,
    SchLabelInst,
    SchNetInfo,
    SchPinInst,
    SchPowerInst,
    SchSheetData,
)
from v3_src.sch_dataset import build_layout_graph_from_sheet  # noqa: E402

KICAD_V3_DATA = SCH_LAB_ROOT / "artifacts" / "v3" / "data"
PARENT_CKPT = SCH_LAB_ROOT / "artifacts" / "v3" / "sch_layout_v3_best.pt"

AD_SCALE_DIR = Path(r"E:\rwkk\tools\pcb-foundation\expansion\ad_scale")
AD_EXPORTS_DIR = Path(r"E:\rwkk\tools\pcb-rag-judge-lab\altium_flagships\exports")
ALTIUM_ROOT = Path(r"E:\rwkk\tools\pcb-rag-judge-lab\altium_flagships")
RAG_OUTPUTS_DIR = AD_SCALE_DIR / "rag" / "outputs"

JLC_SCAN_DIR = Path(r"E:\rwkk\tools\pcb-foundation\expansion\jlc_scale\epro_scan")
JLC_MANIFEST = JLC_SCAN_DIR / "jlc_v1_quality_manifest.json"
JLC_CLONE_RESULTS = JLC_SCAN_DIR / "clone_v2_results.jsonl"

SEED = 261221
SCH_UNIT_MM = 0.254  # EasyEDA Pro: 10 mil = 0.254 mm

PERMISSIVE_LICENSES = {
    "mit", "mit-0", "apache-2.0", "bsd-2-clause", "bsd-3-clause",
    "cc0-1.0", "cern-ohl-p-2.0", "unlicense", "isc",
    "solderpad-hardware-2.1", "shl-2.1", "shl-0.51", "cc-by-4.0",
    "cc-by-sa-4.0", "cern-ohl-s-2.0", "cern-ohl-1.2", "mpl-2.0",
}

AD_ELEC_MAP = {
    "0": "input",
    "1": "bidirectional",
    "2": "output",
    "3": "open_collector",
    "4": "passive",
    "5": "tri_state",
    "6": "open_emitter",
    "7": "power_in",
}

JLC_ELEC_MAP = {
    "in": "input",
    "input": "input",
    "out": "output",
    "output": "output",
    "bi": "bidirectional",
    "bidirectional": "bidirectional",
    "io": "bidirectional",
    "power": "power_in",
    "pwr": "power_in",
    "power_in": "power_in",
    "power_out": "power_out",
    "passive": "passive",
    "undefined": "passive",
    "unspecified": "passive",
    "oc": "open_collector",
    "open_collector": "open_collector",
    "oe": "open_emitter",
    "open_emitter": "open_emitter",
    "hiz": "tri_state",
    "tri_state": "tri_state",
}

AD_AUTO_NET_RE = re.compile(r"^net[a-z]+[0-9]+_[a-z0-9]+$", re.I)
JLC_AUTO_NET_RE = re.compile(r"^(\$|\$?1n\d+|net[a-z]+\d+_\d+|n\$\d+|unconnected-)", re.I)
AGENT_FIXTURE_REPO_RE = re.compile(
    r"(agent|skill|doctor|preflight|sentinel|copilot|diff|lens|harness|guard|pilot|viewer|converter|format|mcp|workflow|compat|revcheck|boardcheck|netgate|pintruth|pinbridge|boardlink|boardpact|boardrev|boardwise|boardweaver|boardbringup|easyboard|wishboard|wisheda|wishforge|wish-eda|wish-hardware|easyeda-ai|easyeda-return|eprj-doctor|margin-sentinel|veriboard|eda-board-review|pcb-eco-agent|circuitguard|chip2lib|dwg-to-easyeda|jlc-ddr-tuner|jlc-pcb-fit|pcb-smt-viewer|assertboard|coppersafe|epro2kicad|eext-plm|pogoforge)",
    re.I,
)
POWER_PIN_NAME_RE = re.compile(
    r"^(vdd[a-z0-9_]*|vcc[a-z0-9_]*|avdd[a-z0-9_]*|dvdd[a-z0-9_]*|pvdd[a-z0-9_]*|vddio[a-z0-9_]*|"
    r"vbat[a-z0-9_]*|vbus[a-z0-9_]*|vin[a-z0-9_]*|vsys[a-z0-9_]*|vref[a-z0-9_]*|"
    r"gnd[a-z0-9_]*|agnd[a-z0-9_]*|dgnd[a-z0-9_]*|pgnd[a-z0-9_]*|vss[a-z0-9_]*|avss[a-z0-9_]*|dvss[a-z0-9_]*|ep|epad)$",
    re.I,
)
POWER_OUT_PIN_RE = re.compile(r"^(vout[a-z0-9_]*|vreg[a-z0-9_]*|sw[0-9]*|lx[0-9]*|ldo_out)$", re.I)
INPUT_PIN_NAME_RE = re.compile(r"^(in[0-9]*|din[0-9]*|en[0-9]*|enable|rst[a-z0-9_]*|nrst|reset|clk[a-z0-9_]*|sck|sclk|cs[a-z0-9_]*|nss|rx[a-z0-9_]*|rxd|mosi|sdi|boot[0-9]*|ce)$", re.I)
OUTPUT_PIN_NAME_RE = re.compile(r"^(out[0-9]*|dout[0-9]*|tx[a-z0-9_]*|txd|miso|sdo|int[a-z0-9_]*|irq|pg|pgood|fault|stat[0-9]*)$", re.I)


def _norm_repo(repo: Any) -> str:
    return str(repo or "").strip().lower().rstrip("/").removesuffix(".git")


def _f(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _q(x: float, y: float) -> Tuple[int, int]:
    """Quantize sheet mm coordinates to 0.05 mm integer grid units (exact sch_parser._q)."""
    return (int(round(x * 20.0)), int(round(y * 20.0)))


def _canonical_net_name(raw: str, fallback_ref: str = "", fallback_pin: str = "") -> str:
    nm = clean_net_name(str(raw or ""))
    if not nm or AD_AUTO_NET_RE.match(nm) or JLC_AUTO_NET_RE.match(nm):
        if fallback_ref:
            return f"Net-({fallback_ref}-Pad{fallback_pin or '1'})"
        return ""
    return nm


def _infer_elec_from_name(raw_elec: str, pin_name: str, is_multipin: bool) -> str:
    if raw_elec != "passive" or not is_multipin:
        return raw_elec
    pn = str(pin_name or "").strip().strip("\\/").replace("\\", "")
    if not pn:
        return raw_elec
    if POWER_OUT_PIN_RE.match(pn):
        return "power_out"
    if POWER_PIN_NAME_RE.match(pn):
        return "power_in"
    if INPUT_PIN_NAME_RE.match(pn):
        return "input"
    if OUTPUT_PIN_NAME_RE.match(pn):
        return "output"
    return raw_elec


def _load_kicad_locked_repos_and_fps() -> Tuple[Set[str], Set[str]]:
    repos: Set[str] = set()
    fps: Set[str] = set()
    for sp in ("train", "val", "test"):
        p = KICAD_V3_DATA / f"layout_v3_{sp}.pkl"
        items = pickle.loads(p.read_bytes())
        for it in items:
            rp = _norm_repo(it.get("repo", ""))
            if rp:
                repos.add(rp)
            if sp in ("val", "test"):
                fps.add(_graph_struct_fp(it))
    return repos, fps


def _graph_struct_fp(g: Dict[str, Any]) -> str:
    nc = int(g["n_comps"])
    nn = int(g["n_nets"])
    nf = g["node_feats"]
    cats = tuple(int(np.sum(nf[:nc, 2 + i] > 0.5)) for i in range(12))
    pin_bins = tuple(sorted(round(float(v), 2) for v in nf[:nc, 17])[:32])
    net_bins = tuple(sorted(round(float(v), 2) for v in nf[nc:, 17])[:32])
    raw = f"{nc}|{nn}|{cats}|{pin_bins}|{net_bins}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _sheet_struct_fp(sh: SchSheetData) -> str:
    nc = len(sh.components)
    nn = len(sh.nets)
    cat_cnt = collections.Counter(c.category for c in sh.components)
    cats = tuple(sorted(cat_cnt.items()))
    p_cnts = tuple(sorted(len(c.pins) for c in sh.components)[:40])
    n_degs = tuple(sorted(len(n.pin_refs) for n in sh.nets)[:40])
    enets = tuple(sorted(n.name.upper() for n in sh.nets if not n.name.startswith("Net-("))[:20])
    raw = f"{nc}|{nn}|{cats}|{p_cnts}|{n_degs}|{enets}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _load_codex_sch_audit() -> Tuple[Set[str], Dict[str, float]]:
    """Return (flawed_board_ids_lower, gold_board_id_to_max_sch_grade) from Codex RAG outputs."""
    flawed: Set[str] = set()
    best_grade: Dict[str, float] = {}

    rag_v3 = RAG_OUTPUTS_DIR / "paired_submodule_rag_v3.jsonl"
    if rag_v3.is_file():
        with rag_v3.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                src = rec.get("source") or {}
                bid = str(src.get("board_id") or rec.get("board_id") or "").strip().lower()
                if not bid:
                    continue
                st = str(rec.get("sch_tier") or "").strip().lower()
                sg = rec.get("sch_grade")
                if sg is None:
                    sg = rec.get("sch_grade_overall")
                if st == "flawed":
                    flawed.add(bid)
                if isinstance(sg, (int, float)) and math.isfinite(float(sg)):
                    sf = float(sg)
                    if sf > best_grade.get(bid, -1.0):
                        best_grade[bid] = sf

    # Also scan individual shard outputs (e.g. latest ad_scale_* / jlc_scale_*) for any extra ratings
    for jf in sorted(RAG_OUTPUTS_DIR.glob("*.jsonl")):
        if jf.name == "paired_submodule_rag_v3.jsonl":
            continue
        with jf.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                bid = str(rec.get("board_id") or (rec.get("source") or {}).get("board_id") or "").strip().lower()
                if not bid:
                    continue
                st = str(rec.get("sch_tier") or "").strip().lower()
                sg = rec.get("sch_grade_overall")
                if sg is None:
                    sg = rec.get("sch_grade")
                if st == "flawed":
                    flawed.add(bid)
                if isinstance(sg, (int, float)) and math.isfinite(float(sg)):
                    sf = float(sg)
                    if sf > best_grade.get(bid, -1.0):
                        best_grade[bid] = sf

    gold = {b: g for b, g in best_grade.items() if g >= 3.65 and b not in flawed}
    return flawed, gold


def _build_wire_clusters_and_nets(
    components: List[SchCompInst],
    power_symbols: List[SchPowerInst],
    labels: List[SchLabelInst],
    wire_segs: List[Tuple[float, float, float, float]],
    junctions: List[Tuple[float, float]],
    extra_pin_net_hints: Optional[Dict[Tuple[int, str], str]] = None,
    extra_wire_net_hints: Optional[List[Tuple[Tuple[float, float], str]]] = None,
    snap_tol_q: int = 2,
) -> List[SchNetInfo]:
    """Exact KiCad sch_parser.py wire-cluster + logical net + policy builder (with optional IR fallback)."""
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
    h_segs: Dict[int, List[Tuple[int, int, Tuple[int, int]]]] = collections.defaultdict(list)
    v_segs: Dict[int, List[Tuple[int, int, Tuple[int, int]]]] = collections.defaultdict(list)
    diag_pts: List[Tuple[int, int]] = []

    def _find(pt: Tuple[int, int]) -> Tuple[int, int]:
        cur = pt
        while parent.get(cur, cur) != cur:
            nxt = parent[cur]
            parent[cur] = parent.get(nxt, nxt)
            cur = nxt
        return cur

    def _union(a: Tuple[int, int], b: Tuple[int, int]) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    for x1, y1, x2, y2 in wire_segs:
        qa, qb = _q(x1, y1), _q(x2, y2)
        if qa not in parent:
            parent[qa] = qa
        if qb not in parent:
            parent[qb] = qb
        _union(qa, qb)
        if abs(qa[1] - qb[1]) <= 1:
            ym = (qa[1] + qb[1]) // 2
            h_segs[ym].append((min(qa[0], qb[0]), max(qa[0], qb[0]), qa))
        elif abs(qa[0] - qb[0]) <= 1:
            xm = (qa[0] + qb[0]) // 2
            v_segs[xm].append((min(qa[1], qb[1]), max(qa[1], qb[1]), qa))
        else:
            diag_pts.append(qa)
            diag_pts.append(qb)

    # Also union wire endpoints that coincide within +/-1 grid unit (0.05 mm)
    end_buckets: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for pt in list(parent.keys()):
        bx, by = pt[0] // 2, pt[1] // 2
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nb = end_buckets.get((bx + dx, by + dy))
                if nb is not None and abs(nb[0] - pt[0]) <= 1 and abs(nb[1] - pt[1]) <= 1:
                    _union(pt, nb)
        end_buckets[(bx, by)] = pt

    def _attach_point_to_wires(pt_q: Tuple[int, int]) -> None:
        if pt_q not in parent:
            parent[pt_q] = pt_q
        px, py = pt_q
        for dy in range(-snap_tol_q, snap_tol_q + 1):
            for xlo, xhi, rep in h_segs.get(py + dy, ()):
                if xlo - snap_tol_q <= px <= xhi + snap_tol_q:
                    _union(pt_q, rep)
        for dx in range(-snap_tol_q, snap_tol_q + 1):
            for ylo, yhi, rep in v_segs.get(px + dx, ()):
                if ylo - snap_tol_q <= py <= yhi + snap_tol_q:
                    _union(pt_q, rep)
        # Also snap near endpoint bucket
        bx, by = px // 2, py // 2
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nb = end_buckets.get((bx + dx, by + dy))
                if nb is not None and abs(nb[0] - px) <= snap_tol_q and abs(nb[1] - py) <= snap_tol_q:
                    _union(pt_q, nb)

    for jx, jy in junctions:
        _attach_point_to_wires(_q(jx, jy))
    for comp in components:
        for sp in comp.pins:
            _attach_point_to_wires(_q(sp.x_mm, sp.y_mm))
    for pw in power_symbols:
        _attach_point_to_wires(_q(pw.x_mm, pw.y_mm))
    for lb in labels:
        _attach_point_to_wires(_q(lb.x_mm, lb.y_mm))

    root_to_cid: Dict[Tuple[int, int], int] = {}

    def _get_cid(pt_q: Tuple[int, int]) -> int:
        r = _find(pt_q)
        cid = root_to_cid.get(r)
        if cid is None:
            cid = len(root_to_cid) + 1
            root_to_cid[r] = cid
        return cid

    for comp in components:
        for sp in comp.pins:
            sp.wire_cluster_id = _get_cid(_q(sp.x_mm, sp.y_mm))
    for pw in power_symbols:
        pw.wire_cluster_id = _get_cid(_q(pw.x_mm, pw.y_mm))
    for lb in labels:
        lb.wire_cluster_id = _get_cid(_q(lb.x_mm, lb.y_mm))

    # Merge physical wire clusters that share a label, power symbol, or IR/wire net name
    cid_parent: Dict[int, int] = {}

    def _find_c(c: int) -> int:
        while cid_parent.get(c, c) != c:
            cid_parent[c] = cid_parent.get(cid_parent[c], cid_parent[c])
            c = cid_parent[c]
        return c

    def _union_c(a: int, b: int) -> None:
        ra, rb = _find_c(a), _find_c(b)
        if ra != rb:
            cid_parent[ra] = rb

    name_to_cids: Dict[str, List[int]] = collections.defaultdict(list)
    cid_to_names: Dict[int, List[str]] = collections.defaultdict(list)

    for lb in labels:
        nm = _canonical_net_name(lb.text)
        if nm:
            name_to_cids[nm.upper()].append(lb.wire_cluster_id)
            cid_to_names[lb.wire_cluster_id].append(nm)
    for pw in power_symbols:
        if pw.is_pwr_flag:
            continue
        nm = _canonical_net_name(pw.value)
        if nm:
            name_to_cids[nm.upper()].append(pw.wire_cluster_id)
            cid_to_names[pw.wire_cluster_id].append(nm)

    # Optional wire-level net hints (e.g., invisible JLC WIRE NET attrs) — only merge/name if named
    if extra_wire_net_hints:
        for (wx, wy), raw_nm in extra_wire_net_hints:
            nm = _canonical_net_name(raw_nm)
            if not nm:
                continue
            qpt = _q(wx, wy)
            if qpt in parent:
                cid = _get_cid(qpt)
                if cid not in cid_to_names:
                    cid_to_names[cid].append(nm)
                name_to_cids[nm.upper()].append(cid)

    # Optional compiled-IR pin net hints (for AD26 pins whose non-standard pin length missed a wire)
    if extra_pin_net_hints:
        ir_net_to_cids: Dict[str, List[int]] = collections.defaultdict(list)
        for comp in components:
            for sp in comp.pins:
                raw_ir = extra_pin_net_hints.get((comp.idx, sp.number), "")
                if not raw_ir:
                    continue
                ir_key = clean_net_name(raw_ir).upper()
                if ir_key:
                    ir_net_to_cids[ir_key].append(sp.wire_cluster_id)
                canon = _canonical_net_name(raw_ir)
                if canon and sp.wire_cluster_id not in cid_to_names:
                    cid_to_names[sp.wire_cluster_id].append(canon)
        for ir_key, cids in ir_net_to_cids.items():
            # Also unify with any label/power cluster carrying the exact same net name
            all_cids = list(cids) + name_to_cids.get(ir_key, [])
            if len(all_cids) >= 2:
                first = all_cids[0]
                for other in all_cids[1:]:
                    _union_c(first, other)

    for nm_u, cids in name_to_cids.items():
        if len(cids) >= 2:
            first = cids[0]
            for other in cids[1:]:
                _union_c(first, other)

    net_pins: Dict[int, List[Tuple[int, str]]] = collections.defaultdict(list)
    net_pin_seen: Dict[int, Set[Tuple[int, str]]] = collections.defaultdict(set)
    net_cids: Dict[int, Set[int]] = collections.defaultdict(set)
    net_pin_cids: Dict[int, Set[int]] = collections.defaultdict(set)
    net_labels_cnt: Dict[int, int] = collections.defaultdict(int)
    net_pwr_cnt: Dict[int, int] = collections.defaultdict(int)
    net_raw_names: Dict[int, List[str]] = collections.defaultdict(list)

    for comp in components:
        for sp in comp.pins:
            r = _find_c(sp.wire_cluster_id)
            key = (comp.idx, sp.number)
            if key not in net_pin_seen[r]:
                net_pin_seen[r].add(key)
                net_pins[r].append(key)
            net_cids[r].add(sp.wire_cluster_id)
            net_pin_cids[r].add(sp.wire_cluster_id)
            if sp.wire_cluster_id in cid_to_names:
                net_raw_names[r].extend(cid_to_names[sp.wire_cluster_id])

    for lb in labels:
        r = _find_c(lb.wire_cluster_id)
        net_cids[r].add(lb.wire_cluster_id)
        net_labels_cnt[r] += 1
        nm = _canonical_net_name(lb.text)
        if nm:
            net_raw_names[r].append(nm)

    for pw in power_symbols:
        if pw.is_pwr_flag:
            continue
        r = _find_c(pw.wire_cluster_id)
        net_cids[r].add(pw.wire_cluster_id)
        net_pwr_cnt[r] += 1
        nm = _canonical_net_name(pw.value)
        if nm:
            net_raw_names[r].append(nm)

    nets: List[SchNetInfo] = []
    root_to_net_name: Dict[int, str] = {}
    used_net_names: Set[str] = set()
    for r, pins_list in sorted(net_pins.items(), key=lambda kv: kv[0]):
        if len(pins_list) < 2 and net_pwr_cnt[r] == 0 and net_labels_cnt[r] == 0:
            continue
        names = [n for n in net_raw_names[r] if n]
        if names:
            # Prefer most frequent clean name
            net_name = collections.Counter(names).most_common(1)[0][0]
        else:
            net_name = f"Net-({components[pins_list[0][0]].ref}-Pad{pins_list[0][1]})"
        if net_name in used_net_names:
            net_name = f"{net_name}#{len(nets)}"
        used_net_names.add(net_name)
        root_to_net_name[r] = net_name

        is_p, is_g, is_neg = classify_net(net_name)
        n_pwr_syms = net_pwr_cnt[r]
        n_lbls = net_labels_cnt[r]
        pin_cids = set(net_pin_cids[r])
        n_pin_islands = len(pin_cids)
        # A true net-label cut across disjoint wire islands requires >=2 physical pin islands AND >=2 labels/ports
        # (prevents IR-merged missed-wire pins or invisible wire attributes from mislabeling direct_wire as net_label!)
        needs_cut = (n_pin_islands >= 2) and (n_lbls >= 2)

        if is_p or is_g or n_pwr_syms >= 2:
            policy = "local_power_flag" if n_pwr_syms >= 1 else ("net_label" if needs_cut else "direct_wire")
        elif needs_cut:
            policy = "net_label"
        else:
            policy = "direct_wire"

        comp_set = sorted({ci for ci, _ in pins_list})
        nets.append(
            SchNetInfo(
                net_id=len(nets),
                name=net_name,
                is_power=is_p,
                is_gnd=is_g,
                is_neg_rail=is_neg,
                pin_refs=pins_list,
                comp_indices=comp_set,
                wire_cluster_ids=net_cids[r],
                label_count=n_lbls,
                power_flag_count=n_pwr_syms,
                policy=policy,
                pin_wire_cluster_ids=pin_cids,
                annotation_count=n_lbls,
                needs_cut=needs_cut,
            )
        )

    for comp in components:
        for sp in comp.pins:
            r = _find_c(sp.wire_cluster_id)
            sp.net_name = root_to_net_name.get(r, "")

    return nets


def _finalize_comp_lib_metrics(
    sheet_pins: List[SchPinInst],
    body_lib_bbox: Tuple[float, float, float, float],
) -> Tuple[float, float, Tuple[float, float, float, float], Tuple[float, float, float, float], float, float]:
    """EXACT canonical lib geometry metrics matching sch_parser.py lines 870-907."""
    bx0, by0, bx1, by1 = body_lib_bbox
    raw_bw = max(1.0, abs(bx1 - bx0))
    raw_bh = max(1.0, abs(by1 - by0))
    pin_cnt = len(sheet_pins)
    if pin_cnt == 2:
        p0, p1 = sheet_pins[0], sheet_pins[1]
        pin_span_mm = round(math.hypot(p1.lib_lx - p0.lib_lx, p1.lib_ly - p0.lib_ly), 3)
        vx = p1.lib_lx - p0.lib_lx
        vy = p1.lib_ly - p0.lib_ly
        body_thick = raw_bh if abs(vx) >= abs(vy) else raw_bw
        lib_body_w = max(pin_span_mm, 2.54)
        lib_body_h = max(body_thick, 1.27)
        pin_side_fracs = (0.5, 0.5, 0.0, 0.0)
        pin_elec_fracs = (0.0, 0.0, 0.0, 0.0)
    else:
        pin_span_mm = round(math.hypot(raw_bw, raw_bh), 3)
        body_thick = min(raw_bw, raw_bh)
        lib_body_w = raw_bw
        lib_body_h = raw_bh
        if pin_cnt > 0:
            cL = sum(1 for sp in sheet_pins if sp.lib_side == "L") / pin_cnt
            cR = sum(1 for sp in sheet_pins if sp.lib_side == "R") / pin_cnt
            cT = sum(1 for sp in sheet_pins if sp.lib_side == "T") / pin_cnt
            cB = sum(1 for sp in sheet_pins if sp.lib_side == "B") / pin_cnt
            pin_side_fracs = (round(cL, 4), round(cR, 4), round(cT, 4), round(cB, 4))
            pwr_tl = sum(1 for sp in sheet_pins if "power" in sp.elec_type and sp.lib_side in ("T", "L")) / pin_cnt
            gnd_br = sum(1 for sp in sheet_pins if "power" in sp.elec_type and sp.lib_side in ("B", "R")) / pin_cnt
            in_l = sum(1 for sp in sheet_pins if sp.elec_type in ("input", "tri_state") and sp.lib_side == "L") / pin_cnt
            out_r = sum(1 for sp in sheet_pins if sp.elec_type in ("output", "open_collector", "open_emitter") and sp.lib_side == "R") / pin_cnt
            pin_elec_fracs = (round(pwr_tl, 4), round(gnd_br, 4), round(in_l, 4), round(out_r, 4))
        else:
            pin_side_fracs = (0.0, 0.0, 0.0, 0.0)
            pin_elec_fracs = (0.0, 0.0, 0.0, 0.0)
    return round(lib_body_w, 3), round(lib_body_h, 3), pin_side_fracs, pin_elec_fracs, pin_span_mm, round(body_thick, 3)


def _sheet_passes_sanity(sh: SchSheetData, max_nodes: int = 360) -> Tuple[bool, str]:
    nc = len(sh.components)
    nn = len(sh.nets)
    if nc < 5:
        return False, "few_comps"
    if nn < 2:
        return False, "few_nets"
    if nc + nn > max_nodes:
        return False, "too_many_nodes"
    if len(sh.wire_segs) < 5:
        return False, "few_wires"
    if any(len(c.pins) > 400 for c in sh.components):
        return False, "mega_pin_symbol"
    conn_comps = sum(1 for c in sh.components if any(p.net_name for p in c.pins))
    if conn_comps / max(1, nc) < 0.55:
        return False, "low_conn_ratio"
    # KiCad sch_aesthetic_filter.py Rule #5: healthy_connectivity_ratio >= 0.35
    # Rejects detached stub-label islands / synthetic netlist-grid dumps!
    sig_nets = [n for n in sh.nets if not n.is_power and not n.is_gnd and not n.is_neg_rail and len(n.comp_indices) >= 2]
    if len(sig_nets) >= 3:
        dw_ratio = sum(1 for n in sig_nets if n.policy == "direct_wire") / len(sig_nets)
        if dw_ratio < 0.35:
            return False, "low_direct_wire_ratio"
    # Reject degenerate zero-span sheets
    xs = [c.x_mm for c in sh.components]
    ys = [c.y_mm for c in sh.components]
    if max(xs) - min(xs) < 10.0 and max(ys) - min(ys) < 10.0:
        return False, "degenerate_bbox"
    return True, "ok"


# ===========================================================================
# 1. AD26 NATIVE V2 ADAPTER (Y-UP mm -> KiCad Y-DOWN mm SchSheetData)
# ===========================================================================

def _load_ad_provenance() -> Dict[str, Tuple[str, str]]:
    out: Dict[str, Tuple[str, str]] = {}
    bp = AD_SCALE_DIR / "board_plan.jsonl"
    if bp.is_file():
        with bp.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                bid = str(r.get("board_id") or "").strip()
                if bid:
                    out[bid] = (str(r.get("repo") or ""), str(r.get("license") or ""))
    for p_extra in (
        AD_SCALE_DIR / "new_boards_provenance.json",
        ALTIUM_ROOT / "new_board_catalog.json",
        ALTIUM_ROOT / "altium_geometry_inventory.json",
    ):
        if not p_extra.is_file():
            continue
        obj = json.loads(p_extra.read_text(encoding="utf-8-sig", errors="replace"))
        rows = obj.get("items") if isinstance(obj, dict) else obj
        if isinstance(rows, list):
            for r in rows:
                bid = str(r.get("board_id") or "").strip()
                if bid and bid not in out:
                    out[bid] = (
                        str(r.get("repo") or r.get("source_repo") or ""),
                        str(r.get("license") or r.get("source_license") or ""),
                    )
    return out


def _ad_inv_transform(dx_yup: float, dy_yup: float, orient_deg: float, mirrored: bool) -> Tuple[float, float]:
    """Invert Altium sheet Y-up (rotate -> horizontal mirror) back into canonical lib Y-up space."""
    ux = -dx_yup if mirrored else dx_yup
    uy = dy_yup
    rad = math.radians(-orient_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    return (round(ux * ca - uy * sa, 4), round(ux * sa + uy * ca, 4))


def _load_ad_ir_lookup(ir_path: Path) -> Tuple[Dict[str, Dict[str, Dict[str, Any]]], Dict[str, Dict[str, Any]]]:
    """Return (by_sheet_basename -> ref -> info, board_wide_ref -> info)."""
    by_sheet: Dict[str, Dict[str, Dict[str, Any]]] = {}
    by_ref: Dict[str, Dict[str, Any]] = {}
    if not ir_path.is_file():
        return by_sheet, by_ref
    try:
        ir = json.loads(ir_path.read_text(encoding="utf-8-sig", errors="replace"))
    except Exception:
        return by_sheet, by_ref
    for ish in ir.get("sheets") or []:
        sname = Path(str(ish.get("file") or "")).name.lower()
        smap = by_sheet.setdefault(sname, {})
        for c in ish.get("components") or []:
            ref = str(c.get("ref") or "").strip()
            if not ref:
                continue
            params = c.get("params") or {}
            val = str(params.get("Value") or "").strip()
            if not val or val.startswith("="):
                val = str(params.get("Comment") or "").strip()
            if val.startswith("="):
                val = ""
            lib_ref = str(params.get("Library Reference") or c.get("description") or c.get("footprint") or "").strip()
            p_nets: Dict[str, str] = {}
            raw_pins = c.get("pins")
            if isinstance(raw_pins, list):
                for pe in raw_pins:
                    if isinstance(pe, dict):
                        pnum = str(pe.get("num") or pe.get("pin") or "").strip()
                        pnet = str(pe.get("net") or "").strip()
                        if pnum and pnet:
                            p_nets[pnum] = pnet
            elif isinstance(raw_pins, dict):
                for pnum, pnet in raw_pins.items():
                    if pnum and pnet:
                        p_nets[str(pnum).strip()] = str(pnet).strip()
            info = {"value": val, "lib_id": lib_ref, "pin_nets": p_nets}
            smap[ref] = info
            if ref not in by_ref:
                by_ref[ref] = info
    return by_sheet, by_ref


def adapt_ad26_sheet(
    sheet_raw: Dict[str, Any],
    ir_sheet_map: Dict[str, Dict[str, Any]],
    ir_board_map: Dict[str, Dict[str, Any]],
    sheet_path_str: str,
) -> Optional[SchSheetData]:
    raw_syms = sheet_raw.get("symbols") or []
    raw_wires = sheet_raw.get("wires") or []
    raw_pos = sheet_raw.get("power_objects") or []
    raw_nls = sheet_raw.get("net_labels") or []
    raw_ports = sheet_raw.get("ports") or []

    if len(raw_syms) < 5 or len(raw_wires) < 5:
        return None

    # 1. Determine sheet coordinate bounds (AD26 native is Y-UP mm) -> map to KiCad Y-DOWN mm
    xs_all: List[float] = []
    ys_all: List[float] = []
    for s in raw_syms:
        xs_all.append(_f(s.get("x")))
        ys_all.append(_f(s.get("y")))
        for p in s.get("pins") or []:
            xs_all.append(_f(p.get("x")))
            ys_all.append(_f(p.get("y")))
    for w in raw_wires:
        for pt in w.get("pts") or []:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                xs_all.append(_f(pt[0]))
                ys_all.append(_f(pt[1]))
    for obj in raw_pos + raw_nls + raw_ports:
        if obj.get("x") is not None and obj.get("y") is not None:
            xs_all.append(_f(obj.get("x")))
            ys_all.append(_f(obj.get("y")))
    if not xs_all:
        return None

    min_x, max_x = min(xs_all), max(xs_all)
    min_y, max_y = min(ys_all), max(ys_all)

    def to_ydown(x_ad: float, y_ad: float) -> Tuple[float, float]:
        return round(x_ad - min_x + 10.0, 3), round(max_y - y_ad + 10.0, 3)

    # 2. Convert wires, power objects, labels, ports into KiCad Y-down mm
    wire_segs: List[Tuple[float, float, float, float]] = []
    wire_pt_counts: Dict[Tuple[int, int], int] = collections.Counter()
    # Spatial lookup for ray-casting Altium body-edge pins -> exact outer wire tips!
    h_idx: Dict[int, List[Tuple[int, int]]] = collections.defaultdict(list)
    v_idx: Dict[int, List[Tuple[int, int]]] = collections.defaultdict(list)
    anchor_pts: Dict[Tuple[int, int], str] = {}  # quantized pt -> net text (if power/label/port)

    for w in raw_wires:
        pts = w.get("pts") or []
        if len(pts) < 2:
            continue
        for i in range(len(pts) - 1):
            x1, y1 = to_ydown(_f(pts[i][0]), _f(pts[i][1]))
            x2, y2 = to_ydown(_f(pts[i + 1][0]), _f(pts[i + 1][1]))
            if abs(x2 - x1) < 1e-3 and abs(y2 - y1) < 1e-3:
                continue
            wire_segs.append((x1, y1, x2, y2))
            qa, qb = _q(x1, y1), _q(x2, y2)
            wire_pt_counts[qa] += 1
            wire_pt_counts[qb] += 1
            anchor_pts.setdefault(qa, "")
            anchor_pts.setdefault(qb, "")
            if abs(qa[1] - qb[1]) <= 1:
                ym = (qa[1] + qb[1]) // 2
                h_idx[ym].append((min(qa[0], qb[0]), max(qa[0], qb[0])))
            elif abs(qa[0] - qb[0]) <= 1:
                xm = (qa[0] + qb[0]) // 2
                v_idx[xm].append((min(qa[1], qb[1]), max(qa[1], qb[1])))

    junctions: List[Tuple[float, float]] = [
        (qx / 20.0, qy / 20.0) for (qx, qy), cnt in wire_pt_counts.items() if cnt >= 3
    ]

    power_symbols: List[SchPowerInst] = []
    for po in raw_pos:
        txt = str(po.get("text") or "").strip()
        if not txt:
            continue
        px, py = to_ydown(_f(po.get("x")), _f(po.get("y")))
        is_p, is_g, is_neg = classify_net(txt)
        anchor_pts[_q(px, py)] = clean_net_name(txt).upper()
        power_symbols.append(
            SchPowerInst(
                lib_id="power:" + txt,
                ref="#PWR",
                value=txt,
                is_power=is_p,
                is_gnd=is_g,
                is_neg_rail=is_neg,
                is_pwr_flag=False,
                x_mm=px,
                y_mm=py,
                rot_deg=0.0,
                mirror=None,
                dir_dx=0.0,
                dir_dy=1.0 if (is_g or is_neg) else -1.0,
                text_bbox=(px - 1.5, py - 1.0, px + 1.5, py + 1.0),
            )
        )

    labels: List[SchLabelInst] = []
    for nl in raw_nls:
        txt = str(nl.get("text") or "").strip()
        if not txt:
            continue
        lx, ly = to_ydown(_f(nl.get("x")), _f(nl.get("y")))
        tw = max(2.5, len(txt) * 1.1)
        anchor_pts[_q(lx, ly)] = clean_net_name(txt).upper()
        labels.append(
            SchLabelInst(
                kind="label",
                text=txt,
                x_mm=lx,
                y_mm=ly,
                rot_deg=0.0,
                text_bbox=(lx, ly - 1.5, lx + tw, ly + 0.3),
            )
        )
    for pt in raw_ports:
        txt = str(pt.get("name") or pt.get("text") or "").strip()
        if not txt:
            continue
        lx, ly = to_ydown(_f(pt.get("x")), _f(pt.get("y")))
        tw = max(2.5, len(txt) * 1.1)
        anchor_pts[_q(lx, ly)] = clean_net_name(txt).upper()
        labels.append(
            SchLabelInst(
                kind="hierarchical_label",
                text=txt,
                x_mm=lx,
                y_mm=ly,
                rot_deg=0.0,
                text_bbox=(lx, ly - 1.5, lx + tw, ly + 0.3),
            )
        )

    def _hits_wire_or_anchor(x_mm: float, y_mm: float) -> Tuple[bool, str]:
        qx, qy = _q(x_mm, y_mm)
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                k = (qx + dx, qy + dy)
                if k in anchor_pts:
                    return True, anchor_pts[k]
        for dy in (-2, -1, 0, 1, 2):
            for xlo, xhi in h_idx.get(qy + dy, ()):
                if xlo - 2 <= qx <= xhi + 2:
                    return True, ""
        for dx in (-2, -1, 0, 1, 2):
            for ylo, yhi in v_idx.get(qx + dx, ()):
                if ylo - 2 <= qy <= yhi + 2:
                    return True, ""
        return False, ""

    # 3. Build SchCompInst list (reconstructing outer wire-tip coordinates & canonical Y-up lib coords)
    components: List[SchCompInst] = []
    seen_iids: Dict[str, int] = collections.Counter()
    extra_pin_net_hints: Dict[Tuple[int, str], str] = {}

    for sym in raw_syms:
        ref = str(sym.get("ref") or "").strip()
        if not ref or ref.startswith("#") or ref.endswith("?") or ref.upper().startswith(("TP", "FID", "MH", "H", "NT", "BORDER")):
            if ref.upper().startswith(("BORDER", "FID", "MH")):
                continue
            if not ref or ref.startswith("#") or ref.endswith("?"):
                continue
        raw_pins = sym.get("pins") or []
        if not raw_pins:
            continue

        ir_info = ir_sheet_map.get(ref) or ir_board_map.get(ref) or {}
        value = str(ir_info.get("value") or "").strip()
        lib_id = str(ir_info.get("lib_id") or "").strip()
        pin_nets_ir: Dict[str, str] = ir_info.get("pin_nets") or {}

        vlow = value.lower()
        if vlow in ("dnp", "dni", "no_populate", "not populated") or vlow.startswith(("dnp_", "dni_")):
            continue

        orient = float(int(round(_f(sym.get("orientation"), 0.0))) % 360)
        mirrored = bool(sym.get("mirrored"))
        mirror_str = "y" if mirrored else None

        # Deduplicate pins by pin number (same as sch_parser.py)
        dedup_raw: List[Tuple[str, Dict[str, Any]]] = []
        seen_pnums: Set[str] = set()
        for pi_idx, rp in enumerate(raw_pins):
            pnum = str(rp.get("num") or "").strip()
            if not pnum:
                pnum = str(pi_idx + 1)
            if pnum in seen_pnums:
                continue
            seen_pnums.add(pnum)
            dedup_raw.append((pnum, rp))

        if not dedup_raw:
            continue

        # Convert body-edge pin coords to KiCad Y-down mm
        pin_xy_yd = [to_ydown(_f(rp.get("x")), _f(rp.get("y"))) for _, rp in dedup_raw]
        pxs = [p[0] for p in pin_xy_yd]
        pys = [p[1] for p in pin_xy_yd]
        pb_x0, pb_x1 = min(pxs), max(pxs)
        pb_y0, pb_y1 = min(pys), max(pys)
        pcx = 0.5 * (pb_x0 + pb_x1)
        pcy = 0.5 * (pb_y0 + pb_y1)

        bb = sym.get("bbox_mm")
        if isinstance(bb, (list, tuple)) and len(bb) >= 4:
            bx0_a, by0_a = to_ydown(min(_f(bb[0]), _f(bb[2])), max(_f(bb[1]), _f(bb[3])))
            bx1_a, by1_a = to_ydown(max(_f(bb[0]), _f(bb[2])), min(_f(bb[1]), _f(bb[3])))
            s_bx0, s_by0, s_bx1, s_by1 = min(bx0_a, bx1_a), min(by0_a, by1_a), max(bx0_a, bx1_a), max(by0_a, by1_a)
        else:
            s_bx0, s_by0, s_bx1, s_by1 = pb_x0 - 1.27, pb_y0 - 1.27, pb_x1 + 1.27, pb_y1 + 1.27

        # Component center in sheet Y-down mm (use pin-box center if valid, else symbol bbox center)
        cx_s = round(pcx, 3) if len(dedup_raw) >= 2 else round(0.5 * (s_bx0 + s_bx1), 3)
        cy_s = round(pcy, 3) if len(dedup_raw) >= 2 else round(0.5 * (s_by0 + s_by1), 3)

        is_2pin = len(dedup_raw) == 2
        is_multi = len(dedup_raw) >= 3
        span_x = pb_x1 - pb_x0
        span_y = pb_y1 - pb_y0

        sheet_pins: List[SchPinInst] = []
        comp_idx = len(components)

        for idx_p, ((pnum, rp), (bx, by)) in enumerate(zip(dedup_raw, pin_xy_yd)):
            pname = str(rp.get("name") or "").strip()
            raw_elec = AD_ELEC_MAP.get(str(rp.get("elec") or "4").strip(), "passive")
            elec_type = _infer_elec_from_name(raw_elec, pname, is_multi)
            ir_net = pin_nets_ir.get(pnum, "")
            ir_net_u = clean_net_name(ir_net).upper() if ir_net else ""

            # Geometric outward direction prior in Y-down space
            if is_2pin:
                ox_p = pin_xy_yd[1 - idx_p][0]
                oy_p = pin_xy_yd[1 - idx_p][1]
                dvx, dvy = bx - ox_p, by - oy_p
                if abs(dvx) >= abs(dvy):
                    geo_dir = (-1.0, 0.0) if dvx <= 0 else (1.0, 0.0)
                else:
                    geo_dir = (0.0, -1.0) if dvy <= 0 else (0.0, 1.0)
            elif span_x < 0.5 and span_y >= 1.0:
                # Single-column header/connector: outward points away from bbox center X
                bcx = 0.5 * (s_bx0 + s_bx1)
                geo_dir = (-1.0, 0.0) if bx <= bcx else (1.0, 0.0)
            elif span_y < 0.5 and span_x >= 1.0:
                bcy = 0.5 * (s_by0 + s_by1)
                geo_dir = (0.0, -1.0) if by <= bcy else (0.0, 1.0)
            else:
                # Multi-pin IC: nearest edge of body pin-box [pb_x0..pb_x1, pb_y0..pb_y1]
                dL = (bx - pb_x0) / max(span_x, 1.0)
                dR = (pb_x1 - bx) / max(span_x, 1.0)
                dT = (by - pb_y0) / max(span_y, 1.0)
                dB = (pb_y1 - by) / max(span_y, 1.0)
                m = min(dL, dR, dT, dB)
                if m == dL:
                    geo_dir = (-1.0, 0.0)
                elif m == dR:
                    geo_dir = (1.0, 0.0)
                elif m == dT:
                    geo_dir = (0.0, -1.0)
                else:
                    geo_dir = (0.0, 1.0)

            # Ray-cast along standard Altium pin lengths to locate exact outer wire tip!
            # Prefer geo_dir first; allow perpendicular directions for 1-column connectors or corner pins
            cand_dirs = [geo_dir]
            if is_multi and (span_x < 0.5 or span_y < 0.5):
                opp = (-geo_dir[0], -geo_dir[1])
                cand_dirs.append(opp)
            elif is_multi:
                for d in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)):
                    if d != geo_dir and d != (-geo_dir[0], -geo_dir[1]):
                        cand_dirs.append(d)

            cand_lens = (2.54, 5.08, 0.0, 1.27, 3.81, 7.62) if is_2pin else (5.08, 2.54, 7.62, 0.0, 3.81, 1.27, 10.16)
            best_tip = None
            best_dir = geo_dir
            best_score = -1.0
            for d_rank, (dx, dy) in enumerate(cand_dirs):
                for l_rank, L in enumerate(cand_lens):
                    tx = bx + dx * L
                    ty = by + dy * L
                    hit, anet = _hits_wire_or_anchor(tx, ty)
                    if not hit:
                        continue
                    sc = (10.0 if d_rank == 0 else 4.0) - l_rank * 0.35
                    if ir_net_u and anet and anet == ir_net_u:
                        sc += 8.0
                    elif ir_net_u and anet and anet != ir_net_u:
                        sc -= 6.0
                    if sc > best_score:
                        best_score = sc
                        best_tip = (round(tx, 3), round(ty, 3))
                        best_dir = (dx, dy)

            if best_tip is not None:
                tip_x, tip_y = best_tip
                ox_s, oy_s = best_dir
            else:
                def_L = 2.54 if is_2pin else 5.08
                ox_s, oy_s = geo_dir
                tip_x = round(bx + ox_s * def_L, 3)
                tip_y = round(by + oy_s * def_L, 3)

            # Convert sheet Y-down -> sheet Y-up -> canonical lib Y-up (exact inverse of orient + mirror)
            ox_yup, oy_yup = ox_s, -oy_s
            lib_ox, lib_oy = _ad_inv_transform(ox_yup, oy_yup, orient, mirrored)
            lib_lx, lib_ly = _ad_inv_transform(tip_x - cx_s, -(tip_y - cy_s), orient, mirrored)

            sheet_pins.append(
                SchPinInst(
                    number=pnum,
                    name=pname,
                    elec_type=elec_type,
                    x_mm=tip_x,
                    y_mm=tip_y,
                    out_dx=ox_s,
                    out_dy=oy_s,
                    lib_lx=lib_lx,
                    lib_ly=lib_ly,
                    lib_out_dx=lib_ox,
                    lib_out_dy=lib_oy,
                )
            )
            if ir_net:
                extra_pin_net_hints[(comp_idx, pnum)] = ir_net

        # Body bbox in lib Y-up space (use pin-box for multi-pin IC body dimensions so it excludes text/pins)
        if is_multi and (span_x >= 1.0 or span_y >= 1.0):
            # Transform pin-box corners into lib Y-up space
            bcorners = [
                _ad_inv_transform(x - cx_s, -(y - cy_s), orient, mirrored)
                for x in (pb_x0, pb_x1) for y in (pb_y0, pb_y1)
            ]
            body_lib_bbox = (
                min(c[0] for c in bcorners), min(c[1] for c in bcorners),
                max(c[0] for c in bcorners), max(c[1] for c in bcorners),
            )
            body_bbox_s = (round(pb_x0, 3), round(pb_y0, 3), round(pb_x1, 3), round(pb_y1, 3))
        else:
            bcorners = [
                _ad_inv_transform(x - cx_s, -(y - cy_s), orient, mirrored)
                for x in (s_bx0, s_bx1) for y in (s_by0, s_by1)
            ]
            body_lib_bbox = (
                min(c[0] for c in bcorners), min(c[1] for c in bcorners),
                max(c[0] for c in bcorners), max(c[1] for c in bcorners),
            )
            body_bbox_s = (round(s_bx0, 3), round(s_by0, 3), round(s_bx1, 3), round(s_by1, 3))

        fx0 = min(body_bbox_s[0], min(sp.x_mm for sp in sheet_pins))
        fy0 = min(body_bbox_s[1], min(sp.y_mm for sp in sheet_pins))
        fx1 = max(body_bbox_s[2], max(sp.x_mm for sp in sheet_pins))
        fy1 = max(body_bbox_s[3], max(sp.y_mm for sp in sheet_pins))
        full_bbox_s = (round(fx0, 3), round(fy0, 3), round(fx1, 3), round(fy1, 3))

        lib_w, lib_h, pin_side_fracs, pin_elec_fracs, pin_span_mm, body_thick = _finalize_comp_lib_metrics(
            sheet_pins, body_lib_bbox
        )
        cat = classify_sch_component(ref, value, lib_id, len(sheet_pins))
        val_feats = parse_sch_value_features(cat, value)
        is_pol = is_polarized_component(cat, value, lib_id)

        seen_iids[ref] += 1
        iid = ref if seen_iids[ref] == 1 else f"{ref}#{seen_iids[ref]}"

        components.append(
            SchCompInst(
                idx=comp_idx,
                instance_id=iid,
                ref=ref,
                value=value,
                lib_id=lib_id,
                category=cat,
                unit=1,
                x_mm=cx_s,
                y_mm=cy_s,
                rot_deg=orient,
                mirror=mirror_str,
                is_multi_unit=False,
                is_polarized=is_pol,
                val_feats=val_feats,
                body_bbox=body_bbox_s,
                full_bbox=full_bbox_s,
                ref_text_bbox=None,
                val_text_bbox=None,
                pins=sheet_pins,
                lib_body_w_mm=lib_w,
                lib_body_h_mm=lib_h,
                lib_pin_side_fracs=pin_side_fracs,
                lib_pin_elec_fracs=pin_elec_fracs,
                pin_span_mm=pin_span_mm,
                body_thickness_mm=body_thick,
            )
        )

    if len(components) < 5:
        return None

    nets = _build_wire_clusters_and_nets(
        components=components,
        power_symbols=power_symbols,
        labels=labels,
        wire_segs=wire_segs,
        junctions=junctions,
        extra_pin_net_hints=extra_pin_net_hints,
        snap_tol_q=2,
    )

    return SchSheetData(
        path=sheet_path_str,
        paper_w_mm=round(max(210.0, max_x - min_x + 20.0), 2),
        paper_h_mm=round(max(148.0, max_y - min_y + 20.0), 2),
        components=components,
        power_symbols=power_symbols,
        labels=labels,
        wire_segs=wire_segs,
        junctions=junctions,
        no_connects=[],
        block_rects=[],
        subsheet_rects=[],
        nets=nets,
        raw_tree=None,
    )


# ===========================================================================
# 2. JLC NATIVE PRO ADAPTER (.epro2 / .eprj3 / .epro -> KiCad Y-DOWN mm SchSheetData)
# ===========================================================================

def _jlc_xform(cx: float, cy: float, rot: float, mirror: bool, lx: float, ly: float, is_y_down: bool) -> Tuple[float, float]:
    """Exact EasyEDA Pro symbol-local -> sheet transform (empirically verified 98.5% wire hit)."""
    mx = -lx if mirror else lx
    rad = math.radians(-rot if is_y_down else rot)
    co, si = math.cos(rad), math.sin(rad)
    return (cx + mx * co - ly * si, cy + mx * si + ly * co)


def _epro_zip_to_v3_lines(zf: Path) -> List[str]:
    """Convert EasyEDA Pro v2.0 `.epro` ZIP (project.json + SYMBOL/*.esym + SHEET/*/*.esch) to v3 lines."""
    if not zf.is_file() or not zipfile.is_zipfile(zf):
        return []
    out: List[str] = []

    def _emit(t: str, payload: Dict[str, Any], oid: str = "") -> None:
        hdr = {"type": t}
        if oid:
            hdr["id"] = oid
        out.append(json.dumps(hdr, ensure_ascii=False) + "||" + json.dumps(payload, ensure_ascii=False) + "|")

    try:
        with zipfile.ZipFile(zf) as z:
            names = z.namelist()
            if "project.json" in names:
                try:
                    pj = json.loads(z.read("project.json").decode("utf-8", errors="replace"))
                    for duuid, dinfo in (pj.get("devices") or {}).items():
                        if isinstance(dinfo, dict):
                            _emit("DOCHEAD", {"docType": "DEVICE", "uuid": str(duuid)})
                            _emit("META", {"title": str(dinfo.get("title") or ""), "attributes": dinfo.get("attributes") or {}})
                except Exception:
                    pass
            for nm in names:
                if not nm.lower().endswith(".esym"):
                    continue
                _emit("DOCHEAD", {"docType": "SYMBOL", "uuid": Path(nm).stem})
                cur_part = "_default"
                for line in z.read(nm).decode("utf-8", errors="replace").splitlines():
                    if not line.startswith("["):
                        continue
                    try:
                        arr = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(arr, list) or not arr:
                        continue
                    tag = arr[0]
                    if tag == "PART" and len(arr) >= 3:
                        cur_part = str(arr[1] or "_default")
                        meta = arr[2] if isinstance(arr[2], dict) else {}
                        _emit("PART", {"partId": cur_part, "BBOX": meta.get("BBOX")}, oid=cur_part)
                    elif tag == "RECT" and len(arr) >= 6:
                        _emit("RECT", {"partId": cur_part, "dotX1": arr[2], "dotY1": arr[3], "dotX2": arr[4], "dotY2": arr[5]}, oid=str(arr[1]))
                    elif tag == "POLY" and len(arr) >= 4 and isinstance(arr[2], list):
                        raw_p = arr[2]
                        pts = [{"x": raw_p[i], "y": raw_p[i + 1]} for i in range(0, len(raw_p) - 1, 2)
                               if isinstance(raw_p[i], (int, float)) and isinstance(raw_p[i + 1], (int, float))]
                        if len(pts) >= 2:
                            _emit("POLY", {"partId": cur_part, "points": pts, "closed": bool(arr[3])}, oid=str(arr[1]))
                    elif tag == "CIRCLE" and len(arr) >= 5:
                        _emit("CIRCLE", {"partId": cur_part, "centerX": arr[2], "centerY": arr[3], "radius": arr[4]}, oid=str(arr[1]))
                    elif tag == "PIN" and len(arr) >= 8:
                        _emit("PIN", {"partId": cur_part, "x": arr[4], "y": arr[5], "length": arr[6], "rotation": arr[7]}, oid=str(arr[1]))
                    elif tag == "ATTR" and len(arr) >= 9:
                        k = str(arr[3] or "")
                        if k == "NAME":
                            k = "Pin Name"
                        elif k == "NUMBER":
                            k = "Pin Number"
                        elif k in ("PIN_TYPE", "ELECTRICAL_TYPE"):
                            k = "Pin Type"
                        _emit("ATTR", {
                            "partId": cur_part, "parentId": str(arr[2] or ""), "key": k, "value": arr[4],
                            "valueVisible": bool(arr[6]), "x": arr[7], "y": arr[8],
                        }, oid=str(arr[1]))
            for idx, nm in enumerate(sorted(n for n in names if n.lower().endswith(".esch")), 1):
                _emit("DOCHEAD", {"docType": "SCH_PAGE", "uuid": f"sheet_{idx}"})
                _emit("META", {"title": Path(nm).parent.name[:12] + "_" + Path(nm).stem})
                for line in z.read(nm).decode("utf-8", errors="replace").splitlines():
                    if not line.startswith("["):
                        continue
                    try:
                        arr = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(arr, list) or not arr:
                        continue
                    tag = arr[0]
                    if tag == "COMPONENT" and len(arr) >= 7:
                        _emit("COMPONENT", {
                            "partId": str(arr[2] or ""), "x": arr[3], "y": arr[4],
                            "rotation": arr[5], "isMirror": bool(arr[6]),
                        }, oid=str(arr[1]))
                    elif tag == "ATTR" and len(arr) >= 9:
                        _emit("ATTR", {
                            "parentId": str(arr[2] or ""), "key": str(arr[3] or ""), "value": arr[4],
                            "valueVisible": bool(arr[6]), "x": arr[7], "y": arr[8],
                        }, oid=str(arr[1]))
                    elif tag == "WIRE" and len(arr) >= 3 and isinstance(arr[2], list):
                        wid = str(arr[1])
                        for seg in arr[2]:
                            if isinstance(seg, list) and len(seg) >= 4:
                                for i in range(0, len(seg) - 3, 2):
                                    if all(isinstance(seg[i + k], (int, float)) for k in range(4)):
                                        _emit("LINE", {"lineGroup": wid, "startX": seg[i], "startY": seg[i + 1], "endX": seg[i + 2], "endY": seg[i + 3]})
                    elif tag == "JUNCTION" and len(arr) >= 4:
                        _emit("JUNCTION", {"x": arr[2], "y": arr[3]}, oid=str(arr[1]))
                    elif tag == "RECT" and len(arr) >= 6:
                        _emit("RECT", {"dotX1": arr[2], "dotY1": arr[3], "dotX2": arr[4], "dotY2": arr[5]}, oid=str(arr[1]))
    except Exception:
        return []
    return out


def _load_jlc_v3_lines(rec: Dict[str, Any]) -> Tuple[List[str], str]:
    """Return (v3_lines, effective_fmt) where effective_fmt in {'epro2', 'eprj3', 'epro'}."""
    fmt = str(rec.get("format") or "")
    rr = Path(str(rec.get("local_repo") or ""))
    if not rr.exists():
        return [], fmt
    if fmt == "epro2":
        zf = rr / str(rec.get("file") or "").replace("/", os.sep)
        if zf.is_file() and zipfile.is_zipfile(zf):
            try:
                with zipfile.ZipFile(zf) as z:
                    eprus = [n for n in z.namelist() if n.lower().endswith(".epru")]
                    if eprus:
                        return z.read(eprus[0]).decode("utf-8", errors="replace").splitlines(), "epro2"
                    if any(n.lower().endswith(".esch") for n in z.namelist()):
                        return _epro_zip_to_v3_lines(zf), "epro"
            except Exception:
                return [], fmt
    elif fmt == "eprj3":
        lines: List[str] = []
        sfiles = list(rec.get("sch_files") or [])
        if not sfiles:
            d = rr / str(rec.get("dir") or "").replace("/", os.sep)
            if d.is_dir():
                for sp in sorted(d.glob("sch/*/*.esch2")) + sorted(d.glob("*.esch2")):
                    sfiles.append(str(sp.relative_to(rr)))
        for rel in sfiles:
            sp = rr / str(rel).replace("/", os.sep)
            if sp.is_file():
                try:
                    lines.extend(sp.read_text(encoding="utf-8", errors="replace").splitlines())
                except Exception:
                    pass
        return lines, "eprj3"
    elif fmt == "epro":
        zf = rr / str(rec.get("file") or "").replace("/", os.sep)
        if zf.is_file() and zipfile.is_zipfile(zf):
            try:
                with zipfile.ZipFile(zf) as z:
                    eprus = [n for n in z.namelist() if n.lower().endswith(".epru")]
                    if eprus:
                        return z.read(eprus[0]).decode("utf-8", errors="replace").splitlines(), "epro2"
            except Exception:
                pass
        return _epro_zip_to_v3_lines(zf), "epro"
    return [], fmt


def parse_jlc_v3_to_sch_sheets(lines: Iterable[str], fmt: str, board_id: str) -> List[SchSheetData]:
    """Parse EasyEDA Pro v3/v2 stream into canonical KiCad-convention SchSheetData objects."""
    symbols: Dict[str, Dict[str, Any]] = {}
    devices: Dict[str, Dict[str, Any]] = {}
    raw_sheets: List[Dict[str, Any]] = []

    cur_doc = ""
    cur_uuid = ""
    cur_sheet: Optional[Dict[str, Any]] = None

    def _new_part() -> Dict[str, Any]:
        return {
            "bbox": None,
            "gfx_pts": [],
            "pins": {},  # pid -> (lx, ly, plen, prot)
            "pin_attrs": collections.defaultdict(dict),
        }

    for raw in lines:
        if "||" not in raw:
            continue
        h, _, rest = raw.partition("||")
        rest = rest.rstrip("|\r\n ")
        if not rest:
            continue
        try:
            hj = json.loads(h)
            pj = json.loads(rest)
        except Exception:
            continue
        if not isinstance(hj, dict) or not isinstance(pj, dict):
            continue
        t = hj.get("type")
        if t == "DOCHEAD":
            cur_doc = str(pj.get("docType") or "")
            cur_uuid = str(pj.get("uuid") or "")
            cur_sheet = None
            if cur_doc == "SYMBOL":
                symbols[cur_uuid] = {"title": "", "global_net": "", "parts": {}, "default_part": None}
            elif cur_doc == "DEVICE":
                devices[cur_uuid] = {"title": "", "value": "", "mpn": "", "symbol": ""}
            elif cur_doc in ("SCH_PAGE", "SCH", "SCHEMATIC"):
                cur_sheet = {
                    "title": f"Sheet_{len(raw_sheets) + 1}",
                    "ydir": "",
                    "comps": {},
                    "attrs": collections.defaultdict(dict),
                    "lines": [],  # (x1, y1, x2, y2, lineGroup)
                    "wire_nets": {},  # wire_id -> (net_name, visible, x, y)
                    "standalone_labels": [],  # (x, y, text)
                    "junctions": [],
                    "rects": [],
                }
                raw_sheets.append(cur_sheet)
            continue

        if cur_doc == "DEVICE" and cur_uuid in devices:
            dev = devices[cur_uuid]
            if t == "META":
                dev["title"] = str(pj.get("title") or "")
                attrs = pj.get("attributes")
                if isinstance(attrs, dict):
                    if attrs.get("Symbol"):
                        dev["symbol"] = str(attrs["Symbol"]).strip()
                    if attrs.get("Value"):
                        dev["value"] = str(attrs["Value"]).strip()
                    if attrs.get("Manufacturer Part") or attrs.get("MPN"):
                        dev["mpn"] = str(attrs.get("Manufacturer Part") or attrs.get("MPN") or "").strip()
            elif t == "ATTR":
                k, v = str(pj.get("key") or ""), str(pj.get("value") or "").strip()
                if k == "Symbol" and v:
                    dev["symbol"] = v
                elif k == "Value" and v:
                    dev["value"] = v
                elif k in ("Manufacturer Part", "MPN") and v:
                    dev["mpn"] = v

        elif cur_doc == "SYMBOL" and cur_uuid in symbols:
            sym = symbols[cur_uuid]
            if t == "META":
                sym["title"] = str(pj.get("title") or "")
                continue
            if t == "ATTR":
                k = str(pj.get("key") or "")
                v = str(pj.get("value") or "").strip() if pj.get("value") is not None else ""
                pid = str(pj.get("parentId") or "")
                if k == "Global Net Name" and v:
                    sym["global_net"] = v
                    continue
                if k == "Symbol" and v and not sym["title"]:
                    sym["title"] = v
                if not pid or k not in ("Pin Name", "Pin Number", "Pin Type"):
                    continue
                part_id = str(pj.get("partId") or sym.get("default_part") or "_default")
                if part_id not in sym["parts"]:
                    sym["parts"][part_id] = _new_part()
                    if sym["default_part"] is None:
                        sym["default_part"] = part_id
                sym["parts"][part_id]["pin_attrs"][pid][k] = v
                continue
            if t not in ("PART", "RECT", "POLY", "CIRCLE", "PIN"):
                continue
            part_id = str(pj.get("partId") or (hj.get("id") if t == "PART" else "") or sym.get("default_part") or "_default")
            if part_id not in sym["parts"]:
                sym["parts"][part_id] = _new_part()
                if sym["default_part"] is None:
                    sym["default_part"] = part_id
            part = sym["parts"][part_id]
            if t == "PART":
                bb = pj.get("BBOX")
                if isinstance(bb, list) and len(bb) == 4:
                    part["bbox"] = [_f(x) for x in bb]
            elif t == "RECT":
                part["gfx_pts"].extend([(_f(pj.get("dotX1")), _f(pj.get("dotY1"))), (_f(pj.get("dotX2")), _f(pj.get("dotY2")))])
            elif t == "POLY":
                pts = pj.get("points")
                if isinstance(pts, list):
                    for pt in pts:
                        if isinstance(pt, dict) and "x" in pt and "y" in pt:
                            part["gfx_pts"].append((_f(pt["x"]), _f(pt["y"])))
            elif t == "CIRCLE":
                ccx, ccy, cr = _f(pj.get("centerX")), _f(pj.get("centerY")), abs(_f(pj.get("radius")))
                part["gfx_pts"].extend([(ccx - cr, ccy - cr), (ccx + cr, ccy + cr)])
            elif t == "PIN":
                pid = str(hj.get("id") or "")
                if pid and pj.get("x") is not None and pj.get("y") is not None:
                    part["pins"][pid] = (
                        _f(pj.get("x")), _f(pj.get("y")), _f(pj.get("length"), 10.0), _f(pj.get("rotation"), 0.0)
                    )

        elif cur_sheet is not None:
            if t == "META" and pj.get("title"):
                cur_sheet["title"] = str(pj["title"])
            elif t == "CANVAS":
                yd = str(pj.get("yAxisDirection") or "").strip().lower()
                if yd:
                    cur_sheet["ydir"] = yd
            elif t == "COMPONENT":
                cid = str(hj.get("id") or "")
                if cid:
                    cur_sheet["comps"][cid] = {
                        "x": _f(pj.get("x")),
                        "y": _f(pj.get("y")),
                        "rot": _f(pj.get("rotation")),
                        "mirror": bool(pj.get("isMirror")),
                        "partId": str(pj.get("partId") or ""),
                    }
            elif t == "ATTR":
                pid = str(pj.get("parentId") or "")
                k = str(pj.get("key") or "")
                v = str(pj.get("value") or "").strip() if pj.get("value") is not None else ""
                if pid and k:
                    if v or k not in cur_sheet["attrs"][pid]:
                        cur_sheet["attrs"][pid][k] = v
                if k == "NET" and v:
                    vis = pj.get("valueVisible")
                    ax = _f(pj.get("x")) if pj.get("x") is not None else None
                    ay = _f(pj.get("y")) if pj.get("y") is not None else None
                    if pid:
                        prev = cur_sheet["wire_nets"].get(pid)
                        # Prefer visible NET attribute if multiple exist for same wire
                        if prev is None or (vis is True and prev[1] is not True):
                            cur_sheet["wire_nets"][pid] = (v, vis, ax, ay)
                    elif ax is not None and ay is not None:
                        cur_sheet["standalone_labels"].append((ax, ay, v))
            elif t == "LINE":
                cur_sheet["lines"].append((
                    _f(pj.get("startX")), _f(pj.get("startY")),
                    _f(pj.get("endX")), _f(pj.get("endY")),
                    str(pj.get("lineGroup") or ""),
                ))
            elif t == "JUNCTION":
                if pj.get("x") is not None and pj.get("y") is not None:
                    cur_sheet["junctions"].append((_f(pj.get("x")), _f(pj.get("y"))))
            elif t == "RECT":
                if pj.get("dotX1") is not None and pj.get("dotX2") is not None:
                    cur_sheet["rects"].append((
                        _f(pj.get("dotX1")), _f(pj.get("dotY1")),
                        _f(pj.get("dotX2")), _f(pj.get("dotY2")),
                    ))

    def _resolve_sym_part(amap: Dict[str, str], comp: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        dev = devices.get(amap.get("Device", ""), {})
        su = amap.get("Symbol") or dev.get("symbol") or ""
        sym = symbols.get(su)
        if not sym or not sym["parts"]:
            return None, None
        pid = comp.get("partId") or ""
        if pid in sym["parts"]:
            return sym, sym["parts"][pid]
        if "." in pid:
            suf = "." + pid.split(".")[-1]
            for pk, pv in sym["parts"].items():
                if pk.endswith(suf):
                    return sym, pv
        dp = sym.get("default_part")
        return sym, sym["parts"].get(dp) or next(iter(sym["parts"].values()))

    def _is_border(amap: Dict[str, str], sym: Dict[str, Any], part: Dict[str, Any]) -> bool:
        des = amap.get("Designator") or ""
        if des.upper().startswith("BORDER") or amap.get("Border") == "1" or "Page Size" in amap:
            return True
        st_low = (sym.get("title") or "").lower()
        if any(k in st_low for k in ("sheet-symbol", "border", "sheet_frame", "titleblock", "drawing_frame")):
            return True
        b = part.get("bbox")
        if b and (abs(b[2] - b[0]) > 1050 or abs(b[3] - b[1]) > 720):
            return True
        return False

    out_sheets: List[SchSheetData] = []
    for sh_idx, sh in enumerate(raw_sheets, 1):
        if len(sh["lines"]) < 5 or len(sh["comps"]) < 5:
            continue
        # Empirically proven Y-axis convention:
        #   - epro2 (.epru): Y-DOWN (unless CANVAS explicitly says yAxisDirection=='up')
        #   - eprj3 (.esch2) & epro (v2): Y-UP (unless CANVAS explicitly says yAxisDirection=='down')
        if sh["ydir"] == "up":
            is_y_down = False
        elif sh["ydir"] == "down":
            is_y_down = True
        else:
            is_y_down = (fmt == "epro2")

        xs_all: List[float] = []
        ys_all: List[float] = []
        for x1, y1, x2, y2, _ in sh["lines"]:
            xs_all.extend((x1, x2))
            ys_all.extend((y1, y2))
        for cid, c in sh["comps"].items():
            amap = sh["attrs"].get(cid, {})
            sym, part = _resolve_sym_part(amap, c)
            if not sym or not part or _is_border(amap, sym, part):
                continue
            xs_all.append(c["x"])
            ys_all.append(c["y"])
        if not xs_all:
            continue
        min_x, max_x = min(xs_all), max(xs_all)
        min_y, max_y = min(ys_all), max(ys_all)

        def to_mm(x_u: float, y_u: float) -> Tuple[float, float]:
            xm = (x_u - min_x) * SCH_UNIT_MM + 10.0
            ym = ((y_u - min_y) if is_y_down else (max_y - y_u)) * SCH_UNIT_MM + 10.0
            return round(xm, 3), round(ym, 3)

        wire_segs: List[Tuple[float, float, float, float]] = []
        wire_group_rep: Dict[str, Tuple[float, float]] = {}
        wire_pt_counts: Dict[Tuple[int, int], int] = collections.Counter()
        for x1, y1, x2, y2, lg in sh["lines"]:
            sx1, sy1 = to_mm(x1, y1)
            sx2, sy2 = to_mm(x2, y2)
            if abs(sx2 - sx1) < 1e-3 and abs(sy2 - sy1) < 1e-3:
                continue
            wire_segs.append((sx1, sy1, sx2, sy2))
            wire_pt_counts[_q(sx1, sy1)] += 1
            wire_pt_counts[_q(sx2, sy2)] += 1
            if lg and lg not in wire_group_rep:
                wire_group_rep[lg] = (sx1, sy1)

        junctions: List[Tuple[float, float]] = [to_mm(jx, jy) for jx, jy in sh["junctions"]]
        junctions.extend((qx / 20.0, qy / 20.0) for (qx, qy), cnt in wire_pt_counts.items() if cnt >= 3)

        labels: List[SchLabelInst] = []
        extra_wire_net_hints: List[Tuple[Tuple[float, float], str]] = []
        for wid, (net_txt, vis, ax, ay) in sh["wire_nets"].items():
            rep_pt = wire_group_rep.get(wid)
            if rep_pt is None:
                continue
            canon = _canonical_net_name(net_txt)
            if not canon:
                continue
            if vis is True:
                lx, ly = to_mm(ax, ay) if (ax is not None and ay is not None) else rep_pt
                # Ensure label attaches to its wire cluster even if text was offset slightly from wire
                tw = max(2.5, len(canon) * 1.1)
                labels.append(
                    SchLabelInst(
                        kind="label",
                        text=canon,
                        x_mm=rep_pt[0],
                        y_mm=rep_pt[1],
                        rot_deg=0.0,
                        text_bbox=(lx, ly - 1.5, lx + tw, ly + 0.3),
                    )
                )
            else:
                extra_wire_net_hints.append((rep_pt, canon))

        for ax, ay, txt in sh["standalone_labels"]:
            canon = _canonical_net_name(txt)
            if canon:
                lx, ly = to_mm(ax, ay)
                tw = max(2.5, len(canon) * 1.1)
                labels.append(
                    SchLabelInst(
                        kind="label",
                        text=canon,
                        x_mm=lx,
                        y_mm=ly,
                        rot_deg=0.0,
                        text_bbox=(lx, ly - 1.5, lx + tw, ly + 0.3),
                    )
                )

        block_rects: List[Tuple[float, float, float, float]] = []
        for rx1, ry1, rx2, ry2 in sh["rects"]:
            ax, ay = to_mm(rx1, ry1)
            bx, by = to_mm(rx2, ry2)
            x0, x1 = min(ax, bx), max(ax, bx)
            y0, y1 = min(ay, by), max(ay, by)
            if (x1 - x0) >= 25.0 and (y1 - y0) >= 20.0:
                block_rects.append((x0, y0, x1, y1))

        components: List[SchCompInst] = []
        power_symbols: List[SchPowerInst] = []
        seen_iids: Dict[str, int] = collections.Counter()

        for cid, c in sh["comps"].items():
            amap = sh["attrs"].get(cid, {})
            sym, part = _resolve_sym_part(amap, c)
            if not sym or not part or _is_border(amap, sym, part):
                continue

            cx, cy, rot, mir = c["x"], c["y"], c["rot"], c["mirror"]
            des = str(amap.get("Designator") or "").strip()

            # Components WITHOUT Designator -> Power/GND symbol or NetPort label!
            if not des:
                st_title = sym.get("title") or ""
                fallback_gn = ""
                if "-" in st_title and any(st_title.lower().startswith(p) for p in ("ground-", "power-", "gnd-", "vcc-")):
                    fallback_gn = st_title.split("-", 1)[1]
                gnet = amap.get("Name") or amap.get("NET") or sym.get("global_net") or fallback_gn
                gnet = str(gnet or "").strip()
                if not gnet:
                    continue
                # Pin tip is exact wire attachment point
                if part["pins"]:
                    plx, ply, plen, prot = next(iter(part["pins"].values()))
                    px_u, py_u = _jlc_xform(cx, cy, rot, mir, plx, ply, is_y_down)
                    p_in_rad = math.radians(-prot if is_y_down else prot)
                    ex_u, ey_u = _jlc_xform(cx, cy, rot, mir, plx + plen * math.cos(p_in_rad), ply + plen * math.sin(p_in_rad), is_y_down)
                    px_m, py_m = to_mm(px_u, py_u)
                    ex_m, ey_m = to_mm(ex_u, ey_u)
                    ddx, ddy = ex_m - px_m, ey_m - py_m
                    dlen = math.hypot(ddx, ddy)
                    ddx, ddy = (ddx / dlen, ddy / dlen) if dlen > 1e-4 else (0.0, 0.0)
                else:
                    px_m, py_m = to_mm(cx, cy)
                    ddx, ddy = 0.0, 0.0
                is_p, is_g, is_neg = classify_net(gnet)
                is_pwr_obj = (
                    is_p or is_g or is_neg
                    or any(k in st_title.lower() for k in ("ground", "power", "gnd", "vcc", "supply", "vss", "rail"))
                )
                if is_pwr_obj:
                    if ddx == 0.0 and ddy == 0.0:
                        ddy = 1.0 if (is_g or is_neg) else -1.0
                    power_symbols.append(
                        SchPowerInst(
                            lib_id=st_title or ("power:" + gnet),
                            ref="#PWR",
                            value=gnet,
                            is_power=is_p,
                            is_gnd=is_g,
                            is_neg_rail=is_neg,
                            is_pwr_flag=False,
                            x_mm=px_m,
                            y_mm=py_m,
                            rot_deg=float(rot % 360.0),
                            mirror="y" if mir else None,
                            dir_dx=round(ddx, 4),
                            dir_dy=round(ddy, 4),
                            text_bbox=(px_m - 1.5, py_m - 1.0, px_m + 1.5, py_m + 1.0),
                        )
                    )
                else:
                    canon = _canonical_net_name(gnet)
                    if canon:
                        tw = max(2.5, len(canon) * 1.1)
                        labels.append(
                            SchLabelInst(
                                kind="global_label",
                                text=canon,
                                x_mm=px_m,
                                y_mm=py_m,
                                rot_deg=float(rot % 360.0),
                                text_bbox=(px_m, py_m - 1.5, px_m + tw, py_m + 0.3),
                            )
                        )
                continue

            # Regular electrical component
            if des.startswith("#") or "?" in des or des.upper().startswith(("FID", "MH", "BORDER")):
                continue
            if not part["pins"]:
                continue

            dev = devices.get(amap.get("Device", ""), {})
            raw_val = amap.get("Value") or amap.get("Name") or ""
            if raw_val.startswith("={") or raw_val.startswith("${"):
                raw_val = ""
            value = str(raw_val or dev.get("value") or dev.get("mpn") or dev.get("title") or "").strip()
            vlow = value.lower()
            if vlow in ("dnp", "dni", "no_populate", "not populated") or vlow.startswith(("dnp_", "dni_")):
                continue
            lib_id = str(sym.get("title") or dev.get("title") or amap.get("Footprint") or "").strip()

            # Compute body bbox in lib Y-up mm (from part graphic primitives or BBOX)
            gpts = part["gfx_pts"]
            if gpts:
                gxs = [p[0] * SCH_UNIT_MM for p in gpts]
                gys = [(-p[1] if is_y_down else p[1]) * SCH_UNIT_MM for p in gpts]
                body_lib_bbox = (min(gxs), min(gys), max(gxs), max(gys))
            elif part["bbox"]:
                b = part["bbox"]
                bx0_l = min(b[0], b[2]) * SCH_UNIT_MM
                bx1_l = max(b[0], b[2]) * SCH_UNIT_MM
                by_a = (-b[1] if is_y_down else b[1]) * SCH_UNIT_MM
                by_b = (-b[3] if is_y_down else b[3]) * SCH_UNIT_MM
                body_lib_bbox = (bx0_l, min(by_a, by_b), bx1_l, max(by_a, by_b))
            else:
                lxs = [p[0] * SCH_UNIT_MM for p in part["pins"].values()]
                lys = [(-p[1] if is_y_down else p[1]) * SCH_UNIT_MM for p in part["pins"].values()]
                body_lib_bbox = (min(lxs) - 1.27, min(lys) - 1.27, max(lxs) + 1.27, max(lys) + 1.27)

            bcx_lib = 0.5 * (body_lib_bbox[0] + body_lib_bbox[2])
            bcy_lib = 0.5 * (body_lib_bbox[1] + body_lib_bbox[3])

            is_multi = len(part["pins"]) >= 3
            cat_pre = classify_sch_component(des, value, lib_id, len(part["pins"]))
            # EasyEDA Pro defaults unconfigured symbol pins to Pin Type='IN' (150:1 IN/OUT bias).
            # Only trust 'IN' when the symbol actually differentiates electrical types across its pins!
            raw_ptypes = {
                JLC_ELEC_MAP.get(str(part["pin_attrs"].get(pid, {}).get("Pin Type") or "").strip().lower(), "passive")
                for pid in part["pins"]
            }
            all_default_in = (raw_ptypes <= {"input", "passive"}) and ("input" in raw_ptypes) and (len(part["pins"]) >= 2)
            sheet_pins: List[SchPinInst] = []
            seen_pnums: Set[str] = set()
            for pi_idx, (pid, (plx, ply, plen, prot)) in enumerate(part["pins"].items()):
                pat = part["pin_attrs"].get(pid, {})
                pnum = str(pat.get("Pin Number") or "").strip()
                if not pnum:
                    pnum = str(pi_idx + 1)
                if pnum in seen_pnums:
                    continue
                seen_pnums.add(pnum)
                pname = str(pat.get("Pin Name") or "").strip()
                raw_etype = JLC_ELEC_MAP.get(str(pat.get("Pin Type") or "").strip().lower(), "passive")
                if (not is_multi and cat_pre in ("R", "C", "L", "FB", "SW", "XTAL", "TVS")) or (all_default_in and raw_etype == "input"):
                    raw_etype = "passive"
                elec_type = _infer_elec_from_name(raw_etype, pname, is_multi)

                # Sheet-space wire tip (start) and inward body point (end)
                px_u, py_u = _jlc_xform(cx, cy, rot, mir, plx, ply, is_y_down)
                p_in_rad = math.radians(-prot if is_y_down else prot)
                plen_eff = max(plen, 5.0)
                ex_u, ey_u = _jlc_xform(
                    cx, cy, rot, mir,
                    plx + plen_eff * math.cos(p_in_rad),
                    ply + plen_eff * math.sin(p_in_rad),
                    is_y_down,
                )
                px_m, py_m = to_mm(px_u, py_u)
                ex_m, ey_m = to_mm(ex_u, ey_u)
                # Outward vector in sheet Y-down space points from body-end -> wire-tip!
                odx_s, ody_s = px_m - ex_m, py_m - ey_m
                olen_s = math.hypot(odx_s, ody_s)
                if olen_s > 1e-4:
                    odx_s, ody_s = round(odx_s / olen_s, 4), round(ody_s / olen_s, 4)
                else:
                    odx_s, ody_s = -1.0, 0.0

                # Lib Y-up coordinates & outward unit vector
                lib_lx = round(plx * SCH_UNIT_MM, 3)
                lib_ly = round((-ply if is_y_down else ply) * SCH_UNIT_MM, 3)
                # Algebra verified: in both Y-up & Y-down (flipped to Y-up), inward is (cos(prot), sin(prot)) -> outward is (-cos, -sin)
                lib_ox = round(-math.cos(math.radians(prot)), 4)
                lib_oy = round(-math.sin(math.radians(prot)), 4)
                # Sanity check against body center (exact same as sch_parser._compute_lib_outward_vec)
                dx_c = lib_lx - bcx_lib
                dy_c = lib_ly - bcy_lib
                if (dx_c * lib_ox + dy_c * lib_oy) < -0.5 and math.hypot(dx_c, dy_c) > 1.0:
                    if abs(dx_c) >= abs(dy_c):
                        lib_ox, lib_oy = (-1.0 if dx_c < 0 else 1.0), 0.0
                    else:
                        lib_ox, lib_oy = 0.0, (-1.0 if dy_c < 0 else 1.0)

                sheet_pins.append(
                    SchPinInst(
                        number=pnum,
                        name=pname,
                        elec_type=elec_type,
                        x_mm=px_m,
                        y_mm=py_m,
                        out_dx=odx_s,
                        out_dy=ody_s,
                        lib_lx=lib_lx,
                        lib_ly=lib_ly,
                        lib_out_dx=lib_ox,
                        lib_out_dy=lib_oy,
                    )
                )

            if not sheet_pins:
                continue

            # Sheet-space body bbox & full bbox
            bx0_u, by0_u = body_lib_bbox[0] / SCH_UNIT_MM, body_lib_bbox[1] / SCH_UNIT_MM
            bx1_u, by1_u = body_lib_bbox[2] / SCH_UNIT_MM, body_lib_bbox[3] / SCH_UNIT_MM
            if is_y_down:
                by0_u, by1_u = -by1_u, -by0_u
            scorners = [to_mm(*_jlc_xform(cx, cy, rot, mir, x, y, is_y_down)) for x in (bx0_u, bx1_u) for y in (by0_u, by1_u)]
            s_bx0 = round(min(p[0] for p in scorners), 3)
            s_by0 = round(min(p[1] for p in scorners), 3)
            s_bx1 = round(max(p[0] for p in scorners), 3)
            s_by1 = round(max(p[1] for p in scorners), 3)
            body_bbox_s = (s_bx0, s_by0, s_bx1, s_by1)
            full_bbox_s = (
                round(min(s_bx0, min(sp.x_mm for sp in sheet_pins)), 3),
                round(min(s_by0, min(sp.y_mm for sp in sheet_pins)), 3),
                round(max(s_bx1, max(sp.x_mm for sp in sheet_pins)), 3),
                round(max(s_by1, max(sp.y_mm for sp in sheet_pins)), 3),
            )

            lib_w, lib_h, pin_side_fracs, pin_elec_fracs, pin_span_mm, body_thick = _finalize_comp_lib_metrics(
                sheet_pins, body_lib_bbox
            )
            cat = classify_sch_component(des, value, lib_id, len(sheet_pins))
            val_feats = parse_sch_value_features(cat, value)
            is_pol = is_polarized_component(cat, value, lib_id)

            is_multi_unit = sum(1 for p in sym["parts"].values() if p["pins"]) > 1
            seen_iids[des] += 1
            iid = des if seen_iids[des] == 1 else f"{des}#{seen_iids[des]}"
            cx_m, cy_m = to_mm(cx, cy)
            # Center x_mm, y_mm on body center (just like KiCad symbols)
            cx_m = round(0.5 * (s_bx0 + s_bx1), 3)
            cy_m = round(0.5 * (s_by0 + s_by1), 3)

            components.append(
                SchCompInst(
                    idx=len(components),
                    instance_id=iid,
                    ref=des,
                    value=value,
                    lib_id=lib_id,
                    category=cat,
                    unit=1,
                    x_mm=cx_m,
                    y_mm=cy_m,
                    rot_deg=float(int(round(rot)) % 360),
                    mirror="y" if mir else None,
                    is_multi_unit=is_multi_unit,
                    is_polarized=is_pol,
                    val_feats=val_feats,
                    body_bbox=body_bbox_s,
                    full_bbox=full_bbox_s,
                    ref_text_bbox=None,
                    val_text_bbox=None,
                    pins=sheet_pins,
                    lib_body_w_mm=lib_w,
                    lib_body_h_mm=lib_h,
                    lib_pin_side_fracs=pin_side_fracs,
                    lib_pin_elec_fracs=pin_elec_fracs,
                    pin_span_mm=pin_span_mm,
                    body_thickness_mm=body_thick,
                )
            )

        if len(components) < 5:
            continue

        nets = _build_wire_clusters_and_nets(
            components=components,
            power_symbols=power_symbols,
            labels=labels,
            wire_segs=wire_segs,
            junctions=junctions,
            extra_wire_net_hints=extra_wire_net_hints,
            snap_tol_q=2,
        )

        # Assign block_id if block_rects exist
        for comp in components:
            best_area = 1e18
            best_bid = -1
            for bi, (rx0, ry0, rx1, ry1) in enumerate(block_rects):
                if rx0 - 2.0 <= comp.x_mm <= rx1 + 2.0 and ry0 - 2.0 <= comp.y_mm <= ry1 + 2.0:
                    area = (rx1 - rx0) * (ry1 - ry0)
                    if area < best_area:
                        best_area = area
                        best_bid = bi
            comp.block_id = best_bid

        out_sheets.append(
            SchSheetData(
                path=f"jlc://{board_id}/{sh['title']}#{sh_idx}",
                paper_w_mm=round(max(210.0, (max_x - min_x) * SCH_UNIT_MM + 20.0), 2),
                paper_h_mm=round(max(148.0, (max_y - min_y) * SCH_UNIT_MM + 20.0), 2),
                components=components,
                power_symbols=power_symbols,
                labels=labels,
                wire_segs=wire_segs,
                junctions=junctions,
                no_connects=[],
                block_rects=block_rects,
                subsheet_rects=[],
                nets=nets,
                raw_tree=None,
            )
        )
    return out_sheets


# ===========================================================================
# 3. EXTRACTION PIPELINE + REPO-DISJOINT SPLIT + PARITY AUDIT + ZERO-SHOT EVAL
# ===========================================================================

def repo_disjoint_split(
    items: List[Dict[str, Any]], val_frac: float = 0.15, seed: int = SEED
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    repos = sorted({_norm_repo(x.get("repo", "")) for x in items if _norm_repo(x.get("repo", ""))})
    rng = random.Random(seed)
    rng.shuffle(repos)
    n_val = max(1, int(round(len(repos) * val_frac)))
    val_set = set(repos[:n_val])
    tr, va = [], []
    for x in items:
        rp = _norm_repo(x.get("repo", ""))
        it = dict(x)
        if rp in val_set:
            it["split"] = "val"
            va.append(it)
        else:
            it["split"] = "train"
            tr.append(it)
    return tr, va, sorted(val_set)


def extract_ad26_all(
    kicad_repos: Set[str],
    kicad_val_test_fps: Set[str],
    flawed_bids: Set[str],
    gold_bids: Dict[str, float],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    t0 = time.time()
    prov = _load_ad_provenance()
    stats = collections.Counter()
    seen_fps: Set[str] = set()
    seen_graph_fps: Set[str] = set()
    items: List[Dict[str, Any]] = []

    folders = sorted(p for p in AD_EXPORTS_DIR.iterdir() if p.is_dir())
    for b_idx, folder in enumerate(folders, 1):
        bid = folder.name
        sch_p = folder / "ad26_sch_geometry.json"
        if not sch_p.is_file():
            stats["missing_sch"] += 1
            continue
        if bid.lower() in flawed_bids:
            stats["codex_flawed_board"] += 1
            continue
        repo, lic = prov.get(bid, ("", ""))
        nrepo = _norm_repo(repo)
        if not nrepo:
            stats["missing_repo"] += 1
            continue
        if nrepo in kicad_repos:
            stats["kicad_repo_locked"] += 1
            continue
        if lic and lic.strip().lower() not in PERMISSIVE_LICENSES:
            stats["non_permissive_license"] += 1
            continue
        try:
            sj = json.loads(sch_p.read_text(encoding="utf-8-sig", errors="replace"))
        except Exception:
            stats["json_error"] += 1
            continue
        if str(sj.get("geometry_source") or "") != "AD26_SCHSERVER_NATIVE_V2":
            stats["not_v2"] += 1
            continue

        ir_by_sh, ir_by_ref = _load_ad_ir_lookup(folder / "ad26_compiled_ir.json")
        is_gold = bid.lower() in gold_bids
        sch_grade = float(gold_bids.get(bid.lower(), 0.0))

        for s_idx, sh_raw in enumerate(sj.get("sheets") or [], 1):
            stats["sheets_scanned"] += 1
            syms = sh_raw.get("symbols") or []
            wires = sh_raw.get("wires") or []
            n_pins = sum(len(s.get("pins") or []) for s in syms)
            if len(syms) < 8 or len(wires) < 10 or n_pins < 16:
                stats["below_v2_thresh"] += 1
                continue
            sh_file = str(sh_raw.get("file") or f"sheet_{s_idx}.SchDoc")
            sname = Path(sh_file).name.lower()
            sh_data = adapt_ad26_sheet(sh_raw, ir_by_sh.get(sname, {}), ir_by_ref, f"ad26://{bid}/{Path(sh_file).name}")
            if sh_data is None:
                stats["adapt_none"] += 1
                continue
            ok, reason = _sheet_passes_sanity(sh_data, max_nodes=360)
            if not ok:
                stats[f"sanity_{reason}"] += 1
                continue
            sfp = _sheet_struct_fp(sh_data)
            if sfp in seen_fps:
                stats["dup_sheet_fp"] += 1
                continue
            g = build_layout_graph_from_sheet(sh_data, split="train", board_id=bid, repo=nrepo, include_targets=True)
            gfp = _graph_struct_fp(g)
            if gfp in kicad_val_test_fps or gfp in seen_graph_fps:
                stats["dup_graph_fp"] += 1
                continue
            seen_fps.add(sfp)
            seen_graph_fps.add(gfp)
            g["cad"] = "ad26"
            g["license"] = lic
            g["codex_sch_gold"] = bool(is_gold)
            g["codex_sch_grade"] = round(sch_grade, 3)
            items.append(g)
            stats["kept_sheets"] += 1

        if b_idx % 400 == 0 or b_idx == len(folders):
            print(f"[AD26 {b_idx}/{len(folders)}] kept={len(items)} dup={stats['dup_sheet_fp']+stats['dup_graph_fp']} ({time.time()-t0:.1f}s)", flush=True)

    return items, dict(stats)


def extract_jlc_all(
    kicad_repos: Set[str],
    ad_repos: Set[str],
    kicad_val_test_fps: Set[str],
    flawed_bids: Set[str],
    gold_bids: Dict[str, float],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    t0 = time.time()
    qman = json.loads(JLC_MANIFEST.read_text(encoding="utf-8"))["boards"]
    res_map: Dict[str, Dict[str, Any]] = {}
    with JLC_CLONE_RESULTS.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                res_map[r["board_id"]] = r
            except Exception:
                continue

    stats = collections.Counter()
    seen_fps: Set[str] = set()
    seen_graph_fps: Set[str] = set()
    items: List[Dict[str, Any]] = []

    # Candidate boards: all accepted boards in jlc_v1_quality_manifest (includes newly harvested oshw_*!)
    # PLUS any additional permissive-licensed non-fixture oshw_* / epro2 / eprj3 / epro boards from clone_v2_results
    # that have schematics (excluding rejected/flawed manifest boards).
    rejected_src_ids = {
        str(q.get("source_board_id") or "")
        for q in qman.values()
        if not q.get("accepted")
    }
    board_jobs: List[Tuple[str, str, str, Dict[str, Any]]] = []  # (bid, repo, lic, rec)
    covered_src_ids: Set[str] = set()

    for bid, q in sorted(qman.items()):
        if not q.get("accepted"):
            stats["manifest_not_accepted"] += 1
            continue
        src_id = str(q.get("source_board_id") or "")
        rec = res_map.get(src_id)
        if not rec:
            stats["missing_clone_rec"] += 1
            continue
        covered_src_ids.add(src_id)
        board_jobs.append((bid, str(q.get("repo") or rec.get("repo") or ""), str(q.get("license") or rec.get("license") or ""), rec))

    # Also include permissive-licensed schematic-bearing boards from clone_v2_results not in manifest (e.g. SCH-only projects)
    for src_id, rec in sorted(res_map.items()):
        if src_id in covered_src_ids or src_id in rejected_src_ids:
            continue
        if rec.get("status") != "ok":
            continue
        if rec.get("format") not in ("epro2", "eprj3", "epro"):
            continue
        if rec.get("license_group") != "ok":
            continue
        repo = str(rec.get("repo") or "")
        if AGENT_FIXTURE_REPO_RE.search(repo):
            stats["fixture_repo_skipped"] += 1
            continue
        bid_clean = "jlc_extra_" + re.sub(r"[^A-Za-z0-9_]+", "_", src_id)[:48] + "_" + hashlib.sha1(src_id.encode("utf-8")).hexdigest()[:6]
        board_jobs.append((bid_clean, repo, str(rec.get("license") or ""), rec))

    print(f"[JLC] total candidate boards: {len(board_jobs)} (manifest_accepted={len(covered_src_ids)}, extra_ok={len(board_jobs)-len(covered_src_ids)})", flush=True)

    for idx, (bid, repo, lic, rec) in enumerate(board_jobs, 1):
        if bid.lower() in flawed_bids:
            stats["codex_flawed_board"] += 1
            continue
        nrepo = _norm_repo(repo)
        if not nrepo:
            stats["missing_repo"] += 1
            continue
        if nrepo in kicad_repos:
            stats["kicad_repo_locked"] += 1
            continue
        if nrepo in ad_repos:
            stats["ad_repo_overlap"] += 1
            continue
        if AGENT_FIXTURE_REPO_RE.search(nrepo):
            stats["fixture_repo_skipped"] += 1
            continue
        if lic and lic.strip().lower() not in PERMISSIVE_LICENSES:
            stats["non_permissive_license"] += 1
            continue

        lines, eff_fmt = _load_jlc_v3_lines(rec)
        if not lines:
            stats["no_v3_lines"] += 1
            continue
        sheets = parse_jlc_v3_to_sch_sheets(lines, eff_fmt, bid)
        if not sheets:
            stats["no_parsed_sheets"] += 1
            continue

        is_gold = bid.lower() in gold_bids
        sch_grade = float(gold_bids.get(bid.lower(), 0.0))

        for sh_data in sheets:
            stats["sheets_scanned"] += 1
            ok, reason = _sheet_passes_sanity(sh_data, max_nodes=360)
            if not ok:
                stats[f"sanity_{reason}"] += 1
                continue
            sfp = _sheet_struct_fp(sh_data)
            if sfp in seen_fps:
                stats["dup_sheet_fp"] += 1
                continue
            g = build_layout_graph_from_sheet(sh_data, split="train", board_id=bid, repo=nrepo, include_targets=True)
            gfp = _graph_struct_fp(g)
            if gfp in kicad_val_test_fps or gfp in seen_graph_fps:
                stats["dup_graph_fp"] += 1
                continue
            seen_fps.add(sfp)
            seen_graph_fps.add(gfp)
            g["cad"] = "jlc"
            g["jlc_format"] = eff_fmt
            g["license"] = lic
            g["codex_sch_gold"] = bool(is_gold)
            g["codex_sch_grade"] = round(sch_grade, 3)
            items.append(g)
            stats["kept_sheets"] += 1
            stats[f"kept_fmt_{eff_fmt}"] += 1

        if idx % 100 == 0 or idx == len(board_jobs):
            print(f"[JLC {idx}/{len(board_jobs)}] kept={len(items)} dup={stats['dup_sheet_fp']+stats['dup_graph_fp']} ({time.time()-t0:.1f}s)", flush=True)

    return items, dict(stats)


def compute_split_parity_stats(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Comprehensive tensor, NaN/Inf, channel density, and target distribution audit."""
    nf_all = np.concatenate([x["node_feats"] for x in items], axis=0)
    psf_all = np.concatenate([x["pin_side_feats"] for x in items], axis=0)
    fl_all = np.concatenate([x["flow_target"] for x in items], axis=0)
    ax_all = np.concatenate([x["axis_target"] for x in items], axis=0)
    pol_all = np.concatenate([x["pol_target"] for x in items], axis=0)
    mir_all = np.concatenate([x["mir_target"] for x in items], axis=0)
    m2p_all = np.concatenate([x["is_2pin_mask"] for x in items], axis=0)
    np_all = np.concatenate([x["net_policy_target"] for x in items], axis=0)
    as_all = np.concatenate([x["attach_side_target"] for x in items], axis=0)
    sl_all = np.concatenate([x["slot_target"] for x in items], axis=0)

    nonfinite = 0
    for x in items:
        for k in ("node_feats", "pin_side_feats", "adj", "flow_target", "human_flow_target", "slot_target"):
            arr = x[k]
            if not np.all(np.isfinite(arr)):
                nonfinite += 1

    adj_dens = [0.0] * 8
    for x in items:
        a = x["adj"]
        n = a.shape[1]
        denom = max(1, n * n)
        for r in range(8):
            adj_dens[r] += float(np.sum(a[r] > 0.0)) / denom
    adj_dens = [round(v / max(1, len(items)), 5) for v in adj_dens]

    m2 = m2p_all > 0.5
    ax_2p = ax_all[m2] if np.any(m2) else ax_all
    pol_2p = pol_all[m2] if np.any(m2) else pol_all

    def _dist(arr: np.ndarray, n_cls: int) -> List[float]:
        cnt = np.bincount(arr.astype(np.int64), minlength=n_cls).astype(np.float64)
        return [round(float(v / max(1.0, cnt.sum())), 4) for v in cnt[:n_cls]]

    n_comps_list = [int(x["n_comps"]) for x in items]
    n_nets_list = [int(x["n_nets"]) for x in items]
    dpx_list = [int(len(x["dag_pairs_x"])) for x in items]
    dpy_list = [int(len(x["dag_pairs_y"])) for x in items]

    # Component vs Net sub-summaries
    comp_nf = np.concatenate([x["node_feats"][: int(x["n_comps"])] for x in items], axis=0)
    net_nf = np.concatenate([x["node_feats"][int(x["n_comps"]):] for x in items], axis=0)

    return {
        "n_sheets": len(items),
        "n_repos": len({_norm_repo(x.get("repo", "")) for x in items if x.get("repo")}),
        "nonfinite_tensors": nonfinite,
        "mean_n_comps": round(float(np.mean(n_comps_list)), 2),
        "mean_n_nets": round(float(np.mean(n_nets_list)), 2),
        "mean_dag_pairs_x": round(float(np.mean(dpx_list)), 1),
        "mean_dag_pairs_y": round(float(np.mean(dpy_list)), 1),
        "frac_2pin": round(float(np.mean(m2p_all)), 4),
        "frac_explicit_net_name": round(float(np.mean(net_nf[:, 38])), 4),
        "frac_pwr_net": round(float(np.mean(net_nf[:, 15])), 4),
        "frac_gnd_net": round(float(np.mean(net_nf[:, 16])), 4),
        "node_feats_summary": {
            "mean": round(float(nf_all.mean()), 4),
            "std": round(float(nf_all.std()), 4),
            "min": round(float(nf_all.min()), 4),
            "max": round(float(nf_all.max()), 4),
            "comp_cat_dist": [round(float(comp_nf[:, 2 + i].mean()), 4) for i in range(12)],
        },
        "pin_side_feats_summary": {
            "mean": round(float(psf_all.mean()), 4),
            "std": round(float(psf_all.std()), 4),
            "min": round(float(psf_all.min()), 4),
            "max": round(float(psf_all.max()), 4),
            "col_means": [round(float(psf_all[:, i].mean()), 4) for i in range(12)],
        },
        "adj_channel_densities": adj_dens,
        "flow_target_summary": {
            "mean_x": round(float(fl_all[:, 0].mean()), 4),
            "std_x": round(float(fl_all[:, 0].std()), 4),
            "mean_y": round(float(fl_all[:, 1].mean()), 4),
            "std_y": round(float(fl_all[:, 1].std()), 4),
        },
        "axis_target_all_dist": _dist(ax_all, 5),
        "axis_target_2pin_dist": _dist(ax_2p, 5),
        "pol_target_2pin_dist": _dist(pol_2p, 2),
        "mir_target_mean": round(float(mir_all.mean()), 4),
        "net_policy_dist": _dist(np_all, 3),
        "attach_side_dist": _dist(as_all, 4),
        "slot_target_offsets_mean": [round(float(sl_all[:, i].mean()), 4) for i in range(4, 8)],
    }


def eval_frozen_parent_zero_shot(
    kicad_val: List[Dict[str, Any]],
    ad_val: List[Dict[str, Any]],
    jlc_val: List[Dict[str, Any]],
    max_eval: int = 250,
) -> Dict[str, Any]:
    """Run frozen KiCad v3 parent checkpoint zero-shot on CPU over kicad_val, ad_val, jlc_val."""
    import torch
    from v3_src.sch_models import SchLayoutGPS
    from v3_src.train_sch_layout import (
        _compute_class_weights,
        compute_batch_loss,
        evaluate_layout,
        pack_layout_batch,
    )

    dev = torch.device("cpu")
    model = SchLayoutGPS().to(dev)
    ckpt = torch.load(PARENT_CKPT, map_location=dev, weights_only=False)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    kicad_tr = pickle.loads((KICAD_V3_DATA / "layout_v3_train.pkl").read_bytes())
    axis_w, net_w = _compute_class_weights(kicad_tr, dev)

    out: Dict[str, Any] = {}
    for name, items in (("kicad_val", kicad_val), ("ad_val", ad_val), ("jlc_val", jlc_val)):
        sub = items[:max_eval]
        metrics = evaluate_layout(model, sub, dev, batch_size=24)
        losses = []
        comp_losses = collections.defaultdict(list)
        with torch.no_grad():
            for i in range(0, len(sub), 24):
                ch = sub[i : i + 24]
                b = pack_layout_batch(ch, dev, include_targets=True)
                tot, parts = compute_batch_loss(model, b, axis_w, net_w, dev, lambda_dir=0.3)
                losses.append(float(tot.item()))
                for k, v in parts.items():
                    comp_losses[k].append(float(v))
        score = (
            0.32 * metrics["pin_axis_2pin_acc"]
            + 0.20 * metrics["net_policy_macro_f1"]
            + 0.28 * metrics["block_pair_auc"]
            + 0.20 * max(0.0, metrics["flow_spearman_rho"])
        )
        out[name] = {
            "n_eval": len(sub),
            "zero_shot_loss": round(float(np.mean(losses)) if losses else 0.0, 4),
            "loss_parts": {k: round(float(np.mean(vs)), 4) for k, vs in comp_losses.items()},
            "composite_score": round(score, 4),
            **metrics,
        }
        print(
            f"[ZERO-SHOT {name:10s} n={len(sub):3d}] loss={out[name]['zero_shot_loss']:.3f} "
            f"sc={score:.4f} | pin2p={metrics['pin_axis_2pin_acc']:.3f} pol={metrics['polarity_acc']:.3f} "
            f"netF1={metrics['net_policy_macro_f1']:.3f} blkAUC={metrics['block_pair_auc']:.3f} "
            f"rho={metrics['flow_spearman_rho']:.3f}(x={metrics['flow_rho_x']:.3f},y={metrics['flow_rho_y']:.3f}) "
            f"dag=({metrics['dag_pair_acc_x']:.3f},{metrics['dag_pair_acc_y']:.3f})",
            flush=True,
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--max-zero-shot", type=int, default=250)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    kicad_repos, kicad_vt_fps = _load_kicad_locked_repos_and_fps()
    flawed_bids, gold_bids = _load_codex_sch_audit()
    print(f"[Init] KiCad locked repos={len(kicad_repos)}, val/test fps={len(kicad_vt_fps)} | Codex sch_flawed={len(flawed_bids)}, sch_gold(>=3.65)={len(gold_bids)}", flush=True)

    # 1. Extract AD26
    ad_all, ad_stats = extract_ad26_all(kicad_repos, kicad_vt_fps, flawed_bids, gold_bids)
    ad_tr, ad_va, ad_val_repos = repo_disjoint_split(ad_all, val_frac=args.val_frac, seed=SEED)
    ad_all_repos = {_norm_repo(x["repo"]) for x in ad_all}

    # 2. Extract JLC Native Pro
    jlc_all, jlc_stats = extract_jlc_all(kicad_repos, ad_all_repos, kicad_vt_fps, flawed_bids, gold_bids)
    jlc_tr, jlc_va, jlc_val_repos = repo_disjoint_split(jlc_all, val_frac=args.val_frac, seed=SEED)
    jlc_all_repos = {_norm_repo(x["repo"]) for x in jlc_all}

    # 3. Hard anti-leakage assertions!
    ad_tr_r = {_norm_repo(x["repo"]) for x in ad_tr}
    ad_va_r = {_norm_repo(x["repo"]) for x in ad_va}
    jlc_tr_r = {_norm_repo(x["repo"]) for x in jlc_tr}
    jlc_va_r = {_norm_repo(x["repo"]) for x in jlc_va}

    assert len(ad_all_repos & kicad_repos) == 0, "LEAK: AD26 overlaps KiCad repos!"
    assert len(jlc_all_repos & kicad_repos) == 0, "LEAK: JLC overlaps KiCad repos!"
    assert len(jlc_all_repos & ad_all_repos) == 0, "LEAK: JLC overlaps AD26 repos!"
    assert len(ad_tr_r & ad_va_r) == 0, "LEAK: AD26 train/val repo overlap!"
    assert len(jlc_tr_r & jlc_va_r) == 0, "LEAK: JLC train/val repo overlap!"

    # 4. Save pickles
    for fname, data in (
        ("ad_draft_v3_train.pkl", ad_tr),
        ("ad_draft_v3_val.pkl", ad_va),
        ("jlc_draft_v3_train.pkl", jlc_tr),
        ("jlc_draft_v3_val.pkl", jlc_va),
    ):
        p = OUT_DIR / fname
        with p.open("wb") as fh:
            pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[Saved] {p.name}: {len(data)} sheets ({p.stat().st_size / 1e6:.2f} MB)", flush=True)

    # 5. Parity audit + frozen parent zero-shot eval on CPU
    kicad_val = pickle.loads((KICAD_V3_DATA / "layout_v3_val.pkl").read_bytes())
    parity = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": SEED,
        "anti_leakage": {
            "kicad_locked_repos": len(kicad_repos),
            "ad_kicad_overlap": 0,
            "jlc_kicad_overlap": 0,
            "jlc_ad_overlap": 0,
            "ad_train_val_repo_overlap": 0,
            "jlc_train_val_repo_overlap": 0,
        },
        "counts": {
            "ad_train": {"sheets": len(ad_tr), "repos": len(ad_tr_r), "codex_gold_sheets": sum(1 for x in ad_tr if x.get("codex_sch_gold"))},
            "ad_val": {"sheets": len(ad_va), "repos": len(ad_va_r), "codex_gold_sheets": sum(1 for x in ad_va if x.get("codex_sch_gold"))},
            "jlc_train": {"sheets": len(jlc_tr), "repos": len(jlc_tr_r), "codex_gold_sheets": sum(1 for x in jlc_tr if x.get("codex_sch_gold"))},
            "jlc_val": {"sheets": len(jlc_va), "repos": len(jlc_va_r), "codex_gold_sheets": sum(1 for x in jlc_va if x.get("codex_sch_gold"))},
        },
        "ad_extract_stats": ad_stats,
        "jlc_extract_stats": jlc_stats,
        "feature_parity": {
            "kicad_val": compute_split_parity_stats(kicad_val),
            "ad_val": compute_split_parity_stats(ad_va),
            "jlc_val": compute_split_parity_stats(jlc_va),
        },
        "zero_shot_parent_eval": eval_frozen_parent_zero_shot(kicad_val, ad_va, jlc_va, max_eval=args.max_zero_shot),
        "elapsed_s": round(time.time() - t0, 1),
    }

    rep_p = OUT_DIR / "draft_3cad_parity_report.json"
    rep_p.write_text(json.dumps(parity, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Parity report written to {rep_p} ({parity['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
