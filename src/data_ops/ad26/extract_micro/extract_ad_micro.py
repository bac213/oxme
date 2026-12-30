# -*- coding: utf-8 -*-
"""Extract AD26 native exports into the micro_v3 layout schema.

The extractor is intentionally self-contained at the orchestration level.  It
reuses the read-only schema/feature implementations from pcb-gnn-lab and
pcb-layout-gen-lab, while writing artifacts only below this directory.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

# Hard CPU-only contract.  This is set before importing torch or onnxruntime.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
ROOT = Path(r"E:\rwkk\tools")
EXPORTS = ROOT / "pcb-rag-judge-lab" / "altium_flagships" / "exports"
ALTIUM_ROOT = ROOT / "pcb-rag-judge-lab" / "altium_flagships"
TARGET_ROOT = ROOT / "pcb-foundation" / "data" / "unified" / "micro_v3_pack"
GNN_ROOT = ROOT / "pcb-gnn-lab"
LAYOUT_ROOT = ROOT / "pcb-layout-gen-lab"
PAIRING_ROOT = ROOT / "pcb-foundation" / "expansion" / "ad_expansion"

if str(LAYOUT_ROOT) not in sys.path:
    sys.path.insert(0, str(LAYOUT_ROOT))
if str(PAIRING_ROOT) not in sys.path:
    sys.path.insert(0, str(PAIRING_ROOT))

from src.common import load_gnn_lab_module  # noqa: E402
from src.layout_tensors import (  # noqa: E402
    compute_sample_input_hash,
    extract_canonical_layout_sample,
)
from ad_pairing import Board  # noqa: E402

S = load_gnn_lab_module("schema")
V = load_gnn_lab_module("schema_v2")
GF = load_gnn_lab_module("graph_features")
GF2 = load_gnn_lab_module("graph_features_v2")
AUTO = load_gnn_lab_module("auto_labeler")

SCHEMA_KEYS = [
    "board_id", "repo", "ic_ref", "family", "n_mov", "n_exit", "n_obs", "n_total",
    "anchor_hw", "node_feats_32", "node_type", "intrinsic_lw", "pad_span", "pin_xy",
    "pin_normal", "fixed_pose", "topo_feats", "flow_extra", "gnn_priors", "edges_u8",
    "y_gt", "z_gt", "anchor_layer", "pad_match_mode", "polarity_valid", "aux_pin_dot",
    "role_gt", "pairs", "chains", "chain_next_idx", "mov_refs", "split",
]

GATE_MIN_COMPS = 20
GATE_MIN_PADS = 60
GATE_MIN_OUTLINE_POINTS = 3
GATE_MIN_PARTS = 3
GATE_MAX_PARTS = 32
REQUIRED_PCB_SOURCES = {"AD26_PCBSERVER_NATIVE", "AD26_PCBSERVER_NATIVE_V2"}
REQUIRED_SCH_SOURCES = {"AD26_SCHSERVER_NATIVE", "AD26_SCHSERVER_NATIVE_V2"}

# These are the provenance records available on this machine.  The inventory
# covers the first AD batches, the catalog covers the explicitly catalogued
# boards, and the remaining names are the verified AD expansion mapping.
EXPLICIT_REPOS = {
    "helios_ld_harness": "pulp-bio/helios-r",
    "helios_ld_monitoring_decoupling": "pulp-bio/helios-r",
    "helios_ld_pulser": "pulp-bio/helios-r",
    "helios_ld_pulser_testboard": "pulp-bio/helios-r",
    "helios_ld_system_control": "pulp-bio/helios-r",
    "heron_acquisition_mit": "PA-OST-2023/heron-hardware",
    "heron_angle_sensor_mit": "PA-OST-2023/heron-hardware",
    "heron_mainboard_mit": "PA-OST-2023/heron-hardware",
    "heron_microphone_arm_mit": "PA-OST-2023/heron-hardware",
    "heron_microphone_mit": "PA-OST-2023/heron-hardware",
    "jetson_tx2_cam_adapter": "antmicro/jetson-tx2-deep-learning-platform",
    "limesdr_xtrx_rev5": "myriadrf/LimeSDR-XTRX",
    "odrive_v2_inverter": "odriverobotics/ODriveHardware",
    "odrive_v3": "odriverobotics/ODriveHardware",
    "riscv_fe310_module": "antmicro/riscv-badge-hw",
    "solar_bms_afe_1_0": "zbrozek/solarcar-batterypack",
    "solar_bms_afe_1_1": "zbrozek/solarcar-batterypack",
    "solar_bms_afe_tester_1_0": "zbrozek/solarcar-batterypack",
    "solar_bms_fan_breakout_1_0": "zbrozek/solarcar-batterypack",
    "solar_bms_main_1_0": "zbrozek/solarcar-batterypack",
    "solar_bms_main_1_1": "zbrozek/solarcar-batterypack",
    "solar_bms_tester_1_1": "zbrozek/solarcar-batterypack",
}
EXPLICIT_DOMAINS = {
    "audio_amp_mit": "class_d_or_audio_amp",
    "classd_amp_mit": "class_d_or_audio_amp",
    "buck_converter_cern": "async_buck_converter",
    "cube_sat_eps_mit": "battery_charger_or_bms",
    "heron_acquisition_mit": "audio_codec_or_dac_adc",
    "heron_microphone_mit": "audio_codec_or_dac_adc",
    "heron_mainboard_mit": "audio_codec_or_dac_adc",
    "heron_microphone_arm_mit": "audio_codec_or_dac_adc",
    "solar_bms_main_1_1": "battery_charger_or_bms",
    "solar_bms_tester_1_1": "battery_charger_or_bms",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))


def _atomic_pickle(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _norm_repo(repo: str) -> str:
    return str(repo or "").strip().lower().rstrip("/").removesuffix(".git")


def _value_of(ir_row: Dict[str, Any]) -> str:
    params = ir_row.get("params") or {}
    for key in ("Value", "Capacitance", "Resistance", "Inductance", "Comment", "Part Number"):
        value = str(params.get(key) or "").strip()
        if value and not value.startswith("=") and value != "*" and "\ufffd" not in value:
            return value
    return ""


def _load_board_meta() -> Dict[str, Dict[str, Any]]:
    by_id: Dict[str, Dict[str, Any]] = {}
    inv_path = ALTIUM_ROOT / "altium_geometry_inventory.json"
    if inv_path.exists():
        inv = _load_json(inv_path)
        for row in inv.get("items", []):
            bid = str(row.get("board_id") or "")
            if not bid:
                continue
            cur = by_id.setdefault(bid, {})
            if row.get("source_repo"):
                cur["repo"] = row["source_repo"]
            if row.get("source_license"):
                cur["license_spdx"] = row["source_license"]
            if row.get("geometry_source"):
                cur["inventory_geometry_source"] = row["geometry_source"]
    catalog_path = ALTIUM_ROOT / "new_board_catalog.json"
    if catalog_path.exists():
        for row in _load_json(catalog_path):
            bid = str(row.get("board_id") or "")
            if not bid:
                continue
            cur = by_id.setdefault(bid, {})
            for key in ("repo", "license"):
                if row.get(key) and key == "repo":
                    cur["repo"] = row[key]
                elif row.get(key):
                    cur["license_spdx"] = row[key]
            if row.get("domain"):
                cur["domain"] = row["domain"]
    # 本轮扩容板的 repo / license（由 ad_scale/build_provenance.py 从克隆与导出记录汇总）。
    extra_path = Path(__file__).resolve().parents[2] / "new_boards_provenance.json"
    if extra_path.exists():
        for row in _load_json(extra_path):
            bid = str(row.get("board_id") or "")
            if not bid:
                continue
            cur = by_id.setdefault(bid, {})
            if row.get("repo"):
                cur["repo"] = row["repo"]
            if row.get("license"):
                cur["license_spdx"] = row["license"]
    for bid, repo in EXPLICIT_REPOS.items():
        by_id.setdefault(bid, {})["repo"] = repo
    for bid, domain in EXPLICIT_DOMAINS.items():
        by_id.setdefault(bid, {})["domain"] = domain
    return by_id


def _target_sets() -> Tuple[set, set, set]:
    """Return target board ids, repos, and inference-visible content hashes."""
    board_ids: set = set()
    repos: set = set()
    hashes: set = set()
    for split in ("train", "val", "test"):
        path = TARGET_ROOT / f"v3_layout_{split}.pkl"
        if not path.exists():
            continue
        with path.open("rb") as f:
            rows = pickle.load(f)
        for row in rows:
            board_ids.add(str(row.get("board_id", "")))
            r = _norm_repo(row.get("repo", ""))
            if r:
                repos.add(r)
            try:
                hashes.add(compute_sample_input_hash(row))
            except Exception:
                # A malformed reference row is handled by verify, and must not
                # prevent extraction of otherwise valid AD rows.
                continue
    return board_ids, repos, hashes


def _finite_rows(values: Iterable[Any]) -> bool:
    for value in values:
        try:
            if not np.isfinite(np.asarray(value, dtype=np.float64)).all():
                return False
        except Exception:
            return False
    return True


def _convert_ad_to_board_ir(g: Dict[str, Any], ir_refs: Dict[str, Dict[str, Any]], board_id: str, source_path: Path) -> Any:
    """Convert AD mm JSON to the shared BoardIR used by the frozen features.

    ComponentInfo coordinates stay in AD's Y-down convention so the canonical
    layout extractor can apply its normal Y-down -> Y-up transform.  Intrinsic
    pad coordinates are computed in the resulting Y-up, IC-local frame.
    """
    net_names = sorted({str(p.get("net") or "") for p in g.get("pads", []) if p.get("net")})
    net_ids = {name: i + 1 for i, name in enumerate(net_names)}
    pads_by_ref: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for pad in g.get("pads", []):
        pads_by_ref[str(pad.get("ref") or "")].append(pad)

    components: List[Any] = []
    net_pins: Dict[int, set] = collections.defaultdict(set)
    net_comps: Dict[int, Dict[str, set]] = collections.defaultdict(lambda: collections.defaultdict(set))
    for c in g.get("components", []):
        ref = str(c.get("ref") or "")
        layer = str(c.get("layer") or "")
        if layer not in ("Top Layer", "Bottom Layer") or not pads_by_ref.get(ref):
            continue
        x = float(c["x_mm"])
        y = float(c["y_mm"])
        rot = float(c.get("rotation_deg", 0.0))
        co = math.cos(math.radians(rot))
        si = math.sin(math.radians(rot))
        pads: List[Any] = []
        for p in pads_by_ref[ref]:
            ax = float(p["x_mm"])
            ay = float(p["y_mm"])
            # Global Y-up values are -AD_y.  This is the same intrinsic frame
            # used by the canonical KiCad extractor after its Y flip.
            dx = ax - x
            dy = -ay + y
            lx = co * dx - si * dy
            ly = si * dx + co * dy
            net_name = str(p.get("net") or "")
            net_id = int(net_ids.get(net_name, 0))
            pads.append(
                S.PadInfo(
                    str(p.get("pad_name") or ""), lx, ly, ax, ay,
                    float(p.get("size_x_mm") or 0.0), float(p.get("size_y_mm") or 0.0),
                    net_id, net_name, "smd" if bool(p.get("is_smd")) else "thru_hole",
                )
            )
        pin_count = len({p.pad_num for p in pads if p.pad_num}) or len(pads)
        ir_row = ir_refs.get(ref, {})
        value = _value_of(ir_row)
        category = S.classify_component(ref, value, str(c.get("footprint") or ""), pin_count)
        x0, y0, x1, y1 = [float(v) for v in c.get("bbox_mm", [x, y, x, y])]
        length_mm, width_mm = sorted((abs(x1 - x0), abs(y1 - y0)), reverse=True)
        if width_mm <= 0.0:
            continue
        comp = S.ComponentInfo(
            ref=ref, value=value, footprint=str(c.get("footprint") or ""), category=category,
            layer="F" if layer == "Top Layer" else "B", x=x, y=y, rot_deg=rot,
            length_mm=length_mm, width_mm=width_mm, pin_count=pin_count, pads=pads,
            cap_f=S.parse_capacitance_f(value) if category == "C" else None,
            res_ohm=S.parse_resistance_ohm(value) if category in ("R", "FB") else None,
            ind_h=S.parse_inductance_h(value) if category == "L" else None,
            freq_hz=S.parse_frequency_hz(value) if category == "XTAL" else None,
        )
        components.append(comp)
        for pad in pads:
            if pad.net_id:
                net_pins[pad.net_id].add((ref, pad.pad_num))
                net_comps[pad.net_id][category].add(ref)

    nets: Dict[int, Any] = {}
    for name, net_id in net_ids.items():
        by_cat = net_comps[net_id]
        nets[net_id] = S.NetInfo(
            net_id, name, *V.classify_net_v2(name),
            len(net_pins[net_id]), len(by_cat["IC"]),
            sum(len(by_cat[k]) for k in ("R", "C", "L", "FB", "XTAL", "TVS")),
            len(by_cat["CONN"]),
        )
    outline = g.get("board_outline_mm") or []
    xs = [float(p[0]) for p in outline]
    ys = [float(p[1]) for p in outline]
    return S.BoardIR(
        board_id, str(source_path), "AD26", components, nets,
        0, 0, 0, 0.0, max(xs) - min(xs), max(ys) - min(ys),
    )


class _SenseRunner:
    """Lazy CPU loader for the frozen Exp-B Sense GNN checkpoint."""

    def __init__(self) -> None:
        self.model = None
        self.error = ""
        try:
            import torch

            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            model_mod = load_gnn_lab_module("model_v2")
            ckpt_path = GNN_ROOT / "checkpoints_v2" / "exp_b_gps_deploy_best.pt"
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            self.model = model_mod.SubcircuitGPSv2(
                hidden_dim=int(ck.get("hidden_dim", 128)),
                num_layers=int(ck.get("num_layers", 6)),
                num_heads=int(ck.get("num_heads", 4)),
                dropout=0.22,
            )
            self.model.load_state_dict(ck["state_dict"], strict=True)
            self.model.eval()
            self.torch = torch
            self.source = str(ckpt_path)
        except Exception as exc:  # pragma: no cover - defensive fallback
            self.error = f"{type(exc).__name__}: {exc}"
            self.source = "zeros_fallback"

    def infer(self, sg: Any, mov_refs: List[str]) -> np.ndarray:
        priors = np.zeros((len(mov_refs), 16), dtype=np.float16)
        if self.model is None or sg is None or sg.pair_feats.shape[0] == 0:
            return priors
        try:
            t = self.torch
            with t.inference_mode():
                role_logits, _, _, placement = self.model(
                    t.from_numpy(np.asarray(sg.node_feats, dtype=np.float32)),
                    t.from_numpy(np.asarray(sg.adj, dtype=np.float32)),
                    t.from_numpy(np.asarray(sg.pair_indices, dtype=np.int64)),
                    t.from_numpy(np.asarray(sg.pair_feats, dtype=np.float32)),
                )
            logits = role_logits.detach().cpu().numpy().astype(np.float32)
            logits -= logits.max(axis=1, keepdims=True)
            role_probs = np.exp(logits)
            role_probs /= np.maximum(role_probs.sum(axis=1, keepdims=True), 1e-12)
            pp = np.clip(placement.detach().cpu().numpy().astype(np.float32), -5.0, 5.0)
            for i, ref in enumerate(mov_refs):
                # The reference implementation uses ``get(ref, 0)`` when a
                # weakly labelled movable is absent from the compact Sense
                # candidate graph.  Preserve that exact deterministic policy.
                idx = int(sg.comp_to_idx.get(ref, 0))
                if 0 <= idx < role_probs.shape[0]:
                    priors[i] = np.concatenate((role_probs[idx], pp[idx, :6])).astype(np.float16)
        except Exception:
            # The caller records zero rows and the report explicitly names the
            # fallback.  No synthetic nonzero prior is ever fabricated.
            return np.zeros((len(mov_refs), 16), dtype=np.float16)
        return priors


def _attach_gnn_priors(runner: _SenseRunner, board: Any, sample: Dict[str, Any], preindexed: Any, pin_cache: Dict[str, Any]) -> str:
    try:
        sg = GF2.extract_ic_subgraph_v2(
            board, sample["ic_ref"], max_nodes=96, preindexed=preindexed,
            ic_pins_cache=pin_cache, sch_placements=None,
        )
        sample["gnn_priors"] = runner.infer(sg, list(sample["mov_refs"]))
        if runner.model is None:
            return "zeros_model_load_error"
        if sg is None or sg.pair_feats.shape[0] == 0:
            return "zeros_no_gnn_pairs"
        if np.all(sample["gnn_priors"] == 0):
            return "zeros_inference_error"
        return "cpu_exp_b_checkpoint"
    except Exception:
        sample["gnn_priors"] = np.zeros((int(sample["n_mov"]), 16), dtype=np.float16)
        return "zeros_subgraph_error"


def _sample_fingerprint(sample: Dict[str, Any]) -> str:
    return compute_sample_input_hash(sample)


def _process_board(
    bid: str,
    meta: Dict[str, Any],
    target_board_ids: set,
    target_repos: set,
    target_hashes: set,
    runner: _SenseRunner,
    seen_hashes: set,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    folder = EXPORTS / bid
    audit: Dict[str, Any] = {
        "board_id": bid,
        "repo": meta.get("repo", ""),
        "domain": meta.get("domain", ""),
        "status": "skipped",
        "rows": 0,
        "source_dir": str(folder),
    }
    prov: List[Dict[str, Any]] = []
    required = [folder / "ad26_pcb_geometry.json", folder / "ad26_sch_geometry.json", folder / "ad26_compiled_ir.json"]
    if not all(p.is_file() for p in required):
        audit["skip_reason"] = "missing_geometry_json"
        audit["missing_files"] = [str(p) for p in required if not p.is_file()]
        return [], audit, prov
    if bid in target_board_ids or (_norm_repo(meta.get("repo", "")) and _norm_repo(meta.get("repo", "")) in target_repos):
        audit["skip_reason"] = "board_or_repo_present_in_target_pack"
        return [], audit, prov

    try:
        b = Board(folder)
        g, sch, ir = b.g, b.sch, b.ir
        pcb_src = str(g.get("geometry_source") or "")
        sch_src = str(sch.get("geometry_source") or "")
        tracks_count = len(g.get("tracks") or [])
        vias_count = len(g.get("vias") or [])
        audit.update(
            raw_components=len(g.get("components", [])), raw_pads=len(g.get("pads", [])),
            outline_points=len(g.get("board_outline_mm", [])),
            geometry_source=pcb_src, sch_geometry_source=sch_src,
            coordinate_units=sch.get("coordinate_units", "mm"),
            tracks_present=tracks_count > 0, vias_present=vias_count > 0,
            tracks_count=tracks_count, vias_count=vias_count,
        )
        if pcb_src not in REQUIRED_PCB_SOURCES:
            audit["skip_reason"] = "pcb_geometry_source_gate"
            return [], audit, prov
        if sch_src not in REQUIRED_SCH_SOURCES:
            audit["skip_reason"] = "sch_geometry_source_gate"
            return [], audit, prov
        if sch.get("coordinate_units", "mm") != "mm":
            audit["skip_reason"] = "coordinate_units_gate"
            return [], audit, prov
        if len(g.get("board_outline_mm", [])) < GATE_MIN_OUTLINE_POINTS:
            audit["skip_reason"] = "outline_gate"
            return [], audit, prov
        coords: List[Any] = []
        for c in g.get("components", []):
            coords.extend([c.get("x_mm"), c.get("y_mm")])
            coords.extend(c.get("bbox_mm", []))
        for p in g.get("pads", []):
            coords.extend([p.get("x_mm"), p.get("y_mm"), p.get("size_x_mm"), p.get("size_y_mm")])
        if not _finite_rows(coords + [z for pt in g.get("board_outline_mm", []) for z in pt]):
            audit["skip_reason"] = "nonfinite_geometry"
            return [], audit, prov

        groups, unmatched = b.group()
        kept, dropped, canonical_suffix, suffix_counter = b.select(groups)
        kg = b.kept_geometry(kept)
        audit.update(
            paired_bases=len(groups), unmatched_refs=len(unmatched), kept_components=len(kg.get("components", [])),
            kept_pads=len(kg.get("pads", [])), dropped_components=len(dropped),
            canonical_suffix=canonical_suffix, suffix_counts=dict(suffix_counter),
        )
        if len(kg.get("components", [])) < GATE_MIN_COMPS or len(kg.get("pads", [])) < GATE_MIN_PADS:
            audit["skip_reason"] = f"post_pair_geometry_gate comps={len(kg.get('components', []))} pads={len(kg.get('pads', []))}"
            return [], audit, prov

        board = _convert_ad_to_board_ir(kg, b.ir_refs, bid, required[0])
        preindexed = GF.build_board_net_index(board)
        gt_map = AUTO.auto_label_board(board)
        pin_cache: Dict[str, Any] = {}
        trk_nets = {str(t.get("net") or "").strip() for t in (g.get("tracks") or []) if str(t.get("net") or "").strip()}
        pad_net_deg = collections.Counter(str(p.get("net") or "").strip() for p in (g.get("pads") or []) if str(p.get("net") or "").strip())
        rows: List[Dict[str, Any]] = []
        domain_tags = [str(meta["domain"])] if meta.get("domain") else []
        rec = {"board_id": bid, "repo": meta.get("repo", ""), "domain_tags": domain_tags}
        for ic in board.components:
            if ic.category != "IC" or ic.pin_count < 4:
                continue
            if trk_nets:
                ic_multi_nets = {str(p.net_name or "").strip() for p in ic.pads if str(p.net_name or "").strip() and pad_net_deg.get(str(p.net_name or "").strip(), 0) >= 2}
                if len(ic_multi_nets) >= 3 and (len(ic_multi_nets & trk_nets) / len(ic_multi_nets)) < 0.65:
                    audit["skipped_unrouted_local_ics"] = int(audit.get("skipped_unrouted_local_ics", 0)) + 1
                    continue
            sample = extract_canonical_layout_sample(
                board=board, rec=rec, ic=ic, gt_map=gt_map, preindexed=preindexed,
                ic_pins_cache=pin_cache, sch_placements=None,
                min_parts=GATE_MIN_PARTS, max_parts=GATE_MAX_PARTS, check_gt_clean=True,
            )
            if sample is None:
                continue
            sample.pop("gps_cache", None)
            sample["split"] = "train"
            gnn_status = _attach_gnn_priors(runner, board, sample, preindexed, pin_cache)
            sample_hash = _sample_fingerprint(sample)
            if sample_hash in target_hashes or sample_hash in seen_hashes:
                audit.setdefault("duplicate_hashes", []).append(sample_hash)
                continue
            seen_hashes.add(sample_hash)
            row_index = len(rows)
            rows.append(sample)
            prov.append({
                "local_row": row_index,
                "board_id": bid,
                "repo": meta.get("repo", ""),
                "ic_ref": sample["ic_ref"],
                "content_fingerprint": sample_hash,
                "structural_fingerprint": V.compute_structural_fingerprint(board),
                "source_files": {"pcb_geometry": str(required[0]), "sch_geometry": str(required[1]), "compiled_ir": str(required[2])},
                "pcbdoc_path": g.get("pcbdoc_path", ""),
                "geometry_source": g.get("geometry_source", ""),
                "sch_geometry_source": sch.get("geometry_source", ""),
                "coordinate_units": sch.get("coordinate_units", "mm"),
                "gnn_status": gnn_status,
                "tracks_present": tracks_count > 0,
                "vias_present": vias_count > 0,
                "tracks_count": tracks_count,
                "vias_count": vias_count,
            })
        audit["rows"] = len(rows)
        audit["status"] = "ok" if rows else "no_eligible_ic_subgraphs"
        if not rows:
            audit["skip_reason"] = "no_eligible_ic_subgraphs"
        audit["gnn_status_counts"] = dict(collections.Counter(x["gnn_status"] for x in prov))
        audit["route_dependent_fields"] = []
        return rows, audit, prov
    except Exception as exc:
        audit["skip_reason"] = f"exception:{type(exc).__name__}:{exc}"
        return [], audit, prov


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract AD26 micro_v3 layout samples (v1/v2).")
    parser.add_argument("--out", type=Path, default=OUT / "ad_micro_train_v2.pkl")
    parser.add_argument("--audit-out", type=Path, default=OUT / "audit_v2.json")
    parser.add_argument("--prov-out", type=Path, default=OUT / "provenance_v2.json")
    parser.add_argument("--summary-out", type=Path, default=OUT / "extract_summary_v2.json")
    parser.add_argument("--quality-manifest", type=Path, default=None, help="Optional 4-gate quality manifest JSON (rejects boards with accepted!=True + enforces local IC routing gate).")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    qmap: Optional[Dict[str, Dict[str, Any]]] = None
    if args.quality_manifest is not None:
        qraw = json.loads(args.quality_manifest.read_text(encoding="utf-8"))
        qmap = qraw.get("boards", qraw)
    meta = _load_board_meta()
    board_ids = sorted(p.name for p in EXPORTS.iterdir() if p.is_dir())
    target_board_ids, target_repos, target_hashes = _target_sets()
    runner = _SenseRunner()
    all_rows: List[Dict[str, Any]] = []
    audits: List[Dict[str, Any]] = []
    provenance: List[Dict[str, Any]] = []
    seen_hashes: set = set()

    for bid in board_ids:
        if qmap is not None:
            qinfo = qmap.get(bid)
            if not qinfo or not qinfo.get("accepted"):
                reason = "not_in_quality_manifest_or_v1" if not qinfo else ("quality_gate:" + ",".join(qinfo.get("reasons") or ["rejected"]))
                audits.append({"board_id": bid, "status": "skipped", "rows": 0, "skip_reason": reason})
                continue
        rows, audit, prov = _process_board(
            bid, meta.get(bid, {}), target_board_ids, target_repos, target_hashes, runner, seen_hashes,
        )
        start = len(all_rows)
        all_rows.extend(rows)
        for p in prov:
            p["sample_index"] = start + int(p.pop("local_row"))
            if qmap is not None and bid in qmap:
                p["geom_quality_tier"] = qmap[bid].get("tier")
                p["geom_quality_score"] = qmap[bid].get("geom_quality_score")
        provenance.extend(prov)
        audits.append(audit)

    # A final exact-key assertion makes accidental additions such as gps_cache
    # impossible to ship.
    for row in all_rows:
        if list(row.keys()) != SCHEMA_KEYS:
            raise RuntimeError(f"schema key order mismatch for {row.get('board_id')} {row.get('ic_ref')}: {list(row.keys())}")

    _atomic_pickle(args.out, all_rows)
    _atomic_json(args.audit_out, audits)
    _atomic_json(args.prov_out, provenance)
    routed_track_boards = {p["board_id"] for p in provenance if int(p.get("tracks_count", 0)) > 0}
    routed_via_boards = {p["board_id"] for p in provenance if int(p.get("vias_count", 0)) > 0}
    summary = {
        "rows": len(all_rows),
        "boards_with_rows": len({r["board_id"] for r in all_rows}),
        "unique_repos": len({_norm_repo(r.get("repo", "")) for r in all_rows if _norm_repo(r.get("repo", ""))}),
        "family_distribution": dict(collections.Counter(str(r.get("family", "")) for r in all_rows)),
        "gnn_status_counts": dict(collections.Counter(str(p.get("gnn_status", "")) for p in provenance)),
        "geometry_source_counts": dict(collections.Counter(str(p.get("geometry_source", "")) for p in provenance)),
        "routed_boards_with_tracks": len(routed_track_boards),
        "routed_boards_with_vias": len(routed_via_boards),
        "routed_rows_with_tracks": sum(1 for p in provenance if int(p.get("tracks_count", 0)) > 0),
        "routed_rows_with_vias": sum(1 for p in provenance if int(p.get("vias_count", 0)) > 0),
        "board_ids": sorted({r["board_id"] for r in all_rows}),
        "target_board_ids": len(target_board_ids),
        "target_repos": len(target_repos),
        "gnn_checkpoint": runner.source,
        "gnn_loader_error": runner.error,
        "output_size_bytes": args.out.stat().st_size,
        "output_sha256": _sha256_file(args.out),
        "status_counts": dict(collections.Counter(str(a.get("status", "")) for a in audits)),
        "skip_reasons": dict(collections.Counter(str(a.get("skip_reason", "")) for a in audits if a.get("status") != "ok")),
        "all_outputs": {"samples": str(args.out), "audit": str(args.audit_out), "provenance": str(args.prov_out)},
    }
    _atomic_json(args.summary_out, summary)
    print(json.dumps({
        "rows": len(all_rows),
        "boards": summary["boards_with_rows"],
        "unique_repos": summary["unique_repos"],
        "routed_track_boards": len(routed_track_boards),
        "routed_via_boards": len(routed_via_boards),
        "out": str(args.out),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
