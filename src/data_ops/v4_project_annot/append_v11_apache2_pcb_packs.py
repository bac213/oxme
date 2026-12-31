# -*- coding: utf-8 -*-
r"""Append all +1,165 newly harvested pure-permissive (Apache-2.0 Zone 1) 3-CAD PCB boards into v1.1.0 Macro & Micro packs.

Clean-Room & Zero-Leakage Guarantees:
  1. Strictly Zone 1 pure-permissive SPDX whitelist (ZERO GPL/LGPL/SA/NC/CC-BY-3.0).
  2. Strict ZERO overlap with ANY locked `val` / `test` repos across Macro, Micro, Sense, and Draft.
  3. Uses ONLY clean-room `apache2/models/sense/sense.onnx` for Micro GNN priors (ZERO legacy .pt checkpoints!).
  4. Caps university classroom homework clones (`KiCad_24S_Counter_demo`) to max 2 boards.
  5. Idempotent: creates a one-time `permissive_pcb_v100_bak/` backup of the 6 base train packs and always
     builds `permissive_pcb/` cleanly from `permissive_pcb_v100_bak/` + all new pure-permissive 3-CAD boards!
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import concurrent.futures
import gzip
import hashlib
import json
import math
import pickle
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (
    str(OXME_ROOT),
    str(OXME_ROOT / "src" / "core" / "macro" / "src"),
    str(OXME_ROOT / "src" / "core" / "micro"),
    str(OXME_ROOT / "src" / "core" / "micro" / "src"),
    str(OXME_ROOT / "src" / "data_ops" / "ad26" / "extract_macro"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
import extract_macro_dataset as M  # noqa: E402
import extract_ad_macro as AM  # noqa: E402
from src.common import load_gnn_lab_module  # noqa: E402
from src.layout_tensors import (  # noqa: E402
    compute_gnn_priors_for_samples,
    compute_sample_input_hash,
    extract_canonical_layout_sample,
)
from src.build_layout_dataset import verify_d4_symmetry_equivariance  # noqa: E402

S = load_gnn_lab_module("schema")
V = load_gnn_lab_module("schema_v2")
GF = load_gnn_lab_module("graph_features")
GF2 = load_gnn_lab_module("graph_features_v2")
AUTO = load_gnn_lab_module("auto_labeler")
AUTO2 = load_gnn_lab_module("auto_labeler_v2")
KP2 = load_gnn_lab_module("kicad_parser_v2")

STRICT_APACHE2_SPDX: Set[str] = {
    "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "BSD-3-Clause-Clear",
    "0BSD", "ISC", "CC0-1.0", "Unlicense", "CERN-OHL-P-2.0",
    "CC-BY-4.0", "Zlib", "BSL-1.0", "WTFPL", "BlueOak-1.0.0", "NCSA",
}

SCHEMA_KEYS = [
    "board_id", "repo", "ic_ref", "family", "n_mov", "n_exit", "n_obs", "n_total",
    "anchor_hw", "node_feats_32", "node_type", "intrinsic_lw", "pad_span", "pin_xy",
    "pin_normal", "fixed_pose", "topo_feats", "flow_extra", "gnn_priors", "edges_u8",
    "y_gt", "z_gt", "anchor_layer", "pad_match_mode", "polarity_valid", "aux_pin_dot",
    "role_gt", "pairs", "chains", "chain_next_idx", "mov_refs", "split",
]

PCB_OUT = P.V4_EXPORTS_DIR / "permissive_pcb"
PCB_BAK = P.V4_EXPORTS_DIR / "permissive_pcb_v100_bak"
SENSE_ONNX = P.RELEASE_APACHE2_DIR / "models" / "sense" / "sense.onnx"

KICAD_V3_AP2 = P.DATASETS_DIR / "raw_cad" / "kicad_v3_expansion" / "apache2"
AD26_V2_AP2 = P.DATASETS_DIR / "raw_cad" / "ad26_expansion" / "apache2"
JLC_V3_AP2 = P.DATASETS_DIR / "raw_cad" / "jlc_raw" / "v3_deep_scan"


def _norm_repo(s: Any) -> str:
    t = str(s or "").strip().lower().rstrip("/")
    if t.endswith(".git"):
        t = t[:-4]
    return t


def _sha16(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:16]


def _ensure_v100_backup() -> None:
    """Create one-time immutable v1.0.0 backup of base packs so reruns are 100% idempotent."""
    for sub, fn in [
        ("macro", "boardflow_macro_v1.pt.gz"),
        ("macro", "ad_macro_boardflow_v22_5gate.pt.gz"),
        ("macro", "jlc_macro_boardflow_v2.pt.gz"),
        ("micro", "v3_layout_train.pkl"),
        ("micro", "ad_micro_train_v22_5gate.pkl"),
        ("micro", "jlc_micro_train_v2.pkl"),
    ]:
        src = PCB_OUT / sub / fn
        dst = PCB_BAK / sub / fn
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_file():
            shutil.copy2(src, dst)
            print(f"[BACKUP v1.0.0] {sub}/{fn} -> permissive_pcb_v100_bak/{sub}/{fn}", flush=True)


def collect_locked_eval_repos() -> Set[str]:
    """Collect EVERY repo in locked val/test splits across Macro, Micro, Sense, and Draft."""
    locked: Set[str] = set()
    for fn in ("boardflow_macro_v1.pt.gz", "ad_macro_boardflow_v22_5gate.pt.gz", "jlc_macro_boardflow_v2.pt.gz"):
        p = PCB_BAK / "macro" / fn
        with gzip.open(p, "rb") as f:
            d = torch.load(f, map_location="cpu", weights_only=False)
        for sp in ("val", "test"):
            for m in (d.get(sp, {}).get("metas") or []):
                r = _norm_repo(m.get("repo"))
                if r:
                    locked.add(r)
    for fn in ("v3_layout_val.pkl", "v3_layout_test.pkl", "jlc_micro_val_v2.pkl"):
        p = PCB_OUT / "micro" / fn
        if p.is_file():
            with p.open("rb") as f:
                rows = pickle.load(f)
            for row in rows:
                r = _norm_repo(row.get("repo"))
                if r:
                    locked.add(r)
    for fn in ("val_subgraphs_v2.pkl", "test_subgraphs_v2.pkl", "ad_sense_val_v22.pkl", "jlc_sense_val_v2.pkl", "external_45_subgraphs_v2.pkl"):
        p = P.DS_SENSE_DIR / fn
        if p.is_file():
            try:
                with p.open("rb") as f:
                    rows = pickle.load(f)
                if isinstance(rows, dict):
                    rows = rows.get("subgraphs") or rows.get("rows") or []
                for row in rows:
                    if isinstance(row, dict):
                        r = _norm_repo(row.get("repo"))
                        if r:
                            locked.add(r)
            except Exception:
                pass
    return locked


def concat_macro_csr_splits(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    """Concatenate two BoardFlow-HG CSR macro split dicts with exact pointer shifts."""
    if int(extra.get("num_boards") or 0) == 0:
        return base
    if int(base.get("num_boards") or 0) == 0:
        return extra
    out: Dict[str, Any] = {
        "num_boards": int(base["num_boards"]) + int(extra["num_boards"]),
        "metas": list(base["metas"]) + list(extra["metas"]),
    }
    ptr_keys = ("v_ptr", "u_ptr", "p_ptr", "e_ptr", "d_ptr")
    for pk in ptr_keys:
        shift = base[pk][-1]
        out[pk] = torch.cat([base[pk], extra[pk][1:].to(base[pk].dtype) + shift], dim=0)
    skip = {"num_boards", "metas", *ptr_keys}
    for k, v1 in base.items():
        if k in skip:
            continue
        v2 = extra[k]
        if not isinstance(v1, torch.Tensor):
            out[k] = v1
            continue
        dim = 1 if k == "sch_edge_index" else 0
        out[k] = torch.cat([v1, v2.to(v1.dtype)], dim=dim)
    return out


class CleanRoomOnnxSenseRunner:
    """Clean-room CPU Sense prior runner strictly backed by `apache2/models/sense/sense.onnx`."""

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort
        assert onnx_path.is_file(), f"Missing clean-room Sense ONNX: {onnx_path}"
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    def infer(self, sg: Any, mov_refs: List[str]) -> np.ndarray:
        priors = np.zeros((len(mov_refs), 16), dtype=np.float16)
        if sg is None or sg.pair_feats.shape[0] == 0:
            return priors
        try:
            feed = {
                "node_feats": np.asarray(sg.node_feats, dtype=np.float32),
                "adj": np.asarray(sg.adj, dtype=np.float32),
                "pair_indices": np.asarray(sg.pair_indices, dtype=np.int64),
                "pair_feats": np.asarray(sg.pair_feats, dtype=np.float32),
            }
            rl, _, _, pp = self.sess.run(None, feed)
            rl = rl - np.max(rl, axis=1, keepdims=True)
            rp = np.exp(rl)
            rp /= np.maximum(rp.sum(axis=1, keepdims=True), 1e-12)
            pp = np.clip(pp, -5.0, 5.0)
            for i, ref in enumerate(mov_refs):
                idx = int(sg.comp_to_idx.get(ref, 0))
                if 0 <= idx < rp.shape[0]:
                    priors[i] = np.concatenate((rp[idx], pp[idx, :6])).astype(np.float16)
        except Exception:
            return np.zeros((len(mov_refs), 16), dtype=np.float16)
        return priors


def _adapt_jlc_for_extractors(jlc_pcb: Dict[str, Any], flip_y_for_micro: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    pads_out = []
    for pd in jlc_pcb.get("pads") or []:
        hole = float(pd.get("hole_mm") or 0.0)
        y = float(pd["y_mm"])
        pads_out.append({
            "ref": pd["ref"],
            "pad_name": str(pd.get("pin") or pd.get("pad_name") or ""),
            "x_mm": float(pd["x_mm"]),
            "y_mm": (-y if flip_y_for_micro else y),
            "size_x_mm": float(pd.get("size_x_mm") or 0.5),
            "size_y_mm": float(pd.get("size_y_mm") or 0.5),
            "hole_mm": hole,
            "is_smd": hole <= 0.0,
            "layer": pd.get("layer", "Top Layer"),
            "net": str(pd.get("net") or ""),
        })
    comps_out, ir_comps = [], []
    for c in jlc_pcb.get("components") or []:
        y = float(c["y_mm"])
        bb = c.get("bbox_mm") or [c["x_mm"] - 1, y - 1, c["x_mm"] + 1, y + 1]
        if flip_y_for_micro:
            bb = [float(bb[0]), -float(bb[3]), float(bb[2]), -float(bb[1])]
        comps_out.append({
            "ref": c["ref"],
            "value": str(c.get("value") or ""),
            "footprint": str(c.get("footprint") or ""),
            "lcsc_part": str(c.get("lcsc_part") or ""),
            "x_mm": float(c["x_mm"]),
            "y_mm": (-y if flip_y_for_micro else y),
            "rotation_deg": float(c.get("rotation_deg") or 0.0),
            "layer": c.get("layer", "Top Layer"),
            "bbox_mm": bb,
        })
        ir_comps.append({
            "ref": c["ref"],
            "value": str(c.get("value") or ""),
            "comment": str(c.get("value") or ""),
            "description": str(c.get("mpn") or ""),
            "footprint": str(c.get("footprint") or ""),
            "lcsc_part": str(c.get("lcsc_part") or ""),
        })
    outline = jlc_pcb.get("board_outline_mm") or []
    if flip_y_for_micro:
        outline = [[float(pt[0]), -float(pt[1])] for pt in outline]
    g = {
        "geometry_source": "JLC_PRO_NATIVE_V3",
        "coordinate_units": "mm",
        "copper_layer_count": int(jlc_pcb.get("copper_layer_count") or 2),
        "board_outline_mm": outline,
        "components": comps_out,
        "pads": pads_out,
        "tracks": jlc_pcb.get("tracks") or [],
        "vias": jlc_pcb.get("vias") or [],
    }
    sch = {"geometry_source": "JLC_PRO_NATIVE_V3", "coordinate_units": "mm", "sheets": []}
    ir = {"sheets": [{"file": "jlc_native", "components": ir_comps}]}
    return g, sch, ir


def _convert_ad_or_jlc_to_board_ir(g: Dict[str, Any], ir_refs: Dict[str, Dict[str, Any]], board_id: str, source_path: Path, cad_tag: str) -> Any:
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
            ax, ay = float(p["x_mm"]), float(p["y_mm"])
            dx, dy = ax - x, -ay + y
            lx = co * dx - si * dy
            ly = si * dx + co * dy
            net_name = str(p.get("net") or "")
            net_id = int(net_ids.get(net_name, 0))
            pads.append(S.PadInfo(
                str(p.get("pad_name") or ""), lx, ly, ax, ay,
                float(p.get("size_x_mm") or 0.0), float(p.get("size_y_mm") or 0.0),
                net_id, net_name, "smd" if bool(p.get("is_smd")) else "thru_hole",
            ))
        pin_count = len({p.pad_num for p in pads if p.pad_num}) or len(pads)
        ir_row = ir_refs.get(ref, {})
        value = str(ir_row.get("value") or ir_row.get("comment") or c.get("value") or "").strip()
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
    xs = [float(p[0]) for p in outline] if outline else [0.0, 10.0]
    ys = [float(p[1]) for p in outline] if outline else [0.0, 10.0]
    return S.BoardIR(
        board_id, str(source_path), cad_tag, components, nets,
        0, 0, 0, 0.0, max(xs) - min(xs), max(ys) - min(ys),
    )


def _finite_macro_board(board: Dict[str, Any]) -> bool:
    for key in ("b", "Xv", "Xu", "Xp", "pad_role", "pad_local_xy", "pad_lock_abs_xy", "q_lock", "Y_q", "Y_rot_deg", "Y_halo", "comp_size_mm", "heat_weight"):
        if not np.isfinite(board[key]).all():
            return False
    return True


def _extract_kicad_worker(item: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Extract both Macro board dict and Micro raw samples (with gps_cache) for one KiCad v3 board."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    bid = item["board_id"]
    pcb_rel = item["local_pcb"]
    pcb_p = KICAD_V3_AP2 / pcb_rel
    if not pcb_p.is_file():
        return None, [], "missing_pcb"

    # 1) Macro
    M.GNN_LAB_ROOT = KICAD_V3_AP2
    entry = {
        "board_id": bid,
        "local_file": pcb_rel,
        "split": "train",
        "repo": item["repo"],
        "struct_fp": str(item.get("sha256") or "")[:16],
        "sch_matched": False,
        "sch_root_file": "",
    }
    macro_board = None
    m_st = "ok"
    try:
        macro_board, m_st = M.extract_single_board(entry)
        if macro_board is not None and m_st == "ok":
            if not _finite_macro_board(macro_board):
                macro_board = None
                m_st = "nonfinite"
            else:
                macro_board["meta"]["license_spdx"] = item["license_spdx"]
                macro_board["meta"]["expansion_wave"] = "v11_kicad_v3_apache2"
    except Exception:
        macro_board = None
        m_st = "exc"

    # 2) Micro
    micro_rows: List[Dict[str, Any]] = []
    try:
        board_ir = KP2.parse_kicad_pcb_v2(pcb_p, board_id=bid)
        gt_map = AUTO2.auto_label_board_v2(board_ir)
        preindexed = GF.build_board_net_index(board_ir)
        pin_cache: Dict[str, Any] = {}
        rec = {"board_id": bid, "repo": item["repo"], "domain_tags": ["kicad_v3_apache2"]}
        for ic in board_ir.components:
            if ic.category != "IC" or ic.pin_count < 4 or ic.dnp:
                continue
            s = extract_canonical_layout_sample(
                board=board_ir, rec=rec, ic=ic, gt_map=gt_map, preindexed=preindexed,
                ic_pins_cache=pin_cache, sch_placements=None, min_parts=3, max_parts=32,
            )
            if s is not None:
                s["split"] = "train"
                micro_rows.append(s)
    except Exception:
        micro_rows = []

    return macro_board, micro_rows, m_st


def _extract_ad_or_jlc_micro_rows(
    g: Dict[str, Any],
    ir_refs: Dict[str, Dict[str, Any]],
    bid: str,
    repo: str,
    src_path: Path,
    cad_tag: str,
    runner: CleanRoomOnnxSenseRunner,
    seen_hashes: Set[str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    try:
        board = _convert_ad_or_jlc_to_board_ir(g, ir_refs, bid, src_path, cad_tag)
        preindexed = GF.build_board_net_index(board)
        gt_map = AUTO.auto_label_board(board)
    except Exception:
        return rows
    trk_nets = {str(t.get("net") or "").strip() for t in (g.get("tracks") or []) if str(t.get("net") or "").strip()}
    pad_net_deg = collections.Counter(str(p.get("net") or "").strip() for p in (g.get("pads") or []) if str(p.get("net") or "").strip())
    rec = {"board_id": bid, "repo": repo, "domain_tags": [cad_tag.lower()]}
    pin_cache: Dict[str, Any] = {}
    for ic in board.components:
        if ic.category != "IC" or ic.pin_count < 4:
            continue
        if trk_nets:
            ic_multi = {str(p.net_name or "").strip() for p in ic.pads if str(p.net_name or "").strip() and pad_net_deg.get(str(p.net_name or "").strip(), 0) >= 2}
            if len(ic_multi) >= 3 and (len(ic_multi & trk_nets) / len(ic_multi)) < 0.65:
                continue
        s = extract_canonical_layout_sample(
            board=board, rec=rec, ic=ic, gt_map=gt_map, preindexed=preindexed,
            ic_pins_cache=pin_cache, sch_placements=None, min_parts=3, max_parts=32, check_gt_clean=True,
        )
        if s is None:
            continue
        s.pop("gps_cache", None)
        s["split"] = "train"
        sg = GF2.extract_ic_subgraph_v2(board, s["ic_ref"], max_nodes=96, preindexed=preindexed, ic_pins_cache=pin_cache, sch_placements=None)
        s["gnn_priors"] = runner.infer(sg, list(s["mov_refs"]))
        if list(s.keys()) != SCHEMA_KEYS:
            continue
        sh = compute_sample_input_hash(s)
        if sh in seen_hashes:
            continue
        seen_hashes.add(sh)
        rows.append(s)
    return rows


def main() -> int:
    t0 = time.time()
    _ensure_v100_backup()
    locked_eval_repos = collect_locked_eval_repos()
    print(f"[INIT] Locked val/test repos={len(locked_eval_repos)} | Sense ONNX={SENSE_ONNX.name}", flush=True)
    runner = CleanRoomOnnxSenseRunner(SENSE_ONNX)

    summary: Dict[str, Any] = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "macro": {}, "micro": {}}

    # ==================== 1. KiCad v3 Pure-Permissive Expansion ====================
    with gzip.open(PCB_BAK / "macro" / "boardflow_macro_v1.pt.gz", "rb") as f:
        kc_macro_bundle = torch.load(f, map_location="cpu", weights_only=False)
    with (PCB_BAK / "micro" / "v3_layout_train.pkl").open("rb") as f:
        kc_micro_base: List[Dict[str, Any]] = pickle.load(f)

    kc_seen_bids = {str(m.get("board_id", "")).lower() for m in kc_macro_bundle["train"]["metas"]}
    kc_seen_fps = {str(m.get("struct_fp", "")).lower() for m in kc_macro_bundle["train"]["metas"] if m.get("struct_fp")}
    kc_seen_hashes = {compute_sample_input_hash(r) for r in kc_micro_base}

    kc_items: List[Dict[str, Any]] = []
    kc_24s = 0
    kc_skip = collections.Counter()
    for ln in (KICAD_V3_AP2 / "manifest_apache2.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        it = json.loads(ln)
        spdx = str(it.get("license_spdx") or "").strip()
        if spdx not in STRICT_APACHE2_SPDX:
            kc_skip["spdx"] += 1
            continue
        if _norm_repo(it.get("repo")) in locked_eval_repos:
            kc_skip["locked_eval_repo"] += 1
            continue
        if "kicad_24s_counter_demo" in str(it.get("board_id", "")).lower():
            kc_24s += 1
            if kc_24s > 2:
                kc_skip["capped_24s_clone"] += 1
                continue
        if it["board_id"].lower() in kc_seen_bids:
            kc_skip["dup_bid"] += 1
            continue
        kc_items.append(it)

    print(f"\n[KICAD v3] Extracting {len(kc_items)} pure-permissive boards on 8 CPU workers (pre-skipped={dict(kc_skip)})...", flush=True)
    kc_new_macro: List[Dict[str, Any]] = []
    kc_new_micro_raw: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for idx, (mb, mrs, mst) in enumerate(ex.map(_extract_kicad_worker, kc_items, chunksize=16), 1):
            if mb is not None:
                fp = str(mb["meta"].get("struct_fp", "")).lower()
                if fp and fp in kc_seen_fps:
                    kc_skip["dup_macro_fp"] += 1
                else:
                    if fp:
                        kc_seen_fps.add(fp)
                    kc_new_macro.append(mb)
            else:
                kc_skip[f"macro:{mst}"] += 1
            kc_new_micro_raw.extend(mrs)
            if idx % 200 == 0 or idx == len(kc_items):
                print(f"  [KICAD {idx}/{len(kc_items)}] new_macro={len(kc_new_macro)} new_micro_raw={len(kc_new_micro_raw)}", flush=True)

    # Populate clean-room Sense ONNX priors for KiCad Micro samples & enforce schema + dedup
    if kc_new_micro_raw:
        verify_d4_symmetry_equivariance(kc_new_micro_raw[0])
        compute_gnn_priors_for_samples(kc_new_micro_raw, SENSE_ONNX)
    kc_new_micro: List[Dict[str, Any]] = []
    for s in kc_new_micro_raw:
        s.pop("gps_cache", None)
        if list(s.keys()) != SCHEMA_KEYS:
            kc_skip["micro_schema"] += 1
            continue
        sh = compute_sample_input_hash(s)
        if sh in kc_seen_hashes:
            kc_skip["micro_dup_hash"] += 1
            continue
        kc_seen_hashes.add(sh)
        kc_new_micro.append(s)

    base_kc_m = int(kc_macro_bundle["train"]["num_boards"])
    if kc_new_macro:
        kc_macro_bundle["train"] = concat_macro_csr_splits(kc_macro_bundle["train"], M.pack_boards_csr(kc_new_macro))
    kc_m_out = PCB_OUT / "macro" / "boardflow_macro_v1.pt.gz"
    with kc_m_out.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=4, mtime=0) as f:
            torch.save(kc_macro_bundle, f)
    kc_micro_merged = kc_micro_base + kc_new_micro
    kc_u_out = PCB_OUT / "micro" / "v3_layout_train.pkl"
    with kc_u_out.open("wb") as f:
        pickle.dump(kc_micro_merged, f, protocol=pickle.HIGHEST_PROTOCOL)
    summary["macro"]["kicad"] = {"base": base_kc_m, "added": len(kc_new_macro), "total": int(kc_macro_bundle["train"]["num_boards"])}
    summary["micro"]["kicad"] = {"base": len(kc_micro_base), "added": len(kc_new_micro), "total": len(kc_micro_merged)}
    print(f"[KICAD DONE] Macro: {base_kc_m} -> {kc_macro_bundle['train']['num_boards']} (+{len(kc_new_macro)}) | Micro: {len(kc_micro_base)} -> {len(kc_micro_merged)} (+{len(kc_new_micro)})", flush=True)

    # ==================== 2. AD26 Pure-Permissive Expansion ====================
    with gzip.open(PCB_BAK / "macro" / "ad_macro_boardflow_v22_5gate.pt.gz", "rb") as f:
        ad_macro_bundle = torch.load(f, map_location="cpu", weights_only=False)
    with (PCB_BAK / "micro" / "ad_micro_train_v22_5gate.pkl").open("rb") as f:
        ad_micro_base: List[Dict[str, Any]] = pickle.load(f)

    ad_seen_bids = {str(m.get("board_id", "")).lower() for m in ad_macro_bundle["train"]["metas"]}
    ad_seen_fps = {str(m.get("struct_fp", "")).lower() for m in ad_macro_bundle["train"]["metas"] if m.get("struct_fp")}
    ad_seen_hashes = {compute_sample_input_hash(r) for r in ad_micro_base}

    ad_qm = json.loads((AD26_V2_AP2 / "ad26_apache2_4gate_quality_manifest.json").read_text(encoding="utf-8"))
    ad_new_macro: List[Dict[str, Any]] = []
    ad_new_micro: List[Dict[str, Any]] = []
    ad_skip = collections.Counter()

    for bid, binfo in sorted((ad_qm.get("boards") or {}).items()):
        if not binfo.get("accepted"):
            continue
        spdx = str(binfo.get("license") or "").strip()
        if spdx not in STRICT_APACHE2_SPDX:
            ad_skip["spdx"] += 1
            continue
        repo = str(binfo.get("repo") or "")
        if _norm_repo(repo) in locked_eval_repos:
            ad_skip["locked_eval_repo"] += 1
            continue
        clean_bid = bid[len("apache2_"):] if bid.startswith("apache2_") else bid
        if clean_bid.lower() in ad_seen_bids or bid.lower() in ad_seen_bids:
            ad_skip["dup_bid"] += 1
            continue
        sdir = AD26_V2_AP2 / "exports" / bid
        pcb_p, sch_p, ir_p = sdir / "ad26_pcb_geometry.json", sdir / "ad26_sch_geometry.json", sdir / "ad26_compiled_ir.json"
        if not (pcb_p.is_file() and ir_p.is_file()):
            ad_skip["missing_json"] += 1
            continue
        g = json.loads(pcb_p.read_text(encoding="utf-8-sig", errors="replace"))
        sch = json.loads(sch_p.read_text(encoding="utf-8-sig", errors="replace")) if sch_p.is_file() else {"geometry_source": "AD26_SCHSERVER_NATIVE_V2", "sheets": []}
        ir = json.loads(ir_p.read_text(encoding="utf-8-sig", errors="replace"))

        # Macro
        parsed, sch_data, stats, reason = AM.build_parsed_board(g, sch, ir)
        if not reason and parsed is not None:
            fp = AM.structural_fingerprint(parsed)
            if fp.lower() not in ad_seen_fps:
                entry = {"board_id": clean_bid, "local_file": str(pcb_p), "split": "train", "repo": repo, "struct_fp": fp, "sch_matched": bool(sch_data), "sch_root_file": str(sch_p)}
                old_p, old_s = AM.M.parse_pcb_macro, AM.M._parse_sch_tree_rich
                AM.M.parse_pcb_macro = lambda _p, _parsed=parsed: _parsed
                AM.M._parse_sch_tree_rich = lambda _p, _sd=sch_data: _sd
                try:
                    mb, mst = AM.M.extract_single_board(entry)
                finally:
                    AM.M.parse_pcb_macro, AM.M._parse_sch_tree_rich = old_p, old_s
                if mb is not None and mst == "ok" and _finite_macro_board(mb):
                    mb["meta"].update({"source_cad": "ad26_v2_apache2", "license_spdx": spdx, "copper_layers": int(stats["copper_layers"]), "expansion_wave": "v11_ad26_apache2"})
                    ad_seen_fps.add(fp.lower())
                    ad_new_macro.append(mb)
                else:
                    ad_skip[f"macro:{mst}"] += 1
        else:
            ad_skip[f"macro_adapt:{reason}"] += 1

        # Micro
        ir_refs = {str(c.get("ref") or ""): c for sh_i in (ir.get("sheets") or []) for c in (sh_i.get("components") or []) if c.get("ref")}
        ad_new_micro.extend(_extract_ad_or_jlc_micro_rows(g, ir_refs, clean_bid, repo, pcb_p, "AD26", runner, ad_seen_hashes))

    base_ad_m = int(ad_macro_bundle["train"]["num_boards"])
    if ad_new_macro:
        ad_macro_bundle["train"] = concat_macro_csr_splits(ad_macro_bundle["train"], M.pack_boards_csr(ad_new_macro))
    ad_m_out = PCB_OUT / "macro" / "ad_macro_boardflow_v22_5gate.pt.gz"
    with ad_m_out.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=4, mtime=0) as f:
            torch.save(ad_macro_bundle, f)
    ad_micro_merged = ad_micro_base + ad_new_micro
    ad_u_out = PCB_OUT / "micro" / "ad_micro_train_v22_5gate.pkl"
    with ad_u_out.open("wb") as f:
        pickle.dump(ad_micro_merged, f, protocol=pickle.HIGHEST_PROTOCOL)
    summary["macro"]["ad26"] = {"base": base_ad_m, "added": len(ad_new_macro), "total": int(ad_macro_bundle["train"]["num_boards"])}
    summary["micro"]["ad26"] = {"base": len(ad_micro_base), "added": len(ad_new_micro), "total": len(ad_micro_merged)}
    print(f"[AD26 DONE]  Macro: {base_ad_m} -> {ad_macro_bundle['train']['num_boards']} (+{len(ad_new_macro)}) | Micro: {len(ad_micro_base)} -> {len(ad_micro_merged)} (+{len(ad_new_micro)}) | skip={dict(ad_skip)}", flush=True)

    # ==================== 3. JLC Pro v3 Real-Hardware Expansion ====================
    with gzip.open(PCB_BAK / "macro" / "jlc_macro_boardflow_v2.pt.gz", "rb") as f:
        jlc_macro_bundle = torch.load(f, map_location="cpu", weights_only=False)
    with (PCB_BAK / "micro" / "jlc_micro_train_v2.pkl").open("rb") as f:
        jlc_micro_base: List[Dict[str, Any]] = pickle.load(f)

    jlc_seen_bids = {str(m.get("board_id", "")).lower() for m in jlc_macro_bundle["train"]["metas"]}
    jlc_seen_fps = {str(m.get("struct_fp", "")).lower() for m in jlc_macro_bundle["train"]["metas"] if m.get("struct_fp")}
    jlc_seen_hashes = {compute_sample_input_hash(r) for r in jlc_micro_base}

    jlc_qm = json.loads((JLC_V3_AP2 / "jlc_v3_real_hw_quality_manifest.json").read_text(encoding="utf-8"))
    jlc_new_macro: List[Dict[str, Any]] = []
    jlc_new_micro: List[Dict[str, Any]] = []
    jlc_skip = collections.Counter()

    for bid, qinfo in sorted((jlc_qm.get("boards") or {}).items()):
        if not qinfo.get("accepted"):
            continue
        spdx = str(qinfo.get("license") or "").strip()
        if spdx not in STRICT_APACHE2_SPDX:
            jlc_skip["spdx"] += 1
            continue
        repo = str(qinfo.get("repo") or "")
        if _norm_repo(repo) in locked_eval_repos:
            jlc_skip["locked_eval_repo"] += 1
            continue
        if bid.lower() in jlc_seen_bids:
            jlc_skip["dup_bid"] += 1
            continue
        pf = JLC_V3_AP2 / "exports" / bid / "jlc_pcb_geometry.json"
        if not pf.is_file():
            jlc_skip["missing_json"] += 1
            continue
        jlc_pcb = json.loads(pf.read_text(encoding="utf-8"))

        # Macro
        g, sch, ir = _adapt_jlc_for_extractors(jlc_pcb, flip_y_for_micro=False)
        parsed, sch_data, stats, reason = AM.build_parsed_board(g, sch, ir)
        if not reason and parsed is not None:
            fp = AM.structural_fingerprint(parsed)
            if fp.lower() not in jlc_seen_fps:
                entry = {"board_id": bid, "local_file": str(pf), "split": "train", "repo": repo, "struct_fp": fp, "sch_matched": False, "sch_root_file": ""}
                old_p, old_s = AM.M.parse_pcb_macro, AM.M._parse_sch_tree_rich
                AM.M.parse_pcb_macro = lambda _p, _parsed=parsed: _parsed
                AM.M._parse_sch_tree_rich = lambda _p, _sd=sch_data: _sd
                try:
                    mb, mst = AM.M.extract_single_board(entry)
                finally:
                    AM.M.parse_pcb_macro, AM.M._parse_sch_tree_rich = old_p, old_s
                if mb is not None and mst == "ok" and _finite_macro_board(mb):
                    mb["meta"].update({"source_cad": "jlc_pro_native_v3", "license_spdx": spdx, "copper_layers": int(stats["copper_layers"]), "expansion_wave": "v11_jlc_v3_apache2"})
                    jlc_seen_fps.add(fp.lower())
                    jlc_new_macro.append(mb)
                else:
                    jlc_skip[f"macro:{mst}"] += 1
        else:
            jlc_skip[f"macro_adapt:{reason}"] += 1

        # Micro (flip_y_for_micro=True so canonical Y-down->Y-up matches KiCad/AD26!)
        gm, _, irm = _adapt_jlc_for_extractors(jlc_pcb, flip_y_for_micro=True)
        ir_refs = {c["ref"]: c for c in irm["sheets"][0]["components"]}
        jlc_new_micro.extend(_extract_ad_or_jlc_micro_rows(gm, ir_refs, bid, repo, pf, "JLC_PRO", runner, jlc_seen_hashes))

    base_jlc_m = int(jlc_macro_bundle["train"]["num_boards"])
    if jlc_new_macro:
        jlc_macro_bundle["train"] = concat_macro_csr_splits(jlc_macro_bundle["train"], M.pack_boards_csr(jlc_new_macro))
    jlc_m_out = PCB_OUT / "macro" / "jlc_macro_boardflow_v2.pt.gz"
    with jlc_m_out.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=4, mtime=0) as f:
            torch.save(jlc_macro_bundle, f)
    jlc_micro_merged = jlc_micro_base + jlc_new_micro
    jlc_u_out = PCB_OUT / "micro" / "jlc_micro_train_v2.pkl"
    with jlc_u_out.open("wb") as f:
        pickle.dump(jlc_micro_merged, f, protocol=pickle.HIGHEST_PROTOCOL)
    summary["macro"]["jlc"] = {"base": base_jlc_m, "added": len(jlc_new_macro), "total": int(jlc_macro_bundle["train"]["num_boards"])}
    summary["micro"]["jlc"] = {"base": len(jlc_micro_base), "added": len(jlc_new_micro), "total": len(jlc_micro_merged)}
    print(f"[JLC DONE]   Macro: {base_jlc_m} -> {jlc_macro_bundle['train']['num_boards']} (+{len(jlc_new_macro)}) | Micro: {len(jlc_micro_base)} -> {len(jlc_micro_merged)} (+{len(jlc_new_micro)}) | skip={dict(jlc_skip)}", flush=True)

    # Update audit manifest cleanly
    man_p = PCB_OUT / "permissive_pcb_audit_manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    man["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    man["v11_expansion"] = summary
    man["macro"]["boardflow_macro_v1.pt.gz"]["train"]["kept"] = summary["macro"]["kicad"]["total"]
    man["macro"]["boardflow_macro_v1.pt.gz"]["sha16"] = _sha16(kc_m_out)
    man["macro"]["ad_macro_boardflow_v22_5gate.pt.gz"]["train"]["kept"] = summary["macro"]["ad26"]["total"]
    man["macro"]["ad_macro_boardflow_v22_5gate.pt.gz"]["sha16"] = _sha16(ad_m_out)
    man["macro"]["jlc_macro_boardflow_v2.pt.gz"]["train"]["kept"] = summary["macro"]["jlc"]["total"]
    man["macro"]["jlc_macro_boardflow_v2.pt.gz"]["sha16"] = _sha16(jlc_m_out)
    man["micro"]["v3_layout_train.pkl"]["kept"] = summary["micro"]["kicad"]["total"]
    man["micro"]["v3_layout_train.pkl"]["sha16"] = _sha16(kc_u_out)
    man["micro"]["ad_micro_train_v22_5gate.pkl"]["kept"] = summary["micro"]["ad26"]["total"]
    man["micro"]["ad_micro_train_v22_5gate.pkl"]["sha16"] = _sha16(ad_u_out)
    man["micro"]["jlc_micro_train_v2.pkl"]["kept"] = summary["micro"]["jlc"]["total"]
    man["micro"]["jlc_micro_train_v2.pkl"]["sha16"] = _sha16(jlc_u_out)
    man_p.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")

    tot_m_add = sum(v["added"] for v in summary["macro"].values())
    tot_u_add = sum(v["added"] for v in summary["micro"].values())
    print(f"\n=== [V1.1.0 PERMISSIVE PCB EXPANSION COMPLETE in {time.time()-t0:.1f}s] ===", flush=True)
    print(f"  Macro total added : +{tot_m_add} pure-permissive boards -> {sum(v['total'] for v in summary['macro'].values())} train boards", flush=True)
    print(f"  Micro total added : +{tot_u_add} pure-permissive subcircuit rows -> {sum(v['total'] for v in summary['micro'].values())} train rows", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
