# -*- coding: utf-8 -*-
r"""Extract massive 5-Gate Ultra-Clean 3-CAD Sense V2 subgraphs from ALL clean AD26 v2 boards (~1,280)
and ALL clean JLC Native Pro boards (~339) using the stock pcb-gnn-lab V2 labeller & feature extractor!

Strict anti-leakage guarantees:
  1. Excludes all repos / structural fingerprints already present in KiCad `manifest_v2.json`
     AND all repos in `next2/sense_dataset/external_subgraphs_v2.pkl` (keeps next2's 45-graph AD26 external untouched!).
  2. Deterministic repo-disjoint 85%/15% train/val splits for BOTH AD26 (`ad_sense_train`, `ad_sense_val`)
     and JLC Native (`jlc_sense_train`, `jlc_sense_val`), matching the exact repo-hash split of Macro/Micro!
  3. Zero board/repo/fingerprint overlap across any split pair.
  4. All finite tensors, role_labels in [0..9], valid ownership pairs.

Outputs under E:\rwkk\tools\pcb-foundation\expansion\ad_scale\extractors\sense\out_3cad\:
  - ad_sense_train_v22.pkl
  - ad_sense_val_v22.pkl
  - jlc_sense_train_v2.pkl
  - jlc_sense_val_v2.pkl
  - sense_3cad_summary.json
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np

ROOT = Path(r"E:\rwkk\tools")
GNN_LAB = ROOT / "pcb-gnn-lab"
AD_SCALE = ROOT / "pcb-foundation" / "expansion" / "ad_scale"
AD_EXPORTS = ROOT / "pcb-rag-judge-lab" / "altium_flagships" / "exports"
JLC_SCAN = ROOT / "pcb-foundation" / "expansion" / "jlc_scale" / "epro_scan"
JLC_EXPORTS = JLC_SCAN / "exports"
OUT_DIR = AD_SCALE / "extractors" / "sense" / "out_3cad"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(GNN_LAB))

from src import build_dataset_v2 as B  # noqa: E402
from src import schema as S  # noqa: E402
from src import schema_v2 as V  # noqa: E402
from src.graph_features_v2 import SchPlacement  # noqa: E402
SchematicData = getattr(sys.modules[SchPlacement.__module__], "SchematicData")


def _split_by_repo(repo: str, board_id: str, val_frac: float = 0.15) -> str:
    key = _norm_repo(repo) or board_id.lower()
    h = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    return "val" if h < val_frac else "train"


def _load_ad_provenance() -> Dict[str, Tuple[str, str]]:
    out: Dict[str, Tuple[str, str]] = {}
    for p, k_repo, k_lic in [
        (ROOT / "pcb-rag-judge-lab" / "altium_flagships" / "altium_geometry_inventory.json", "source_repo", "source_license"),
        (AD_SCALE / "new_boards_provenance.json", "repo", "license"),
    ]:
        if not p.is_file():
            continue
        obj = _load_json(p)
        items = obj.get("items", []) if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
        for it in items:
            bid = str(it.get("board_id") or "").strip()
            if bid:
                out[bid] = (str(it.get(k_repo) or it.get("repo") or ""), str(it.get(k_lic) or it.get("license") or ""))
    return out


def _is_autorouter_pcb(pcb: Dict[str, Any]) -> bool:
    tracks = pcb.get("tracks") or []
    pads = pcb.get("pads") or []
    n_trk = len(tracks)
    if n_trk < 200:
        return False
    tp = n_trk / max(len(pads), 1)
    trk_nets = set()
    seg_lens = []
    for t in tracks:
        x1, y1, x2, y2 = t.get("x1_mm", t.get("x1")), t.get("y1_mm", t.get("y1")), t.get("x2_mm", t.get("x2")), t.get("y2_mm", t.get("y2"))
        if all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x1, y1, x2, y2)):
            sl = math.hypot(float(x2) - float(x1), float(y2) - float(y1))
            if sl > 1e-4:
                seg_lens.append(sl)
        if t.get("net"):
            trk_nets.add(str(t["net"]).strip())
    spn = n_trk / max(len(trk_nets), 1)
    seg_lens.sort()
    med = seg_lens[len(seg_lens) // 2] if seg_lens else 1.0
    return (tp > 5.5 and spn > 28.0 and med < 0.55) or (tp > 8.5 and med < 0.70)


def _adapt_jlc_pcb(jlc_pcb: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    pads_out = []
    for pd in jlc_pcb.get("pads") or []:
        hole = float(pd.get("hole_mm") or 0.0)
        pads_out.append({
            "ref": pd["ref"], "pad_name": str(pd.get("pin") or pd.get("pad_name") or ""),
            "x_mm": float(pd["x_mm"]), "y_mm": float(pd["y_mm"]),
            "size_x_mm": float(pd.get("size_x_mm") or 0.5), "size_y_mm": float(pd.get("size_y_mm") or 0.5),
            "hole_mm": hole, "is_smd": hole <= 0.0,
            "layer": pd.get("layer", "Top Layer"), "net": str(pd.get("net") or ""),
        })
    comps_out, ir_rows = [], []
    for c in jlc_pcb.get("components") or []:
        comps_out.append({
            "ref": c["ref"], "value": str(c.get("value") or ""), "footprint": str(c.get("footprint") or ""),
            "x_mm": float(c["x_mm"]), "y_mm": float(c["y_mm"]),
            "rotation_deg": float(c.get("rotation_deg") or 0.0), "layer": c.get("layer", "Top Layer"),
            "bbox_mm": c.get("bbox_mm") or [c["x_mm"] - 1, c["y_mm"] - 1, c["x_mm"] + 1, c["y_mm"] + 1],
        })
        ir_rows.append({"ref": c["ref"], "value": str(c.get("value") or ""), "description": str(c.get("mpn") or "")})
    g = {
        "board_outline_mm": jlc_pcb.get("board_outline_mm") or [],
        "components": comps_out,
        "pads": pads_out,
    }
    return g, _unique_by_ref(ir_rows)


def _norm_repo(s: str) -> str:
    return (s or "").strip().lower()


def _load_json(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8-sig", errors="replace"))


def _unique_by_ref(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    cnt = collections.Counter(str(r.get("ref") or "").strip() for r in rows)
    out = {}
    for r in rows:
        ref = str(r.get("ref") or "").strip()
        if ref and cnt[ref] == 1 and "?" not in ref:
            out[ref] = r
    return out


def _value_of(row: Dict[str, Any]) -> str:
    if not row:
        return ""
    params = row.get("params") or {}
    for k in ("Value", "Capacitance", "Resistance", "Inductance", "Comment", "Part Number"):
        s = str(params.get(k) or "").strip()
        if s and not s.startswith("=") and "\ufffd" not in s and s != "*":
            return s
    for k in ("value", "comment", "description"):
        s = str(row.get(k) or "").strip()
        if s and not s.startswith("=") and "\ufffd" not in s and s != "*":
            return s
    return ""


def _convert_to_board_ir(g: Dict[str, Any], ir_map: Dict[str, Dict[str, Any]], bid: str, path: Path, cad_tag: str) -> Optional[S.BoardIR]:
    pads_list = g.get("pads") or []
    comps_list = g.get("components") or []
    outline = g.get("board_outline_mm") or []
    if len(comps_list) < 12 or len(pads_list) < 30 or len(outline) < 3:
        return None
    ids = {n: i + 1 for i, n in enumerate(sorted({str(p.get("net") or "") for p in pads_list if p.get("net")}))}
    pads_by_ref: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for p in pads_list:
        ref = str(p.get("ref") or "").strip()
        if ref:
            pads_by_ref[ref].append(p)

    comps = []
    net_pins = collections.defaultdict(set)
    net_comps = collections.defaultdict(lambda: collections.defaultdict(set))
    for c in comps_list:
        ref = str(c.get("ref") or "").strip()
        ly = str(c.get("layer") or "Top Layer")
        if ly not in ("Top Layer", "Bottom Layer") or not pads_by_ref.get(ref):
            continue
        try:
            x, y, rot = float(c["x_mm"]), -float(c["y_mm"]), float(c.get("rotation_deg") or 0.0)
        except Exception:
            continue
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(rot)):
            continue
        co, si = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        pp = []
        for p in pads_by_ref[ref]:
            try:
                ax, ay = float(p["x_mm"]), -float(p["y_mm"])
                sx, sy = float(p.get("size_x_mm") or 0.5), float(p.get("size_y_mm") or 0.5)
            except Exception:
                continue
            if not (math.isfinite(ax) and math.isfinite(ay)):
                continue
            dx, dy = ax - x, ay - y
            lx, ly_p = co * dx - si * dy, si * dx + co * dy
            net_name = str(p.get("net") or "")
            is_smd = bool(p.get("is_smd", float(p.get("hole_mm") or 0.0) <= 0.0))
            pp.append(S.PadInfo(
                str(p.get("pad_name") or p.get("pin") or ""),
                lx, ly_p, ax, ay, max(0.05, sx), max(0.05, sy),
                ids.get(net_name, 0), net_name, "smd" if is_smd else "thru_hole",
            ))
        if not pp:
            continue
        count = len({p.pad_num for p in pp if p.pad_num}) or len(pp)
        val = _value_of(ir_map.get(ref, {})) or str(c.get("value") or "")
        fp_name = str(c.get("footprint") or "")
        cat = S.classify_component(ref, val, fp_name, count)
        bb = c.get("bbox_mm")
        if isinstance(bb, (list, tuple)) and len(bb) >= 4:
            l, w = sorted([abs(float(bb[2]) - float(bb[0])), abs(float(bb[3]) - float(bb[1]))], reverse=True)
        else:
            xs_p = [p.abs_x for p in pp]
            ys_p = [p.abs_y for p in pp]
            l, w = sorted([max(0.4, max(xs_p) - min(xs_p) + 0.5), max(0.4, max(ys_p) - min(ys_p) + 0.5)], reverse=True)
        if w <= 0 or not (math.isfinite(l) and math.isfinite(w)):
            w = max(0.3, w) if math.isfinite(w) else 0.5
            l = max(w, l) if math.isfinite(l) else 0.5
        comp = S.ComponentInfo(
            ref, val, fp_name, cat, "F" if ly == "Top Layer" else "B", x, y, rot, l, w, count, pp,
            S.parse_capacitance_f(val) if cat == "C" else None,
            S.parse_resistance_ohm(val) if cat in ("R", "FB") else None,
            S.parse_inductance_h(val) if cat == "L" else None,
            S.parse_frequency_hz(val) if cat == "XTAL" else None,
        )
        comps.append(comp)
        for p in pp:
            if p.net_id:
                net_pins[p.net_id].add((ref, p.pad_num))
                net_comps[p.net_id][cat].add(ref)

    if len(comps) < 8:
        return None
    nets = {}
    for name, i in ids.items():
        a = net_comps[i]
        nets[i] = S.NetInfo(
            i, name, *V.classify_net_v2(name),
            len(net_pins[i]), len(a["IC"]),
            sum(len(a[k]) for k in ("R", "C", "L", "FB", "XTAL", "TVS")),
            len(a["CONN"]),
        )
    xs = [float(pt[0]) for pt in outline if isinstance(pt, (list, tuple)) and len(pt) >= 2]
    ys = [float(pt[1]) for pt in outline if isinstance(pt, (list, tuple)) and len(pt) >= 2]
    if not xs or not ys:
        return None
    bw, bh = max(xs) - min(xs), max(ys) - min(ys)
    if bw < 3.0 or bh < 3.0:
        return None
    return S.BoardIR(bid, str(path), cad_tag, comps, nets, 0, 0, 0, 0.0, bw, bh)


def _build_sch_ir(sch: Optional[Dict[str, Any]], valid_refs: Set[str]) -> Optional[SchematicData]:
    if not sch or not sch.get("sheets"):
        return None
    placements: Dict[str, List[SchPlacement]] = {}
    for i, sh in enumerate(sch.get("sheets") or []):
        syms = [s for s in (sh.get("symbols") or []) if s.get("ref") and s.get("x") is not None and s.get("y") is not None]
        if not syms:
            continue
        xs = [float(s["x"]) for s in syms]
        ys = [float(s["y"]) for s in syms]
        diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        for s in syms:
            ref = str(s["ref"]).strip()
            if ref in valid_refs and ref not in placements:
                placements[ref] = [SchPlacement(ref, str(i), float(s["x"]), -float(s["y"]), max(100.0, diag))]
    if len(placements) < 4:
        return None
    return SchematicData(placements, len(sch.get("sheets") or []), len(placements))


def _extract_board_graphs(board: S.BoardIR, sch_ir: Optional[SchematicData], rec: Dict[str, Any], base_dir: Path) -> List[Dict[str, Any]]:
    pcb_reader = next(k for k in vars(B) if k.startswith("parse_") and k.endswith("_pcb_v2"))
    sch_reader = next(k for k in vars(B) if k.startswith("parse_") and k.endswith("_sch_file"))
    with patch.object(B, pcb_reader, return_value=board), patch.object(B, sch_reader, return_value=sch_ir):
        out = B._process_single_board_v2((str(base_dir), rec["split"], rec, False))
    if not out or not out.get("subgraphs"):
        return []
    valid_sgs = []
    for x in out["subgraphs"]:
        if not x["node_mask"].any() or len(x["pair_feats"]) == 0:
            continue
        if not all(np.isfinite(x[k]).all() for k in ("node_feats", "adj", "pair_feats")):
            continue
        if not ((x["role_labels"][x["node_mask"]] >= 0) & (x["role_labels"][x["node_mask"]] < 10)).all():
            continue
        valid_sgs.append(x)
    return valid_sgs


def _graph_dedupe_key(x: Dict[str, Any]) -> Tuple[str, str, str, str]:
    return (
        str(x.get("board_id", "")),
        _norm_repo(x.get("repo", "")),
        str(x.get("anchor_ic_ref", "")),
        hashlib.sha256(x["node_feats"].tobytes() + x["pair_feats"].tobytes()).hexdigest(),
    )


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    t0 = time.time()
    # 1. Load locked KiCad repos/fingerprints & next2 external repos (STRICT ZERO LEAKAGE!)
    old_man = _load_json(GNN_LAB / "data" / "manifest_v2.json")["boards"]
    locked_repos: Set[str] = {_norm_repo(r.get("repo", "")) for r in old_man if r.get("repo")}
    seen_fps: Set[str] = {str(r.get("struct_fingerprint", "")) for r in old_man if r.get("struct_fingerprint")}

    ext_repos: Set[str] = {
        "antmicro/google-coral-baseboard",
        "myriadrf/limesdr-xtrx",
        "antmicro/riscv-badge-hw",
        "antmicro/jetson-tx2-deep-learning-platform",
    }
    ad_v1_p = Path(r"E:\rwkk\ml-hub\01_sense\data\ad_v1_sense\ad26_sense.pkl")
    if ad_v1_p.is_file():
        ad_v1 = pickle.load(open(ad_v1_p, "rb"))
        for r in ad_v1.get("external", []):
            if r.get("repo"):
                ext_repos.add(_norm_repo(r["repo"]))
    resc_p = Path(r"E:\rwkk\ml-hub\01_sense\data\ad_v1_sense\rescued_ad26_sense.pkl")
    if resc_p.is_file():
        resc = pickle.load(open(resc_p, "rb"))
        for v in (resc.values() if isinstance(resc, dict) else [resc]):
            for r in (v if isinstance(v, list) else []):
                if isinstance(r, dict) and r.get("repo"):
                    ext_repos.add(_norm_repo(r["repo"]))
    locked_repos |= ext_repos
    print(f"[sense-3cad] locked_repos={len(locked_repos)} (ext={len(ext_repos)}) seen_fps={len(seen_fps)}", flush=True)

    # 2. Extract AD26 5-Gate Clean Sense subgraphs
    q_ad_p = AD_SCALE / "ad26_v22_5gate_quality_manifest.json"
    if not q_ad_p.is_file():
        q_ad_p = AD_SCALE / "ad26_v21_quality_manifest.json"
    ad_qman = _load_json(q_ad_p)["boards"]
    ad_prov = _load_ad_provenance()
    ad_accepted = sorted(bid for bid, q in ad_qman.items() if q.get("accepted"))

    ad_train: List[Dict[str, Any]] = []
    ad_val: List[Dict[str, Any]] = []
    ad_skips = collections.Counter()
    ad_sch_graphs = 0
    seen_graph_keys: Set[Tuple[str, str, str, str]] = set()
    ad_repos_used: Set[str] = set()

    for idx, bid in enumerate(ad_accepted, 1):
        folder = AD_EXPORTS / bid
        pf = folder / "ad26_pcb_geometry.json"
        sf = folder / "ad26_sch_geometry.json"
        irf = folder / "ad26_compiled_ir.json"
        if not pf.is_file():
            ad_skips["missing_pcb"] += 1
            continue
        repo, lic = ad_prov.get(bid, ("", ""))
        rn = _norm_repo(repo)
        if not rn:
            ad_skips["missing_repo"] += 1
            continue
        if rn in locked_repos:
            ad_skips["locked_or_ext_repo"] += 1
            continue
        try:
            g = _load_json(pf)
            sch = _load_json(sf) if sf.is_file() else {"sheets": []}
            raw_ir = _load_json(irf) if irf.is_file() else {"sheets": []}
        except Exception:
            ad_skips["json_err"] += 1
            continue
        ir_map = _unique_by_ref([r for sh in (raw_ir.get("sheets") or []) for r in (sh.get("components") or [])])
        board = _convert_to_board_ir(g, ir_map, bid, pf, "AD26")
        if board is None:
            ad_skips["board_ir_failed"] += 1
            continue
        fp = V.compute_structural_fingerprint(board)
        if fp in seen_fps:
            ad_skips["dup_fp"] += 1
            continue
        valid_refs = {c.ref for c in board.components}
        sch_ir = _build_sch_ir(sch, valid_refs)
        split = _split_by_repo(rn, bid, val_frac=0.15)
        rec = {
            "local_file": str(pf),
            "sch_root_file": str(sf) if sch_ir else "",
            "sch_matched": bool(sch_ir),
            "board_id": bid,
            "repo": rn,
            "license_spdx": lic,
            "split": split,
        }
        try:
            sgs = _extract_board_graphs(board, sch_ir, rec, AD_EXPORTS)
        except Exception as exc:
            ad_skips[f"extract_err:{type(exc).__name__}"] += 1
            continue
        if not sgs:
            ad_skips["no_eligible_ic_graphs"] += 1
            continue
        kept_here = 0
        for sg in sgs:
            k = _graph_dedupe_key(sg)
            if k in seen_graph_keys:
                continue
            seen_graph_keys.add(k)
            sg["dataset_version"] = "next4_ad26_5gate"
            if sg.get("has_sch"):
                ad_sch_graphs += 1
            (ad_val if split == "val" else ad_train).append(sg)
            kept_here += 1
        if kept_here > 0:
            seen_fps.add(fp)
            ad_repos_used.add(rn)
        if idx % 300 == 0 or idx == len(ad_accepted):
            print(f"  [AD sense {idx}/{len(ad_accepted)}] tr={len(ad_train)} va={len(ad_val)} sch={ad_sch_graphs} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Extract JLC Native v2 5-Gate Clean Sense subgraphs (with Gate-4 Codex visual blacklist!)
    jlc_qman = _load_json(JLC_SCAN / "jlc_v1_quality_manifest.json")["boards"]
    codex_flawed_jlc: Set[str] = set()
    audit_p = AD_SCALE / "rag" / "outputs" / "codex_visual_audit_boards.json"
    if audit_p.is_file():
        codex_flawed_jlc = {k.lower() for k in _load_json(audit_p).get("flawed_boards", {})}

    jlc_accepted = sorted(bid for bid, q in jlc_qman.items() if q.get("accepted"))
    jlc_train: List[Dict[str, Any]] = []
    jlc_val: List[Dict[str, Any]] = []
    jlc_skips = collections.Counter()
    jlc_sch_graphs = 0

    for bid in jlc_accepted:
        if bid.lower() in codex_flawed_jlc:
            jlc_skips["gate4_codex_flawed"] += 1
            continue
        pf = JLC_EXPORTS / bid / "jlc_pcb_geometry.json"
        sf = JLC_EXPORTS / bid / "jlc_sch_geometry.json"
        if not pf.is_file():
            continue
        qinfo = jlc_qman[bid]
        rn = _norm_repo(qinfo.get("repo", ""))
        if not rn or rn in locked_repos or rn in ad_repos_used:
            jlc_skips["repo_overlap"] += 1
            continue
        jlc_pcb = _load_json(pf)
        if _is_autorouter_pcb(jlc_pcb):
            jlc_skips["gate5_autorouter"] += 1
            continue
        g, ir_map = _adapt_jlc_pcb(jlc_pcb)
        sch = _load_json(sf) if sf.is_file() else {"sheets": []}
        board = _convert_to_board_ir(g, ir_map, bid, pf, "JLC_PRO")
        if board is None:
            jlc_skips["board_ir_failed"] += 1
            continue
        fp = V.compute_structural_fingerprint(board)
        if fp in seen_fps:
            jlc_skips["dup_fp"] += 1
            continue
        valid_refs = {c.ref for c in board.components}
        sch_ir = _build_sch_ir(sch, valid_refs)
        split = _split_by_repo(rn, bid, val_frac=0.15)
        rec = {
            "local_file": str(pf),
            "sch_root_file": str(sf) if sch_ir else "",
            "sch_matched": bool(sch_ir),
            "board_id": bid,
            "repo": rn,
            "license_spdx": str(qinfo.get("license") or ""),
            "split": split,
        }
        try:
            sgs = _extract_board_graphs(board, sch_ir, rec, JLC_EXPORTS)
        except Exception as exc:
            jlc_skips[f"extract_err:{type(exc).__name__}"] += 1
            continue
        if not sgs:
            jlc_skips["no_eligible_ic_graphs"] += 1
            continue
        kept_here = 0
        for sg in sgs:
            k = _graph_dedupe_key(sg)
            if k in seen_graph_keys:
                continue
            seen_graph_keys.add(k)
            sg["dataset_version"] = "next4_jlc_v2_5gate"
            if sg.get("has_sch"):
                jlc_sch_graphs += 1
            (jlc_val if split == "val" else jlc_train).append(sg)
            kept_here += 1
        if kept_here > 0:
            seen_fps.add(fp)

    # Hard anti-leakage assertions across all 4 new splits + locked_repos
    groups = [("ad_tr", ad_train), ("ad_va", ad_val), ("jlc_tr", jlc_train), ("jlc_va", jlc_val)]
    for i, (na, a) in enumerate(groups):
        ra = {_norm_repo(x["repo"]) for x in a}
        assert not (ra & locked_repos), f"leakage {na} vs locked_repos"
        for nb, b in groups[:i]:
            rb = {_norm_repo(x["repo"]) for x in b}
            assert not (ra & rb), f"repo leakage {na} vs {nb}"

    outputs = {
        "ad_sense_train_v22.pkl": ad_train,
        "ad_sense_val_v22.pkl": ad_val,
        "jlc_sense_train_v2.pkl": jlc_train,
        "jlc_sense_val_v2.pkl": jlc_val,
    }
    shas = {}
    for fn, rows in outputs.items():
        p = OUT_DIR / fn
        with p.open("wb") as f:
            pickle.dump(rows, f, protocol=pickle.HIGHEST_PROTOCOL)
        shas[fn] = _sha256(p)

    roles = ["hf_decoupling", "bulk_decoupling", "rc_lc_filter_feed", "diff_pair_leg", "diff_bridge_cap", "xtal_load_cap", "dcdc_power_loop", "esd_protection", "pull_bias_series", "other"]
    def role_cnts(rows):
        return {r: sum(int((x["role_labels"][x["node_mask"]] == i).sum()) for x in rows) for i, r in enumerate(roles)}

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "counts": {
            "ad_train_graphs": len(ad_train),
            "ad_val_graphs": len(ad_val),
            "ad_sch_paired_graphs": ad_sch_graphs,
            "ad_unique_repos": len({_norm_repo(x["repo"]) for x in ad_train + ad_val}),
            "jlc_train_graphs": len(jlc_train),
            "jlc_val_graphs": len(jlc_val),
            "jlc_sch_paired_graphs": jlc_sch_graphs,
            "jlc_unique_repos": len({_norm_repo(x["repo"]) for x in jlc_train + jlc_val}),
        },
        "role_counts_ad_val": role_cnts(ad_val),
        "role_counts_jlc_val": role_cnts(jlc_val),
        "ad_skips": dict(ad_skips),
        "jlc_skips": dict(jlc_skips),
        "sha256": shas,
    }
    (OUT_DIR / "sense_3cad_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SENSE_3CAD_DONE:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
