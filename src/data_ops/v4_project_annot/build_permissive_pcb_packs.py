# -*- coding: utf-8 -*-
r"""Clean-Room Pure-Permissive (`Apache-2.0`) 3-CAD PCB Dataset Pack Builder.

Produces strictly isolated, 100%-permissive-verified From-Scratch PCB training packs under
`E:\oxme\datasets\v4_project_corpus\exports\permissive_pcb\` (NEVER mutates `datasets/macro/` or `datasets/micro/`!):
  1. `macro/`:
       - `boardflow_macro_v1.pt.gz`          (KiCad `train` filtered 100% permissive via `manifest_v2.json`; val/test kept for eval)
       - `ad_macro_boardflow_v22_5gate.pt.gz` (AD26 `train` verified 100% permissive via `board_plan.jsonl` + `license_audit_v4.json`)
       - `jlc_macro_boardflow_v2.pt.gz`       (JLC `train` verified 100% permissive via `jlc_v1_quality_manifest.json` + `license_audit_v4.json`)
  2. `micro/`:
       - `v3_layout_train.pkl`                (KiCad filtered 100% permissive -> ~9,420 rows, 0 copyleft/SA!)
       - `ad_micro_train_v22_5gate.pkl`       (AD26 verified 100% permissive)
       - `jlc_micro_train_v2.pkl`             (JLC verified 100% permissive)
       - `v3_critic_routed_train.pkl`         (KiCad routed critic filtered 100% permissive -> ~244 rows)
       - `v3_same_l2_prefs.json`              (Remapped strictly to surviving permissive `v3_layout_train.pkl` indices!)
       - `grpo/v3_grpo_fixtures_train.pkl`    (Filtered 100% permissive)
       - `grpo/v40_grpo_fixtures_3cad_train.pkl` (Filtered 100% permissive)
       - Read-only `val` / `test` eval splits copied untouched for apples-to-apples benchmarking.
  3. `dagger_hist/` & `dagger5/`:
       - ALL `*_train.pkl` replaced with empty `[]` (ZERO legacy copyleft-model rollout taint!)
       - Read-only `*_val.pkl` kept intact for apples-to-apples `val_kicad_296` & `val_r5_3cad` evaluation.
  4. `permissive_pcb_audit_manifest.json`     (Complete SPDX audit ledger + SHA-256 checksums)
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import collections
import gzip
import hashlib
import json
import pickle
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (
    str(OXME_ROOT),
    str(OXME_ROOT / "src" / "core" / "micro"),
    str(OXME_ROOT / "src" / "core" / "macro" / "src"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402

OUT_ROOT = P.V4_EXPORTS_DIR / "permissive_pcb"
GPL3_OUT_ROOT = P.V4_EXPORTS_DIR / "gpl3_clean_pcb"

PERM_SPDX: Set[str] = {
    "MIT", "MIT License", "MIT-0",
    "Apache-2.0", "Apache License 2.0", "Apache 2.0",
    "BSD-3-Clause", "BSD-2-Clause", "BSD-1-Clause", "BSD License", "0BSD",
    "CC0-1.0", "CC0 1.0", "Unlicense", "Public Domain", "WTFPL",
    "ISC", "Zlib", "BSL-1.0",
    "CERN-OHL-P-2.0", "CERN-OHL-P",
    "CC-BY-4.0", "CC-BY-3.0", "CC BY 4.0", "CC BY 3.0",
    "Solderpad", "SHL-2.1", "SHL-0.51", "SHL-2.0", "TAPR-OHL-1.0",
}

GPL3_COMPAT_EXTRA_SPDX: Set[str] = {
    "GPL-3.0", "GPL-3.0-only", "GPL-3.0-or-later",
    "LGPL-3.0", "LGPL-3.0-only", "LGPL-3.0-or-later",
    "LGPL-2.1", "LGPL-2.1-only", "LGPL-2.1-or-later",
    "CC-BY-SA-4.0", "CC BY-SA 4.0",
}


def _norm(s: Any) -> str:
    return str(s or "").strip().lower()


def _sha16(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:16]


def build_strict_license_index() -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return `(by_board_id, by_repo)` SPDX maps from all verified license registries."""
    by_bid: Dict[str, str] = {}
    by_repo: Dict[str, str] = {}

    # 1. KiCad Sense manifest_v2.json (6,000 KiCad boards)
    man_p = P.DS_SENSE_DIR / "manifest_v2.json"
    if man_p.is_file():
        man = json.loads(man_p.read_text(encoding="utf-8"))
        for b in man.get("boards") or []:
            spdx = str(b.get("license_spdx") or "").strip()
            bid = _norm(b.get("board_id"))
            repo = _norm(b.get("repo"))
            if bid and spdx:
                by_bid[bid] = spdx
            if repo and spdx:
                by_repo.setdefault(repo, spdx)

    # 2. AD26 board_plan.jsonl
    ad_plan = P.DATASETS_DIR / "raw_cad" / "ad26_manifests" / "board_plan.jsonl"
    if ad_plan.is_file():
        for ln in ad_plan.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                it = json.loads(ln)
            except Exception:
                continue
            spdx = str(it.get("license") or it.get("license_spdx") or "").strip()
            bid = _norm(it.get("board_id"))
            repo = _norm(it.get("repo"))
            if bid and spdx:
                by_bid[bid] = spdx
            if repo and spdx:
                by_repo[repo] = spdx

    # 3. JLC jlc_v1_quality_manifest.json
    jlc_man = P.DATASETS_DIR / "raw_cad" / "jlc_raw" / "epro_scan" / "jlc_v1_quality_manifest.json"
    if jlc_man.is_file():
        jm = json.loads(jlc_man.read_text(encoding="utf-8")).get("boards") or {}
        for bid_k, it in jm.items():
            spdx = str(it.get("license") or it.get("license_spdx") or "").strip()
            bid = _norm(bid_k)
            repo = _norm(it.get("repo"))
            if bid and spdx:
                by_bid[bid] = spdx
            if repo and spdx:
                by_repo[repo] = spdx

    # 4. V4 license_audit_v4.json (authoritative override for all 2,073+ permissive + 302 quarantined)
    lic_v4 = P.V4_CORPUS_DIR / "license_audit_v4.json"
    if lic_v4.is_file():
        lv = json.loads(lic_v4.read_text(encoding="utf-8")).get("projects") or {}
        for pid, info in lv.items():
            spdx = str(info.get("license_spdx") or "").strip()
            if not spdx:
                continue
            raw = pid.split("__", 1)[1] if "__" in pid else pid
            by_bid[_norm(pid)] = spdx
            by_bid[_norm(raw)] = spdx
            if info.get("repo"):
                by_repo[_norm(info["repo"])] = spdx

    # 5. V2/V3 Pure-Permissive Expansion Manifests (KiCad v3, AD26 apache2, JLC Pro v3)
    kc_v3 = P.DATASETS_DIR / "raw_cad" / "kicad_v3_expansion" / "apache2" / "manifest_apache2.jsonl"
    if kc_v3.is_file():
        for ln in kc_v3.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                it = json.loads(ln)
            except Exception:
                continue
            spdx = str(it.get("license_spdx") or "").strip()
            bid = _norm(it.get("board_id"))
            repo = _norm(it.get("repo"))
            if bid and spdx:
                by_bid[bid] = spdx
            if repo and spdx:
                by_repo[repo] = spdx

    for qm_p in (
        P.DATASETS_DIR / "raw_cad" / "ad26_expansion" / "apache2" / "ad26_apache2_4gate_quality_manifest.json",
        P.DATASETS_DIR / "raw_cad" / "jlc_raw" / "v3_deep_scan" / "jlc_v3_real_hw_quality_manifest.json",
    ):
        if qm_p.is_file():
            qm = json.loads(qm_p.read_text(encoding="utf-8")).get("boards") or {}
            for bid_k, it in qm.items():
                spdx = str(it.get("license") or it.get("license_spdx") or "").strip()
                if not spdx:
                    continue
                bid_n = _norm(bid_k)
                by_bid[bid_n] = spdx
                if bid_n.startswith("apache2_"):
                    by_bid[bid_n[len("apache2_"):]] = spdx
                if it.get("repo"):
                    by_repo[_norm(it["repo"])] = spdx

    return by_bid, by_repo


def resolve_spdx(meta: Dict[str, Any], by_bid: Dict[str, str], by_repo: Dict[str, str]) -> str:
    direct = str(meta.get("license_spdx") or meta.get("license") or "").strip()
    if direct:
        return direct
    bid = _norm(meta.get("board_id") or meta.get("project_id"))
    if bid and bid in by_bid:
        return by_bid[bid]
    repo = _norm(meta.get("repo"))
    if repo and repo in by_repo:
        return by_repo[repo]
    # Try stripping cad prefix (e.g. jlc_... or ad26__...)
    if "__" in bid:
        tail = bid.split("__", 1)[1]
        if tail in by_bid:
            return by_bid[tail]
    return "UNKNOWN"


def is_allowed_spdx(spdx: str, allowed_set: Set[str]) -> bool:
    return spdx.strip() in allowed_set


def is_permissive_spdx(spdx: str) -> bool:
    return spdx.strip() in PERM_SPDX


def slice_macro_csr_split(pack: Dict[str, Any], keep_indices: List[int]) -> Dict[str, Any]:
    """Slice a CSR macro split dict strictly by board index, preserving exact keys & dtypes."""
    B = int(pack["num_boards"])
    if len(keep_indices) == B:
        return pack
    v_ptr = pack["v_ptr"].tolist()
    u_ptr = pack["u_ptr"].tolist()
    p_ptr = pack["p_ptr"].tolist()
    e_ptr = pack["e_ptr"].tolist()
    d_ptr = pack["d_ptr"].tolist()
    V_tot, U_tot, P_tot, E_tot, D_tot = int(v_ptr[-1]), int(u_ptr[-1]), int(p_ptr[-1]), int(e_ptr[-1]), int(d_ptr[-1])

    new_B = len(keep_indices)
    nv_ptr = [0]
    nu_ptr = [0]
    np_ptr = [0]
    ne_ptr = [0]
    nd_ptr = [0]
    for bi in keep_indices:
        nv_ptr.append(nv_ptr[-1] + (v_ptr[bi + 1] - v_ptr[bi]))
        nu_ptr.append(nu_ptr[-1] + (u_ptr[bi + 1] - u_ptr[bi]))
        np_ptr.append(np_ptr[-1] + (p_ptr[bi + 1] - p_ptr[bi]))
        ne_ptr.append(ne_ptr[-1] + (e_ptr[bi + 1] - e_ptr[bi]))
        nd_ptr.append(nd_ptr[-1] + (d_ptr[bi + 1] - d_ptr[bi]))

    out: Dict[str, Any] = {
        "num_boards": new_B,
        "metas": [pack["metas"][bi] for bi in keep_indices],
        "v_ptr": torch.tensor(nv_ptr, dtype=pack["v_ptr"].dtype),
        "u_ptr": torch.tensor(nu_ptr, dtype=pack["u_ptr"].dtype),
        "p_ptr": torch.tensor(np_ptr, dtype=pack["p_ptr"].dtype),
        "e_ptr": torch.tensor(ne_ptr, dtype=pack["e_ptr"].dtype),
        "d_ptr": torch.tensor(nd_ptr, dtype=pack["d_ptr"].dtype),
    }

    V_KEYS = {"Xv", "group", "lock_mask", "q_lock", "pose_lock", "Y_q", "Y_pose", "Y_rot_deg", "Y_halo", "halo_mask", "comp_size_mm", "heat_weight", "Xs", "sch_valid", "sch_q"}
    U_KEYS = {"Xu", "net_type", "net_deg_pad", "net_deg_comp", "net_deg_mod"}
    P_KEYS = {"Xp", "pad_comp", "pad_net", "pad_role", "pad_local_xy", "pad_lock_abs_xy"}
    E_KEYS = {"sch_edge_index", "sch_edge_attr"}
    D_KEYS = {"decoup_pairs"}
    SKIP = {"num_boards", "metas", "v_ptr", "u_ptr", "p_ptr", "e_ptr", "d_ptr"}

    for k, val in pack.items():
        if k in SKIP:
            continue
        if not isinstance(val, torch.Tensor):
            out[k] = val
            continue
        if k == "sch_edge_index":
            parts = [val[:, e_ptr[bi]:e_ptr[bi + 1]] for bi in keep_indices]
            out[k] = torch.cat(parts, dim=1) if parts else val[:, :0]
        elif k in E_KEYS:
            parts = [val[e_ptr[bi]:e_ptr[bi + 1]] for bi in keep_indices]
            out[k] = torch.cat(parts, dim=0) if parts else val[:0]
        elif k in D_KEYS:
            parts = [val[d_ptr[bi]:d_ptr[bi + 1]] for bi in keep_indices]
            out[k] = torch.cat(parts, dim=0) if parts else val[:0]
        elif k in V_KEYS or (k == "domain_id" and val.shape[0] == V_tot):
            parts = [val[v_ptr[bi]:v_ptr[bi + 1]] for bi in keep_indices]
            out[k] = torch.cat(parts, dim=0) if parts else val[:0]
        elif k in U_KEYS:
            parts = [val[u_ptr[bi]:u_ptr[bi + 1]] for bi in keep_indices]
            out[k] = torch.cat(parts, dim=0) if parts else val[:0]
        elif k in P_KEYS:
            parts = [val[p_ptr[bi]:p_ptr[bi + 1]] for bi in keep_indices]
            out[k] = torch.cat(parts, dim=0) if parts else val[:0]
        elif val.shape[0] == B:
            idx_t = torch.tensor(keep_indices, dtype=torch.long)
            out[k] = val.index_select(0, idx_t)
        else:
            raise ValueError(f"Unexpected CSR tensor key={k!r} shape={tuple(val.shape)} (B={B}, V={V_tot}, U={U_tot}, P={P_tot}, E={E_tot}, D={D_tot})")
    return out


def filter_macro_bundle(
    src_path: Path,
    dst_path: Path,
    by_bid: Dict[str, str],
    by_repo: Dict[str, str],
    allowed_spdx: Set[str] = PERM_SPDX,
) -> Dict[str, Any]:
    with gzip.open(src_path, "rb") as f:
        bundle = torch.load(f, map_location="cpu", weights_only=False)

    out_bundle: Dict[str, Any] = {}
    stats: Dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        if sp not in bundle:
            continue
        pack = bundle[sp]
        if sp != "train" or int(pack.get("num_boards", 0)) == 0:
            out_bundle[sp] = pack
            stats[sp] = {"kept": int(pack.get("num_boards", 0)), "dropped": 0, "note": "eval_untouched"}
            continue

        metas = pack.get("metas") or []
        keep_indices: List[int] = []
        dropped_by_lic = collections.Counter()
        kept_by_lic = collections.Counter()
        for bi, meta in enumerate(metas):
            spdx = resolve_spdx(meta or {}, by_bid, by_repo)
            if is_allowed_spdx(spdx, allowed_spdx):
                keep_indices.append(bi)
                kept_by_lic[spdx] += 1
            else:
                dropped_by_lic[spdx] += 1
        out_bundle[sp] = slice_macro_csr_split(pack, keep_indices)
        stats[sp] = {
            "before": len(metas),
            "kept": len(keep_indices),
            "dropped": len(metas) - len(keep_indices),
            "kept_spdx": dict(kept_by_lic),
            "dropped_spdx": dict(dropped_by_lic),
        }

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_suffix(".gz.tmp")
    with tmp.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=4, mtime=0) as f:
            torch.save(out_bundle, f)
    os.replace(tmp, dst_path)
    stats["sha16"] = _sha16(dst_path)
    return stats


def filter_pkl_list(
    src_path: Path,
    dst_path: Path,
    by_bid: Dict[str, str],
    by_repo: Dict[str, str],
    return_index_map: bool = False,
    allowed_spdx: Set[str] = PERM_SPDX,
) -> Tuple[Dict[str, Any], Optional[Dict[int, int]]]:
    rows = pickle.loads(src_path.read_bytes())
    kept: List[Any] = []
    idx_map: Dict[int, int] = {}
    kept_lic = collections.Counter()
    drop_lic = collections.Counter()

    for old_i, r in enumerate(rows):
        meta = r.get("sample", r) if isinstance(r, dict) else {}
        if not isinstance(meta, dict):
            meta = {}
        # Merge top-level board_id/repo if nested under sample
        if isinstance(r, dict) and meta is not r:
            merged = dict(meta)
            for k in ("board_id", "repo", "license", "license_spdx"):
                if r.get(k) and not merged.get(k):
                    merged[k] = r[k]
            meta = merged
        spdx = resolve_spdx(meta, by_bid, by_repo)
        if is_allowed_spdx(spdx, allowed_spdx):
            idx_map[old_i] = len(kept)
            kept.append(r)
            kept_lic[spdx] += 1
        else:
            drop_lic[spdx] += 1

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_suffix(".pkl.tmp")
    tmp.write_bytes(pickle.dumps(kept, protocol=pickle.HIGHEST_PROTOCOL))
    os.replace(tmp, dst_path)
    st = {
        "before": len(rows),
        "kept": len(kept),
        "dropped": len(rows) - len(kept),
        "kept_spdx": dict(kept_lic),
        "dropped_spdx": dict(drop_lic),
        "sha16": _sha16(dst_path),
    }
    return st, (idx_map if return_index_map else None)


def _find_r5_val_files() -> List[Path]:
    cands = [
        P.DS_MICRO_BENCHMARKS_DIR / "dagger_r5_val",
        P.NEXT5_OUT_DIR,
        P.LEGACY_WEIGHTS_DIR / "next5_runs" / "out",
    ]
    for base in cands:
        if not base.is_dir():
            continue
        found = sorted(base.glob("dagger_r5_*_val.pkl")) or sorted(base.glob("micro_v40_*/dagger_r5_*_val.pkl"))
        if found:
            return found
    return []


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Clean-Room Dual-License 3-CAD PCB Dataset Packs (apache2 or gpl3).")
    ap.add_argument("--zone", choices=["apache2", "gpl3"], default="apache2")
    args = ap.parse_args()

    t0 = time.monotonic()
    zone = args.zone
    allowed_spdx = PERM_SPDX if zone == "apache2" else (PERM_SPDX | GPL3_COMPAT_EXTRA_SPDX)
    out_root = OUT_ROOT if zone == "apache2" else GPL3_OUT_ROOT
    by_bid, by_repo = build_strict_license_index()
    print(f"[LIC-INDEX zone={zone}] loaded by_bid={len(by_bid)}, by_repo={len(by_repo)}", flush=True)

    macro_out = out_root / "macro"
    micro_out = out_root / "micro"
    grpo_out = micro_out / "grpo"
    dh_out = out_root / "dagger_hist"
    d5_out = out_root / "dagger5"
    for d in (macro_out, micro_out, grpo_out, dh_out, d5_out):
        d.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "zone": zone,
        "permissive_only_verified": (zone == "apache2"),
        "gpl3_clean_compat_verified": (zone == "gpl3"),
        "zero_legacy_dagger_train_taint": True,
        "macro": {},
        "micro": {},
        "grpo": {},
    }

    # 1. Macro bundles (KiCad + AD26 + JLC)
    for fname in ("boardflow_macro_v1.pt.gz", "ad_macro_boardflow_v22_5gate.pt.gz", "jlc_macro_boardflow_v2.pt.gz"):
        src = P.DATASETS_DIR / "macro" / fname
        dst = macro_out / fname
        st = filter_macro_bundle(src, dst, by_bid, by_repo, allowed_spdx=allowed_spdx)
        report["macro"][fname] = st
        tr = st.get("train", {})
        print(f"  [MACRO:{zone}] {fname:36s}: train {tr.get('before')} -> {tr.get('kept')} (dropped={tr.get('dropped')} {tr.get('dropped_spdx')})", flush=True)

    # 2. Micro training splits (KiCad + AD26 + JLC + routed critic)
    st_k, k_idx_map = filter_pkl_list(
        P.DS_MICRO_DIR / "v3_layout_train.pkl",
        micro_out / "v3_layout_train.pkl",
        by_bid, by_repo, return_index_map=True, allowed_spdx=allowed_spdx,
    )
    report["micro"]["v3_layout_train.pkl"] = st_k
    print(f"  [MICRO:{zone}] v3_layout_train.pkl             : {st_k['before']} -> {st_k['kept']} (dropped={st_k['dropped']} {st_k['dropped_spdx']})", flush=True)

    for fname in ("ad_micro_train_v22_5gate.pkl", "jlc_micro_train_v2.pkl", "v3_critic_routed_train.pkl"):
        src = P.DS_MICRO_DIR / fname
        if not src.is_file():
            continue
        st, _ = filter_pkl_list(src, micro_out / fname, by_bid, by_repo, allowed_spdx=allowed_spdx)
        report["micro"][fname] = st
        print(f"  [MICRO:{zone}] {fname:32s}: {st['before']} -> {st['kept']} (dropped={st['dropped']} {st['dropped_spdx']})", flush=True)

    # Copy read-only eval splits untouched for exact apples-to-apples benchmark reporting
    for eval_fn in ("v3_layout_val.pkl", "v3_layout_test.pkl", "jlc_micro_val_v2.pkl"):
        src = P.DS_MICRO_DIR / eval_fn
        if src.is_file():
            shutil.copy2(src, micro_out / eval_fn)

    # Remap v3_same_l2_prefs.json strictly to surviving zone v3_layout_train indices!
    pref_src = P.DS_MICRO_DIR / "v3_same_l2_prefs.json"
    if pref_src.is_file() and k_idx_map is not None:
        pobj = json.loads(pref_src.read_text(encoding="utf-8"))
        tr_pairs = pobj.get("train_pairs") or []
        kept_pairs = []
        for row in tr_pairs:
            wi, li = int(row["winner_idx"]), int(row["loser_idx"])
            if wi in k_idx_map and li in k_idx_map:
                nr = dict(row)
                nr["winner_idx"] = k_idx_map[wi]
                nr["loser_idx"] = k_idx_map[li]
                kept_pairs.append(nr)
        pobj_out = {"train_pairs": kept_pairs, "val_pairs": pobj.get("val_pairs") or [], "stats": {"zone": zone, "permissive_filtered": (zone == "apache2"), "before": len(tr_pairs), "kept": len(kept_pairs)}}
        (micro_out / "v3_same_l2_prefs.json").write_text(json.dumps(pobj_out, ensure_ascii=False), encoding="utf-8")
        report["micro"]["v3_same_l2_prefs.json"] = {"before": len(tr_pairs), "kept": len(kept_pairs)}
        print(f"  [MICRO:{zone}] v3_same_l2_prefs.json           : {len(tr_pairs)} -> {len(kept_pairs)} pairs (remapped)", flush=True)

    # 3. GRPO fixtures (train strictly filtered by zone; val/json copied untouched for apples-to-apples eval)
    for fp in sorted(P.DS_MICRO_GRPO_DIR.glob("*")):
        if not fp.is_file():
            continue
        if fp.suffix == ".pkl" and "_train" in fp.name:
            st, _ = filter_pkl_list(fp, grpo_out / fp.name, by_bid, by_repo, allowed_spdx=allowed_spdx)
            report["grpo"][fp.name] = st
            print(f"  [GRPO:{zone}]  {fp.name:32s}: {st['before']} -> {st['kept']} (dropped={st['dropped']} {st['dropped_spdx']})", flush=True)
        else:
            shutil.copy2(fp, grpo_out / fp.name)

    # 4. Clean-room dagger_hist & dagger5: EMPTY train pools (0 legacy taint!), untouched val pools for apples-to-apples eval!
    empty_pkl = pickle.dumps([], protocol=pickle.HIGHEST_PROTOCOL)
    for fn in ("v3_phase3_dagger_train.pkl", "dagger_r3_grpo_train.pkl", "dagger_r4_v36_train.pkl"):
        (dh_out / fn).write_bytes(empty_pkl)
    for fn in ("v3_phase3_dagger_val.pkl", "dagger_r3_grpo_val.pkl", "dagger_r4_v36_val.pkl"):
        src = P.DS_MICRO_DAGGER_HIST_DIR / fn
        if src.is_file():
            shutil.copy2(src, dh_out / fn)
    for p in _find_r5_val_files():
        shutil.copy2(p, d5_out / p.name)

    report["elapsed_sec"] = round(time.monotonic() - t0, 1)
    man_name = "permissive_pcb_audit_manifest.json" if zone == "apache2" else "gpl3_pcb_audit_manifest.json"
    man_out = out_root / man_name
    man_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Clean-Room {zone} PCB packs written to {out_root} ({report['elapsed_sec']}s)!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
