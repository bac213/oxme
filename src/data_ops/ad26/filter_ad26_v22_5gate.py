# -*- coding: utf-8 -*-
r"""Apply Gate-5 autorouter blacklist + Macro extreme-|Xp|>12 outlier guard onto AD26 v2.1 Clean
-> outputs ultra-clean 5-Gate AD26 v2.2 packs for Colab next4 training!

Inputs:
  - E:\rwkk\tools\pcb-foundation\expansion\ad_scale\ad26_v21_quality_manifest.json (re-audited with Gate 5!)
  - E:\rwkk\tools\pcb-foundation\expansion\ad_scale\extractors\macro\out_v21_clean\ad_macro_boardflow_v21_clean.pt.gz
  - E:\rwkk\tools\pcb-foundation\expansion\ad_scale\extractors\micro\out_v21_clean\ad_micro_train_v21_clean.pkl

Outputs:
  - E:\rwkk\tools\pcb-foundation\expansion\ad_scale\ad26_v22_5gate_quality_manifest.json
  - E:\rwkk\tools\pcb-foundation\expansion\ad_scale\extractors\macro\out_v22_5gate\ad_macro_boardflow_v22_5gate.pt.gz
  - E:\rwkk\tools\pcb-foundation\expansion\ad_scale\extractors\micro\out_v22_5gate\ad_micro_train_v22_5gate.pkl
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import torch

AD_SCALE = Path(r"E:\rwkk\tools\pcb-foundation\expansion\ad_scale")
MACRO_LAB = Path(r"E:\rwkk\tools\pcb-macro-lab")
sys.path.insert(0, str(AD_SCALE))
sys.path.insert(0, str(MACRO_LAB))
sys.path.insert(0, str(AD_SCALE / "extractors" / "macro"))

import geom_quality_gate as GQG  # noqa: E402
from v21_closure import train_v21_compact as M_V21  # noqa: E402
import extract_ad_macro as AM  # noqa: E402


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    t0 = time.time()
    # 1. Run 5-Gate quality auditor over all AD26 v2 exports -> ad26_v22_5gate_quality_manifest.json
    q_out = AD_SCALE / "ad26_v22_5gate_quality_manifest.json"
    sys.argv = ["geom_quality_gate.py", "--out", str(q_out)]
    GQG.main()

    qman = json.loads(q_out.read_text(encoding="utf-8"))["boards"]
    accepted = {bid.lower() for bid, q in qman.items() if q.get("accepted")}
    ar_rejected = sorted(bid for bid, q in qman.items() if any("autorouter" in r for r in q.get("reasons", [])))
    print(f"[ad-5gate] accepted={len(accepted)} | autorouter_rejected={len(ar_rejected)}: {ar_rejected[:10]}", flush=True)

    # 2. Filter Macro v2.1 Clean -> v2.2 5-Gate by slicing CSR directly (preserves ALL 38 keys byte-for-byte!)
    src_macro = AD_SCALE / "extractors" / "macro" / "out_v21_clean" / "ad_macro_boardflow_v21_clean.pt.gz"
    with gzip.open(src_macro, "rb") as f:
        raw_bundle = torch.load(io.BytesIO(f.read()), map_location="cpu", weights_only=False)
    sp = raw_bundle["train"]
    nb = int(sp["num_boards"])
    v_ptr = sp["v_ptr"]
    u_ptr = sp["u_ptr"]
    p_ptr = sp["p_ptr"]
    e_ptr = sp["e_ptr"]
    d_ptr = sp["d_ptr"]
    xp_all = sp["Xp"].float()
    keep_idx = []
    drop_ar = 0
    drop_xp = 0
    for i in range(nb):
        bid = str(sp["metas"][i].get("board_id") or "").lower()
        if bid not in accepted:
            drop_ar += 1
            continue
        ps, pe = int(p_ptr[i]), int(p_ptr[i + 1])
        xp_max = float(xp_all[ps:pe].abs().max().item()) if pe > ps else 0.0
        if xp_max > 12.0:
            drop_xp += 1
            continue
        keep_idx.append(i)

    def _slice_ptr_arr(arr, ptr, idxs, dim=0):
        chunks = []
        new_ptr = [0]
        for i in idxs:
            s, e = int(ptr[i]), int(ptr[i + 1])
            sl = arr[s:e] if dim == 0 else arr[:, s:e]
            chunks.append(sl)
            new_ptr.append(new_ptr[-1] + (e - s))
        cat = torch.cat(chunks, dim=dim) if chunks else arr[:0]
        return cat, torch.tensor(new_ptr, dtype=ptr.dtype)

    v_keys = ["Xv", "group", "lock_mask", "q_lock", "pose_lock", "Y_q", "Y_pose", "Y_rot_deg", "Y_halo", "halo_mask", "comp_size_mm", "heat_weight", "Xs", "sch_valid", "sch_q"]
    u_keys = ["Xu", "net_type", "net_deg_pad", "net_deg_comp", "net_deg_mod"]
    p_keys = ["Xp", "pad_comp", "pad_net", "pad_role", "pad_local_xy", "pad_lock_abs_xy"]
    new_sp = {"num_boards": len(keep_idx), "metas": [sp["metas"][i] for i in keep_idx]}
    idx_t = torch.tensor(keep_idx, dtype=torch.long)
    new_sp["b"] = sp["b"][idx_t]
    new_sp["domain_id"] = sp["domain_id"][idx_t]
    for k in v_keys:
        new_sp[k], new_v_ptr = _slice_ptr_arr(sp[k], v_ptr, keep_idx, dim=0)
    new_sp["v_ptr"] = new_v_ptr
    for k in u_keys:
        new_sp[k], new_u_ptr = _slice_ptr_arr(sp[k], u_ptr, keep_idx, dim=0)
    new_sp["u_ptr"] = new_u_ptr
    for k in p_keys:
        new_sp[k], new_p_ptr = _slice_ptr_arr(sp[k], p_ptr, keep_idx, dim=0)
    new_sp["p_ptr"] = new_p_ptr
    new_sp["sch_edge_index"], new_e_ptr = _slice_ptr_arr(sp["sch_edge_index"], e_ptr, keep_idx, dim=1)
    new_sp["sch_edge_attr"], _ = _slice_ptr_arr(sp["sch_edge_attr"], e_ptr, keep_idx, dim=0)
    new_sp["e_ptr"] = new_e_ptr
    new_sp["decoup_pairs"], new_d_ptr = _slice_ptr_arr(sp["decoup_pairs"], d_ptr, keep_idx, dim=0)
    new_sp["d_ptr"] = new_d_ptr

    out_macro_dir = AD_SCALE / "extractors" / "macro" / "out_v22_5gate"
    out_macro_dir.mkdir(parents=True, exist_ok=True)
    out_macro = out_macro_dir / "ad_macro_boardflow_v22_5gate.pt.gz"
    new_bundle = {
        "train": new_sp,
        "val": AM.empty_pack(),
        "test": AM.empty_pack(),
    }
    with out_macro.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=4, mtime=0) as f:
            torch.save(new_bundle, f)
    macro_meta = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_boards": nb,
        "kept_boards": len(keep_idx),
        "dropped_gate5": drop_ar,
        "dropped_extreme_xp_gt12": drop_xp,
        "unique_repos": len({str(m.get("repo", "")).lower() for m in new_sp["metas"]}),
        "max_abs_xp": float(new_sp["Xp"].abs().max().item()),
        "sha256": _sha256(out_macro),
    }
    (out_macro_dir / "summary_v22_5gate.json").write_text(json.dumps(macro_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("AD26_MACRO_V22_5GATE:", json.dumps(macro_meta, ensure_ascii=False, indent=2), flush=True)

    # 3. Filter Micro v2.1 Clean -> v2.2 5-Gate
    src_micro = AD_SCALE / "extractors" / "micro" / "out_v21_clean" / "ad_micro_train_v21_clean.pkl"
    rows = pickle.load(open(src_micro, "rb"))
    kept_micro = [r for r in rows if str(r.get("board_id", "")).lower() in accepted]
    out_micro_dir = AD_SCALE / "extractors" / "micro" / "out_v22_5gate"
    out_micro_dir.mkdir(parents=True, exist_ok=True)
    out_micro = out_micro_dir / "ad_micro_train_v22_5gate.pkl"
    with out_micro.open("wb") as f:
        pickle.dump(kept_micro, f, protocol=pickle.HIGHEST_PROTOCOL)
    micro_meta = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_rows": len(rows),
        "kept_rows": len(kept_micro),
        "dropped_gate5": len(rows) - len(kept_micro),
        "unique_boards": len({r["board_id"] for r in kept_micro}),
        "unique_repos": len({str(r.get("repo", "")).lower() for r in kept_micro}),
        "sha256": _sha256(out_micro),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_micro_dir / "summary_v22_5gate.json").write_text(json.dumps(micro_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("AD26_MICRO_V22_5GATE:", json.dumps(micro_meta, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
