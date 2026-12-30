"""Build Train-Only Compiled Aesthetic Calibration Pairs for SchCriticGNN.

Generates clean > heuristic_compiled and gps_compiled > heuristic_compiled pairs
strictly from train-split sheets (plus separate val calibration pairs for validation),
with ZERO test-split leakage, calibrating Critic readability_score against
wire crossings, Manhattan wirelength, wire-through-body, and power-flag collisions.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from .eval_sch import measure_compiled_sheet
from .sch_compiler import compile_schematic
from .sch_critic_dataset import extract_critic_graph
from .sch_dataset import build_layout_graph_from_sheet
from .sch_models import SchLayoutGPS
from .sch_parser import parse_kicad_sch_sheet

LAB_ROOT = Path(__file__).resolve().parent.parent


def build_calib_pairs(max_train_sheets: int = 450, max_val_sheets: int = 100) -> Dict[str, int]:
    t0 = time.time()
    curated = json.loads((LAB_ROOT / "data" / "curated_sheets.json").read_text(encoding="utf-8"))
    kept = curated["kept_sheets"]

    layout_ckpt = LAB_ROOT / "artifacts" / "v3" / "sch_layout_v3_best.pt"
    if not layout_ckpt.exists():
        layout_ckpt = LAB_ROOT / "checkpoints" / "sch_layout_best.pt"
    lm = SchLayoutGPS().eval()
    lm.load_state_dict(torch.load(layout_ckpt, map_location="cpu", weights_only=False)["model_state"])

    def _run_gps(sh) -> Dict[str, np.ndarray]:
        g = build_layout_graph_from_sheet(sh, include_targets=False)
        with torch.no_grad():
            bp, fl, pin, netl, sl = lm(
                torch.from_numpy(g["node_feats"]),
                torch.from_numpy(g["adj"]),
                torch.from_numpy(g["pin_side_feats"]),
            )
        return {
            "block_pair_logits": bp.numpy(),
            "flow_coords": fl.numpy(),
            "pin_axis_logits": pin.numpy(),
            "net_policy_logits": netl.numpy(),
            "slot_prior": sl.numpy(),
        }

    def _collect(recs: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
        pairs: List[Dict[str, Any]] = []
        used = 0
        for rec in recs:
            if used >= limit:
                break
            if not (6 <= int(rec.get("n_components", 0)) <= 60):
                continue
            sh = parse_kicad_sch_sheet(rec["path"])
            if sh is None or len(sh.components) < 6:
                continue
            used += 1
            orig_m = measure_compiled_sheet(sh, sh)
            heur_res = compile_schematic(sh, gps_preds=None, critic_fn=None, sa_iters=0)
            heur_m = measure_compiled_sheet(heur_res.sheet, sh)
            gps = _run_gps(sh)
            comp_res = compile_schematic(sh, gps_preds=gps, critic_fn=None, sa_iters=0)
            comp_m = measure_compiled_sheet(comp_res.sheet, sh)

            nf_cl, adj_cl = extract_critic_graph(sh)
            nf_hr, adj_hr = extract_critic_graph(heur_res.sheet)
            nf_cp, adj_cp = extract_critic_graph(comp_res.sheet)

            g_cl = {"node_feats": nf_cl, "adj": adj_cl}
            g_hr = {"node_feats": nf_hr, "adj": adj_hr}
            g_cp = {"node_feats": nf_cp, "adj": adj_cp}

            # Pair 1: clean human > ugly heuristic grid
            if (heur_m["crossings"] > orig_m["crossings"] + 1) or (heur_m["wirelength_mm"] > orig_m["wirelength_mm"] * 1.15):
                pairs.append({"winner": g_cl, "loser": g_hr, "weight": 1.0, "kind": "human_gt_heur"})

            # Pair 2: clean GPS compiled > ugly heuristic when strictly better crossings & WL
            comp_pen = comp_m["crossings"] * 12.0 + comp_m["wire_through_body"] * 50.0 + comp_m["wirelength_mm"] * 0.02
            heur_pen = heur_m["crossings"] * 12.0 + heur_m["wire_through_body"] * 50.0 + heur_m["wirelength_mm"] * 0.02
            if comp_m["certified_match"] and comp_m["overlaps"] == 0 and comp_pen + 5.0 < heur_pen:
                pairs.append({"winner": g_cp, "loser": g_hr, "weight": 1.2, "kind": "gps_gt_heur"})
            elif heur_m["certified_match"] and heur_m["overlaps"] == 0 and heur_pen + 5.0 < comp_pen:
                pairs.append({"winner": g_hr, "loser": g_cp, "weight": 0.8, "kind": "heur_gt_gps"})

            if used % 100 == 0:
                print(f"  processed {used}/{limit} sheets -> {len(pairs)} pairs ({time.time()-t0:.1f}s)", flush=True)
        return pairs

    train_recs = [r for r in kept if r["split"] == "train"]
    val_recs = [r for r in kept if r["split"] == "val"]
    # Spread uniformly across train_recs
    step_tr = max(1, len(train_recs) // max(1, max_train_sheets))
    train_sample = train_recs[::step_tr][:max_train_sheets]

    print(f"Building train compiled calib pairs from {len(train_sample)} train sheets...", flush=True)
    tr_pairs = _collect(train_sample, max_train_sheets)
    print(f"Building val compiled calib pairs from {min(len(val_recs), max_val_sheets)} val sheets...", flush=True)
    va_pairs = _collect(val_recs, max_val_sheets)

    out_path = LAB_ROOT / "data" / "processed" / "critic_calib_pairs.pkl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        pickle.dump({"train": tr_pairs, "val": va_pairs}, fh, protocol=pickle.HIGHEST_PROTOCOL)

    counts = {"train_pairs": len(tr_pairs), "val_pairs": len(va_pairs)}
    print(f"Saved {out_path} in {time.time()-t0:.1f}s: {counts}", flush=True)
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-sheets", type=int, default=450)
    ap.add_argument("--val-sheets", type=int, default=100)
    args = ap.parse_args()
    build_calib_pairs(max_train_sheets=args.train_sheets, max_val_sheets=args.val_sheets)
