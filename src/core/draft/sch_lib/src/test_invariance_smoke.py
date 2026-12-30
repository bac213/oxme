"""Fast CPU Smoke Tests: G5 90-deg R/C Feature Invariance & 6-Mode Critic Mutator Verification."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from .sch_critic_dataset import apply_defect_mode, extract_critic_graph, _clone_sheet
from .sch_dataset import build_layout_graph_from_sheet
from .sch_parser import parse_kicad_sch_sheet
from .sch_schema import CRITIC_DEFECT_MODES, NUM_CRITIC_DEFECTS

LAB_ROOT = Path(__file__).resolve().parent.parent


def run_smoke() -> None:
    curated = json.loads((LAB_ROOT / "data" / "curated_sheets.json").read_text(encoding="utf-8"))
    sample_paths = curated["test_bench_50"][:15]

    # 1. Verify BIT-FOR-BIT G5 invariance on node_feats, pin_side_feats, adj, and all targets
    max_nf_diff = 0.0
    max_psf_diff = 0.0
    max_adj_diff = 0.0
    ax_flips = 0
    for sp in sample_paths:
        s0 = parse_kicad_sch_sheet(sp, rotate_two_pin_rc_deg=0.0)
        s90 = parse_kicad_sch_sheet(sp, rotate_two_pin_rc_deg=90.0)
        g0 = build_layout_graph_from_sheet(s0, include_targets=True)
        g90 = build_layout_graph_from_sheet(s90, include_targets=True)
        max_nf_diff = max(max_nf_diff, float(np.max(np.abs(g0["node_feats"] - g90["node_feats"]))))
        max_psf_diff = max(max_psf_diff, float(np.max(np.abs(g0["pin_side_feats"] - g90["pin_side_feats"]))))
        max_adj_diff = max(max_adj_diff, float(np.max(np.abs(g0["adj"] - g90["adj"]))))
        ax_flips += int(np.sum(g0["axis_target"] != g90["axis_target"]))
        assert np.array_equal(g0["pol_target"], g90["pol_target"])
    print(f"[G5 Feature Invariance] nf_diff={max_nf_diff}, psf_diff={max_psf_diff}, adj_diff={max_adj_diff}, target_flips={ax_flips}")
    assert max_nf_diff == 0.0 and max_psf_diff == 0.0 and max_adj_diff == 0.0 and ax_flips == 0

    # 2. Verify all 6 Critic defect mutators create clear feature shifts
    rng = random.Random(123)
    for m_idx, m_name in enumerate(CRITIC_DEFECT_MODES):
        deltas = []
        for sp in sample_paths[:10]:
            s = parse_kicad_sch_sheet(sp)
            nf0, _ = extract_critic_graph(s)
            mut = _clone_sheet(s)
            dmask = np.zeros((len(s.components), NUM_CRITIC_DEFECTS), dtype=np.float32)
            if apply_defect_mode(mut, m_idx, rng, dmask):
                nf1, _ = extract_critic_graph(mut)
                deltas.append(float(np.abs(nf1 - nf0).sum()))
        print(f"[Critic Mutator {m_idx}:{m_name}] triggered={len(deltas)}/10, mean_L1_feat_delta={np.mean(deltas):.2f}")
        assert len(deltas) >= 5 and np.mean(deltas) > 0.5

    print("ALL CPU SMOKE TESTS PASSED!")


if __name__ == "__main__":
    run_smoke()
