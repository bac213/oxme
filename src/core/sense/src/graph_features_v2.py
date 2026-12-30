"""v2 IC-centric dense subgraph builder extending pair_feats [0..15] with schematic coords [16..19].

Reuses v1 zero-leakage feature extraction from `src/graph_features.py` without modifying it.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .graph_features import (
    PASSIVE_CATS,
    CandidatePair,
    IntrinsicPinInfo,
    LocalSubgraph,
    build_board_net_index,
    compute_ic_intrinsic_pins,
    extract_ic_subgraph,
)
from .kicad_sch_parser import SchPlacement
from .schema import BoardIR
from .schema_v2 import PAIR_FEAT_DIM_V2


@dataclass
class LocalSubgraphV2:
    board_id: str
    anchor_ic_ref: str
    node_kinds: List[str]
    node_keys: List[str]
    comp_to_idx: Dict[str, int]
    net_to_idx: Dict[int, int]
    node_feats: np.ndarray        # float32 [N, 32]
    adj: np.ndarray               # float32 [4, N, N]
    pair_indices: np.ndarray      # int64   [M, 3]
    pair_feats: np.ndarray        # float32 [M, 20]
    candidates: List[CandidatePair]
    has_sch_any: bool = False


def _compute_sch_pair_features(
    candidates: List[CandidatePair],
    sch_placements: Optional[Dict[str, List[SchPlacement]]],
) -> Tuple[np.ndarray, bool]:
    """Compute [M, 4] pin-exact schematic features (has_sch_coords, sch_same_sheet, sch_dist_norm, sch_rank_inv)."""
    m = len(candidates)
    out = np.zeros((m, 4), dtype=np.float32)
    if m == 0 or not sch_placements:
        return out, False

    def _get_pls(ref: str) -> Optional[List[SchPlacement]]:
        return sch_placements.get(ref) or sch_placements.get(ref.upper())

    # Group candidate indices by passive_ref
    by_passive: Dict[str, List[int]] = defaultdict(list)
    for k, cand in enumerate(candidates):
        by_passive[cand.passive_ref].append(k)

    any_sch = False
    for pref, ks in by_passive.items():
        p_pls = _get_pls(pref)
        if not p_pls:
            continue

        # Evaluate each candidate (ic_ref, pin_num) using exact pin coordinates when available
        cand_metrics: Dict[int, Tuple[float, float, Tuple[int, float]]] = {}
        rank_items: List[Tuple[Tuple[int, float], int]] = []

        for k in ks:
            cand = candidates[k]
            ic_pls = _get_pls(cand.ic_ref)
            if not ic_pls:
                continue

            pin_key = str(cand.pin_num).strip()
            ic_pin_pls = [(ip, ip.pin_coords[pin_key]) for ip in ic_pls if pin_key and pin_key in ip.pin_coords]

            same_sheet = False
            direct_wire = False
            best_dist = 1e9
            best_diag = 363.7

            if ic_pin_pls:
                # Exact pin-level distance + direct wire connectivity (no power-symbol teleport)
                for pp in p_pls:
                    p_pts = list(pp.pin_coords.values()) if pp.pin_coords else [(pp.x_mm, pp.y_mm)]
                    p_cids = set(pp.pin_wire_comp.values()) if pp.pin_wire_comp else set()
                    for ip, (ix, iy) in ic_pin_pls:
                        if pp.sheet_id == ip.sheet_id:
                            same_sheet = True
                            ic_cid = ip.pin_wire_comp.get(pin_key) if ip.pin_wire_comp else None
                            if ic_cid is not None and ic_cid in p_cids:
                                direct_wire = True
                            for px, py in p_pts:
                                d = math.hypot(px - ix, py - iy)
                                if d < best_dist:
                                    best_dist = d
                                    best_diag = max(100.0, pp.sheet_diag_mm)
            else:
                # Fallback to IC symbol centroid when pin coordinates are absent
                for pp in p_pls:
                    for ip in ic_pls:
                        if pp.sheet_id == ip.sheet_id:
                            same_sheet = True
                            d = math.hypot(pp.x_mm - ip.x_mm, pp.y_mm - ip.y_mm)
                            if d < best_dist:
                                best_dist = d
                                best_diag = max(100.0, pp.sheet_diag_mm)

            if same_sheet:
                dist_norm = min(2.0, best_dist / max(10.0, best_diag * 0.25))
                tier_val = 1.0 if direct_wire else 0.5
                sort_key = (0 if direct_wire else 1, round(best_dist, 2))
            else:
                dist_norm = 2.0
                tier_val = 0.0
                sort_key = (2, 0.0)

            cand_metrics[k] = (tier_val, dist_norm, sort_key)
            rank_items.append((sort_key, k))

        if not cand_metrics:
            continue

        rank_items.sort(key=lambda x: x[0])
        cand_ranks: Dict[int, int] = {}
        prev_key: Optional[Tuple[int, float]] = None
        cur_rank = 0
        for idx, (skey, k) in enumerate(rank_items):
            if prev_key is None or skey != prev_key:
                cur_rank = idx
                prev_key = skey
            cand_ranks[k] = cur_rank

        for k, (same_f, dist_n, _) in cand_metrics.items():
            rank_inv = 1.0 / (1.0 + float(cand_ranks[k]))
            out[k, 0] = 1.0
            out[k, 1] = same_f
            out[k, 2] = float(dist_n)
            out[k, 3] = float(rank_inv)
            any_sch = True

    return out, any_sch


def extract_ic_subgraph_v2(
    board: BoardIR,
    anchor_ic_ref: str,
    max_nodes: int = 96,
    max_pwr_passives_per_rail: int = 18,
    max_competing_ics_per_rail: int = 6,
    preindexed: Optional[Tuple] = None,
    ic_pins_cache: Optional[Dict[str, Dict[str, IntrinsicPinInfo]]] = None,
    sch_placements: Optional[Dict[str, List[SchPlacement]]] = None,
) -> Optional[LocalSubgraphV2]:
    """Build v2 IC-centric subgraph with 20-dim pair_feats (16 pure-PCB + 4 schematic)."""
    sg = extract_ic_subgraph(
        board=board,
        anchor_ic_ref=anchor_ic_ref,
        max_nodes=max_nodes,
        max_pwr_passives_per_rail=max_pwr_passives_per_rail,
        max_competing_ics_per_rail=max_competing_ics_per_rail,
        preindexed=preindexed,
        ic_pins_cache=ic_pins_cache,
    )
    if sg is None:
        return None

    sch_feats, any_sch = _compute_sch_pair_features(sg.candidates, sch_placements)
    if sg.pair_feats.shape[0] > 0:
        pf20 = np.concatenate([sg.pair_feats.astype(np.float32), sch_feats], axis=1)
    else:
        pf20 = np.zeros((0, PAIR_FEAT_DIM_V2), dtype=np.float32)

    return LocalSubgraphV2(
        board_id=sg.board_id,
        anchor_ic_ref=sg.anchor_ic_ref,
        node_kinds=sg.node_kinds,
        node_keys=sg.node_keys,
        comp_to_idx=sg.comp_to_idx,
        net_to_idx=sg.net_to_idx,
        node_feats=sg.node_feats,
        adj=sg.adj,
        pair_indices=sg.pair_indices,
        pair_feats=pf20,
        candidates=sg.candidates,
        has_sch_any=any_sch,
    )
