"""Pillar 4: Capacity-Aware Shared-Rail Pin Assignment (Hungarian & Rust-Portable Auction).

When multiple decoupling capacitors share a power rail (e.g., 3V3 / VDD) connected to multiple
IC power pins, independent per-passive argmax piles all capacitors onto a single highest-scoring
pin. Capacity-aware assignment allocates soft capacity slots per (IC, Pin) within each
(power_net, passive_tier) group so HF caps spread across distinct VDD pins while allowing an
HF cap and a bulk cap to coexist on the same pin.

Both exact Hungarian (`scipy.optimize.linear_sum_assignment`) and zero-dependency greedy
marginal-regret assignment (directly portable to pure Rust in <60 LOC) are provided.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .schema import ROLE_CLASSES

HF_IDX = ROLE_CLASSES.index("hf_decoupling")
BULK_IDX = ROLE_CLASSES.index("bulk_decoupling")


def _passive_tier(role_idx: int) -> str:
    if role_idx == HF_IDX:
        return "hf"
    if role_idx == BULK_IDX:
        return "bulk"
    return "other"


def assign_shared_rail_pins_subgraph(
    sg: Dict[str, Any],
    own_scores: np.ndarray,
    role_preds: Optional[np.ndarray] = None,
    slot_penalty: float = 0.85,
    mode: str = "hungarian",
    only_shared_pwr: bool = True,
) -> Dict[str, int]:
    """Return mapping passive_ref -> chosen candidate index k using capacity-aware assignment.

    Args:
        sg: Subgraph dict containing cand_passive_refs, cand_ic_refs, cand_pin_nums (or pair_indices),
            own_valid, own_is_shared_pwr, pair_indices.
        own_scores: float32 [M] ownership logits from SubcircuitGPSv2.
        role_preds: optional int64 [N] predicted role indices (used to keep HF & bulk slots separate).
        slot_penalty: logit penalty per additional capacitor assigned to the same (ic, pin) slot.
        mode: 'hungarian' (exact min-cost matching) or 'rust_greedy' (marginal-regret auction).
        only_shared_pwr: if True, only apply capacity spreading to shared power rail passives;
            non-shared passives always use direct argmax.
    """
    m = len(own_scores)
    if m == 0:
        return {}

    prefs = sg["cand_passive_refs"]
    ic_refs = sg["cand_ic_refs"]
    valid = sg["own_valid"]
    shared = sg["own_is_shared_pwr"]
    p_idx_arr = sg["pair_indices"]

    # Determine pin identity per candidate k
    pin_nums = sg.get("cand_pin_nums")
    by_p: Dict[str, List[int]] = defaultdict(list)
    for k in range(m):
        if valid[k]:
            by_p[prefs[k]].append(k)

    chosen: Dict[str, int] = {}

    # Bucket shared-rail passives by (net_node_idx, tier)
    buckets: Dict[Tuple[int, str], List[Tuple[str, List[int]]]] = defaultdict(list)
    for pref, ks in by_p.items():
        if len(ks) == 1:
            chosen[pref] = ks[0]
            continue
        is_sh = any(bool(shared[k]) for k in ks)
        if only_shared_pwr and not is_sh:
            chosen[pref] = max(ks, key=lambda k: float(own_scores[k]))
            continue
        # Only spread decoupling caps (HF / bulk); pull-ups/series keep independent argmax
        p_node = int(p_idx_arr[ks[0], 0])
        r_idx = int(role_preds[p_node]) if role_preds is not None else HF_IDX
        tier = _passive_tier(r_idx)
        if tier == "other":
            chosen[pref] = max(ks, key=lambda k: float(own_scores[k]))
            continue
        net_node = int(p_idx_arr[ks[0], 2])
        buckets[(net_node, tier)].append((pref, ks))

    for _, items in buckets.items():
        if len(items) < 2 or slot_penalty <= 0.0:
            for pref, ks in items:
                chosen[pref] = max(ks, key=lambda k: float(own_scores[k]))
            continue

        # Identify distinct (ic_ref, pin_key) pins across this bucket
        def _pin_key(k: int) -> Tuple[str, str]:
            if pin_nums is not None:
                return (ic_refs[k], str(pin_nums[k]))
            # Fallback if cand_pin_nums is not stored in pickle: distinguish by (ic_ref, rounded pair_feats[:6])
            pf = sg["pair_feats"][k]
            return (ic_refs[k], f"{round(float(pf[1]),3)}_{round(float(pf[4]),3)}_{round(float(pf[6]),3)}_{round(float(pf[14]),3)}")

        all_pins_list: List[Tuple[str, str]] = []
        pin_to_id: Dict[Tuple[str, str], int] = {}
        p_cand_map: List[Dict[int, Tuple[int, float]]] = []  # per passive: pin_id -> (best_k, best_score)

        for pref, ks in items:
            cmap: Dict[int, Tuple[int, float]] = {}
            for k in ks:
                pk = _pin_key(k)
                pid = pin_to_id.get(pk)
                if pid is None:
                    pid = len(all_pins_list)
                    pin_to_id[pk] = pid
                    all_pins_list.append(pk)
                sc = float(own_scores[k])
                if pid not in cmap or sc > cmap[pid][1]:
                    cmap[pid] = (k, sc)
            p_cand_map.append(cmap)

        n_pass = len(items)
        n_pins = len(all_pins_list)
        if n_pins < 2:
            for pref, ks in items:
                chosen[pref] = max(ks, key=lambda k: float(own_scores[k]))
            continue

        if mode == "hungarian":
            # Expand each pin into up to max_slots soft-capacity slots:
            # slot s (0, 1, 2, ...) has additive penalty s * slot_penalty
            max_slots = min(n_pass, max(2, (n_pass + n_pins - 1) // n_pins + 1))
            n_cols = n_pins * max_slots
            BIG = 1e5
            cost = np.full((n_pass, n_cols), BIG, dtype=np.float64)
            for i, cmap in enumerate(p_cand_map):
                for pid, (_, sc) in cmap.items():
                    base_col = pid * max_slots
                    for s in range(max_slots):
                        cost[i, base_col + s] = -(sc - s * slot_penalty)
            row_ind, col_ind = linear_sum_assignment(cost)
            for i, c in zip(row_ind, col_ind):
                pref, ks = items[i]
                pid = int(c) // max_slots
                if pid in p_cand_map[i]:
                    chosen[pref] = p_cand_map[i][pid][0]
                else:
                    chosen[pref] = max(ks, key=lambda k: float(own_scores[k]))
        else:
            # Zero-dependency Rust-portable greedy regret assignment:
            # repeatedly assign the unassigned passive with largest (top1 - top2) adjusted margin
            pin_used = [0] * n_pins
            unassigned = set(range(n_pass))
            while unassigned:
                best_i = -1
                best_pid = -1
                best_regret = -1e18
                for i in unassigned:
                    scored = sorted(
                        ((sc - pin_used[pid] * slot_penalty, pid) for pid, (_, sc) in p_cand_map[i].items()),
                        reverse=True,
                    )
                    top1_sc, top1_pid = scored[0]
                    top2_sc = scored[1][0] if len(scored) > 1 else top1_sc - 10.0
                    regret = top1_sc - top2_sc
                    if regret > best_regret:
                        best_regret = regret
                        best_i = i
                        best_pid = top1_pid
                unassigned.remove(best_i)
                pin_used[best_pid] += 1
                pref, _ = items[best_i]
                chosen[pref] = p_cand_map[best_i][best_pid][0]

    return chosen


def evaluate_assignment_v2(
    subgraphs: Sequence[Dict[str, Any]],
    own_scores_list: Sequence[np.ndarray],
    role_preds_list: Optional[Sequence[np.ndarray]] = None,
    slot_penalty: float = 0.85,
    mode: str = "hungarian",
) -> Dict[str, Any]:
    """Evaluate ownership Top-1 & pin collision rate under capacity-aware pin assignment."""
    overall_ok = overall_tot = 0
    sh_pin_ok = sh_pin_tot = 0
    sh_ic_ok = sh_ic_tot = 0
    sh_multi_ok = sh_multi_tot = 0
    raw_collisions = 0
    assigned_collisions = 0
    multi_cap_rails = 0
    true_pin_targets = 0
    raw_pins_covered = 0
    asg_pins_covered = 0

    for idx, (sg, scores) in enumerate(zip(subgraphs, own_scores_list)):
        rpreds = role_preds_list[idx] if role_preds_list is not None else None
        chosen = assign_shared_rail_pins_subgraph(
            sg, scores, role_preds=rpreds, slot_penalty=slot_penalty, mode=mode
        )
        valid = sg["own_valid"]
        labels = sg["own_labels"]
        shared = sg["own_is_shared_pwr"]
        prefs = sg["cand_passive_refs"]
        ic_refs = sg["cand_ic_refs"]
        p_idx_arr = sg["pair_indices"]

        by_p: Dict[str, List[int]] = defaultdict(list)
        for k, pref in enumerate(prefs):
            if valid[k]:
                by_p[pref].append(k)

        # Measure duplicate-pin collisions & unique power-pin coverage before vs after
        raw_pin_loads: Dict[Tuple[int, str, str], int] = defaultdict(int)
        asg_pin_loads: Dict[Tuple[int, str, str], int] = defaultdict(int)
        true_pin_set: set = set()
        rail_pass_cnt: Dict[int, int] = defaultdict(int)

        for pref, ks in by_p.items():
            if len(ks) < 2:
                continue
            pos_ks = [k for k in ks if labels[k] > 0.5]
            if len(pos_ks) != 1:
                continue
            true_k = pos_ks[0]
            pred_k = chosen.get(pref, max(ks, key=lambda k: float(scores[k])))
            raw_k = max(ks, key=lambda k: float(scores[k]))

            overall_tot += 1
            if pred_k == true_k:
                overall_ok += 1

            if shared[true_k]:
                net_node = int(p_idx_arr[true_k, 2])
                rail_pass_cnt[net_node] += 1
                pnums = sg.get("cand_pin_nums")
                t_pk = str(pnums[true_k]) if pnums is not None else f"{round(float(sg['pair_feats'][true_k,1]),3)}_{round(float(sg['pair_feats'][true_k,14]),3)}"
                r_pk = str(pnums[raw_k]) if pnums is not None else f"{round(float(sg['pair_feats'][raw_k,1]),3)}_{round(float(sg['pair_feats'][raw_k,14]),3)}"
                a_pk = str(pnums[pred_k]) if pnums is not None else f"{round(float(sg['pair_feats'][pred_k,1]),3)}_{round(float(sg['pair_feats'][pred_k,14]),3)}"
                true_pin_set.add((net_node, ic_refs[true_k], t_pk))
                raw_pin_loads[(net_node, ic_refs[raw_k], r_pk)] += 1
                asg_pin_loads[(net_node, ic_refs[pred_k], a_pk)] += 1

                sh_pin_tot += 1
                if pred_k == true_k:
                    sh_pin_ok += 1
                distinct_ics = {ic_refs[k] for k in ks}
                if len(distinct_ics) >= 2:
                    sh_ic_tot += 1
                    if ic_refs[pred_k] == ic_refs[true_k]:
                        sh_ic_ok += 1
                    sh_multi_tot += 1
                    if pred_k == true_k:
                        sh_multi_ok += 1

        for net_n, cnt in rail_pass_cnt.items():
            if cnt >= 2:
                multi_cap_rails += 1
        raw_collisions += sum(max(0, c - 1) for c in raw_pin_loads.values())
        assigned_collisions += sum(max(0, c - 1) for c in asg_pin_loads.values())
        true_pin_targets += len(true_pin_set)
        raw_pins_covered += len(true_pin_set & set(raw_pin_loads.keys()))
        asg_pins_covered += len(true_pin_set & set(asg_pin_loads.keys()))

    return {
        "mode": mode,
        "slot_penalty": slot_penalty,
        "overall_top1": round(overall_ok / max(1, overall_tot), 4),
        "shared_pwr_pin_top1": round(sh_pin_ok / max(1, sh_pin_tot), 4),
        "shared_pwr_ic_top1": round(sh_ic_ok / max(1, sh_ic_tot), 4),
        "shared_pwr_multi_ic_pin_top1": round(sh_multi_ok / max(1, sh_multi_tot), 4),
        "shared_pwr_pin_groups": sh_pin_tot,
        "raw_pin_collisions": raw_collisions,
        "assigned_pin_collisions": assigned_collisions,
        "collision_reduction_pct": round(100.0 * (raw_collisions - assigned_collisions) / max(1, raw_collisions), 1),
        "raw_pin_coverage_recall": round(raw_pins_covered / max(1, true_pin_targets), 4),
        "assigned_pin_coverage_recall": round(asg_pins_covered / max(1, true_pin_targets), 4),
    }
