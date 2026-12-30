"""P3/P5 Reference: Rule Baseline v2 (pure netlist + value + schematic features, zero PCB coords).

Upgrades v1 rule_baseline.py with:
- Signal-side RC/LC low-pass filter rule (Fix 2 parity)
- Schematic proximity scoring option when pair_feats[:, 16] (has_sch_coords) == 1.0
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from .rule_baseline import _decode_cap_f, _decode_cat, _decode_ind_h, _decode_res_ohm
from .schema import ROLE_TO_IDX


def predict_rules_on_subgraph_v2(
    node_feats: np.ndarray,
    adj: np.ndarray,
    pair_indices: np.ndarray,
    pair_feats: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (role_preds [N], ownership_scores [M]) using pure netlist + value (+ optional sch)."""
    n = node_feats.shape[0]
    cats = [_decode_cat(node_feats[i]) for i in range(n)]

    sig_adj = adj[0] > 0.0
    pwr_adj = adj[1] > 0.0
    gnd_adj = adj[2] > 0.0
    adj_pin = adj[3] > 0.0

    def net_neighbors_of(i: int) -> List[int]:
        return list(np.where(sig_adj[i] | pwr_adj[i] | gnd_adj[i])[0])

    def comp_neighbors_of_net(net_i: int) -> List[int]:
        return [j for j in net_neighbors_of(net_i) if cats[j] != "NET"]

    # DC-DC switching inductors
    dcdc_ics = set()
    dcdc_sw_nets = set()
    dcdc_inductors = set()
    for i in range(n):
        if cats[i] != "L":
            continue
        ind_h = _decode_ind_h(node_feats[i])
        length_mm = math.expm1(float(node_feats[i, 11]))
        is_pwr_l = (ind_h is not None and ind_h >= 3.3e-7) or (ind_h is None and length_mm >= 2.5)
        if not is_pwr_l:
            continue
        for sn in np.where(sig_adj[i])[0]:
            gdeg = math.expm1(float(node_feats[sn, 26]))
            if gdeg > 7.0:
                continue
            ics_on_sn = [c for c in comp_neighbors_of_net(int(sn)) if cats[c] == "IC"]
            if ics_on_sn:
                dcdc_inductors.add(i)
                dcdc_sw_nets.add(int(sn))
                dcdc_ics.update(ics_on_sn)

    # Power-side AND signal-side RC/LC filter feeds
    rc_feeds = set()
    filtered_nets = set()
    for i in range(n):
        if cats[i] not in ("FB", "L", "R") or i in dcdc_inductors:
            continue
        if node_feats[i, 15] < 0.5:
            continue
        p_nets = list(np.where(pwr_adj[i])[0])
        s_nets = list(np.where(sig_adj[i])[0])
        g_nets = list(np.where(gnd_adj[i])[0])
        if g_nets:
            continue
        if len(p_nets) == 1 and len(s_nets) == 1:
            if cats[i] == "R":
                r_ohm = _decode_res_ohm(node_feats[i])
                if r_ohm is not None and (r_ohm > 1000.0 or r_ohm <= 0.1):
                    continue
            sn = s_nets[0]
            comps = comp_neighbors_of_net(sn)
            if any(cats[c] == "IC" for c in comps) and any(cats[c] == "C" and np.any(gnd_adj[c]) for c in comps):
                rc_feeds.add(i)
                filtered_nets.add(sn)
        elif len(p_nets) == 0 and len(s_nets) == 2:
            if cats[i] == "R":
                r_ohm = _decode_res_ohm(node_feats[i])
                if r_ohm is not None and not (1.0 <= r_ohm <= 47_000.0):
                    continue
            for sn in s_nets:
                gdeg = math.expm1(float(node_feats[sn, 26]))
                if gdeg > 10.0:
                    continue
                comps = [c for c in comp_neighbors_of_net(sn) if c != i]
                has_ic = any(cats[c] == "IC" and c not in dcdc_ics for c in comps)
                has_cap_gnd = any(cats[c] == "C" and np.any(gnd_adj[c]) for c in comps)
                has_r_gnd = any(cats[c] == "R" and np.any(gnd_adj[c]) for c in comps)
                if has_ic and has_cap_gnd and not has_r_gnd:
                    rc_feeds.add(i)
                    filtered_nets.add(sn)
                    break

    role_preds = np.full(n, ROLE_TO_IDX["other"], dtype=np.int64)
    for i in range(n):
        cat = cats[i]
        if cat in ("NET", "IC", "CONN", "XTAL", "OTHER"):
            continue
        s_nets = list(np.where(sig_adj[i])[0])
        p_nets = list(np.where(pwr_adj[i])[0])
        g_nets = list(np.where(gnd_adj[i])[0])

        if cat == "TVS":
            role_preds[i] = ROLE_TO_IDX["esd_protection"]
            continue
        if cat == "C" and g_nets and s_nets:
            if any(cats[c] == "XTAL" for sn in s_nets for c in comp_neighbors_of_net(sn)):
                role_preds[i] = ROLE_TO_IDX["xtal_load_cap"]
                continue
        if i in dcdc_inductors:
            role_preds[i] = ROLE_TO_IDX["dcdc_power_loop"]
            continue
        if cat == "C" and not g_nets and any(sn in dcdc_sw_nets for sn in s_nets):
            role_preds[i] = ROLE_TO_IDX["dcdc_power_loop"]
            continue
        if cat == "C" and len(s_nets) == 2 and not g_nets and not p_nets:
            if adj_pin[s_nets[0], s_nets[1]]:
                role_preds[i] = ROLE_TO_IDX["diff_bridge_cap"]
                continue
        if i in rc_feeds:
            role_preds[i] = ROLE_TO_IDX["rc_lc_filter_feed"]
            continue
        if cat in ("R", "C", "L") and len(s_nets) == 2 and not g_nets and not p_nets:
            r_ok = True
            if cat == "R":
                r_ohm = _decode_res_ohm(node_feats[i])
                if r_ohm is not None and (r_ohm <= 1.0 or r_ohm > 10_000.0):
                    r_ok = False
            hit_diff = False
            if r_ok:
                for sn in s_nets:
                    for an in np.where(adj_pin[sn])[0]:
                        for c2 in comp_neighbors_of_net(int(an)):
                            if c2 != i and cats[c2] == "C" and sig_adj[c2, sn]:
                                hit_diff = True
                                break
            if hit_diff:
                role_preds[i] = ROLE_TO_IDX["diff_pair_leg"]
                continue
        if cat == "C" and g_nets and (p_nets or any(sn in filtered_nets for sn in s_nets)):
            cap_f = _decode_cap_f(node_feats[i])
            if cap_f is not None:
                role_preds[i] = ROLE_TO_IDX["hf_decoupling"] if cap_f <= 1.0e-6 else ROLE_TO_IDX["bulk_decoupling"]
            else:
                length_mm = math.expm1(float(node_feats[i, 11]))
                role_preds[i] = ROLE_TO_IDX["hf_decoupling"] if length_mm <= 2.4 else ROLE_TO_IDX["bulk_decoupling"]
            continue
        if cat == "R" and s_nets:
            role_preds[i] = ROLE_TO_IDX["pull_bias_series"]
            continue

    m = pair_feats.shape[0]
    own_scores = np.zeros(m, dtype=np.float32)
    has_sch_col = pair_feats.shape[1] >= 20
    for k in range(m):
        pf = pair_feats[k]
        score = (
            2.0 * pf[0]
            + 0.5 * (1.0 - pf[0])
            + 1.5 * pf[15]
            - 0.35 * pf[4]
            + 1.0 * pf[13]
            + 0.4 * pf[9]
            + 0.3 * pf[7]
            - 0.1 * pf[8]
        )
        if has_sch_col and pf[16] > 0.5:
            score += 1.2 * pf[17] - 0.8 * pf[18] + 1.5 * pf[19]
        own_scores[k] = float(score)

    return role_preds, own_scores
